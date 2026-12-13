"""Tests for PreviewInspector fallback, timestamp lead-in, PDF paging, clipboard, and OS reveal commands."""

from __future__ import annotations

from PySide6.QtGui import QColor, QGuiApplication, QImage

from mediadig.gui import platform_ops
from mediadig.gui.client import DaemonClient
from mediadig.gui.state import AppSettings
from mediadig.gui.widgets.preview_pane import PreviewInspector
from mediadig.gui.widgets.result_model import SearchResultItem


def test_platform_ops_reveal_and_video_open_commands() -> None:
    assert platform_ops.compute_seek_start(14.0, 5.0) == 9.0
    assert platform_ops.compute_seek_start(3.0, 5.0) == 0.0
    assert platform_ops.compute_seek_start(None, 5.0) == 0.0

    win_cmd = platform_ops.build_reveal_command("C:/Users/me/cat.mp4", platform="win32")
    assert win_cmd == ("explorer.exe", ["/select,C:\\Users\\me\\cat.mp4"])

    mac_cmd = platform_ops.build_reveal_command("/Users/me/cat.mp4", platform="darwin")
    assert mac_cmd == ("open", ["-R", "/Users/me/cat.mp4"])

    mpv_cmd = platform_ops.build_video_open_command(
        "/v/cat.mp4", 14.0, player="mpv", lead_in_s=5.0, which_fn=lambda n: f"/usr/bin/{n}"
    )
    assert mpv_cmd == ("/usr/bin/mpv", ["--start=9.0", "--", "/v/cat.mp4"])

    vlc_cmd = platform_ops.build_video_open_command(
        "/v/cat.mp4", 14.0, player="vlc", lead_in_s=0.0, which_fn=lambda n: f"/usr/bin/{n}"
    )
    assert vlc_cmd == ("/usr/bin/vlc", ["--start-time=14.0", "/v/cat.mp4"])

    assert (
        platform_ops.build_video_open_command("/v/cat.mp4", 14.0, player="system", which_fn=lambda _n: None)
        is None
    )


def test_preview_fallback_video_stepper_pdf_paging_and_clipboard(
    qtbot, mock_daemon, isolated_settings: AppSettings
) -> None:
    client = DaemonClient()
    client.configure("127.0.0.1", mock_daemon.port, mock_daemon.token)

    pane = PreviewInspector(client, isolated_settings, enable_multimedia=False)
    qtbot.addWidget(pane)
    pane.show()
    assert pane.multimedia_available is False

    # Video without QtMultimedia degrades cleanly to daemon frame fetch + +/-2s frame stepper.
    vid = SearchResultItem.from_api(mock_daemon.search_results[0])
    pane.show_item(vid)
    qtbot.waitUntil(lambda: not pane.current_frame_image().isNull(), timeout=3000)
    assert any("/v1/files/101/frame?t=14.00" in p for _m, p, _b in mock_daemon.requests)

    pane._step_frame(2.0)
    qtbot.waitUntil(
        lambda: any("/v1/files/101/frame?t=16.00" in p for _m, p, _b in mock_daemon.requests),
        timeout=3000,
    )

    # Copy current frame places an image into QClipboard.
    assert pane.copy_current_frame() is True
    cb = QGuiApplication.clipboard()
    assert cb is not None and not cb.image().isNull()

    # Copy file URI sets local file URL on clipboard.
    platform_ops.copy_file_uri("/home/user/Videos/cat_jump.mp4")
    assert cb.mimeData().hasUrls()
    assert cb.mimeData().urls()[0].toLocalFile() == "/home/user/Videos/cat_jump.mp4"

    # PDF opens matched page 3 and Next Page requests page 4.
    pdf = SearchResultItem.from_api(mock_daemon.search_results[2])
    pane.show_item(pdf)
    qtbot.waitUntil(
        lambda: any("/v1/files/103/page?page=3" in p for _m, p, _b in mock_daemon.requests),
        timeout=3000,
    )
    pane._load_pdf_page(4)
    qtbot.waitUntil(
        lambda: any("/v1/files/103/page?page=4" in p for _m, p, _b in mock_daemon.requests),
        timeout=3000,
    )

    # Explicit synthetic image check.
    img = QImage(32, 32, QImage.Format.Format_RGB32)
    img.fill(QColor("#336699"))
    assert platform_ops.copy_image(img) is True


def test_local_image_preview_honors_exif_orientation(
    qtbot, tmp_path, mock_daemon, isolated_settings: AppSettings
) -> None:
    from PIL import Image

    # Write a 40x20 landscape JPEG tagged with EXIF Orientation=6 (90° CW -> should display 20x40 portrait).
    img_path = tmp_path / "rotated.jpg"
    im = Image.new("RGB", (40, 20), (100, 150, 200))
    exif = im.getexif()
    exif[0x0112] = 6
    im.save(img_path, format="JPEG", exif=exif)

    client = DaemonClient()
    client.configure("127.0.0.1", mock_daemon.port, mock_daemon.token)
    pane = PreviewInspector(client, isolated_settings, enable_multimedia=False)
    qtbot.addWidget(pane)
    try:
        pane.show_item(
            SearchResultItem(
                file_id=0,
                segment_id=None,
                root_id=1,
                path=str(img_path),
                name="rotated.jpg",
                kind="image",
                score=1.0,
                match="words",
                snippet="",
                t=None,
                page=None,
            )
        )
        cur = pane.current_frame_image()
        assert not cur.isNull()
        assert (cur.width(), cur.height()) == (20, 40)
    finally:
        client.close()


def test_preview_ignores_late_async_responses_after_selection_change_and_clear(
    qtbot, tmp_path, isolated_settings: AppSettings
) -> None:
    from PIL import Image
    from PySide6.QtCore import QObject, Signal
    from conftest import make_test_png

    # Local green image on disk.
    local_img_path = tmp_path / "local_green.png"
    Image.new("RGB", (32, 32), (20, 210, 40)).save(local_img_path)
    late_blue_png = make_test_png((30, 60, 220), size=(64, 48), label="LATE")

    class _FakeReply(QObject):
        finished = Signal()

        def __init__(self) -> None:
            super().__init__()
            self.aborted = False

        def isRunning(self) -> bool:
            return not self.aborted

    class _DelayedClient:
        configured = True

        def __init__(self) -> None:
            self.aborted: list[_FakeReply] = []
            self.cancelled_tags: list[str] = []
            self.pending_binary: list[tuple[str, _FakeReply, object, object]] = []
            self.pending_files: list[tuple[int, _FakeReply, object, object]] = []

        def frame_url(self, file_id: int, t: float) -> str:
            return f"/v1/files/{file_id}/frame?t={t:.2f}"

        def page_url(self, file_id: int, page: int, width: int = 1024) -> str:
            return f"/v1/files/{file_id}/page?page={page}&width={width}"

        def thumb_url(self, file_id: int, *, size: int = 320, t=None, page=None) -> str:
            return f"/v1/files/{file_id}/thumb?size={size}"

        def fetch_binary(self, url: str, *, on_ok, on_err=None, timeout_ms=15_000, tag=None):
            rep = _FakeReply()
            self.pending_binary.append((url, rep, on_ok, on_err))
            return rep

        def get_file(self, file_id: int, on_ok, on_err=None):
            rep = _FakeReply()
            self.pending_files.append((file_id, rep, on_ok, on_err))
            return rep

        def abort_reply(self, reply) -> None:
            if isinstance(reply, _FakeReply):
                reply.aborted = True
                self.aborted.append(reply)

        def cancel_tag(self, tag: str) -> None:
            self.cancelled_tags.append(tag)

    fake = _DelayedClient()
    pane = PreviewInspector(fake, isolated_settings, enable_multimedia=False)  # type: ignore[arg-type]
    qtbot.addWidget(pane)

    video_item = SearchResultItem(
        file_id=101,
        segment_id=501,
        root_id=2,
        path="/missing/video.mp4",
        name="video.mp4",
        kind="video",
        score=4.0,
        match="both",
        snippet="video snippet",
        t=12.0,
        page=None,
    )
    local_img_item = SearchResultItem(
        file_id=202,
        segment_id=None,
        root_id=1,
        path=str(local_img_path),
        name="local_green.png",
        kind="image",
        score=3.5,
        match="words",
        snippet="green image snippet",
        t=None,
        page=None,
    )
    pdf_item = SearchResultItem(
        file_id=103,
        segment_id=503,
        root_id=1,
        path="/missing/doc.pdf",
        name="doc.pdf",
        kind="pdf",
        score=2.8,
        match="meaning",
        snippet="pdf snippet",
        t=None,
        page=2,
    )

    # 1. Show video -> starts async /frame and /v1/files/101 requests.
    pane.show_item(video_item)
    assert len(fake.pending_binary) == 1
    assert len(fake.pending_files) == 1
    vid_frame_url, vid_frame_reply, vid_frame_ok, vid_frame_err = fake.pending_binary[0]
    _vid_fid, vid_detail_reply, vid_detail_ok, _vid_detail_err = fake.pending_files[0]
    assert "/v1/files/101/frame" in vid_frame_url

    # 2. Switch immediately to local green image -> previous replies aborted and green image displayed.
    pane.show_item(local_img_item)
    assert vid_frame_reply in fake.aborted
    assert vid_detail_reply in fake.aborted
    cur = pane.current_frame_image()
    assert not cur.isNull()
    assert cur.pixelColor(16, 16).green() > 180

    # 3. Late callbacks from previous video arrive -> must be ignored without overwriting green image or OCR.
    vid_frame_ok(late_blue_png, {})
    vid_frame_err(500, "late error")
    vid_detail_ok(
        {
            "file_id": 101,
            "size": 999999,
            "segments": [{"id": 501, "t": 12.0, "text": "STALE VIDEO OCR"}],
        }
    )
    cur_after = pane.current_frame_image()
    assert not cur_after.isNull()
    assert cur_after.pixelColor(16, 16).green() > 180
    assert cur_after.pixelColor(16, 16).blue() < 80
    assert "STALE VIDEO OCR" not in pane._ocr_box.toPlainText()
    assert pane._title_lbl.text() == "local_green.png"

    # 4. Show PDF then clear_preview() -> replies aborted and late /page & /files responses leave preview cleared.
    pane.show_item(pdf_item)
    pdf_page_url, pdf_page_reply, pdf_page_ok, pdf_page_err = fake.pending_binary[-1]
    _pdf_fid, pdf_detail_reply, pdf_detail_ok, _pdf_detail_err = fake.pending_files[-1]
    assert "/v1/files/103/page" in pdf_page_url

    pane.clear_preview()
    assert pdf_page_reply in fake.aborted
    assert pdf_detail_reply in fake.aborted
    assert pane.current_frame_image().isNull()

    pdf_page_ok(late_blue_png, {})
    pdf_page_err(500, "late page err")
    pdf_detail_ok({"file_id": 103, "segments": [{"id": 503, "page": 2, "text": "STALE PDF OCR"}]})
    assert pane.current_frame_image().isNull()
    assert pane._title_lbl.text() == "No selection"
    assert pane._ocr_box.toPlainText() == ""

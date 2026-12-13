"""Tests for dynamic ffmpeg frame extraction, ffprobe fallback, progress callbacks, and preview helpers."""

from __future__ import annotations

import io
import logging
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mediadig import config, extract


def _make_minimal_pdf(path: Path) -> None:
    """Write a valid single-page blank PDF without external PDF writer dependencies."""
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(out))


def test_fps_filter_expr_rational_exactness() -> None:
    assert extract.fps_filter_expr(2000, 0.5) == "fps=fps=1/2:start_time=0.500000:round=up"
    assert extract.fps_filter_expr(500, 0.25) == "fps=fps=2/1:start_time=0.250000:round=up"
    assert extract.fps_filter_expr(250, 0.125) == "fps=fps=4/1:start_time=0.125000:round=up"
    assert extract.fps_filter_expr(1500, 0.5) == "fps=fps=2/3:start_time=0.500000:round=up"


def test_probe_duration_falls_back_to_ffmpeg_stderr() -> None:
    calls: list[list[str]] = []

    class FakeTracker(extract.ChildTracker):
        def run(self, argv: list[str], timeout: float) -> subprocess.CompletedProcess:
            calls.append(argv)
            stderr = b"Input #0, mov:\n  Duration: 00:01:23.45, start: 0.000000, bitrate: 1200 kb/s\n"
            return subprocess.CompletedProcess(argv, 1, b"", stderr)

    dur = extract.probe_duration(
        Path("/tmp/clip.mp4"),
        tracker=FakeTracker(),
        ffmpeg_bin="/usr/bin/ffmpeg",
        ffprobe_bin=None,
    )
    assert dur == pytest.approx(83.45, abs=1e-3)
    assert calls[0][0] == "/usr/bin/ffmpeg"


def test_extract_frames_dynamic_step_cap_and_subsecond_start(tmp_path: Path) -> None:
    recorded: list[list[str]] = []

    class FakeTracker(extract.ChildTracker):
        def run(self, argv: list[str], timeout: float) -> subprocess.CompletedProcess:
            recorded.append(argv)
            if argv[0] == "/fake/ffprobe":
                return subprocess.CompletedProcess(argv, 0, b"10.0\n", b"")
            out_pattern = Path(argv[-1])
            Image.new("RGB", (64, 64), (10, 20, 30)).save(out_pattern.parent / "000001.jpg")
            Image.new("RGB", (64, 64), (40, 50, 60)).save(out_pattern.parent / "000002.jpg")
            return subprocess.CompletedProcess(argv, 0, b"", b"")

    fr = extract.extract_frames(
        tmp_path / "clip.mp4",
        tmp_path,
        step_ms=250,
        tracker=FakeTracker(),
        ffmpeg_bin="/fake/ffmpeg",
        ffprobe_bin="/fake/ffprobe",
    )
    try:
        ff_argv = recorded[1]
        vf_val = ff_argv[ff_argv.index("-vf") + 1]
        cap_val = ff_argv[ff_argv.index("-frames:v") + 1]
        assert vf_val.startswith("fps=fps=4/1:start_time=0.125000:round=up,")
        assert int(cap_val) == config.HARD_MAX_MEDIA_FRAMES == 2400
        assert [t for t, _ in fr.frames] == [0.125, 0.375]
    finally:
        fr.cleanup()


def test_extract_frames_skips_over_max_duration_and_handles_static_gif(tmp_path: Path) -> None:
    class LongTracker(extract.ChildTracker):
        def run(self, argv: list[str], timeout: float) -> subprocess.CompletedProcess:
            return subprocess.CompletedProcess(argv, 0, b"900.0\n", b"")

    with pytest.raises(extract.Skipped):
        extract.extract_frames(
            tmp_path / "long.mp4",
            tmp_path,
            step_ms=500,
            tracker=LongTracker(),
            ffmpeg_bin="/fake/ffmpeg",
            ffprobe_bin="/fake/ffprobe",
        )

    attempt = 0

    class StaticGifTracker(extract.ChildTracker):
        def run(self, argv: list[str], timeout: float) -> subprocess.CompletedProcess:
            nonlocal attempt
            if argv[0] == "/fake/ffprobe":
                return subprocess.CompletedProcess(argv, 0, b"0.1\n", b"")
            attempt += 1
            if attempt == 2:
                out_pattern = Path(argv[-1])
                Image.new("RGB", (64, 64), (90, 90, 90)).save(out_pattern.parent / "000001.jpg")
            return subprocess.CompletedProcess(argv, 0, b"", b"")

    fr = extract.extract_frames(
        tmp_path / "static.gif",
        tmp_path,
        step_ms=2000,
        tracker=StaticGifTracker(),
        ffmpeg_bin="/fake/ffmpeg",
        ffprobe_bin="/fake/ffprobe",
    )
    try:
        assert attempt == 2
        assert len(fr.frames) == 1
        assert fr.frames[0][0] == 0.0
    finally:
        fr.cleanup()


def test_process_frames_progress_callback_and_cancel(tmp_path: Path) -> None:
    d = tmp_path / "f"
    d.mkdir()
    base = np.full((120, 160, 3), 50, dtype=np.uint8)
    f0, f1, f2 = d / "1.jpg", d / "2.jpg", d / "3.jpg"
    Image.fromarray(base).save(f0)
    Image.fromarray(base).save(f1)
    diff = base.copy()
    diff[20:80, 20:100] = 220
    Image.fromarray(diff).save(f2)

    class DummyOcr:
        def text(self, img: Image.Image) -> str:
            return "caption"

    events: list[tuple[int, int]] = []
    segs, thumb = extract.process_frames(
        extract.Frames(d, [(0.5, f0), (2.5, f1), (4.5, f2)]),
        DummyOcr(),  # type: ignore[arg-type]
        on_progress=lambda done, total: events.append((done, total)),
    )
    assert thumb is not None
    assert len(segs) == 2
    assert events == [(1, 3), (2, 3), (3, 3)]

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(extract.ExtractError, match="stopping"):
        extract.process_frames(
            extract.Frames(d, [(0.5, f0)]),
            DummyOcr(),  # type: ignore[arg-type]
            cancel=cancel,
        )


def test_extract_single_frame_validation_and_retry() -> None:
    calls: list[list[str]] = []

    class RetryTracker(extract.ChildTracker):
        def run(self, argv: list[str], timeout: float) -> subprocess.CompletedProcess:
            calls.append(argv)
            # First call with -ss returns empty; fallback without -ss returns JPEG bytes
            return subprocess.CompletedProcess(argv, 0, b"" if "-ss" in argv else b"\xff\xd8FAKEJPEG", b"")

    jpg = extract.extract_single_frame(
        Path("/tmp/clip.mp4"),
        t=12.5,
        max_side=320,
        tracker=RetryTracker(),
        ffmpeg_bin="/fake/ffmpeg",
    )
    assert jpg.startswith(b"\xff\xd8")
    assert len(calls) == 2
    assert "-ss" in calls[0]
    assert "-ss" not in calls[1]

    for bad_t in (True, -1.0, float("nan"), float("inf")):
        with pytest.raises(extract.ExtractError):
            extract.extract_single_frame(Path("/tmp/clip.mp4"), bad_t, ffmpeg_bin="/fake/ffmpeg")  # type: ignore[arg-type]


def test_render_image_thumb_and_pdf_page(tmp_path: Path) -> None:
    img_path = tmp_path / "alpha.png"
    Image.new("RGBA", (800, 400), (20, 100, 200, 128)).save(img_path)
    png_bytes = extract.render_image_thumb(img_path, size=256)
    with Image.open(io.BytesIO(png_bytes)) as im:
        assert im.mode == "RGB"
        assert max(im.size) == 256
        assert im.size == (256, 128)

    pdf_path = tmp_path / "one.pdf"
    _make_minimal_pdf(pdf_path)
    page_png = extract.render_pdf_page(pdf_path, page=1, width=400)
    with Image.open(io.BytesIO(page_png)) as im:
        assert im.mode == "RGB"
        assert max(im.size) == 400

    with pytest.raises(extract.ExtractError):
        extract.render_pdf_page(pdf_path, page=2)
    with pytest.raises(extract.ExtractError):
        extract.render_pdf_page(pdf_path, page=True)  # type: ignore[arg-type]


def test_real_ffmpeg_animated_gif_extract_and_single_frame(tmp_path: Path) -> None:
    from mediadig import hardware

    ff, fp = hardware.find_ffmpeg()
    if not ff:
        pytest.skip("ffmpeg not installed")

    gif_path = tmp_path / "anim.gif"
    imgs = [
        Image.new("RGB", (96, 64), (200, 30, 30)),
        Image.new("RGB", (96, 64), (30, 200, 30)),
        Image.new("RGB", (96, 64), (30, 30, 200)),
        Image.new("RGB", (96, 64), (220, 220, 40)),
    ]
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=500, loop=0)

    fr = extract.extract_frames(gif_path, tmp_path, step_ms=500, ffmpeg_bin=ff, ffprobe_bin=fp)
    try:
        assert len(fr.frames) >= 2
        assert fr.frames[0][0] == 0.25
    finally:
        fr.cleanup()

    jpg = extract.extract_single_frame(gif_path, t=0.5, max_side=128, ffmpeg_bin=ff)
    with Image.open(io.BytesIO(jpg)) as im:
        assert im.size == (96, 64)


def test_pdfium_concurrent_rendering_is_serialized_and_corrupt_raises_extract_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pypdfium2 as pdfium
    from mediadig.ocr import OcrInitError

    pdf_paths = [tmp_path / f"doc_{i}.pdf" for i in range(4)]
    for p in pdf_paths:
        _make_minimal_pdf(p)

    # Instrument PdfDocument to assert no two threads ever enter PDFium concurrently.
    real_pdf_doc = pdfium.PdfDocument
    active = 0
    max_active = 0
    state_lock = threading.Lock()

    class TrackingPdfDocument:
        def __init__(self, *args, **kwargs):
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
            try:
                self._doc = real_pdf_doc(*args, **kwargs)
            except BaseException:
                with state_lock:
                    active -= 1
                raise

        def __len__(self) -> int:
            return len(self._doc)

        def __getitem__(self, idx: int):
            return self._doc[idx]

        def close(self) -> None:
            nonlocal active
            try:
                self._doc.close()
            finally:
                with state_lock:
                    active -= 1

    monkeypatch.setattr(pdfium, "PdfDocument", TrackingPdfDocument)

    widths = [192, 256, 320, 400]
    jobs = [(pdf_paths[i % len(pdf_paths)], widths[i % len(widths)]) for i in range(24)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda item: extract.render_pdf_page(item[0], page=1, width=item[1]), jobs))

    assert max_active == 1
    assert active == 0
    assert len(results) == len(jobs)
    for png_bytes, (_p, expected_w) in zip(results, jobs):
        with Image.open(io.BytesIO(png_bytes)) as im:
            assert im.mode == "RGB"
            assert max(im.size) == expected_w

    # Corrupt/truncated PDFs must normalize PdfiumError to ExtractError (not raw PdfiumError).
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nnot valid pdf data\n")
    with pytest.raises(extract.ExtractError):
        extract.render_pdf_page(corrupt_pdf, page=1, width=256)

    class DummyOcr:
        def text(self, img: Image.Image) -> str:
            return "page text"

    with pytest.raises(extract.ExtractError):
        extract.process_pdf(corrupt_pdf, DummyOcr())  # type: ignore[arg-type]

    # Concurrent process_pdf + render_pdf_page calls across threads must complete cleanly under _PDFIUM_LOCK.
    monkeypatch.undo()
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(extract.process_pdf, pdf_paths[i % len(pdf_paths)], DummyOcr()) for i in range(6)]  # type: ignore[arg-type]
        futs += [pool.submit(extract.render_pdf_page, pdf_paths[i % len(pdf_paths)], 1, 256) for i in range(6)]
        for f in futs:
            f.result()

    # Fatal OcrInitError raised during process_pdf must NOT be swallowed as ExtractError.
    class FailingOcr:
        def text(self, img: Image.Image) -> str:
            raise OcrInitError("missing provider")

    with pytest.raises(OcrInitError, match="missing provider"):
        extract.process_pdf(pdf_paths[0], FailingOcr())  # type: ignore[arg-type]


def test_extract_frames_adjusts_step_for_long_duration_without_truncation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    recorded: list[list[str]] = []

    class LongVideoTracker(extract.ChildTracker):
        def __init__(self, dur_s: float, n_frames: int):
            super().__init__()
            self.dur_s = dur_s
            self.n_frames = n_frames

        def run(self, argv: list[str], timeout: float) -> subprocess.CompletedProcess:
            recorded.append(argv)
            if argv[0] == "/fake/ffprobe":
                return subprocess.CompletedProcess(argv, 0, f"{self.dur_s}\n".encode(), b"")
            out_dir = Path(argv[-1]).parent
            for k in range(1, self.n_frames + 1):
                (out_dir / f"{k:06d}.jpg").write_bytes(b"")
            return subprocess.CompletedProcess(argv, 0, b"", b"")

    caplog.set_level(logging.WARNING, logger="mediadig.extract")
    # 20-minute video (1200s) with 250ms step would need 4800 frames > HARD_MAX_MEDIA_FRAMES (2400).
    # Effective step must widen to 500ms so all 1200s are sampled uniformly without dropping tail frames.
    fr = extract.extract_frames(
        tmp_path / "long_clip.mp4",
        tmp_path,
        step_ms=250,
        max_media_seconds=3600,
        tracker=LongVideoTracker(1200.0, config.HARD_MAX_MEDIA_FRAMES),
        ffmpeg_bin="/fake/ffmpeg",
        ffprobe_bin="/fake/ffprobe",
    )
    try:
        ff_argv = recorded[1]
        vf_val = ff_argv[ff_argv.index("-vf") + 1]
        cap_val = int(ff_argv[ff_argv.index("-frames:v") + 1])
        assert vf_val.startswith("fps=fps=2/1:start_time=0.250000:round=up,")
        assert cap_val == config.HARD_MAX_MEDIA_FRAMES
        assert fr.effective_step_ms == 500
        assert len(fr.frames) == config.HARD_MAX_MEDIA_FRAMES
        assert fr.frames[0][0] == 0.25
        assert fr.frames[-1][0] == pytest.approx(1199.75, abs=1e-4)
        assert any("250ms to 500ms" in rec.message for rec in caplog.records)
    finally:
        fr.cleanup()

    # Very long custom max_media_seconds requiring effective_step_ms > MAX_SAMPLE_STEP_MS (60000ms) also works.
    recorded.clear()
    fr2 = extract.extract_frames(
        tmp_path / "marathon.mp4",
        tmp_path,
        step_ms=1000,
        max_media_seconds=200_000,
        tracker=LongVideoTracker(180_000.0, 2),
        ffmpeg_bin="/fake/ffmpeg",
        ffprobe_bin="/fake/ffprobe",
    )
    try:
        ff_argv2 = recorded[1]
        vf_val2 = ff_argv2[ff_argv2.index("-vf") + 1]
        assert fr2.effective_step_ms == 75_000
        assert vf_val2.startswith("fps=fps=1/75:start_time=0.500000:round=up,")
        assert [t for t, _ in fr2.frames] == [0.5, 75.5]
    finally:
        fr2.cleanup()

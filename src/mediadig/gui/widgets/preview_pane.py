"""Side Preview Inspector supporting images, Wayland-safe video playback, GIFs, PDFs, and text."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import QRect, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QGuiApplication, QImage, QImageReader, QMovie, QPainter
from PySide6.QtNetwork import QNetworkReply
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mediadig.gui import platform_ops
from mediadig.gui.client import DaemonClient
from mediadig.gui.state import AppSettings, format_timestamp
from mediadig.gui.theme import current_tokens, load_icon
from mediadig.gui.widgets.result_model import SearchResultItem
from mediadig.gui.widgets.timeline_bar import TimelineBar

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoFrame, QVideoSink
    from PySide6.QtMultimediaWidgets import QVideoWidget

    HAS_MULTIMEDIA = True
except ImportError:  # gui-lite (PySide6-Essentials only)
    HAS_MULTIMEDIA = False
    QAudioOutput = None  # type: ignore[assignment]
    QMediaPlayer = None  # type: ignore[assignment]
    QVideoFrame = None  # type: ignore[assignment]
    QVideoSink = None  # type: ignore[assignment]
    QVideoWidget = None  # type: ignore[assignment]


class _FileLabel(QLabel):
    def __init__(self, text: str, mode: Qt.TextElideMode) -> None:
        super().__init__(text)
        self._mode = mode
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def paintEvent(self, event) -> None:
        text = self.fontMetrics().elidedText(self.text(), self._mode, self.contentsRect().width())
        painter = QPainter(self)
        painter.setPen(self.palette().windowText().color())
        painter.drawText(self.contentsRect(), Qt.AlignmentFlag.AlignVCenter, text)
        painter.end()


class _ImageCanvas(QWidget):
    """Aspect-fit canvas shared by still images and animated frames."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QImage = QImage()
        self._placeholder: str = "Select an item to preview"
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def current_image(self) -> QImage:
        return self._image

    def set_image(self, img: QImage) -> None:
        self._image = img
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._image = QImage()
        self._placeholder = text
        self.update()

    def paintEvent(self, _event) -> None:
        tokens = current_tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor(tokens.surface_alt))
        if not self._image.isNull():
            target = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            x = (self.width() - target.width()) // 2
            y = (self.height() - target.height()) // 2
            p.drawImage(QRect(x, y, target.width(), target.height()), self._image)
        else:
            p.setPen(QColor(tokens.text_muted))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)
        p.end()


def _is_wayland_platform() -> bool:
    try:
        return QGuiApplication.platformName().lower().startswith("wayland")
    except Exception:
        return False


class PreviewInspector(QFrame):
    """Right-hand preview pane synced with the selected search result."""

    find_similar_requested = Signal(object)  # SearchResultItem

    def __init__(
        self,
        client: DaemonClient,
        settings: AppSettings,
        *,
        enable_multimedia: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("PreviewPane")
        self._client = client
        self._settings = settings
        self._item: SearchResultItem | None = None
        self._file_detail: dict[str, Any] = {}
        self._current_t: float = 0.0
        self._current_page: int = 1
        self._total_pages: int = 1
        self._selection_seq: int = 0
        self._media_req_seq: int = 0
        self._active_replies: list[QNetworkReply] = []
        self._movie: QMovie | None = None
        self._use_wayland_sink = _is_wayland_platform()
        self._multimedia_ready = False
        self._player = None
        self._audio = None
        self._video_sink = None
        self._video_widget = None

        frame = QVBoxLayout(self)
        frame.setContentsMargins(0, 0, 0, 0)
        self._scroll = QScrollArea(self)
        self._scroll.setObjectName("PreviewScroll")
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        frame.addWidget(self._scroll)
        body = QWidget()
        root = QVBoxLayout(body)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        self._title_lbl = _FileLabel("No selection", Qt.TextElideMode.ElideMiddle)
        self._title_lbl.setProperty("sectionTitle", True)
        root.addWidget(self._title_lbl)
        self._path_lbl = _FileLabel("", Qt.TextElideMode.ElideLeft)
        self._path_lbl.setProperty("muted", True)
        self._path_lbl.hide()
        root.addWidget(self._path_lbl)

        self._stack = QStackedWidget()
        self._stack.setMinimumHeight(144)
        self._stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self._canvas = _ImageCanvas(self)
        self._stack.addWidget(self._canvas)  # 0

        self._video_placeholder = QWidget(self)
        self._stack.addWidget(self._video_placeholder)  # 1 (replaced if QVideoWidget initialized)

        self._gif_canvas = _ImageCanvas(self)
        self._stack.addWidget(self._gif_canvas)

        self._text_preview = QPlainTextEdit(self)
        self._text_preview.setReadOnly(True)
        self._stack.addWidget(self._text_preview)  # 3

        root.addWidget(self._stack, 4)

        if enable_multimedia and HAS_MULTIMEDIA:
            self._init_multimedia()

        self._media_bar = QWidget(self)
        mb_lay = QVBoxLayout(self._media_bar)
        mb_lay.setContentsMargins(0, 0, 0, 0)
        mb_lay.setSpacing(4)
        self._timeline = TimelineBar(self._media_bar)
        self._timeline.seek_requested.connect(self._on_seek_requested)
        seek = QHBoxLayout()
        self._time_lbl = QLabel("00:00")
        self._time_lbl.setProperty("muted", True)
        seek.addWidget(self._timeline, 1)
        seek.addWidget(self._time_lbl)
        mb_lay.addLayout(seek)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(5)
        self._play_btn = QToolButton()
        self._play_btn.setProperty("flatIcon", True)
        self._play_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self._play_btn.clicked.connect(self.toggle_play)
        self._step_back_btn = QPushButton("-2s")
        self._step_back_btn.clicked.connect(lambda: self._step_frame(-2.0))
        self._jump_match_btn = QPushButton("Match")
        self._jump_match_btn.setToolTip("Jump to matched timestamp")
        self._jump_match_btn.clicked.connect(self._jump_to_match)
        self._step_fwd_btn = QPushButton("+2s")
        self._step_fwd_btn.clicked.connect(lambda: self._step_frame(2.0))
        self._lead_in_chk = QCheckBox("5s lead")
        self._lead_in_chk.setToolTip("Start playback 5 seconds before matched frame")
        self._lead_in_chk.setChecked(self._settings.video_lead_in_s > 0)
        self._lead_in_chk.toggled.connect(self._on_lead_in_toggled)
        ctrl.addWidget(self._play_btn)
        ctrl.addWidget(self._step_back_btn)
        ctrl.addWidget(self._jump_match_btn)
        ctrl.addWidget(self._step_fwd_btn)
        ctrl.addStretch(1)
        ctrl.addWidget(self._lead_in_chk)
        mb_lay.addLayout(ctrl)
        self._media_bar.hide()
        root.addWidget(self._media_bar)

        self._pdf_bar = QWidget(self)
        pb_lay = QHBoxLayout(self._pdf_bar)
        pb_lay.setContentsMargins(0, 0, 0, 0)
        pb_lay.setSpacing(6)
        self._pdf_prev_btn = QPushButton("Previous")
        self._pdf_prev_btn.clicked.connect(lambda: self._load_pdf_page(self._current_page - 1))
        self._pdf_page_lbl = QLabel("Page 1")
        self._pdf_next_btn = QPushButton("Next")
        self._pdf_next_btn.clicked.connect(lambda: self._load_pdf_page(self._current_page + 1))
        pb_lay.addWidget(self._pdf_prev_btn)
        pb_lay.addStretch(1)
        pb_lay.addWidget(self._pdf_page_lbl)
        pb_lay.addStretch(1)
        pb_lay.addWidget(self._pdf_next_btn)
        self._pdf_bar.hide()
        root.addWidget(self._pdf_bar)

        act_row = QHBoxLayout()
        act_row.setSpacing(4)
        self._open_btn = QPushButton("Open")
        self._open_btn.setToolTip("Open file")
        self._open_btn.clicked.connect(self.open_current)
        self._reveal_btn = QPushButton("Reveal")
        self._reveal_btn.setToolTip("Show in file manager")
        self._reveal_btn.clicked.connect(self.reveal_current)
        self._copy_frame_btn = QPushButton("Copy")
        self._copy_frame_btn.setToolTip("Copy current frame or image to clipboard (Ctrl+Shift+C)")
        self._copy_frame_btn.clicked.connect(self.copy_current_frame)
        self._similar_btn = QPushButton("Similar")
        self._similar_btn.setToolTip("Find visually or semantically similar files")
        self._similar_btn.clicked.connect(self._emit_find_similar)
        for button in (self._open_btn, self._reveal_btn, self._copy_frame_btn, self._similar_btn):
            act_row.addWidget(button, 1)
        root.addLayout(act_row)

        self._meta_lbl = _FileLabel("", Qt.TextElideMode.ElideRight)
        self._meta_lbl.setProperty("muted", True)
        self._meta_lbl.hide()
        root.addWidget(self._meta_lbl)

        self._ocr_box = QPlainTextEdit(self)
        self._ocr_box.setObjectName("ExtractedText")
        self._ocr_box.setAccessibleName("Extracted text")
        self._ocr_box.setReadOnly(True)
        self._ocr_box.setMinimumHeight(44)
        self._ocr_box.setMaximumHeight(96)
        self._ocr_box.hide()
        root.addWidget(self._ocr_box, 1)

        self._scroll.setWidget(body)
        body.setAutoFillBackground(False)
        self._playing = False
        self.refresh_icons()
        self._set_actions_enabled(False)

    def refresh_icons(self) -> None:
        self._open_btn.setIcon(load_icon("external", size=14))
        self._set_playing(self._playing)

    def _set_playing(self, playing: bool) -> None:
        self._playing = playing
        action = "Pause" if playing else "Play"
        self._play_btn.setText(action)
        self._play_btn.setToolTip(action)
        self._play_btn.setIcon(load_icon("pause" if playing else "play", size=16))

    def _set_extracted_text(self, text: str) -> None:
        text = text.strip()
        if self._item and text in (self._item.name, self._item.path):
            text = ""
        self._ocr_box.setPlainText(text)
        self._ocr_box.setVisible(bool(text))

    @property
    def multimedia_available(self) -> bool:
        return self._multimedia_ready

    @property
    def using_wayland_sink(self) -> bool:
        return self._use_wayland_sink

    def _init_multimedia(self) -> None:
        try:
            self._player = QMediaPlayer(self)
            self._audio = QAudioOutput(self)
            self._player.setAudioOutput(self._audio)
            self._player.positionChanged.connect(self._on_player_position)
            self._player.durationChanged.connect(self._on_player_duration)
            self._player.playbackStateChanged.connect(self._on_playback_state)
            if self._use_wayland_sink:
                self._video_sink = QVideoSink(self)
                self._video_sink.videoFrameChanged.connect(self._on_video_frame)
                self._player.setVideoSink(self._video_sink)
            else:
                vw = QVideoWidget(self)
                self._stack.removeWidget(self._video_placeholder)
                self._video_placeholder.deleteLater()
                self._stack.insertWidget(1, vw)
                self._video_widget = vw
                self._player.setVideoOutput(vw)
            self._multimedia_ready = True
        except Exception:
            self._multimedia_ready = False
            self._player = None
            self._audio = None
            self._video_sink = None
            self._video_widget = None

    def _on_video_frame(self, frame) -> None:
        if self._item is None or frame is None or not frame.isValid():
            return
        img = frame.toImage()
        if not img.isNull():
            self._canvas.set_image(img)

    def _on_player_position(self, pos_ms: int) -> None:
        self._current_t = pos_ms / 1000.0
        self._timeline.set_position(self._current_t)
        self._time_lbl.setText(format_timestamp(self._current_t))

    def _on_player_duration(self, dur_ms: int) -> None:
        if dur_ms > 0:
            self._timeline.set_duration(dur_ms / 1000.0)

    def _on_playback_state(self, state) -> None:
        if not HAS_MULTIMEDIA:
            return
        self._set_playing(state == QMediaPlayer.PlaybackState.PlayingState)

    def _on_lead_in_toggled(self, checked: bool) -> None:
        self._settings.video_lead_in_s = 5.0 if checked else 0.0

    def _set_actions_enabled(self, enabled: bool) -> None:
        for btn in (self._open_btn, self._reveal_btn, self._copy_frame_btn, self._similar_btn):
            btn.setEnabled(enabled)

    def _abort_active_replies(self) -> None:
        replies = self._active_replies
        self._active_replies = []
        for reply in replies:
            self._client.abort_reply(reply)
        self._client.cancel_tag("preview_media")
        self._client.cancel_tag("file_detail")

    def _track_reply(self, reply: QNetworkReply | None) -> None:
        if reply is None:
            return
        self._active_replies.append(reply)

        def _cleanup(r: QNetworkReply = reply) -> None:
            try:
                self._active_replies.remove(r)
            except ValueError:
                pass

        reply.finished.connect(_cleanup)

    def _is_current_request(self, seq: int, file_id: int, media_seq: int | None = None) -> bool:
        if seq != self._selection_seq:
            return False
        if self._item is None or self._item.file_id != file_id:
            return False
        if media_seq is not None and media_seq != self._media_req_seq:
            return False
        return True

    def clear_preview(self) -> None:
        self._selection_seq += 1
        self._media_req_seq += 1
        self._abort_active_replies()
        self._stop_media()
        self._item = None
        self._file_detail = {}
        self._title_lbl.setText("No selection")
        self._title_lbl.setToolTip("")
        self._path_lbl.hide()
        self._media_bar.hide()
        self._pdf_bar.hide()
        self._meta_lbl.clear()
        self._meta_lbl.hide()
        self._set_extracted_text("")
        self._canvas.set_placeholder("Select a result to inspect")
        self._stack.setCurrentIndex(0)
        self._set_actions_enabled(False)

    def _stop_media(self) -> None:
        if self._player is not None:
            self._player.stop()
            self._player.setSource(QUrl())
        if self._movie is not None:
            self._movie.stop()
            self._gif_canvas.set_image(QImage())
            self._movie.deleteLater()
            self._movie = None
            self._set_playing(False)

    def show_item(self, item: SearchResultItem) -> None:
        self._selection_seq += 1
        self._media_req_seq += 1
        self._abort_active_replies()
        self._stop_media()
        seq = self._selection_seq
        self._item = item
        self._file_detail = {}
        self._current_t = float(item.t or 0.0)
        self._current_page = int(item.page or 1)
        self._title_lbl.setText(item.name)
        self._scroll.verticalScrollBar().setValue(0)
        self._title_lbl.setToolTip(item.name)
        directory = os.path.dirname(item.path)
        self._path_lbl.setText(directory)
        self._path_lbl.setToolTip(item.path)
        self._path_lbl.setVisible(bool(directory))
        self._set_actions_enabled(True)
        self._media_bar.hide()
        self._pdf_bar.hide()
        document = item.kind in ("docx", "txt")
        if document:
            self._canvas.set_image(QImage())
        self._copy_frame_btn.setEnabled(not document)
        self._set_extracted_text("" if document else item.snippet)
        self._render_meta()

        if item.kind == "video":
            self._setup_video(item)
        elif item.kind == "gif":
            self._setup_gif(item)
        elif item.kind == "pdf":
            self._setup_pdf(item)
        elif item.kind in ("docx", "txt"):
            self._setup_document(item)
        else:
            self._setup_image(item)

        if item.file_id > 0 and self._client.configured:
            reply = self._client.get_file(
                item.file_id,
                on_ok=lambda detail, s=seq, fid=item.file_id: self._on_file_detail(detail, seq=s, file_id=fid),
                on_err=lambda _s, _m: None,
            )
            self._track_reply(reply)

    def _render_meta(self) -> None:
        if self._item is None:
            self._meta_lbl.setText("")
            return
        match = {"both": "Text and meaning", "words": "Text", "meaning": "Meaning"}
        details = [match.get(self._item.match, self._item.match.title()), f"Score {self._item.score:.2f}"]
        hint = []
        if self._item.t is not None:
            hint.append(f"Match at {format_timestamp(self._item.t)}")
        if self._item.page is not None:
            hint.append(f"Match on page {self._item.page}")
        sr = self._file_detail.get("sample_rate")
        sr_dict = sr if isinstance(sr, dict) else {}
        step_s = (
            sr_dict.get("effective_seconds")
            or self._file_detail.get("effective_sample_step")
            or self._item.effective_sample_rate
        )
        src = sr_dict.get("source")
        if step_s:
            label = f"Sampled every {float(step_s):.2g}s"
            if src:
                label += f" ({src.replace('_', ' ')})"
            hint.append(label)
        size = self._file_detail.get("size")
        if isinstance(size, int) and size > 0:
            if size >= 1024 * 1024:
                details.append(f"{size / (1024 * 1024):.1f} MiB")
            else:
                details.append(f"{max(1, size // 1024)} KiB")
        self._meta_lbl.setText("  ·  ".join(details))
        self._meta_lbl.setToolTip("\n".join([self._meta_lbl.text(), *hint]))
        self._meta_lbl.show()

    def _on_file_detail(
        self,
        detail: dict[str, Any],
        *,
        seq: int | None = None,
        file_id: int | None = None,
    ) -> None:
        if seq is not None and seq != self._selection_seq:
            return
        if self._item is None:
            return
        expected_fid = self._item.file_id if file_id is None else file_id
        detail_fid = int(detail.get("file_id", detail.get("id", -1)))
        if detail_fid != self._item.file_id or expected_fid != self._item.file_id:
            return
        self._file_detail = detail
        self._render_meta()
        segs = detail.get("segments") or []
        if isinstance(segs, list):
            if self._item.kind in ("video", "gif"):
                markers = [float(s["t"]) for s in segs if isinstance(s.get("t"), (int, float))]
                self._timeline.set_markers(markers, matched_t=self._item.t)
            if self._item.kind == "pdf":
                pages = [int(s["page"]) for s in segs if isinstance(s.get("page"), int)]
                if pages:
                    self._total_pages = max(self._total_pages, max(pages))
                    self._pdf_page_lbl.setText(f"Page {self._current_page} / {self._total_pages}")
            matched_txt = ""
            if self._item.segment_id is not None:
                for s in segs:
                    if s.get("id") == self._item.segment_id or s.get("segment_id") == self._item.segment_id:
                        matched_txt = str(s.get("text") or "")
                        break
            if not matched_txt:
                matched_txt = "\n\n".join(str(s.get("text") or "").strip() for s in segs if s.get("text"))[:4000]
            if matched_txt:
                if self._item.kind in ("docx", "txt"):
                    self._text_preview.setPlainText(matched_txt)
                else:
                    self._set_extracted_text(matched_txt)

    def _setup_image(self, item: SearchResultItem) -> None:
        self._stack.setCurrentIndex(0)
        self._canvas.set_placeholder("Loading image...")
        if item.path and os.path.isfile(item.path):
            reader = QImageReader(item.path)
            reader.setAutoTransform(True)
            img = reader.read()
            if not img.isNull():
                self._canvas.set_image(img)
                return
        if item.file_id > 0 and self._client.configured:
            self._media_req_seq += 1
            seq = self._selection_seq
            mseq = self._media_req_seq
            fid = item.file_id
            url = self._client.thumb_url(fid, size=512)
            reply = self._client.fetch_binary(
                url,
                on_ok=lambda raw, _h, s=seq, ms=mseq, f=fid: self._on_media_bytes(raw, s, ms, f),
                on_err=lambda _s, _m, s=seq, ms=mseq, f=fid: self._on_media_error(
                    "Image preview unavailable", s, ms, f
                ),
                tag="preview_media",
            )
            self._track_reply(reply)

    def _setup_video(self, item: SearchResultItem) -> None:
        self._media_bar.show()
        self._play_btn.setEnabled(self._multimedia_ready and os.path.isfile(item.path))
        self._timeline.set_markers([item.t] if item.t is not None else [], matched_t=item.t)
        self._timeline.set_position(self._current_t)
        self._time_lbl.setText(format_timestamp(self._current_t))

        self._stack.setCurrentIndex(0)
        self._canvas.set_placeholder(f"Loading frame @ {format_timestamp(self._current_t)}...")
        self._fetch_frame(item.file_id, self._current_t)

        if self._multimedia_ready and self._player is not None and os.path.isfile(item.path):
            self._player.setSource(QUrl.fromLocalFile(item.path))
            lead = 5.0 if self._lead_in_chk.isChecked() else 0.0
            start_ms = int(platform_ops.compute_seek_start(item.t, lead) * 1000)
            self._player.setPosition(start_ms)

    def _setup_gif(self, item: SearchResultItem) -> None:
        self._media_bar.show()
        self._timeline.set_markers([item.t] if item.t is not None else [], matched_t=item.t)
        self._time_lbl.setText(format_timestamp(self._current_t))
        if item.path and os.path.isfile(item.path):
            movie = QMovie(item.path)
            if movie.isValid():
                self._movie = movie
                movie.frameChanged.connect(self._show_gif_frame)
                self._stack.setCurrentIndex(2)
                movie.start()
                self._play_btn.setEnabled(True)
                self._set_playing(True)
                return
        self._stack.setCurrentIndex(0)
        self._canvas.set_placeholder("Loading frame...")
        self._play_btn.setEnabled(False)
        self._fetch_frame(item.file_id, self._current_t)

    def _show_gif_frame(self, _frame: int) -> None:
        if self._movie is not None:
            self._gif_canvas.set_image(self._movie.currentImage())

    def _setup_pdf(self, item: SearchResultItem) -> None:
        self._stack.setCurrentIndex(0)
        self._pdf_bar.show()
        self._total_pages = max(1, self._current_page)
        self._load_pdf_page(self._current_page)

    def _load_pdf_page(self, page: int) -> None:
        if self._item is None or page < 1:
            return
        self._current_page = page
        self._pdf_page_lbl.setText(f"Page {self._current_page}")
        self._pdf_prev_btn.setEnabled(self._current_page > 1)
        self._canvas.set_placeholder(f"Rendering PDF page {page}...")
        if self._item.file_id > 0 and self._client.configured:
            self._media_req_seq += 1
            seq = self._selection_seq
            mseq = self._media_req_seq
            fid = self._item.file_id
            url = self._client.page_url(fid, page, width=1024)
            reply = self._client.fetch_binary(
                url,
                on_ok=lambda raw, _h, s=seq, ms=mseq, f=fid: self._on_media_bytes(raw, s, ms, f),
                on_err=lambda _s, _m, s=seq, ms=mseq, f=fid, p=page: self._on_media_error(
                    f"Page {p} unavailable", s, ms, f
                ),
                tag="preview_media",
            )
            self._track_reply(reply)

    def _setup_document(self, item: SearchResultItem) -> None:
        self._stack.setCurrentIndex(3)
        self._text_preview.setPlainText(item.snippet or "Loading document text...")
        if item.kind == "txt" and item.path and os.path.isfile(item.path):
            try:
                raw = Path(item.path).read_bytes()[:65536]
                self._text_preview.setPlainText(raw.decode("utf-8", errors="replace"))
            except OSError:
                pass

    def _fetch_frame(self, file_id: int, t: float) -> None:
        if file_id <= 0 or not self._client.configured:
            return
        self._media_req_seq += 1
        seq = self._selection_seq
        mseq = self._media_req_seq
        url = self._client.frame_url(file_id, max(0.0, t))
        reply = self._client.fetch_binary(
            url,
            on_ok=lambda raw, _h, s=seq, ms=mseq, f=file_id: self._on_media_bytes(raw, s, ms, f),
            on_err=lambda _s, _m, s=seq, ms=mseq, f=file_id: self._on_media_error(
                "Frame preview unavailable", s, ms, f
            ),
            tag="preview_media",
        )
        self._track_reply(reply)

    def _on_media_bytes(self, raw: bytes, seq: int, media_seq: int, file_id: int) -> None:
        if not self._is_current_request(seq, file_id, media_seq):
            return
        self._set_canvas_bytes(raw)

    def _on_media_error(self, placeholder: str, seq: int, media_seq: int, file_id: int) -> None:
        if not self._is_current_request(seq, file_id, media_seq):
            return
        self._canvas.set_placeholder(placeholder)

    def _set_canvas_bytes(self, raw: bytes) -> None:
        img = QImage.fromData(raw)
        if not img.isNull():
            self._canvas.set_image(img)

    def toggle_play(self) -> None:
        if self._item is None:
            return
        if self._movie is not None:
            if self._movie.state() == QMovie.MovieState.Running:
                self._movie.setPaused(True)
                self._set_playing(False)
            else:
                self._movie.setPaused(False)
                self._set_playing(True)
            return
        if self._multimedia_ready and self._player is not None:
            if not self._use_wayland_sink and self._video_widget is not None:
                self._stack.setCurrentIndex(1)
            else:
                self._stack.setCurrentIndex(0)
            if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                self._player.pause()
            else:
                self._player.play()

    def _step_frame(self, delta_s: float) -> None:
        if self._item is None:
            return
        self._current_t = max(0.0, self._current_t + delta_s)
        self._timeline.set_position(self._current_t)
        self._time_lbl.setText(format_timestamp(self._current_t))
        if self._multimedia_ready and self._player is not None and self._player.source().isValid():
            self._player.setPosition(int(self._current_t * 1000))
        else:
            self._fetch_frame(self._item.file_id, self._current_t)

    def _jump_to_match(self) -> None:
        if self._item is None:
            return
        lead = 5.0 if self._lead_in_chk.isChecked() else 0.0
        target = platform_ops.compute_seek_start(self._item.t, lead)
        self._on_seek_requested(target)

    def _on_seek_requested(self, target_s: float) -> None:
        if self._item is None:
            return
        self._current_t = max(0.0, target_s)
        self._time_lbl.setText(format_timestamp(self._current_t))
        if self._multimedia_ready and self._player is not None and self._player.source().isValid():
            self._player.setPosition(int(self._current_t * 1000))
        elif self._item.file_id > 0:
            self._stack.setCurrentIndex(0)
            self._fetch_frame(self._item.file_id, self._current_t)

    def current_frame_image(self) -> QImage:
        if self._movie is not None:
            return self._movie.currentImage()
        if self._video_widget is not None and self._stack.currentIndex() == 1:
            sink = self._video_widget.videoSink()
            if sink is not None:
                vf = sink.videoFrame()
                if vf.isValid():
                    return vf.toImage()
        return self._canvas.current_image()

    def copy_current_frame(self) -> bool:
        img = self.current_frame_image()
        return platform_ops.copy_image(img)

    def open_current(self) -> None:
        if self._item is None:
            return
        lead = 5.0 if self._lead_in_chk.isChecked() else 0.0
        platform_ops.open_file(
            self._item.path,
            kind=self._item.kind,
            t=self._item.t,
            player=self._settings.video_player,
            lead_in_s=lead,
        )

    def reveal_current(self) -> None:
        if self._item is not None:
            platform_ops.reveal_in_file_manager(self._item.path)

    def _emit_find_similar(self) -> None:
        if self._item is not None:
            self.find_similar_requested.emit(self._item)

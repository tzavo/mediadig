"""Pinned indexer status and controls."""

from __future__ import annotations

import os
from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from mediadig.gui.state import (
    StatusStore,
    extract_active_run,
    format_active_embed,
    format_active_ocr,
    format_duration,
)
from mediadig.gui.supervisor import (
    STATE_CONNECTED,
    STATE_ERROR,
    STATE_LAUNCHING,
    STATE_PROBING,
    STATE_RECONNECTING,
)
from mediadig.gui.theme import load_icon


class _DetailLabel(QLabel):
    """Keep long filenames and daemon messages out of the window's minimum width."""

    def __init__(self) -> None:
        super().__init__()
        self._detail = ""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setProperty("muted", True)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_detail(self, text: str) -> None:
        self._detail = text
        self._elide()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        self.setText(self.fontMetrics().elidedText(self._detail, Qt.TextElideMode.ElideRight, self.width()))


class IndexerStatusBar(QFrame):
    """Compact pinned bottom strip summarizing connection, hardware, progress, and quick actions."""

    pause_clicked = Signal()
    resume_clicked = Signal()
    scan_clicked = Signal()
    toggle_drawer_clicked = Signal()
    open_issues_clicked = Signal(str)  # "error" | "skipped"
    open_settings_clicked = Signal()
    restart_daemon_clicked = Signal()

    def __init__(self, status_store: StatusStore, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StatusBarStrip")
        self.setFixedHeight(42)
        self._store = status_store
        self._paused = False
        self._conn_state: str | None = None

        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 0, 10, 0)
        lay.setSpacing(8)

        self._dot = QFrame()
        self._dot.setObjectName("StatusDot")
        self._dot.setFixedSize(8, 8)
        lay.addWidget(self._dot)

        self._stage_lbl = QLabel()
        self._stage_lbl.setObjectName("StatusStage")
        self._stage_lbl.setTextFormat(Qt.TextFormat.PlainText)
        lay.addWidget(self._stage_lbl)

        self._restart_btn = self._button("StatusRestart", "Restart daemon")
        self._restart_btn.clicked.connect(self.restart_daemon_clicked.emit)
        lay.addWidget(self._restart_btn)

        self._counts_lbl = QLabel()
        self._counts_lbl.setProperty("muted", True)
        lay.addWidget(self._counts_lbl)

        self._progress = QProgressBar()
        self._progress.setObjectName("StatusProgress")
        self._progress.setFixedSize(80, 6)
        self._progress.setTextVisible(False)
        lay.addWidget(self._progress)

        self._detail_lbl = _DetailLabel()
        lay.addWidget(self._detail_lbl, 1)

        actions = QHBoxLayout()
        actions.setSpacing(3)
        lay.addLayout(actions)
        self._mode_btn = self._button("StatusMode")
        self._mode_btn.clicked.connect(self.open_settings_clicked.emit)
        actions.addWidget(self._mode_btn)

        self._errors_btn = self._button("StatusFailed")
        self._errors_btn.clicked.connect(lambda: self.open_issues_clicked.emit("error"))
        actions.addWidget(self._errors_btn)

        self._skipped_btn = self._button("StatusSkipped")
        self._skipped_btn.clicked.connect(lambda: self.open_issues_clicked.emit("skipped"))
        actions.addWidget(self._skipped_btn)

        self._pause_btn = self._button("StatusPause", icon_only=True)
        self._pause_btn.clicked.connect(self._on_pause_toggle)
        actions.addWidget(self._pause_btn)

        self._scan_btn = self._button("StatusScan", icon_only=True)
        self._scan_btn.setAccessibleName("Scan now")
        self._scan_btn.setToolTip("Scan now (F5)")
        self._scan_btn.clicked.connect(self.scan_clicked.emit)
        actions.addWidget(self._scan_btn)

        self._drawer_btn = self._button("StatusActivity", "Activity")
        self._drawer_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._drawer_btn.setCheckable(True)
        self._drawer_btn.clicked.connect(self.toggle_drawer_clicked.emit)
        actions.addWidget(self._drawer_btn)

        self.refresh_icons()
        self._show_connection("Connecting", "warn", "")
        self._store.status_updated.connect(self.refresh_from_status)

    @staticmethod
    def _button(name: str, text: str = "", *, icon_only: bool = False) -> QToolButton:
        btn = QToolButton()
        btn.setObjectName(name)
        btn.setProperty("flatIcon", True)
        btn.setFixedHeight(28)
        btn.setIconSize(QSize(16, 16))
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        if not icon_only:
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            btn.setText(text)
        return btn

    def refresh_icons(self) -> None:
        self._scan_btn.setIcon(load_icon("refresh", size=16))
        self._update_pause_button()
        self.set_drawer_open(self._drawer_btn.isChecked())

    def _update_pause_button(self) -> None:
        action = "Resume indexing" if self._paused else "Pause indexing"
        self._pause_btn.setIcon(load_icon("play" if self._paused else "pause", size=16))
        self._pause_btn.setToolTip(action)
        self._pause_btn.setAccessibleName(action)

    def set_drawer_open(self, is_open: bool) -> None:
        self._drawer_btn.setChecked(is_open)
        self._drawer_btn.setIcon(load_icon("chevron_down" if is_open else "chevron_up", size=16))
        self._drawer_btn.setToolTip("Hide activity" if is_open else "Show activity and issues")

    def set_connection_state(self, state: str, detail: str = "") -> None:
        self._conn_state = state
        label, tone = {
            STATE_PROBING: ("Connecting", "warn"),
            STATE_LAUNCHING: ("Starting", "warn"),
            STATE_CONNECTED: ("Connected", "ok"),
            STATE_RECONNECTING: ("Reconnecting", "warn"),
            STATE_ERROR: ("Offline", "error"),
        }.get(state, ("Disconnected", "muted"))
        self._show_connection(label, tone, detail)

    def _show_connection(self, label: str, tone: str, detail: str) -> None:
        self._restart_btn.setVisible(self._conn_state == STATE_ERROR)
        self._mode_btn.hide()
        self._errors_btn.hide()
        self._skipped_btn.hide()
        self._counts_lbl.hide()
        self._progress.hide()
        if self._paused:
            self._paused = False
            self._update_pause_button()
        self._pause_btn.setEnabled(False)
        self._scan_btn.setEnabled(False)
        message = " ".join(detail.splitlines()) if self._conn_state == STATE_ERROR else ""
        self._set_stage(label, tone, message, detail or label)

    def show_restart_hint(self, retry_count: int) -> None:
        if self._conn_state == STATE_RECONNECTING and retry_count >= 3:
            self._restart_btn.show()

    def _on_pause_toggle(self) -> None:
        if self._paused:
            self.resume_clicked.emit()
        else:
            self.pause_clicked.emit()

    def _set_stage(self, label: str, tone: str, detail: str, tooltip: str) -> None:
        if self._dot.property("tone") != tone:
            self._dot.setProperty("tone", tone)
            self._dot.style().unpolish(self._dot)
            self._dot.style().polish(self._dot)
            self._dot.update()
        self._stage_lbl.setText(label)
        self._detail_lbl.set_detail(detail)
        for widget in (self._dot, self._stage_lbl, self._counts_lbl, self._progress, self._detail_lbl):
            widget.setToolTip(tooltip)

    def refresh_from_status(self, snapshot: dict[str, Any]) -> None:
        # A coalesced progress tick can arrive after the supervisor disconnects.
        if self._conn_state not in (None, STATE_CONNECTED):
            return

        daemon = snapshot.get("daemon") or {}
        compute = daemon.get("compute") or {}
        semantic = daemon.get("semantic_available")
        self._mode_btn.setText("Semantic + text" if semantic else "Text only")
        mode = "Semantic and text search" if semantic else "Text search only"
        embed = format_active_embed(compute) if compute.get("active_embed") else "Unknown"
        ocr = format_active_ocr(compute)[1] or "Default"
        self._mode_btn.setToolTip(f"{mode}\nEmbeddings: {embed}\nOCR: {ocr}\nOpen settings")
        self._mode_btn.show()

        idx = snapshot.get("indexer") or {}
        totals = idx.get("totals") or {}
        discovered = int(totals.get("discovered", 0))
        indexed = int(totals.get("indexed", 0))
        errors = int(totals.get("errors", 0))
        skipped = int(totals.get("skipped", 0))
        self._counts_lbl.setText(f"{indexed:,} indexed")
        self._counts_lbl.show()
        self._errors_btn.setText(f"{errors:,} failed")
        self._errors_btn.setVisible(errors > 0)
        self._skipped_btn.setText(f"{skipped:,} skipped")
        self._skipped_btn.setVisible(skipped > 0)

        state = str(idx.get("state") or "idle")
        paused = bool(idx.get("paused")) or state == "paused"
        if self._paused != paused:
            self._paused = paused
            self._update_pause_button()
        self._pause_btn.setEnabled(True)
        self._scan_btn.setEnabled(True)

        counts = f"{indexed:,} of {discovered:,} files indexed"
        if not paused and state in ("scanning", "indexing", "running"):
            self._show_active(idx, state, indexed, discovered, counts)
            return

        self._progress.hide()
        if paused:
            self._set_stage("Paused", "warn", "", f"Paused\n{counts}")
        elif state == "error":
            exit_code = idx.get("last_exit")
            reason = f"Indexer exited with code {exit_code}" if exit_code is not None else "Indexing failed"
            self._set_stage("Indexing failed", "error", "", f"{reason}\n{counts}")
        else:
            roots = sum(1 for root in snapshot.get("roots") or [] if root.get("enabled", True))
            label = f"Watching {roots} folder{'s' if roots != 1 else ''}" if roots else "No folders watched"
            self._set_stage(label, "ok" if roots else "muted", "", f"{label}\n{counts}")

    def _show_active(
        self, idx: dict[str, Any], state: str, indexed: int, discovered: int, counts: str
    ) -> None:
        active = extract_active_run(idx) or {}
        stage = str(active.get("stage") or idx.get("stage") or state)
        label = {"extract": "Extracting", "extract_frames": "Extracting frames"}.get(
            stage, stage.replace("_", " ").capitalize()
        )
        run = idx.get("current_run") or {}
        queued = int(run.get("queued") or 0)
        if state == "scanning":
            self._progress.setRange(0, 0)
        elif queued:
            completed = int(run.get("completed") or 0)
            self._progress.setRange(0, queued)
            self._progress.setValue(completed)
            counts += f"\n{completed:,} of {queued:,} files processed this run"
        else:
            self._progress.setRange(0, discovered)
            self._progress.setValue(indexed)
        self._progress.show()

        parts = []
        rate = active.get("rate_per_s")
        eta = active.get("eta_s")
        if rate and rate > 0:
            parts.append(f"{rate:.1f} files/s" if rate >= 0.1 else "<0.1 files/s")
            if eta is None:
                eta = self._store.computed_eta_s()
        if duration := format_duration(eta):
            parts.append(f"ETA {duration}")
        path = str(active.get("path") or "")
        done, total = active.get("frames_done"), active.get("frames_total")
        if isinstance(done, int) and isinstance(total, int) and total > 0:
            parts.append(f"{done:,}/{total:,} frames")
        detail = " · ".join(parts)
        tooltip = "\n".join(filter(None, (label, counts, detail, path)))
        if path:
            parts.append(os.path.basename(path))
        self._set_stage(label, "ok", " · ".join(parts), tooltip)

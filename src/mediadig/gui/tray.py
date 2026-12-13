"""Optional QSystemTrayIcon controller guarded by QSystemTrayIcon.isSystemTrayAvailable()."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from mediadig.gui.state import StatusStore
from mediadig.gui.theme import current_tokens, load_icon


class TrayController(QObject):
    """Background system tray integration with live status tooltip and quick controls."""

    open_requested = Signal()
    quick_search_requested = Signal()
    pause_requested = Signal()
    resume_requested = Signal()
    scan_requested = Signal()
    quit_gui_requested = Signal()
    quit_and_stop_requested = Signal()

    def __init__(self, status_store: StatusStore, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._store = status_store
        self._available = bool(QSystemTrayIcon.isSystemTrayAvailable())
        self._tray: QSystemTrayIcon | None = None
        self._paused = False
        self._status_action = None
        self._pause_action = None

        if self._available:
            self._tray = QSystemTrayIcon(self)
            self._tray.setIcon(load_icon("tray", current_tokens().accent, 22))
            self._tray.setToolTip("mediadig")
            menu = QMenu()
            menu.addAction("Open mediadig", self.open_requested.emit)
            menu.addAction("Quick Search...", self.quick_search_requested.emit)
            menu.addSeparator()
            self._status_action = menu.addAction("Status: Connecting...")
            self._status_action.setEnabled(False)
            self._pause_action = menu.addAction("Pause Indexing", self._on_pause_click)
            menu.addAction("Scan Now", self.scan_requested.emit)
            menu.addSeparator()
            menu.addAction("Quit GUI (Keep Daemon Running)", self.quit_gui_requested.emit)
            menu.addAction("Quit and Stop Daemon", self.quit_and_stop_requested.emit)
            self._tray.setContextMenu(menu)
            self._tray.activated.connect(self._on_activated)

        self._store.status_updated.connect(self.update_status)

    @property
    def available(self) -> bool:
        return self._available and self._tray is not None

    @property
    def is_visible(self) -> bool:
        return self.available and bool(self._tray and self._tray.isVisible())

    def set_enabled(self, enabled: bool) -> None:
        if not self.available or self._tray is None:
            return
        self._tray.setVisible(bool(enabled))

    def refresh_icon(self) -> None:
        if self._tray is None:
            return
        self._tray.setIcon(load_icon("tray", current_tokens().accent, 22))

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.open_requested.emit()

    def _on_pause_click(self) -> None:
        if self._paused:
            self.resume_requested.emit()
        else:
            self.pause_requested.emit()

    def update_status(self, snapshot: dict[str, Any]) -> None:
        if self._tray is None:
            return
        idx = snapshot.get("indexer") or {}
        totals = idx.get("totals") or {}
        state = str(idx.get("state") or "idle")
        self._paused = bool(idx.get("paused", False)) or state == "paused"
        discovered = int(totals.get("discovered", 0))
        indexed = int(totals.get("indexed", 0))
        errors = int(totals.get("errors", 0))
        tokens = current_tokens()

        if self._paused:
            summary = f"Paused ({indexed:,} / {discovered:,})"
            color = tokens.warn
        elif state in ("scanning", "indexing", "running"):
            pct = int(round((indexed / discovered) * 100)) if discovered > 0 else 0
            summary = f"Indexing {indexed:,} / {discovered:,} ({pct}%)"
            color = tokens.accent
        elif errors > 0:
            summary = f"Idle ({indexed:,} indexed, {errors} failed)"
            color = tokens.error
        else:
            summary = f"Idle ({indexed:,} files)"
            color = tokens.ok

        self._tray.setIcon(load_icon("tray", color, 22))
        self._tray.setToolTip(f"mediadig: {summary}")
        if self._status_action is not None:
            self._status_action.setText(summary)
        if self._pause_action is not None:
            self._pause_action.setText("Resume Indexing" if self._paused else "Pause Indexing")

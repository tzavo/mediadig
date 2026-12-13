"""Main mediadig desktop window: activity rail, workspace stack, collapsible drawer, status bar, and tray."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QEventLoop, QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QHBoxLayout,
    QMainWindow,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mediadig.gui.client import DaemonClient
from mediadig.gui.state import AppSettings, SamplingDraftModel, StatusStore
from mediadig.gui.supervisor import DaemonSupervisor
from mediadig.gui.theme import apply_theme, load_icon
from mediadig.gui.thumb_cache import ThumbnailCache
from mediadig.gui.tray import TrayController
from mediadig.gui.widgets.folders_view import FoldersView
from mediadig.gui.widgets.search_view import SearchView
from mediadig.gui.widgets.settings_view import SettingsView
from mediadig.gui.widgets.status_bar import IndexerStatusBar
from mediadig.gui.widgets.status_drawer import IndexerDrawer


class MainWindow(QMainWindow):
    """Top-level QtWidgets desktop window orchestrating search, folders/sampling, settings, and observability."""

    def __init__(
        self,
        *,
        data_dir: Path | None = None,
        secret_path: Path | None = None,
        expected_data_dir_id: str | None = None,
        autostart: bool = True,
        enable_multimedia: bool = True,
        settings: AppSettings | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("mediadig")
        self.resize(1280, 800)
        self.setMinimumSize(920, 600)

        self._settings = settings or AppSettings()
        self._force_quit = False
        self._stop_daemon_on_quit = False
        self._shutdown_done = False
        self._initial_sample_rates_loaded = False

        self._client = DaemonClient(self)
        self._status_store = StatusStore(coalesce_ms=100, parent=self)
        self._sampling_draft = SamplingDraftModel(self)
        self._thumb_cache = ThumbnailCache(self._client, parent=self)
        self._supervisor = DaemonSupervisor(
            self._client,
            data_dir=data_dir,
            secret_path=secret_path,
            expected_data_dir_id=expected_data_dir_id,
            autostart=autostart,
            parent=self,
        )

        # Central layout: [ActivityRail | Vertical(WorkspaceStack + Drawer) ] + StatusBarStrip
        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)

        # Slim left activity rail
        self._rail = QWidget()
        self._rail.setObjectName("ActivityRail")
        self._rail.setFixedWidth(84)
        rail_lay = QVBoxLayout(self._rail)
        rail_lay.setContentsMargins(8, 14, 8, 14)
        rail_lay.setSpacing(6)

        self._rail_group = QButtonGroup(self)
        self._rail_group.setExclusive(True)
        self._rail_buttons: list[QToolButton] = []
        for idx, (label, icon_name) in enumerate(
            [("Search", "search"), ("Folders", "folder"), ("Settings", "settings")]
        ):
            btn = QToolButton()
            btn.setProperty("rail", True)
            btn.setCheckable(True)
            btn.setText(label)
            btn.setIcon(load_icon(icon_name, size=22))
            btn.setIconSize(QSize(22, 22))
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            btn.setFixedSize(66, 62)
            btn.setToolTip(f"{label} (Ctrl+{idx + 1})")
            if idx == 2:
                rail_lay.addStretch(1)
            btn.clicked.connect(lambda _chk=False, i=idx: self.switch_workspace(i))
            self._rail_group.addButton(btn, idx)
            self._rail_buttons.append(btn)
            rail_lay.addWidget(btn)
        self._rail_buttons[0].setChecked(True)
        body_row.addWidget(self._rail)

        # Workspace stack + collapsible bottom drawer inside a vertical splitter
        self._v_splitter = QSplitter(Qt.Orientation.Vertical)
        self._stack = QStackedWidget()

        self._search_view = SearchView(
            self._client,
            self._status_store,
            self._thumb_cache,
            self._settings,
            enable_multimedia=enable_multimedia,
            parent=self,
        )
        self._folders_view = FoldersView(self._client, self._status_store, self._sampling_draft, parent=self)
        self._settings_view = SettingsView(self._client, self._status_store, self._settings, parent=self)

        self._stack.addWidget(self._search_view)  # 0
        self._stack.addWidget(self._folders_view)  # 1
        self._stack.addWidget(self._settings_view)  # 2

        self._drawer = IndexerDrawer(self._client, self._status_store, parent=self)
        self._drawer.setMinimumHeight(220)
        self._drawer.hide()

        self._v_splitter.addWidget(self._stack)
        self._v_splitter.addWidget(self._drawer)
        self._v_splitter.setStretchFactor(0, 3)
        self._v_splitter.setStretchFactor(1, 1)
        self._v_splitter.setSizes([560, 240])
        body_row.addWidget(self._v_splitter, 1)

        outer.addLayout(body_row, 1)

        # Always-visible bottom status strip
        self._status_bar = IndexerStatusBar(self._status_store, parent=self)
        outer.addWidget(self._status_bar)

        # Optional system tray
        self._tray = TrayController(self._status_store, parent=self)
        self._tray.set_enabled(self._settings.show_tray)

        self._wire_signals()
        self._install_shortcuts()
        self._search_view.focus_search()

    @property
    def client(self) -> DaemonClient:
        return self._client

    @property
    def supervisor(self) -> DaemonSupervisor:
        return self._supervisor

    @property
    def status_store(self) -> StatusStore:
        return self._status_store

    @property
    def sampling_draft(self) -> SamplingDraftModel:
        return self._sampling_draft

    @property
    def thumb_cache(self) -> ThumbnailCache:
        return self._thumb_cache

    @property
    def search_view(self) -> SearchView:
        return self._search_view

    @property
    def folders_view(self) -> FoldersView:
        return self._folders_view

    @property
    def settings_view(self) -> SettingsView:
        return self._settings_view

    @property
    def status_bar(self) -> IndexerStatusBar:
        return self._status_bar

    @property
    def drawer(self) -> IndexerDrawer:
        return self._drawer

    @property
    def tray(self) -> TrayController:
        return self._tray

    def _wire_signals(self) -> None:
        self._supervisor.state_changed.connect(self._status_bar.set_connection_state)
        self._supervisor.state_changed.connect(self._settings_view.set_connection_state)
        self._supervisor.reconnect_failed.connect(self._status_bar.show_restart_hint)
        self._supervisor.connected.connect(self._on_daemon_connected)
        self._supervisor.event_received.connect(self._on_sse_event)

        self._status_bar.pause_clicked.connect(lambda: self._client.indexer_pause())
        self._status_bar.resume_clicked.connect(lambda: self._client.indexer_resume())
        self._status_bar.scan_clicked.connect(lambda: self._client.indexer_scan(force=False))
        self._status_bar.toggle_drawer_clicked.connect(self.toggle_drawer)
        self._status_bar.open_issues_clicked.connect(self.open_issues_drawer)
        self._status_bar.open_settings_clicked.connect(lambda: self.switch_workspace(2))
        self._status_bar.restart_daemon_clicked.connect(self._supervisor.restart_daemon)
        self._drawer.close_requested.connect(lambda: self.set_drawer_open(False))

        self._search_view.open_settings_requested.connect(lambda: self.switch_workspace(2))
        self._settings_view.theme_changed.connect(self.apply_theme_mode)
        self._settings_view.tray_prefs_changed.connect(self._sync_tray_prefs)
        self._settings_view.restart_daemon_requested.connect(self._supervisor.restart_daemon)
        self._settings_view.stop_daemon_requested.connect(self._stop_daemon_now)

        self._tray.open_requested.connect(self._restore_from_tray)
        self._tray.quick_search_requested.connect(self._quick_search_from_tray)
        self._tray.pause_requested.connect(lambda: self._client.indexer_pause())
        self._tray.resume_requested.connect(lambda: self._client.indexer_resume())
        self._tray.scan_requested.connect(lambda: self._client.indexer_scan(force=False))
        self._tray.quit_gui_requested.connect(lambda: self.quit_gui(stop_daemon=False))
        self._tray.quit_and_stop_requested.connect(lambda: self.quit_gui(stop_daemon=True))

        try:
            QGuiApplication.styleHints().colorSchemeChanged.connect(self._on_os_color_scheme_changed)
        except Exception:
            pass

    def _install_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+K"), self, self._focus_search_anywhere)
        QShortcut(QKeySequence("Ctrl+F"), self, self._focus_search_anywhere)
        QShortcut(QKeySequence("Ctrl+1"), self, lambda: self.switch_workspace(0))
        QShortcut(QKeySequence("Ctrl+2"), self, lambda: self.switch_workspace(1))
        QShortcut(QKeySequence("Ctrl+3"), self, lambda: self.switch_workspace(2))
        QShortcut(QKeySequence("F5"), self, lambda: self._client.indexer_scan(force=False))
        QShortcut(QKeySequence("Ctrl+R"), self, lambda: self._client.indexer_scan(force=False))

    def start(self) -> None:
        self._supervisor.start()

    def switch_workspace(self, index: int) -> None:
        if not (0 <= index < self._stack.count()):
            return
        self._stack.setCurrentIndex(index)
        self._rail_buttons[index].setChecked(True)
        if index == 0:
            self._search_view.focus_search()
        elif index == 1:
            self._folders_view.refresh_from_daemon()
        elif index == 2:
            self._settings_view.refresh_from_daemon()

    def _focus_search_anywhere(self) -> None:
        self.switch_workspace(0)

    def toggle_drawer(self) -> None:
        self.set_drawer_open(not self._drawer.isVisible())

    def set_drawer_open(self, visible: bool) -> None:
        self._drawer.setVisible(visible)
        self._status_bar.set_drawer_open(visible)

    def open_issues_drawer(self, status_filter: str) -> None:
        self.set_drawer_open(True)
        self._drawer.open_issues_tab(status_filter)

    def _on_daemon_connected(self, _health: dict[str, Any]) -> None:
        self._client.status(on_ok=self._status_store.set_snapshot, on_err=lambda _s, _m: None)
        self._client.get_config(on_ok=self._settings_view._apply_daemon_config, on_err=lambda _s, _m: None)

        def _on_sample_rates(payload: dict[str, Any]) -> None:
            force = not self._initial_sample_rates_loaded
            self._initial_sample_rates_loaded = True
            self._sampling_draft.load_from_api(payload, force=force)

        self._client.get_sample_rates(on_ok=_on_sample_rates, on_err=lambda _s, _m: None)

    def _on_sse_event(self, event_name: str, payload: dict[str, Any], _event_id: str) -> None:
        self._status_store.apply_sse(event_name, payload)
        if event_name == "config.changed":
            self._client.get_sample_rates(on_ok=self._sampling_draft.load_from_api, on_err=lambda _s, _m: None)
            self._client.get_config(on_ok=self._settings_view._apply_daemon_config, on_err=lambda _s, _m: None)
        elif event_name == "roots.changed":
            self._client.status(on_ok=self._status_store.set_snapshot, on_err=lambda _s, _m: None)

    def apply_theme_mode(self, mode: str) -> None:
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, mode)
        for btn, icon_name in zip(self._rail_buttons, ("search", "folder", "settings")):
            btn.setIcon(load_icon(icon_name, size=22))
        self._search_view.refresh_icons()
        self._status_bar.refresh_icons()
        self._tray.refresh_icon()
        self._search_view.results_view.viewport().update()

    def _on_os_color_scheme_changed(self, _scheme) -> None:
        if self._settings.theme == "system":
            self.apply_theme_mode("system")

    def _sync_tray_prefs(self) -> None:
        self._tray.set_enabled(self._settings.show_tray)

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _quick_search_from_tray(self) -> None:
        self._restore_from_tray()
        self._focus_search_anywhere()

    def _stop_daemon_now(self) -> None:
        if self._client.configured:
            self._client.shutdown_daemon()

    def quit_gui(self, *, stop_daemon: bool = False) -> None:
        self._force_quit = True
        self._stop_daemon_on_quit = stop_daemon
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def closeEvent(self, event: QCloseEvent) -> None:
        if (
            not self._force_quit
            and self._settings.close_to_tray
            and self._tray.is_visible
        ):
            event.ignore()
            self.hide()
            return

        if not self._shutdown_done:
            self._shutdown_done = True
            should_stop = self._stop_daemon_on_quit or (
                self._supervisor.owned_daemon and not self._settings_view.keep_running_on_gui_exit
            )
            if should_stop and self._client.configured:
                reply = self._client.shutdown_daemon()
                if reply is not None and reply.isRunning():
                    loop = QEventLoop(self)
                    reply.finished.connect(loop.quit)
                    QTimer.singleShot(1500, loop.quit)
                    loop.exec()
            self._thumb_cache.shutdown()
            self._supervisor.stop()
            self._tray.set_enabled(False)
        super().closeEvent(event)

"""Settings and Hardware workspace: daemon config via PATCH /v1/config and local UI prefs."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from mediadig.gui.client import DaemonClient
from mediadig.gui.state import (
    AppSettings,
    StatusStore,
    embed_device_to_spec,
    format_active_embed,
    format_active_ocr,
    ocr_provider_to_spec,
)
from mediadig.gui.supervisor import (
    STATE_CONNECTED,
    STATE_DISCONNECTED,
    STATE_ERROR,
    STATE_LAUNCHING,
)


class SettingsView(QWidget):
    """Configuration workspace separating daemon config (config.toml) from local GUI preferences."""

    theme_changed = Signal(str)
    tray_prefs_changed = Signal()
    restart_daemon_requested = Signal()
    stop_daemon_requested = Signal()

    def __init__(
        self,
        client: DaemonClient,
        status_store: StatusStore,
        settings: AppSettings,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._client = client
        self._store = status_store
        self._settings = settings
        self._loading_daemon = False
        self._keep_running = True
        self._loaded_compute: dict[str, Any] = {}
        self._loaded_daemon: dict[str, Any] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        body = QWidget()
        scroll.setWidget(body)
        root = QVBoxLayout(body)
        root.setContentsMargins(18, 14, 18, 18)
        root.setSpacing(14)

        # Missing binary / model warning banner (ready for Phase 2 auto-downloader)
        self._missing_banner = QFrame()
        self._missing_banner.setObjectName("BannerWarn")
        mb_lay = QVBoxLayout(self._missing_banner)
        mb_lay.setContentsMargins(12, 10, 12, 10)
        mb_lay.setSpacing(4)
        self._missing_title = QLabel("Missing Runtime Components Detected")
        self._missing_title.setProperty("sectionTitle", True)
        self._missing_lbl = QLabel("")
        self._missing_lbl.setWordWrap(True)
        mb_lay.addWidget(self._missing_title)
        mb_lay.addWidget(self._missing_lbl)
        self._missing_banner.hide()
        root.addWidget(self._missing_banner)

        # --- Hardware & Compute ---
        hw_card = QFrame()
        hw_card.setObjectName("CardPanel")
        hw_lay = QVBoxLayout(hw_card)
        hw_lay.setContentsMargins(14, 12, 14, 12)
        hw_lay.setSpacing(8)
        hw_title = QLabel("Compute & Hardware Acceleration")
        hw_title.setProperty("sectionTitle", True)
        hw_lay.addWidget(hw_title)

        self._hw_active_lbl = QLabel("Active backend: detecting...")
        self._hw_active_lbl.setProperty("muted", True)
        hw_lay.addWidget(self._hw_active_lbl)

        hw_form = QFormLayout()
        hw_form.setSpacing(8)
        self._embed_dev_combo = QComboBox()
        self._embed_dev_combo.addItem("Auto (recommended)", "auto")
        self._embed_dev_combo.addItem("CPU only", "cpu")
        hw_form.addRow("Embedding device:", self._embed_dev_combo)

        self._ocr_dev_combo = QComboBox()
        self._ocr_dev_combo.addItem("Auto (recommended)", "auto")
        self._ocr_dev_combo.addItem("CPU", "cpu")
        hw_form.addRow("OCR provider:", self._ocr_dev_combo)

        self._query_emb_combo = QComboBox()
        self._query_emb_combo.addItem("Managed by daemon (recommended)", "managed")
        self._query_emb_combo.addItem("External loopback URL", "external")
        self._query_emb_combo.addItem("Disabled (word/OCR search only)", "disabled")
        hw_form.addRow("Query embedder:", self._query_emb_combo)
        hw_lay.addLayout(hw_form)

        hw_btn_row = QHBoxLayout()
        self._save_daemon_btn = QPushButton("Save Daemon Config")
        self._save_daemon_btn.setProperty("primary", True)
        self._save_daemon_btn.clicked.connect(self._save_daemon_config)
        self._save_status_lbl = QLabel("")
        self._save_status_lbl.setProperty("muted", True)
        hw_btn_row.addWidget(self._save_daemon_btn)
        hw_btn_row.addWidget(self._save_status_lbl, 1)
        hw_lay.addLayout(hw_btn_row)
        root.addWidget(hw_card)

        # --- Daemon Lifecycle ---
        d_card = QFrame()
        d_card.setObjectName("CardPanel")
        d_lay = QVBoxLayout(d_card)
        d_lay.setContentsMargins(14, 12, 14, 12)
        d_lay.setSpacing(8)
        d_title = QLabel("Background Daemon")
        d_title.setProperty("sectionTitle", True)
        d_lay.addWidget(d_title)

        self._keep_running_chk = QCheckBox("Keep daemon running in background when closing mediadig GUI")
        self._keep_running_chk.setChecked(True)
        self._keep_running_chk.toggled.connect(self._on_keep_running_toggled)
        d_lay.addWidget(self._keep_running_chk)

        self._auto_index_chk = QCheckBox("Start indexing automatically when daemon starts")
        self._auto_index_chk.setChecked(False)
        self._auto_index_chk.toggled.connect(self._on_auto_index_toggled)
        d_lay.addWidget(self._auto_index_chk)

        d_btns = QHBoxLayout()
        restart_btn = QPushButton("Reconnect / Restart Daemon")
        restart_btn.clicked.connect(self.restart_daemon_requested.emit)
        stop_btn = QPushButton("Stop Daemon")
        stop_btn.setProperty("danger", True)
        stop_btn.clicked.connect(self.stop_daemon_requested.emit)
        d_btns.addWidget(restart_btn)
        d_btns.addWidget(stop_btn)
        d_btns.addStretch(1)
        d_lay.addLayout(d_btns)
        root.addWidget(d_card)

        # --- Desktop Appearance & Playback ---
        ui_card = QFrame()
        ui_card.setObjectName("CardPanel")
        ui_lay = QVBoxLayout(ui_card)
        ui_lay.setContentsMargins(14, 12, 14, 12)
        ui_lay.setSpacing(8)
        ui_title = QLabel("Desktop Appearance & Media Playback")
        ui_title.setProperty("sectionTitle", True)
        ui_lay.addWidget(ui_title)

        ui_form = QFormLayout()
        ui_form.setSpacing(8)

        self._theme_combo = QComboBox()
        self._theme_combo.addItem("Follow System", "system")
        self._theme_combo.addItem("Dark", "dark")
        self._theme_combo.addItem("Light", "light")
        idx = self._theme_combo.findData(self._settings.theme)
        self._theme_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        ui_form.addRow("Theme:", self._theme_combo)

        self._show_tray_chk = QCheckBox("Show system tray icon (when supported by desktop)")
        self._show_tray_chk.setChecked(self._settings.show_tray)
        self._show_tray_chk.toggled.connect(self._on_tray_toggled)
        ui_form.addRow("", self._show_tray_chk)

        self._close_tray_chk = QCheckBox("Minimize to system tray when closing window")
        self._close_tray_chk.setChecked(self._settings.close_to_tray)
        self._close_tray_chk.toggled.connect(self._on_close_tray_toggled)
        ui_form.addRow("", self._close_tray_chk)

        self._player_combo = QComboBox()
        self._player_combo.addItem("Auto (prefer mpv / vlc for timestamps)", "auto")
        self._player_combo.addItem("mpv", "mpv")
        self._player_combo.addItem("VLC", "vlc")
        self._player_combo.addItem("System Default App", "system")
        p_idx = self._player_combo.findData(self._settings.video_player)
        self._player_combo.setCurrentIndex(p_idx if p_idx >= 0 else 0)
        self._player_combo.currentIndexChanged.connect(self._on_player_changed)
        ui_form.addRow("External video player:", self._player_combo)

        self._lead_in_spin = QDoubleSpinBox()
        self._lead_in_spin.setRange(0.0, 30.0)
        self._lead_in_spin.setSingleStep(1.0)
        self._lead_in_spin.setSuffix(" s")
        self._lead_in_spin.setValue(self._settings.video_lead_in_s)
        self._lead_in_spin.valueChanged.connect(self._on_lead_in_changed)
        ui_form.addRow("Video timestamp lead-in:", self._lead_in_spin)

        ui_lay.addLayout(ui_form)
        root.addWidget(ui_card)
        root.addStretch(1)

        self._store.status_updated.connect(self._on_status_updated)

    @property
    def keep_running_on_gui_exit(self) -> bool:
        return self._keep_running

    @property
    def missing_banner(self) -> QFrame:
        return self._missing_banner

    def set_connection_state(self, state: str, detail: str = "") -> None:
        if state in (STATE_ERROR, STATE_DISCONNECTED):
            self._hw_active_lbl.setText("Active backend: offline")
            if detail:
                self._missing_title.setText("Daemon Offline")
                self._missing_lbl.setText(detail)
                self._missing_banner.show()
        elif state == STATE_LAUNCHING:
            self._hw_active_lbl.setText("Active backend: starting daemon...")
            self._missing_banner.hide()
        elif state == STATE_CONNECTED:
            self._missing_title.setText("Missing Runtime Components Detected")
            self._missing_banner.hide()

    def refresh_from_daemon(self) -> None:
        if not self._client.configured:
            return
        self._client.get_config(on_ok=self._apply_daemon_config, on_err=lambda _s, _m: None)

    def _apply_daemon_config(self, data: dict[str, Any]) -> None:
        self._loading_daemon = True
        try:
            daemon_cfg = data.get("daemon") or {}
            compute_cfg = data.get("compute") or {}
            self._keep_running = bool(daemon_cfg.get("keep_running_on_gui_exit", True))
            auto_idx = bool(daemon_cfg.get("auto_index_on_start", False))
            q_mode = str(daemon_cfg.get("query_embedder") or "managed")
            self._loaded_daemon = {
                "keep_running_on_gui_exit": self._keep_running,
                "auto_index_on_start": auto_idx,
                "query_embedder": q_mode,
            }

            self._keep_running_chk.setChecked(self._keep_running)
            self._auto_index_chk.setChecked(auto_idx)

            q_idx = self._query_emb_combo.findData(q_mode)
            if q_idx >= 0:
                self._query_emb_combo.setCurrentIndex(q_idx)

            loaded_device = str(compute_cfg.get("device") or "auto")
            emb_dev = str(compute_cfg.get("embed_device") or compute_cfg.get("device") or "auto")
            ocr_dev = str(compute_cfg.get("ocr_device") or "auto")
            self._loaded_compute = {
                "device": loaded_device,
                "embed_device": emb_dev,
                "ocr_device": ocr_dev,
            }
            self._select_or_add(self._embed_dev_combo, emb_dev)
            self._select_or_add(self._ocr_dev_combo, ocr_dev)
        finally:
            self._loading_daemon = False

    def _on_status_updated(self, snapshot: dict[str, Any]) -> None:
        daemon = snapshot.get("daemon") or {}
        compute = daemon.get("compute") or {}
        act_emb = format_active_embed(compute) if compute else "unknown"
        ocr_short, ocr_full = format_active_ocr(compute) if compute else ("", "")
        act_ocr = f"{ocr_short} ({ocr_full})" if ocr_short and ocr_short != ocr_full else (ocr_full or "unknown")
        self._hw_active_lbl.setText(f"Active embedding backend: {act_emb}  ·  Active OCR: {act_ocr}")

        avail_emb = compute.get("available_embed_devices") or []
        for dev in avail_emb:
            if isinstance(dev, dict):
                spec = embed_device_to_spec(dev)
                dev_id = str(dev.get("id") or spec)
                dev_name = str(dev.get("name") or dev_id)
                label = f"{dev_name} ({dev_id})" if dev_name != dev_id else dev_id
            else:
                spec = str(dev).lower()
                label = str(dev)
            if spec and self._embed_dev_combo.findData(spec) < 0:
                self._embed_dev_combo.addItem(label, spec)

        avail_ocr = compute.get("available_ocr_providers") or []
        for prov in avail_ocr:
            p_str = str(prov)
            spec = ocr_provider_to_spec(p_str)
            short = p_str.replace("ExecutionProvider", "").replace("Dml", "DirectML").strip() or p_str
            label = f"{short} ({p_str})" if short != p_str else p_str
            if spec and self._ocr_dev_combo.findData(spec) < 0:
                self._ocr_dev_combo.addItem(label, spec)

        warnings: list[str] = []
        for w in compute.get("warnings") or []:
            warnings.append(str(w))
        for w in daemon.get("warnings") or []:
            if str(w) not in warnings:
                warnings.append(str(w))
        missing = [str(x) for x in (daemon.get("missing_components") or [])]
        if missing:
            warnings.append("Missing: " + ", ".join(missing))
        if warnings:
            self._missing_title.setText("Missing Runtime Components Detected")
            self._missing_lbl.setText(
                "\n".join(warnings)
                + "\nRun `mediadig doctor` for setup diagnostics and required model/binary paths."
            )
            self._missing_banner.show()
        else:
            self._missing_banner.hide()

    def _on_keep_running_toggled(self, checked: bool) -> None:
        self._keep_running = checked
        if self._loading_daemon or not self._client.configured:
            return

        def _ok(_d: dict[str, Any]) -> None:
            if self._loaded_daemon:
                self._loaded_daemon["keep_running_on_gui_exit"] = checked
            self._save_status_lbl.setText("Saved.")

        self._client.patch_config(
            {"daemon": {"keep_running_on_gui_exit": checked}},
            on_ok=_ok,
            on_err=lambda st, msg: self._save_status_lbl.setText(f"Save failed (HTTP {st}): {msg}"),
        )

    def _on_auto_index_toggled(self, checked: bool) -> None:
        if self._loading_daemon or not self._client.configured:
            return

        def _ok(_d: dict[str, Any]) -> None:
            if self._loaded_daemon:
                self._loaded_daemon["auto_index_on_start"] = checked
            self._save_status_lbl.setText("Saved.")

        self._client.patch_config(
            {"daemon": {"auto_index_on_start": checked}},
            on_ok=_ok,
            on_err=lambda st, msg: self._save_status_lbl.setText(f"Save failed (HTTP {st}): {msg}"),
        )

    def _save_daemon_config(self) -> None:
        if not self._client.configured:
            self._save_status_lbl.setText("Daemon disconnected.")
            return

        cur_embed = str(self._embed_dev_combo.currentData() or "auto")
        cur_ocr = str(self._ocr_dev_combo.currentData() or "auto")
        cur_keep = self._keep_running_chk.isChecked()
        cur_auto_idx = self._auto_index_chk.isChecked()
        cur_query = str(self._query_emb_combo.currentData() or "managed")

        compute_patch: dict[str, Any] = {}
        if not self._loaded_compute or cur_embed != self._loaded_compute.get("embed_device"):
            compute_patch["embed_device"] = cur_embed
        if not self._loaded_compute or cur_ocr != self._loaded_compute.get("ocr_device"):
            compute_patch["ocr_device"] = cur_ocr

        daemon_patch: dict[str, Any] = {}
        if not self._loaded_daemon or cur_keep != self._loaded_daemon.get("keep_running_on_gui_exit"):
            daemon_patch["keep_running_on_gui_exit"] = cur_keep
        if not self._loaded_daemon or cur_auto_idx != self._loaded_daemon.get("auto_index_on_start"):
            daemon_patch["auto_index_on_start"] = cur_auto_idx
        if not self._loaded_daemon or cur_query != self._loaded_daemon.get("query_embedder"):
            daemon_patch["query_embedder"] = cur_query

        payload: dict[str, Any] = {}
        if compute_patch:
            payload["compute"] = compute_patch
        if daemon_patch:
            payload["daemon"] = daemon_patch

        if not payload:
            self._save_status_lbl.setText("No changes to save.")
            return

        def _on_saved(resp: dict[str, Any]) -> None:
            if isinstance(resp, dict):
                c_cfg = resp.get("compute")
                if isinstance(c_cfg, dict):
                    self._loaded_compute = {
                        "device": str(c_cfg.get("device") or self._loaded_compute.get("device") or "auto"),
                        "embed_device": str(c_cfg.get("embed_device") or c_cfg.get("device") or "auto"),
                        "ocr_device": str(c_cfg.get("ocr_device") or "auto"),
                    }
                elif compute_patch:
                    self._loaded_compute.update(compute_patch)
                d_cfg = resp.get("daemon")
                if isinstance(d_cfg, dict):
                    self._loaded_daemon = {
                        "keep_running_on_gui_exit": bool(d_cfg.get("keep_running_on_gui_exit", True)),
                        "auto_index_on_start": bool(d_cfg.get("auto_index_on_start", False)),
                        "query_embedder": str(d_cfg.get("query_embedder") or "managed"),
                    }
                elif daemon_patch:
                    self._loaded_daemon.update(daemon_patch)
            self._save_status_lbl.setText("Daemon configuration saved.")

        self._save_status_lbl.setText("Saving...")
        self._client.patch_config(
            payload,
            on_ok=_on_saved,
            on_err=lambda st, msg: self._save_status_lbl.setText(f"Save failed (HTTP {st}): {msg}"),
        )

    def _on_theme_changed(self) -> None:
        mode = str(self._theme_combo.currentData() or "system")
        self._settings.theme = mode
        self.theme_changed.emit(mode)

    def _on_tray_toggled(self, checked: bool) -> None:
        self._settings.show_tray = checked
        self.tray_prefs_changed.emit()

    def _on_close_tray_toggled(self, checked: bool) -> None:
        self._settings.close_to_tray = checked
        self.tray_prefs_changed.emit()

    def _on_player_changed(self) -> None:
        self._settings.video_player = str(self._player_combo.currentData() or "auto")

    def _on_lead_in_changed(self, value: float) -> None:
        self._settings.video_lead_in_s = float(value)

    @staticmethod
    def _select_or_add(combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx < 0:
            combo.addItem(value, value)
            idx = combo.count() - 1
        combo.setCurrentIndex(idx)

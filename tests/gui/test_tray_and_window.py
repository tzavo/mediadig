"""Tests for MainWindow workspaces, theme switching, tray fallback, close semantics, and Settings PATCH."""

from __future__ import annotations

from PySide6.QtWidgets import QSystemTrayIcon

from mediadig import hardware
from mediadig.gui.main_window import MainWindow
from mediadig.gui.state import AppSettings
from mediadig.gui.supervisor import STATE_CONNECTED
from mediadig.gui.theme import current_tokens


def test_main_window_no_tray_fallback_theme_and_settings_patch(
    qtbot, mock_daemon, isolated_settings: AppSettings, monkeypatch
) -> None:
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))

    win = MainWindow(
        secret_path=mock_daemon.secret_path,
        expected_data_dir_id=mock_daemon.data_dir_id,
        autostart=False,
        enable_multimedia=False,
        settings=isolated_settings,
    )
    qtbot.addWidget(win)
    win.show()
    win.start()

    assert win.tray.available is False
    qtbot.waitUntil(lambda: win.supervisor.state == STATE_CONNECTED, timeout=4000)

    # Theme switching updates active tokens cleanly.
    win.apply_theme_mode("light")
    assert current_tokens().name == "light"
    win.apply_theme_mode("dark")
    assert current_tokens().name == "dark"

    # Switch to Settings and verify compute dropdowns emit valid hardware.resolve_plan() specs.
    win.switch_workspace(2)
    qtbot.waitUntil(lambda: any(m == "GET" and p == "/v1/config" for m, p, _b in mock_daemon.requests), timeout=3000)
    qtbot.waitUntil(lambda: "CUDA0 (RTX 4080)" in win.settings_view._hw_active_lbl.text(), timeout=3000)
    assert "{" not in win.settings_view._hw_active_lbl.text()
    assert win.settings_view._embed_dev_combo.findData("cuda:0") >= 0
    assert win.settings_view._ocr_dev_combo.findData("cuda") >= 0
    win.settings_view._embed_dev_combo.setCurrentIndex(win.settings_view._embed_dev_combo.findData("cuda:0"))
    win.settings_view._ocr_dev_combo.setCurrentIndex(win.settings_view._ocr_dev_combo.findData("cuda"))
    win.settings_view._keep_running_chk.setChecked(False)
    win.settings_view._save_daemon_config()

    def _saved_compute() -> dict | None:
        for m, p, b in reversed(mock_daemon.requests):
            if m == "PATCH" and p == "/v1/config" and isinstance(b, dict) and "compute" in b:
                return b
        return None

    qtbot.waitUntil(lambda: _saved_compute() is not None, timeout=3000)
    patch_body = _saved_compute()
    assert patch_body is not None
    assert patch_body["daemon"]["keep_running_on_gui_exit"] is False
    assert patch_body["compute"] == {"embed_device": "cuda:0", "ocr_device": "cuda"}
    assert "device" not in patch_body["compute"]
    # Prove saved compute specs pass real hardware.resolve_plan().
    caps = hardware.HardwareCaps(
        os="linux",
        arch="x86_64",
        cpu_cores=8,
        ram_mib=32768,
        embed_devices=(hardware.EmbedDevice("CUDA0", "cuda", "RTX 4080", 16384, 14000),),
        ort_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        llama_bin="/usr/bin/llama-server",
        llama_build=12977,
        ffmpeg_bin="/usr/bin/ffmpeg",
        ffprobe_bin="/usr/bin/ffprobe",
    )
    plan = hardware.resolve_plan(caps, **patch_body["compute"])
    assert plan.embed_device_id == "CUDA0"
    assert plan.ocr_provider == "CUDAExecutionProvider"

    # Missing-component warning banner activates when daemon reports missing binaries/models.
    snap = dict(mock_daemon.status_payload)
    snap["daemon"] = dict(snap["daemon"], missing_components=["llama-server", "embeddinggemma-2-Q8_0.gguf"])
    win.status_store.set_snapshot(snap)
    assert win.settings_view.missing_banner.isVisible() is True

    # Detaching from standalone daemon does NOT call /v1/daemon/shutdown.
    win.close()
    assert mock_daemon.shutdown_called is False


def test_quit_and_stop_daemon_calls_shutdown(
    qtbot, mock_daemon, isolated_settings: AppSettings, monkeypatch
) -> None:
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    win = MainWindow(
        secret_path=mock_daemon.secret_path,
        expected_data_dir_id=mock_daemon.data_dir_id,
        autostart=False,
        enable_multimedia=False,
        settings=isolated_settings,
    )
    qtbot.addWidget(win)
    win.show()
    win.start()
    qtbot.waitUntil(lambda: win.supervisor.state == STATE_CONNECTED, timeout=4000)

    win.quit_gui(stop_daemon=True)
    qtbot.waitUntil(lambda: mock_daemon.shutdown_called is True, timeout=3000)


def test_settings_patch_preserves_compute_device_and_omits_unchanged(
    qtbot, mock_daemon, isolated_settings: AppSettings
) -> None:
    from mediadig.gui.client import DaemonClient
    from mediadig.gui.state import StatusStore
    from mediadig.gui.widgets.settings_view import SettingsView

    mock_daemon.config_state = {
        "compute": {"device": "cuda:0", "embed_device": "auto", "ocr_device": "auto"},
        "daemon": {
            "keep_running_on_gui_exit": True,
            "auto_index_on_start": False,
            "query_embedder": "managed",
        },
    }

    client = DaemonClient()
    client.configure("127.0.0.1", mock_daemon.port, mock_daemon.token)
    store = StatusStore()
    view = SettingsView(client, store, isolated_settings)
    qtbot.addWidget(view)

    try:
        view.refresh_from_daemon()
        qtbot.waitUntil(lambda: view._loaded_compute.get("device") == "cuda:0", timeout=3000)

        # Saving an unrelated daemon setting omits compute entirely and preserves compute.device.
        view._query_emb_combo.setCurrentIndex(view._query_emb_combo.findData("disabled"))
        before_patches = sum(1 for m, p, _b in mock_daemon.requests if m == "PATCH" and p == "/v1/config")
        view._save_daemon_config()
        qtbot.waitUntil(
            lambda: sum(1 for m, p, _b in mock_daemon.requests if m == "PATCH" and p == "/v1/config")
            == before_patches + 1,
            timeout=3000,
        )
        last_patch = [b for m, p, b in mock_daemon.requests if m == "PATCH" and p == "/v1/config"][-1]
        assert last_patch == {"daemon": {"query_embedder": "disabled"}}
        assert mock_daemon.config_state["compute"]["device"] == "cuda:0"

        # Changing only ocr_device sends only compute.ocr_device without clobbering compute.device.
        qtbot.waitUntil(lambda: view._loaded_daemon.get("query_embedder") == "disabled", timeout=3000)
        view._ocr_dev_combo.setCurrentIndex(view._ocr_dev_combo.findData("cpu"))
        view._save_daemon_config()
        qtbot.waitUntil(
            lambda: sum(1 for m, p, _b in mock_daemon.requests if m == "PATCH" and p == "/v1/config")
            == before_patches + 2,
            timeout=3000,
        )
        last_patch = [b for m, p, b in mock_daemon.requests if m == "PATCH" and p == "/v1/config"][-1]
        assert last_patch == {"compute": {"ocr_device": "cpu"}}
        assert "device" not in last_patch["compute"]
        assert mock_daemon.config_state["compute"]["device"] == "cuda:0"

        # Saving again with no changes emits no PATCH.
        qtbot.waitUntil(lambda: view._loaded_compute.get("ocr_device") == "cpu", timeout=3000)
        view._save_daemon_config()
        assert view._save_status_lbl.text() == "No changes to save."
        assert (
            sum(1 for m, p, _b in mock_daemon.requests if m == "PATCH" and p == "/v1/config")
            == before_patches + 2
        )
    finally:
        client.close()


def test_quit_gui_while_hidden_in_tray_quits_qapplication(
    qtbot, mock_daemon, isolated_settings: AppSettings, monkeypatch
) -> None:
    from PySide6.QtWidgets import QApplication

    from mediadig.gui.supervisor import STATE_DISCONNECTED

    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    win = MainWindow(
        secret_path=mock_daemon.secret_path,
        expected_data_dir_id=mock_daemon.data_dir_id,
        autostart=False,
        enable_multimedia=False,
        settings=isolated_settings,
    )
    qtbot.addWidget(win)
    win.show()
    win.start()
    qtbot.waitUntil(lambda: win.supervisor.state == STATE_CONNECTED, timeout=4000)

    # Hide window as if minimized to system tray.
    win.hide()
    assert win.isVisible() is False

    quit_calls: list[bool] = []
    app = QApplication.instance()
    assert app is not None
    monkeypatch.setattr(app, "quit", lambda: quit_calls.append(True))

    win.quit_gui(stop_daemon=False)
    assert win.supervisor.state == STATE_DISCONNECTED
    assert win.tray.is_visible is False
    assert quit_calls == [True]

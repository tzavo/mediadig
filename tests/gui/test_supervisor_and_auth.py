"""Tests for DaemonSupervisor secret validation, HMAC health proof, 401 rotation, and zero token leaks."""

from __future__ import annotations

import json
import secrets
from pathlib import Path

import pytest

from mediadig import config
from mediadig.gui.client import DaemonClient
from mediadig.gui.supervisor import (
    STATE_CONNECTED,
    STATE_ERROR,
    DaemonSupervisor,
)


def test_supervisor_attach_hmac_and_zero_token_in_urls(qtbot, mock_daemon) -> None:
    client = DaemonClient()
    sup = DaemonSupervisor(
        client,
        secret_path=mock_daemon.secret_path,
        expected_data_dir_id=mock_daemon.data_dir_id,
        autostart=False,
    )
    connected_payloads: list[dict] = []
    sup.connected.connect(connected_payloads.append)
    try:
        sup.start()
        qtbot.waitUntil(lambda: sup.state == STATE_CONNECTED, timeout=4000)
        assert sup.owned_daemon is False
        assert connected_payloads and connected_payloads[0]["ok"] is True
        # Ensure bearer token never leaks into any URL query string.
        assert mock_daemon.observed_urls
        for url in mock_daemon.observed_urls:
            assert mock_daemon.token not in url
            assert "token=" not in url
    finally:
        sup.stop()


def test_client_rejects_non_loopback_host() -> None:
    client = DaemonClient()
    with pytest.raises(ValueError, match="non-loopback"):
        client.configure("192.168.1.10", 8080, "secret-token")


def test_supervisor_recovers_from_401_token_and_port_rotation(qtbot, tmp_path: Path, mock_daemon_factory) -> None:
    d1 = mock_daemon_factory(tmp_path / "run1")
    client = DaemonClient()
    sup = DaemonSupervisor(
        client,
        secret_path=d1.secret_path,
        expected_data_dir_id=d1.data_dir_id,
        autostart=False,
    )
    try:
        sup.start()
        qtbot.waitUntil(lambda: sup.state == STATE_CONNECTED, timeout=4000)
        old_token = d1.token

        # Start replacement daemon on a fresh dynamic port + rotated token writing to same secret_path.
        d2 = mock_daemon_factory(tmp_path / "run2", data_dir_id=d1.data_dir_id)
        d2.secret_path = d1.secret_path
        d2.write_secret()
        # Invalidate old server's token so next request gets 401 and triggers secret reload.
        d1.token = secrets.token_urlsafe(32)
        client.status(on_ok=lambda _d: None, on_err=lambda _s, _m: None)
        qtbot.waitUntil(
            lambda: sup.state == STATE_CONNECTED
            and sup.active_secret is not None
            and sup.active_secret.port == d2.port,
            timeout=5000,
        )
        assert sup.active_secret is not None
        assert sup.active_secret.token == d2.token
        assert sup.active_secret.token != old_token
    finally:
        sup.stop()


def test_supervisor_handles_autostart_and_already_running_race(
    qtbot, tmp_path: Path, mock_daemon_factory, monkeypatch
) -> None:
    # Start a live mock daemon whose secret file appears slightly after spawn.
    d = mock_daemon_factory(tmp_path)
    # Remove secret temporarily so initial probe sees missing file and spawns.
    d.secret_path.unlink()

    spawned_argv: list[list[str]] = []

    class FakeProc:
        def __init__(self, argv, **kwargs) -> None:
            spawned_argv.append(list(argv))
            # Simulate winning peer writing secret right as our spawned child exits EXIT_ALREADY_RUNNING.
            d.write_secret()

        def poll(self) -> int:
            return config.EXIT_ALREADY_RUNNING

    monkeypatch.setattr("mediadig.gui.supervisor.subprocess.Popen", FakeProc)
    client = DaemonClient()
    sup = DaemonSupervisor(
        client,
        secret_path=d.secret_path,
        expected_data_dir_id=d.data_dir_id,
        autostart=True,
    )
    try:
        sup.start()
        qtbot.waitUntil(lambda: sup.state == STATE_CONNECTED, timeout=4000)
        assert spawned_argv
        assert "daemon" in spawned_argv[0]
        assert "--mode" in spawned_argv[0]
        assert "gui-managed" in spawned_argv[0]
        # Lost lock race to existing daemon -> not owned by this GUI.
        assert sup.owned_daemon is False
    finally:
        sup.stop()


def test_client_unwraps_structured_error_envelope(qtbot, mock_daemon) -> None:
    client = DaemonClient()
    client.configure("127.0.0.1", mock_daemon.port, mock_daemon.token)
    errors: list[tuple[int, str]] = []
    try:
        # Unknown root_id triggers structured {"error": {"code": "invalid_root", "message": "..."}}.
        client.preview_sample_rates(
            {"global_default": 2.0, "by_ext": {}, "by_root": {"999": {"default": 1.0, "by_ext": {}}}},
            on_ok=lambda _d: None,
            on_err=lambda st, msg: errors.append((st, msg)),
        )
        qtbot.waitUntil(lambda: len(errors) == 1, timeout=3000)
        assert errors[0][0] == 400
        assert "unknown root_id: 999" in errors[0][1]
        assert "{" not in errors[0][1]
    finally:
        client.close()


def test_supervisor_rejects_incompatible_protocol(qtbot, tmp_path: Path) -> None:
    sec_path = tmp_path / "run" / "daemon.json"
    sec_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    sec_path.parent.chmod(0o700)
    sec_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "protocol_version": 99,
                "host": "127.0.0.1",
                "port": 44444,
                "token": secrets.token_urlsafe(32),
                "pid": 1,
                "instance_id": "inst1",
                "data_dir": str(tmp_path),
                "data_dir_id": "aabbccddeeff",
                "started_at": "2026-01-01T00:00:00Z",
                "started_mono_ns": 1,
                "mode": "standalone",
            }
        ),
        encoding="utf-8",
    )
    sec_path.chmod(0o600)
    client = DaemonClient()
    sup = DaemonSupervisor(
        client,
        secret_path=sec_path,
        expected_data_dir_id="aabbccddeeff",
        autostart=False,
    )
    try:
        sup.start()
        assert sup.state == STATE_ERROR
    finally:
        sup.stop()


def test_supervisor_captures_early_exit_log_and_updates_offline_ui(qtbot, tmp_path, monkeypatch):
    import subprocess
    import sys
    from PySide6.QtCore import QSettings
    from mediadig.gui.state import AppSettings, StatusStore
    from mediadig.gui.widgets.settings_view import SettingsView
    from mediadig.gui.widgets.status_bar import IndexerStatusBar

    client = DaemonClient()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    sec_path = tmp_path / "daemon.json"
    sup = DaemonSupervisor(client, data_dir=data_dir, secret_path=sec_path, autostart=True)
    store = StatusStore()
    settings = AppSettings(QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat))
    bar = IndexerStatusBar(store)
    settings_view = SettingsView(client, store, settings)
    qtbot.addWidget(bar)
    qtbot.addWidget(settings_view)
    sup.state_changed.connect(bar.set_connection_state)
    sup.state_changed.connect(settings_view.set_connection_state)

    orig_popen = subprocess.Popen

    def fake_popen(argv, **kwargs):
        return orig_popen(
            [sys.executable, "-c", "import sys; sys.stderr.write('ConfigError: bad config\\n'); sys.exit(1)"],
            **kwargs,
        )

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    try:
        sup.start()
        qtbot.waitUntil(lambda: sup.state == STATE_ERROR, timeout=5000)
        assert bar._stage_lbl.text() == "Offline"
        assert "ConfigError: bad config" in bar._stage_lbl.toolTip()
        assert bar._mode_btn.isHidden()
        assert not bar._restart_btn.isHidden()
        assert settings_view._hw_active_lbl.text() == "Active backend: offline"
        assert "ConfigError: bad config" in settings_view._missing_lbl.text()
    finally:
        sup.stop()


def test_client_transfer_timeout_invokes_on_err_and_explicit_abort_suppresses_it(
    qtbot, tmp_path: Path
) -> None:
    import os
    import socket
    import threading
    import time

    from mediadig import auth
    from mediadig.gui.supervisor import STATE_PROBING, STATE_RECONNECTING

    # Loopback TCP server that accepts connections and intentionally never replies (triggers Qt transfer timeout).
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.2)
    hang_port = int(srv.getsockname()[1])
    stop_ev = threading.Event()
    accepted: list[socket.socket] = []

    def _accept_loop() -> None:
        while not stop_ev.is_set():
            try:
                conn, _addr = srv.accept()
                accepted.append(conn)
            except TimeoutError:
                continue
            except OSError:
                break

    t = threading.Thread(target=_accept_loop, daemon=True)
    t.start()

    client = DaemonClient()
    client.configure("127.0.0.1", hang_port, "test-token")
    conn_failed: list[str] = []
    client.connection_failed.connect(conn_failed.append)

    try:
        # 1. JSON transfer timeout invokes on_err(0, "Request timed out") instead of being dropped.
        json_errs: list[tuple[int, str]] = []
        client.health(
            "nonce-timeout",
            on_ok=lambda _d: pytest.fail("hanging socket must not succeed"),
            on_err=lambda st, msg: json_errs.append((st, msg)),
            timeout_ms=150,
        )
        qtbot.waitUntil(lambda: len(json_errs) == 1, timeout=3000)
        assert json_errs == [(0, "Request timed out")]
        assert "Request timed out" in conn_failed

        # 2. Binary transfer timeout invokes on_err(0, "Request timed out").
        bin_errs: list[tuple[int, str]] = []
        client.fetch_binary(
            "/v1/files/1/thumb",
            on_ok=lambda _raw, _h: pytest.fail("hanging socket must not succeed"),
            on_err=lambda st, msg: bin_errs.append((st, msg)),
            timeout_ms=150,
        )
        qtbot.waitUntil(lambda: len(bin_errs) == 1, timeout=3000)
        assert bin_errs == [(0, "Request timed out")]

        # 3. Explicitly aborted request MUST NOT invoke on_err.
        abort_errs: list[tuple[int, str]] = []
        rep = client.health(
            "nonce-abort",
            on_ok=lambda _d: None,
            on_err=lambda st, msg: abort_errs.append((st, msg)),
            timeout_ms=5000,
        )
        assert rep is not None
        client.abort_reply(rep)
        qtbot.waitUntil(lambda: not rep.isRunning(), timeout=2000)
        qtbot.wait(50)
        assert abort_errs == []

        # 4. DaemonSupervisor does not get stuck in STATE_PROBING when /v1/health times out.
        sec_path = tmp_path / "run" / "daemon.json"
        auth.write_daemon_secret(
            sec_path,
            auth.DaemonSecret(
                schema_version=1,
                protocol_version=1,
                host="127.0.0.1",
                port=hang_port,
                token=secrets.token_urlsafe(32),
                pid=os.getpid(),
                instance_id=secrets.token_hex(8),
                data_dir=str(tmp_path),
                data_dir_id="aabbccddeeff",
                started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                started_mono_ns=time.monotonic_ns(),
                mode="standalone",
            ),
        )
        sup_client = DaemonClient()
        sup = DaemonSupervisor(
            sup_client,
            secret_path=sec_path,
            expected_data_dir_id="aabbccddeeff",
            autostart=False,
        )
        try:
            sup.start()
            assert sup.state == STATE_PROBING
            qtbot.waitUntil(lambda: sup.state == STATE_RECONNECTING, timeout=4000)
        finally:
            sup.stop()
    finally:
        client.close()
        stop_ev.set()
        srv.close()
        for c in accepted:
            try:
                c.close()
            except OSError:
                pass
        t.join(timeout=2.0)

"""Daemon discovery, HMAC health verification, auto-launch, and reconnect state machine."""

from __future__ import annotations

import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QFileSystemWatcher, QObject, QTimer, Signal

from mediadig import auth, config, platform_proc
from mediadig.gui.client import DaemonClient
from mediadig.gui.sse import SseClient

STATE_DISCONNECTED = "disconnected"
STATE_PROBING = "probing"
STATE_LAUNCHING = "launching"
STATE_CONNECTED = "connected"
STATE_RECONNECTING = "reconnecting"
STATE_ERROR = "error"

SUPPORTED_PROTOCOL_VERSION = 1
LAUNCH_TIMEOUT_S = 15.0
LAUNCH_POLL_MS = 200
BACKOFF_SCHEDULE_MS = (500, 1000, 2000, 4000, 5000)


class DaemonSupervisor(QObject):
    """Manages secret-file watching, authenticated attach, detached auto-spawn, and reconnect."""

    state_changed = Signal(str, str)  # (state, human_detail)
    connected = Signal(dict)  # verified /v1/health payload
    event_received = Signal(str, dict, str)  # forwarded SSE event
    reconnect_failed = Signal(int)  # consecutive retry count

    def __init__(
        self,
        client: DaemonClient,
        *,
        data_dir: Path | None = None,
        secret_path: Path | None = None,
        expected_data_dir_id: str | None = None,
        autostart: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._client = client
        self._data_dir = data_dir
        paths = config.resolve_paths(data_dir=data_dir)
        self._secret_path = secret_path or paths.secret_file
        self._daemon_log_path = paths.log_paths["daemon"]
        self._launch_log_offset = 0
        self._expected_data_dir_id = (
            expected_data_dir_id if expected_data_dir_id is not None else paths.data_dir_id
        )
        self._autostart = autostart
        self._state = STATE_DISCONNECTED
        self._owned_daemon = False
        self._active_secret: auth.DaemonSecret | None = None
        self._spawned_proc: subprocess.Popen | None = None
        self._launch_deadline = 0.0
        self._retry_count = 0
        self._probe_in_flight = False
        self._stopped = False

        self._sse = SseClient(self._client, self)
        self._sse.event_received.connect(self._on_sse_event)
        self._sse.auth_failed.connect(self._on_auth_failed)
        self._sse.disconnected.connect(self._on_sse_disconnected)

        self._client.auth_failed.connect(self._on_auth_failed)

        self._watcher = QFileSystemWatcher(self)
        self._watcher.directoryChanged.connect(self._on_secret_dir_changed)
        self._watcher.fileChanged.connect(self._on_secret_dir_changed)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(LAUNCH_POLL_MS)
        self._poll_timer.timeout.connect(self._on_launch_poll)

        self._retry_timer = QTimer(self)
        self._retry_timer.setSingleShot(True)
        self._retry_timer.timeout.connect(self._probe_from_secret)

    @property
    def state(self) -> str:
        return self._state

    @property
    def owned_daemon(self) -> bool:
        return self._owned_daemon

    @property
    def secret_path(self) -> Path:
        return self._secret_path

    @property
    def active_secret(self) -> auth.DaemonSecret | None:
        return self._active_secret

    def _set_state(self, new_state: str, detail: str = "") -> None:
        self._state = new_state
        self.state_changed.emit(new_state, detail)

    def start(self) -> None:
        self._stopped = False
        self._retry_count = 0
        self._watch_secret_parent()
        self._set_state(STATE_PROBING, "Connecting to mediadig daemon...")
        self._probe_from_secret(allow_autostart=self._autostart)

    def stop(self) -> None:
        self._stopped = True
        self._poll_timer.stop()
        self._retry_timer.stop()
        self._sse.stop()
        self._client.close()
        self._set_state(STATE_DISCONNECTED, "Disconnected")

    def restart_daemon(self) -> None:
        """Force a fresh probe or auto-launch from the UI reconnect button."""
        self._retry_count = 0
        self._retry_timer.stop()
        self._sse.stop()
        self._set_state(STATE_PROBING, "Reconnecting to daemon...")
        self._probe_from_secret(allow_autostart=True)

    def _watch_secret_parent(self) -> None:
        parent_dir = str(self._secret_path.parent)
        if self._secret_path.parent.is_dir() and parent_dir not in self._watcher.directories():
            self._watcher.addPath(parent_dir)
        s_path = str(self._secret_path)
        if self._secret_path.exists() and s_path not in self._watcher.files():
            self._watcher.addPath(s_path)

    def _on_secret_dir_changed(self, _path: str) -> None:
        if self._stopped:
            return
        self._watch_secret_parent()
        if self._state in (STATE_LAUNCHING, STATE_RECONNECTING, STATE_ERROR) and not self._probe_in_flight:
            self._probe_from_secret(allow_autostart=False)

    def _read_secret_safe(self) -> auth.DaemonSecret | None:
        try:
            return auth.read_daemon_secret(self._secret_path)
        except (OSError, ValueError):
            return None

    def _probe_from_secret(self, allow_autostart: bool = False) -> None:
        if self._stopped or self._probe_in_flight:
            return
        secret = self._read_secret_safe()
        if secret is None:
            if allow_autostart:
                self._launch_daemon()
            elif self._state == STATE_LAUNCHING:
                return
            else:
                self._schedule_retry("Daemon secret file not found")
            return

        if secret.protocol_version != SUPPORTED_PROTOCOL_VERSION:
            self._set_state(
                STATE_ERROR,
                f"Incompatible daemon protocol v{secret.protocol_version} (expected v{SUPPORTED_PROTOCOL_VERSION})",
            )
            return

        if self._expected_data_dir_id and secret.data_dir_id and secret.data_dir_id != self._expected_data_dir_id:
            if allow_autostart:
                self._launch_daemon()
            else:
                self._schedule_retry("Secret data_dir_id mismatch")
            return

        if secret.pid > 0 and not platform_proc.is_pid_alive(secret.pid):
            if allow_autostart:
                self._launch_daemon()
            elif self._state != STATE_LAUNCHING:
                self._schedule_retry("Stale daemon secret (process not running)")
            return

        try:
            self._client.configure(secret.host, secret.port, secret.token)
        except ValueError as exc:
            self._set_state(STATE_ERROR, str(exc))
            return

        self._probe_in_flight = True
        nonce = secrets.token_urlsafe(16)

        def _on_ok(payload: dict[str, Any]) -> None:
            self._probe_in_flight = False
            if self._stopped:
                return
            if not self._verify_health(secret, nonce, payload):
                if allow_autostart:
                    self._launch_daemon()
                else:
                    self._schedule_retry("Daemon identity verification failed")
                return
            self._poll_timer.stop()
            self._retry_timer.stop()
            self._retry_count = 0
            if self._spawned_proc is not None:
                rc = self._spawned_proc.poll()
                spawned_pid = getattr(self._spawned_proc, "pid", None)
                if rc == config.EXIT_ALREADY_RUNNING or (
                    isinstance(spawned_pid, int) and secret.pid != spawned_pid
                ):
                    self._owned_daemon = False
            if secret.mode == "standalone":
                self._owned_daemon = False
            self._active_secret = secret
            self._set_state(STATE_CONNECTED, f"Connected (pid {secret.pid})")
            self._sse.start(reset_cursor=True)
            self.connected.emit(payload)

        def _on_err(status: int, message: str) -> None:
            self._probe_in_flight = False
            if self._stopped:
                return
            if status == 401:
                # Re-read once immediately in case the daemon rotated its token.
                fresh = self._read_secret_safe()
                if fresh is not None and (fresh.token != secret.token or fresh.port != secret.port):
                    self._probe_from_secret(allow_autostart=allow_autostart)
                    return
            if allow_autostart:
                self._launch_daemon()
            elif self._state == STATE_LAUNCHING:
                return
            else:
                self._schedule_retry(message or f"Health probe failed (HTTP {status})")

        self._client.health(nonce, _on_ok, _on_err, timeout_ms=1500)

    def _verify_health(self, secret: auth.DaemonSecret, nonce: str, payload: dict[str, Any]) -> bool:
        if not payload.get("ok"):
            return False
        if int(payload.get("protocol_version", -1)) != SUPPORTED_PROTOCOL_VERSION:
            return False
        if payload.get("instance_id") != secret.instance_id:
            return False
        if self._expected_data_dir_id and payload.get("data_dir_id") not in (None, self._expected_data_dir_id):
            return False
        proof = str(payload.get("proof") or "")
        return auth.verify_health_proof(
            secret.token,
            nonce,
            secret.instance_id,
            secret.pid,
            secret.port,
            proof,
        )

    def _launch_daemon(self) -> None:
        if self._stopped:
            return
        self._set_state(STATE_LAUNCHING, "Starting mediadig daemon...")
        self._owned_daemon = True
        argv = [sys.executable, "-m", "mediadig", "daemon", "--mode", "gui-managed"]
        if self._data_dir is not None:
            argv += ["--data-dir", str(self._data_dir)]
        log_fp = None
        self._launch_log_offset = 0
        try:
            self._daemon_log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fp = self._daemon_log_path.open("ab")
            self._launch_log_offset = log_fp.tell()
        except OSError:
            log_fp = None
        try:
            out_stream = log_fp if log_fp is not None else subprocess.DEVNULL
            self._spawned_proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=out_stream,
                stderr=out_stream,
                **platform_proc.detach_popen_kwargs(),
            )
        except OSError as exc:
            self._owned_daemon = False
            self._set_state(STATE_ERROR, f"Failed to launch daemon: {exc}")
            return
        finally:
            if log_fp is not None:
                log_fp.close()
        self._watch_secret_parent()
        self._launch_deadline = time.monotonic() + LAUNCH_TIMEOUT_S
        self._poll_timer.start()

    def _read_launch_error_tail(self) -> str:
        try:
            with self._daemon_log_path.open("rb") as f:
                if self._launch_log_offset > 0:
                    f.seek(self._launch_log_offset)
                raw = f.read(8192)
        except OSError:
            return ""
        text = raw.decode("utf-8", errors="replace")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return ""
        tail = lines[-1]
        return tail[:220] + ("..." if len(tail) > 220 else "")

    def _on_launch_poll(self) -> None:
        if self._stopped:
            self._poll_timer.stop()
            return
        proc = self._spawned_proc
        if proc is not None:
            rc = proc.poll()
            if rc is not None:
                self._spawned_proc = None
                if rc == config.EXIT_ALREADY_RUNNING:
                    # Another instance won the lock; attach cleanly as non-owner.
                    self._owned_daemon = False
                elif rc != 0:
                    self._poll_timer.stop()
                    self._owned_daemon = False
                    tail = self._read_launch_error_tail()
                    msg = f"Daemon exited early (code {rc}): {tail}" if tail else f"Daemon exited early with code {rc}"
                    self._set_state(STATE_ERROR, msg)
                    return
        if time.monotonic() > self._launch_deadline:
            self._poll_timer.stop()
            self._set_state(STATE_ERROR, "Timed out waiting for mediadig daemon")
            return
        self._watch_secret_parent()
        if not self._probe_in_flight:
            self._probe_from_secret(allow_autostart=False)

    def _on_auth_failed(self) -> None:
        if self._stopped or self._state == STATE_LAUNCHING:
            return
        self._sse.stop()
        self._set_state(STATE_RECONNECTING, "Daemon credentials rotated, reconnecting...")
        self._probe_from_secret(allow_autostart=False)

    def _on_sse_disconnected(self, reason: str) -> None:
        if self._stopped or self._state == STATE_LAUNCHING:
            return
        self._schedule_retry(reason)

    def _on_sse_event(self, event_name: str, payload: dict[str, Any], event_id: str) -> None:
        self.event_received.emit(event_name, payload, event_id)
        if event_name == "daemon.stopping":
            self._sse.stop()
            self._schedule_retry("Daemon is stopping")

    def _schedule_retry(self, reason: str) -> None:
        if self._stopped:
            return
        self._retry_count += 1
        idx = min(self._retry_count - 1, len(BACKOFF_SCHEDULE_MS) - 1)
        delay_ms = BACKOFF_SCHEDULE_MS[idx]
        self._set_state(STATE_RECONNECTING, f"Reconnecting ({reason})...")
        self.reconnect_failed.emit(self._retry_count)
        self._retry_timer.start(delay_ms)

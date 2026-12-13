"""Thin loopback HTTP/1.1 client for mediadig CLI and tests (no proxy, HMAC health proof, auto-spawn)."""

from __future__ import annotations

import http.client
import json
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from mediadig import auth, config, platform_proc


class DaemonClientError(RuntimeError):
    """Error communicating with or receiving an error response from the daemon."""

    def __init__(self, message: str, status: int = 0, code: str = "connection_error"):
        super().__init__(message)
        self.status = status
        self.code = code


class DaemonUnreachableError(DaemonClientError):
    """The daemon is not running or did not pass authenticated health verification."""


class DaemonClient:
    """Loopback HTTP/1.1 client with verified secret discovery, HMAC health check, and token rotation retry."""

    def __init__(
        self,
        data_dir: Path | str | None = None,
        *,
        secret_file: Path | None = None,
        expected_data_dir_id: str | None = None,
        timeout: float = 10.0,
    ):
        self.data_dir = Path(data_dir) if data_dir is not None else None
        paths = config.resolve_paths(data_dir=data_dir)
        self.secret_file = secret_file or paths.secret_file
        self.expected_data_dir_id = (
            expected_data_dir_id if expected_data_dir_id is not None else paths.data_dir_id
        )
        self.timeout = timeout
        self._secret: auth.DaemonSecret | None = None

    @property
    def secret(self) -> auth.DaemonSecret | None:
        return self._secret

    def _load_secret(self) -> auth.DaemonSecret:
        try:
            sec = auth.read_daemon_secret(self.secret_file)
        except auth.SecretFileError as exc:
            raise DaemonUnreachableError(f"daemon not reachable ({exc})") from exc
        if self.expected_data_dir_id and sec.data_dir_id != self.expected_data_dir_id:
            raise DaemonUnreachableError(
                f"secret data_dir_id mismatch ({sec.data_dir_id} != {self.expected_data_dir_id})"
            )
        if sec.protocol_version != auth.PROTOCOL_VERSION:
            raise DaemonClientError(
                f"incompatible daemon protocol v{sec.protocol_version} (expected v{auth.PROTOCOL_VERSION})",
                code="protocol_mismatch",
            )
        self._secret = sec
        return sec

    def _raw_request(
        self,
        sec: auth.DaemonSecret,
        method: str,
        path: str,
        body: bytes | None = None,
        *,
        extra_headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        # http.client.HTTPConnection connects directly to 127.0.0.1 without consulting OS HTTP proxies.
        conn = http.client.HTTPConnection(sec.host, sec.port, timeout=timeout or self.timeout)
        try:
            headers: dict[str, str] = {
                "Host": f"{sec.host}:{sec.port}",
                "Authorization": f"Bearer {sec.token}",
                "Accept": "application/json",
            }
            if body is not None:
                headers["Content-Type"] = "application/json; charset=utf-8"
            if extra_headers:
                headers.update(extra_headers)
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, raw
        except (OSError, http.client.HTTPException) as exc:
            raise DaemonUnreachableError(f"daemon unreachable at {sec.host}:{sec.port}: {exc}") from exc
        finally:
            conn.close()

    def verify_health(self, sec: auth.DaemonSecret | None = None, timeout: float = 1.5) -> dict[str, Any]:
        target = sec or self._load_secret()
        if not platform_proc.is_pid_alive(target.pid):
            raise DaemonUnreachableError(f"stale daemon secret (pid {target.pid} is not alive)")
        nonce = secrets.token_urlsafe(16)
        status, _hdrs, raw = self._raw_request(
            target,
            "GET",
            "/v1/health",
            extra_headers={"X-Mediadig-Nonce": nonce},
            timeout=timeout,
        )
        if status != 200:
            raise DaemonUnreachableError(f"health check failed (HTTP {status})", status=status)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise DaemonUnreachableError(f"invalid health JSON: {exc}") from exc
        if not isinstance(data, dict) or not data.get("ok"):
            raise DaemonUnreachableError("daemon reported not ok")
        if data.get("instance_id") != target.instance_id:
            raise DaemonUnreachableError("daemon instance_id mismatch")
        if self.expected_data_dir_id and data.get("data_dir_id") != self.expected_data_dir_id:
            raise DaemonUnreachableError("daemon data_dir_id mismatch")
        if int(data.get("protocol_version", -1)) != auth.PROTOCOL_VERSION:
            raise DaemonUnreachableError("daemon protocol version mismatch")
        proof = str(data.get("proof") or "")
        if not auth.verify_health_proof(
            target.token, nonce, target.instance_id, target.pid, target.port, proof
        ):
            raise DaemonUnreachableError("daemon HMAC health proof verification failed")
        self._secret = target
        return data

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        sec = self._secret or self._load_secret()
        for attempt in range(2):
            try:
                status, _hdrs, raw = self._raw_request(sec, method, path, body=body, timeout=timeout)
            except DaemonUnreachableError:
                if attempt == 0:
                    fresh = self._load_secret()
                    if fresh.port != sec.port or fresh.token != sec.token:
                        sec = fresh
                        continue
                raise
            if status == 401 and attempt == 0:
                fresh = self._load_secret()
                if fresh.token != sec.token or fresh.port != sec.port:
                    sec = fresh
                    continue
            try:
                data = json.loads(raw.decode("utf-8")) if raw else {}
            except (UnicodeDecodeError, ValueError) as exc:
                raise DaemonClientError(f"invalid JSON from daemon: {exc}", status=status) from exc
            if 200 <= status < 300:
                return data if isinstance(data, dict) else {"data": data}
            err_obj = data.get("error") if isinstance(data, dict) else None
            if isinstance(err_obj, dict):
                raise DaemonClientError(
                    str(err_obj.get("message") or f"HTTP {status}"),
                    status=status,
                    code=str(err_obj.get("code") or "error"),
                )
            raise DaemonClientError(str(err_obj or f"HTTP {status}"), status=status)
        raise AssertionError("unreachable")

    def ensure_running(
        self,
        *,
        mode: str = "standalone",
        timeout: float = 10.0,
        extra_args: list[str] | None = None,
    ) -> dict[str, Any]:
        """Verify a live daemon or spawn one detached and wait for verified /v1/health."""
        try:
            return self.verify_health(timeout=1.5)
        except DaemonUnreachableError:
            pass

        argv = [sys.executable, "-m", "mediadig", "daemon", "--mode", mode]
        if self.data_dir is not None:
            argv += ["--data-dir", str(self.data_dir)]
        if extra_args:
            argv.extend(extra_args)

        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **platform_proc.detach_popen_kwargs(),
        )

        deadline = time.monotonic() + timeout
        delay = 0.05
        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None and rc not in (0, config.EXIT_ALREADY_RUNNING):
                raise DaemonUnreachableError(f"daemon failed to start (exit code {rc})")
            try:
                sec = self._load_secret()
                return self.verify_health(sec, timeout=1.5)
            except DaemonUnreachableError:
                pass
            time.sleep(delay)
            delay = min(0.5, delay * 1.5)
        raise DaemonUnreachableError(f"timed out waiting for daemon after {timeout:.1f}s")

    # --- High-level API helpers --------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self.verify_health()

    def status(self) -> dict[str, Any]:
        return self.request_json("GET", "/v1/status")

    def shutdown(self) -> dict[str, Any]:
        return self.request_json("POST", "/v1/daemon/shutdown", {})

    def search(
        self,
        q: str,
        *,
        n: int = 10,
        min_score: float = 0.0,
        kinds: list[str] | None = None,
        root_id: int | None = None,
        match: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"q": q, "n": n, "min": min_score}
        if kinds:
            params["kinds"] = ",".join(kinds)
        if root_id is not None:
            params["root_id"] = root_id
        if match and match != "all":
            params["match"] = match
        return self.request_json("GET", "/v1/search?" + urlencode(params))

    def list_roots(self) -> dict[str, Any]:
        return self.request_json("GET", "/v1/roots")

    def add_root(self, path: str, *, enabled: bool = True) -> dict[str, Any]:
        return self.request_json("POST", "/v1/roots", {"path": path, "enabled": enabled})

    def remove_root(self, root_id: int, *, purge: bool = True) -> dict[str, Any]:
        q = urlencode({"purge": "true" if purge else "false"})
        return self.request_json("DELETE", f"/v1/roots/{root_id}?{q}")

    def reindex_root(self, root_id: int) -> dict[str, Any]:
        return self.request_json("POST", f"/v1/roots/{root_id}/reindex", {})

    def get_config(self) -> dict[str, Any]:
        return self.request_json("GET", "/v1/config")

    def patch_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("PATCH", "/v1/config", payload)

    def get_sample_rates(self) -> dict[str, Any]:
        return self.request_json("GET", "/v1/config/sample-rates")

    def preview_sample_rates(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/v1/config/sample-rates/preview", payload)

    def put_sample_rates(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("PUT", "/v1/config/sample-rates", payload)

    def scan(self, *, force: bool = False, resume: bool = False) -> dict[str, Any]:
        return self.request_json("POST", "/v1/indexer/scan", {"force": force, "resume": resume})

    def pause(self) -> dict[str, Any]:
        return self.request_json("POST", "/v1/indexer/pause", {})

    def resume(self) -> dict[str, Any]:
        return self.request_json("POST", "/v1/indexer/resume", {})

    def retry(self, *, all_errors: bool = True, file_ids: list[int] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"file_ids": file_ids} if file_ids else {"all_errors": all_errors}
        return self.request_json("POST", "/v1/indexer/retry", body)

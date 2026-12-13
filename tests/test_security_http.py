"""Security tests for loopback HTTP/1.1 daemon: bearer auth, DNS rebinding, CSRF, body limits, and Noctalia script."""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from mediadig import auth, client as md_client, config, db, extract, indexer, server


def _start_test_daemon(tmp_path: Path, monkeypatch) -> tuple[config.Config, auth.DaemonSecret, threading.Thread]:
    rt = tmp_path / "rt"
    rt.mkdir()
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))
    data_dir = tmp_path / "data"
    root = tmp_path / "root"
    root.mkdir()
    cfg = config.Config(
        paths=config.resolve_paths(data_dir=data_dir),
        roots=[root],
        daemon=config.DaemonConfig(query_embedder="disabled"),
    )
    t = threading.Thread(target=server.serve, kwargs={"cfg": cfg, "start_indexer": False}, daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if cfg.secret_file.exists():
            try:
                sec = auth.read_daemon_secret(cfg.secret_file)
                return cfg, sec, t
            except auth.SecretFileError:
                pass
        time.sleep(0.05)
    raise AssertionError("daemon did not publish secret file in time")


def _stop_test_daemon(sec: auth.DaemonSecret, thread: threading.Thread) -> None:
    conn = http.client.HTTPConnection(sec.host, sec.port, timeout=3.0)
    try:
        conn.request(
            "POST",
            "/v1/daemon/shutdown",
            body=b"{}",
            headers={
                "Host": f"{sec.host}:{sec.port}",
                "Authorization": f"Bearer {sec.token}",
                "Content-Type": "application/json",
            },
        )
        conn.getresponse().read()
    finally:
        conn.close()
    thread.join(timeout=5.0)
    assert not thread.is_alive()


def _raw_http(port: int, method: str, path: str, headers: dict[str, str], body: bytes = b"") -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        for k, v in headers.items():
            conn.putheader(k, v)
        if body or method in ("POST", "PUT", "PATCH"):
            conn.putheader("Content-Length", str(len(body)))
        try:
            conn.endheaders(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def test_http_security_middleware_and_headers(tmp_path: Path, monkeypatch) -> None:
    cfg, sec, thread = _start_test_daemon(tmp_path, monkeypatch)
    try:
        good_host = f"127.0.0.1:{sec.port}"
        good_auth = f"Bearer {sec.token}"

        # 1. Missing Host -> 400
        st, _, _ = _raw_http(sec.port, "GET", "/v1/health", {"Authorization": good_auth})
        assert st == 400

        # 2. DNS rebinding / bad Host -> 403
        for bad_host in (f"evil.example:{sec.port}", f"localhost:{sec.port}", f"127.0.0.1:{sec.port + 1}"):
            st, _, raw = _raw_http(sec.port, "GET", "/v1/health", {"Host": bad_host, "Authorization": good_auth})
            assert st == 403
            assert json.loads(raw)["error"]["code"] == "invalid_host"

        # 3. Browser CSRF headers & OPTIONS preflight -> 403, no CORS allow headers
        for bad_hdrs in (
            {"Host": good_host, "Authorization": good_auth, "Origin": "http://evil.example"},
            {"Host": good_host, "Authorization": good_auth, "Origin": "null"},
            {"Host": good_host, "Authorization": good_auth, "Sec-Fetch-Site": "cross-site"},
            {"Host": good_host, "Authorization": good_auth, "Sec-Fetch-Mode": "cors"},
        ):
            st, hdrs, _ = _raw_http(sec.port, "GET", "/v1/health", bad_hdrs)
            assert st == 403
            assert "access-control-allow-origin" not in hdrs

        st, hdrs, _ = _raw_http(sec.port, "OPTIONS", "/v1/search", {"Host": good_host, "Origin": "http://evil.example"})
        assert st == 403
        assert "access-control-allow-origin" not in hdrs

        # 4. Missing or bad Bearer -> 401 + WWW-Authenticate
        st, hdrs, _ = _raw_http(sec.port, "GET", "/v1/health", {"Host": good_host})
        assert st == 401
        assert "Bearer" in hdrs.get("www-authenticate", "")

        st, _, _ = _raw_http(sec.port, "GET", "/v1/status", {"Host": good_host, "Authorization": "Bearer wrong"})
        assert st == 401

        # 5. Token in query string explicitly rejected even with valid Authorization header
        st, _, raw = _raw_http(
            sec.port, "GET", f"/v1/events?token={sec.token}", {"Host": good_host, "Authorization": good_auth}
        )
        assert st == 401
        assert json.loads(raw)["error"]["code"] == "token_in_query_forbidden"

        # 6. Oversized body (> 1 MiB) -> 413
        big_body = b"x" * (server.MAX_REQUEST_BODY + 1)
        st, _, raw = _raw_http(
            sec.port,
            "POST",
            "/v1/roots",
            {"Host": good_host, "Authorization": good_auth, "Content-Type": "application/json"},
            body=big_body,
        )
        assert st == 413
        assert json.loads(raw)["error"]["code"] == "payload_too_large"

        # 7. Valid request carries defensive response headers
        st, hdrs, _ = _raw_http(sec.port, "GET", "/v1/health", {"Host": good_host, "Authorization": good_auth})
        assert st == 200
        assert hdrs.get("x-content-type-options") == "nosniff"
        assert hdrs.get("content-security-policy") == "default-src 'none'"
        assert hdrs.get("referrer-policy") == "no-referrer"
        assert hdrs.get("cache-control") == "no-store"

        # 8. Out-of-root / missing file_id rejected on /thumb and /frame
        st, _, _ = _raw_http(sec.port, "GET", "/v1/files/99999/thumb", {"Host": good_host, "Authorization": good_auth})
        assert st == 404
        st, _, _ = _raw_http(sec.port, "GET", "/v1/files/99999/frame?t=1", {"Host": good_host, "Authorization": good_auth})
        assert st == 404
    finally:
        _stop_test_daemon(sec, thread)


def test_health_hmac_rejects_spoofed_server_on_recycled_port(tmp_path: Path, monkeypatch) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))

    # Fake rogue process claiming ok=true without knowing the bearer token
    class SpoofHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            body = json.dumps({
                "ok": True,
                "protocol_version": 1,
                "instance_id": "fake-id",
                "data_dir_id": "fake",
                "proof": "0" * 64,
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SpoofHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        paths = config.resolve_paths(data_dir=tmp_path / "data")
        sec = auth.DaemonSecret.create(port=port, data_dir=paths.data_dir, data_dir_id=paths.data_dir_id)
        auth.write_daemon_secret(paths.secret_file, sec)

        c = md_client.DaemonClient(data_dir=paths.data_dir)
        with pytest.raises(md_client.DaemonUnreachableError):
            c.verify_health(timeout=1.5)
    finally:
        srv.shutdown()
        srv.server_close()


def test_noctalia_shared_luau_has_no_legacy_unix_socket_or_jq_and_uses_curl_stdin() -> None:
    luau = (Path(__file__).resolve().parents[1] / "mediadig" / "shared.luau").read_text(encoding="utf-8")
    assert "--unix-socket" not in luau
    assert "search.sock" not in luau
    assert "jq" not in luau
    assert "--noproxy '*'" in luau
    assert "-K -" in luau
    assert "daemon.json" in luau
    assert "/v1/search" in luau
    # Verify Authorization token is piped via stdin, never passed as curl -H argument
    assert "-H " not in luau

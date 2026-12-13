"""Shared mock loopback daemon fixture and helpers for headless pytest-qt GUI tests."""

from __future__ import annotations

import io
import json
import os
import queue
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from PIL import Image, ImageDraw
from PySide6.QtCore import QSettings

from mediadig import auth, config, sampling
from mediadig.gui.state import AppSettings
from mediadig.gui.theme import apply_theme


def make_test_png(color: tuple[int, int, int], size: tuple[int, int] = (320, 200), label: str = "") -> bytes:
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    w, h = size
    draw.rectangle([8, 8, w - 9, h - 9], outline=(255, 255, 255), width=2)
    draw.ellipse([w // 4, h // 4, (3 * w) // 4, (3 * h) // 4], fill=(min(255, color[0] + 45), min(255, color[1] + 45), min(255, color[2] + 45)))
    if label:
        draw.text((18, 18), label, fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class MockDaemon:
    """Real loopback HTTP/1.1 + SSE server enforcing Bearer auth and HMAC health proof."""

    def __init__(self, tmp_path: Path, data_dir_id: str = "aabbccddeeff") -> None:
        self.tmp_path = tmp_path
        self.data_dir = tmp_path / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.secret_path = tmp_path / "run" / "daemon.json"
        self.data_dir_id = data_dir_id
        self.token = secrets.token_urlsafe(32)
        self.instance_id = secrets.token_hex(8)
        self.pid = os.getpid()
        self.protocol_version = 1

        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []
        self.observed_urls: list[str] = []
        self.shutdown_called = False
        self.semantic_available = True
        self.search_delay_s = 0.0
        self.sse_queues: list[queue.Queue[tuple[str, dict[str, Any]] | None]] = []
        self._sse_lock = threading.Lock()
        self._event_id = 0

        self.config_state: dict[str, Any] = {
            "compute": {"device": "auto", "embed_device": "auto", "ocr_device": "auto"},
            "daemon": {"keep_running_on_gui_exit": True, "query_embedder": "managed"},
        }
        self.sample_rates: dict[str, Any] = {
            "global_default": 2.0,
            "by_ext": {".gif": 0.75},
            "by_root": {},
        }
        self.sample_rate_bounds: dict[str, Any] = sampling.sample_rate_bounds_dict()
        self.roots: list[dict[str, Any]] = [
            {
                "id": 1,
                "path": "/home/user/Memes",
                "exists": True,
                "enabled": True,
                "discovered": 840,
                "indexed": 835,
                "pending": 2,
                "errors": 1,
                "skipped": 2,
                "status": "watching",
                "last_indexed_at": int(time.time()) - 120,
            },
            {
                "id": 2,
                "path": "/home/user/Videos",
                "exists": True,
                "enabled": True,
                "discovered": 310,
                "indexed": 300,
                "pending": 6,
                "errors": 2,
                "skipped": 2,
                "status": "indexing",
                "last_indexed_at": int(time.time()) - 30,
            },
        ]
        self.status_payload: dict[str, Any] = {
            "daemon": {
                "semantic_available": True,
                "multimodal_query_available": False,
                "compute": {
                    "requested": {"device": "auto", "embed_device": "auto", "ocr_device": "auto"},
                    "active_embed": {
                        "backend": "cuda",
                        "device_id": "CUDA0",
                        "ngl": 99,
                        "flash_attn": "on",
                        "mmproj_offload": True,
                    },
                    "active_ocr": {
                        "provider": "CUDAExecutionProvider",
                        "device_id": 0,
                        "rec_batch_num": 16,
                    },
                    "available_embed_devices": [
                        {"id": "CUDA0", "backend": "cuda", "name": "RTX 4080", "total_mib": 16384, "free_mib": 14000}
                    ],
                    "available_ocr_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                    "warnings": [],
                },
                "log_paths": {
                    "daemon": str(self.tmp_path / "daemon.log"),
                    "indexer": str(self.tmp_path / "indexer.log"),
                    "index_embed": str(self.tmp_path / "index-embed.log"),
                    "query_embed": str(self.tmp_path / "query-embed.log"),
                },
            },
            "indexer": {
                "state": "idle",
                "paused": False,
                "totals": {
                    "discovered": 1150,
                    "indexed": 1135,
                    "pending": 8,
                    "deferred": 0,
                    "errors": 3,
                    "skipped": 4,
                    "segments": 9420,
                },
                "current_run": None,
            },
            "roots": self.roots,
        }
        self.search_results: list[dict[str, Any]] = [
            {
                "file_id": 101,
                "segment_id": 501,
                "root_id": 2,
                "path": "/home/user/Videos/cat_jump.mp4",
                "name": "cat_jump.mp4",
                "kind": "video",
                "score": 4.812,
                "match": "both",
                "snippet": "cat leaps onto kitchen counter and knocks mug",
                "t": 14.0,
                "page": None,
                "effective_sample_rate": 2.0,
            },
            {
                "file_id": 102,
                "segment_id": 502,
                "root_id": 1,
                "path": "/home/user/Memes/cat_desk.png",
                "name": "cat_desk.png",
                "kind": "image",
                "score": 3.64,
                "match": "words",
                "snippet": "why is the cat sitting on the keyboard again",
                "t": None,
                "page": None,
            },
            {
                "file_id": 103,
                "segment_id": 503,
                "root_id": 1,
                "path": "/home/user/Memes/pet_notes.pdf",
                "name": "pet_notes.pdf",
                "kind": "pdf",
                "score": 2.915,
                "match": "meaning",
                "snippet": "Veterinary vaccination schedule and feeding notes",
                "t": None,
                "page": 3,
            },
        ]
        self.issue_files: list[dict[str, Any]] = [
            {
                "id": 901,
                "path": "/home/user/Videos/corrupt_clip.mkv",
                "kind": "video",
                "status": "error",
                "error": "ffmpeg exit 1: invalid moov atom",
                "root_id": 2,
            },
            {
                "id": 902,
                "path": "/home/user/Videos/podcast_full.mp4",
                "kind": "video",
                "status": "skipped",
                "error": "longer than 10 min (42 min)",
                "root_id": 2,
            },
        ]
        self.logs: dict[str, list[str]] = {
            "daemon": ["14:00:01 daemon started on 127.0.0.1", "14:00:02 state loaded: files=1135"],
            "indexer": ["14:00:05 walked=1150 queued=8"],
        }
        self.png_by_file: dict[int, bytes] = {
            101: make_test_png((42, 82, 138), label="VIDEO 00:14"),
            102: make_test_png((52, 122, 86), label="IMAGE"),
            103: make_test_png((112, 72, 138), label="PDF p.3"),
        }
        self.default_png = make_test_png((70, 80, 95), label="MEDIA")

        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> None:
        daemon = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def _send_bytes(self, code: int, raw: bytes, content_type: str = "image/png") -> None:
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def _check_auth(self) -> bool:
                daemon.observed_urls.append(self.path)
                hdr = self.headers.get("Authorization")
                if not auth.verify_bearer(hdr, daemon.token):
                    self._send_json(401, {"error": "unauthorized"})
                    return False
                return True

            def _read_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0:
                    return {}
                return json.loads(self.rfile.read(length).decode("utf-8"))

            def do_GET(self) -> None:
                if not self._check_auth():
                    return
                url = urlsplit(self.path)
                qs = parse_qs(url.query)
                daemon.requests.append(("GET", self.path, None))

                if url.path == "/v1/health":
                    nonce = self.headers.get("X-Mediadig-Nonce") or ""
                    proof = auth.compute_health_proof(
                        daemon.token, nonce, daemon.instance_id, daemon.pid, daemon.port
                    )
                    return self._send_json(
                        200,
                        {
                            "ok": True,
                            "protocol_version": daemon.protocol_version,
                            "pid": daemon.pid,
                            "instance_id": daemon.instance_id,
                            "data_dir_id": daemon.data_dir_id,
                            "uptime_s": 12.5,
                            "semantic_available": daemon.semantic_available,
                            "multimodal_query_available": False,
                            "proof": proof,
                        },
                    )

                if url.path == "/v1/status":
                    payload = dict(daemon.status_payload)
                    payload["daemon"] = dict(payload["daemon"], semantic_available=daemon.semantic_available)
                    payload["roots"] = list(daemon.roots)
                    return self._send_json(200, payload)

                if url.path == "/v1/config":
                    return self._send_json(200, daemon.config_state)

                if url.path == "/v1/config/sample-rates":
                    return self._send_json(
                        200,
                        {
                            "sample_rates": daemon.sample_rates,
                            "sample_rate_bounds": daemon.sample_rate_bounds,
                        },
                    )

                if url.path == "/v1/roots":
                    return self._send_json(200, {"roots": daemon.roots})

                if url.path == "/v1/search":
                    if daemon.search_delay_s > 0:
                        time.sleep(daemon.search_delay_s)
                    q = qs.get("q", [""])[0]
                    kinds_raw = qs.get("kinds", [""])[0]
                    kinds = set(kinds_raw.split(",")) if kinds_raw else set()
                    match_f = qs.get("match", [""])[0]
                    rows = list(daemon.search_results)
                    if kinds:
                        rows = [r for r in rows if r["kind"] in kinds]
                    if match_f:
                        rows = [r for r in rows if r["match"] == match_f]
                    return self._send_json(
                        200,
                        {"query": q, "semantic": daemon.semantic_available, "results": rows},
                    )

                if url.path == "/v1/indexer/files":
                    st_filter = set(qs.get("status", [""])[0].split(",")) - {""}
                    q_sub = qs.get("q", [""])[0].lower()
                    rows = list(daemon.issue_files)
                    if st_filter:
                        rows = [r for r in rows if r["status"] in st_filter]
                    if q_sub:
                        rows = [
                            r
                            for r in rows
                            if q_sub in r["path"].lower() or q_sub in str(r.get("error", "")).lower()
                        ]
                    return self._send_json(200, {"files": rows, "total": len(rows)})

                if url.path == "/v1/daemon/logs":
                    src = qs.get("source", ["daemon"])[0]
                    return self._send_json(200, {"source": src, "lines": daemon.logs.get(src, [])})

                if url.path == "/v1/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    q_ev: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()
                    with daemon._sse_lock:
                        daemon.sse_queues.append(q_ev)
                    try:
                        snap = json.dumps(daemon.status_payload)
                        self.wfile.write(f"id: 1\nevent: status.snapshot\ndata: {snap}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        while True:
                            ev = q_ev.get()
                            if ev is None:
                                break
                            ev_name, ev_data = ev
                            daemon._event_id += 1
                            frame = f"id: {daemon._event_id + 1}\nevent: {ev_name}\ndata: {json.dumps(ev_data)}\n\n"
                            self.wfile.write(frame.encode("utf-8"))
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        with daemon._sse_lock:
                            if q_ev in daemon.sse_queues:
                                daemon.sse_queues.remove(q_ev)
                    return

                parts = url.path.strip("/").split("/")
                if len(parts) >= 3 and parts[0] == "v1" and parts[1] == "files":
                    fid = int(parts[2])
                    if len(parts) == 3:
                        return self._send_json(
                            200,
                            {
                                "file_id": fid,
                                "size": 4_200_000,
                                "sample_rate": {"effective_seconds": 2.0, "source": "global_default"},
                                "segments": [
                                    {"id": 501, "t": 4.0, "page": None, "text": "intro scene"},
                                    {"id": 502, "t": 14.0, "page": 3, "text": "cat leaps onto kitchen counter"},
                                    {"id": 503, "t": 26.0, "page": 4, "text": "ending scene"},
                                ],
                            },
                        )
                    if parts[3] in ("thumb", "frame", "page"):
                        return self._send_bytes(200, daemon.png_by_file.get(fid, daemon.default_png))

                return self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                if not self._check_auth():
                    return
                body = self._read_body()
                url = urlsplit(self.path)
                daemon.requests.append(("POST", self.path, body))

                if url.path == "/v1/config/sample-rates/preview":
                    valid_ids = [r["id"] for r in daemon.roots]
                    try:
                        rules = sampling.rules_from_api_dict(body, valid_ids)
                    except sampling.SampleRateError as exc:
                        return self._send_json(400, {"error": {"code": exc.code, "message": str(exc)}})
                    affected = 12 + 25 * len(rules.by_ext) + 30 * len(rules.by_root)
                    return self._send_json(
                        200,
                        {
                            "affected_files": affected,
                            "untouched_files": max(0, 1150 - affected),
                            "affected_by_root": {str(k): 30 for k in rules.by_root},
                            "affected_by_ext": {".gif": 25 if ".gif" in rules.by_ext else 0, ".mp4": 12},
                        },
                    )

                if url.path == "/v1/search/similar":
                    return self._send_json(
                        200,
                        {"query": "", "semantic": True, "results": list(reversed(daemon.search_results))},
                    )

                if url.path == "/v1/roots":
                    new_id = max((r["id"] for r in daemon.roots), default=0) + 1
                    entry = {
                        "id": new_id,
                        "path": body["path"],
                        "exists": True,
                        "enabled": True,
                        "discovered": 0,
                        "indexed": 0,
                        "pending": 0,
                        "errors": 0,
                        "skipped": 0,
                        "status": "watching",
                    }
                    daemon.roots.append(entry)
                    return self._send_json(201, entry)

                if url.path == "/v1/indexer/pause":
                    daemon.status_payload["indexer"]["paused"] = True
                    daemon.status_payload["indexer"]["state"] = "paused"
                    return self._send_json(200, {"paused": True})

                if url.path == "/v1/indexer/resume":
                    daemon.status_payload["indexer"]["paused"] = False
                    daemon.status_payload["indexer"]["state"] = "idle"
                    return self._send_json(200, {"paused": False})

                if url.path in ("/v1/indexer/scan", "/v1/indexer/retry") or url.path.endswith("/reindex"):
                    return self._send_json(202, {"queued": True})

                if url.path == "/v1/daemon/shutdown":
                    daemon.shutdown_called = True
                    return self._send_json(202, {"stopping": True})

                return self._send_json(404, {"error": "not found"})

            def do_PUT(self) -> None:
                if not self._check_auth():
                    return
                body = self._read_body()
                url = urlsplit(self.path)
                daemon.requests.append(("PUT", self.path, body))
                if url.path == "/v1/config/sample-rates":
                    valid_ids = [r["id"] for r in daemon.roots]
                    try:
                        rules = sampling.rules_from_api_dict(body, valid_ids)
                    except sampling.SampleRateError as exc:
                        return self._send_json(400, {"error": {"code": exc.code, "message": str(exc)}})
                    daemon.sample_rates = sampling.rules_to_api_dict(rules)
                    return self._send_json(
                        200,
                        {
                            "sample_rates": daemon.sample_rates,
                            "sample_rate_bounds": daemon.sample_rate_bounds,
                        },
                    )
                return self._send_json(404, {"error": "not found"})

            def do_PATCH(self) -> None:
                if not self._check_auth():
                    return
                body = self._read_body()
                url = urlsplit(self.path)
                daemon.requests.append(("PATCH", self.path, body))
                if url.path == "/v1/config":
                    for section, vals in body.items():
                        if isinstance(vals, dict):
                            daemon.config_state.setdefault(section, {}).update(vals)
                    return self._send_json(200, daemon.config_state)
                return self._send_json(200, {})

            def do_DELETE(self) -> None:
                if not self._check_auth():
                    return
                url = urlsplit(self.path)
                daemon.requests.append(("DELETE", self.path, None))
                parts = url.path.strip("/").split("/")
                if len(parts) == 3 and parts[0] == "v1" and parts[1] == "roots":
                    rid = int(parts[2])
                    daemon.roots = [r for r in daemon.roots if r["id"] != rid]
                    return self._send_json(200, {"deleted": rid})
                return self._send_json(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.write_secret()

    def write_secret(self) -> None:
        sec = auth.DaemonSecret(
            schema_version=1,
            protocol_version=self.protocol_version,
            host="127.0.0.1",
            port=self.port,
            token=self.token,
            pid=self.pid,
            instance_id=self.instance_id,
            data_dir=str(self.data_dir),
            data_dir_id=self.data_dir_id,
            started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            started_mono_ns=time.monotonic_ns(),
            mode="standalone",
        )
        auth.write_daemon_secret(self.secret_path, sec)

    def push_sse(self, event_name: str, data: dict[str, Any]) -> None:
        with self._sse_lock:
            for q_ev in list(self.sse_queues):
                q_ev.put((event_name, data))

    def stop(self) -> None:
        with self._sse_lock:
            for q_ev in list(self.sse_queues):
                q_ev.put(None)
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


@pytest.fixture
def isolated_settings(tmp_path: Path) -> AppSettings:
    qs = QSettings(str(tmp_path / "gui.ini"), QSettings.Format.IniFormat)
    return AppSettings(qs)


@pytest.fixture
def mock_daemon_factory(qapp):
    apply_theme(qapp, "dark")
    started: list[MockDaemon] = []

    def _make(base_dir: Path, data_dir_id: str = "aabbccddeeff") -> MockDaemon:
        d = MockDaemon(base_dir, data_dir_id=data_dir_id)
        d.start()
        started.append(d)
        return d

    try:
        yield _make
    finally:
        for d in started:
            d.stop()


@pytest.fixture
def mock_daemon(tmp_path: Path, mock_daemon_factory):
    return mock_daemon_factory(tmp_path)

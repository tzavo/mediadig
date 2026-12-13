"""Tests for loopback HTTP/1.1 EmbedClient, IndexServer, QueryServer, and lazy numpy import."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mediadig import config, hardware, llama


def test_request_import_does_not_load_numpy() -> None:
    code = "import sys; from mediadig.llama import request; assert 'numpy' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_rejects_non_loopback_urls() -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        llama.EmbedClient("http://192.168.1.5:8080")
    with pytest.raises(ValueError, match="http://"):
        llama.request("https://127.0.0.1:8080", "GET", "/health", None, 1.0)


def test_embed_client_keepalive_auth_and_reconnect() -> None:
    connections = 0
    requests_seen = 0
    drop_after = {2}
    expected_token = "secret-bearer-token-123"

    class FakeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            pass

        def setup(self) -> None:
            nonlocal connections
            connections += 1
            super().setup()

        def do_POST(self) -> None:
            nonlocal requests_seen
            requests_seen += 1
            if self.headers.get("Authorization") != f"Bearer {expected_token}":
                body = b'{"error":"unauthorized"}'
                self.send_response(401)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            n = len(payload["input"])
            vec = [1.0] + [0.0] * (config.EMBED_DIM - 1)
            body = json.dumps({"data": [{"index": i, "embedding": vec} for i in range(n)]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if requests_seen in drop_after:
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    client = llama.EmbedClient(base_url, timeout=5.0, bearer_token=expected_token)
    bad_client = llama.EmbedClient(base_url, timeout=5.0, bearer_token="wrong")
    try:
        # Wrong bearer token fails with EmbedError (HTTP 401).
        with pytest.raises(llama.EmbedError, match="401"):
            bad_client.embed_texts(["unauth"])
        requests_seen = 0
        connections = 0
        # Re-open fresh pool after unauthorized test.
        client.close()
        client = llama.EmbedClient(base_url, timeout=5.0, bearer_token=expected_token)

        v1 = client.embed_texts(["a"])
        v2 = client.embed_texts(["b"])
        assert v1.shape == (1, config.EMBED_DIM)
        assert v2.shape == (1, config.EMBED_DIM)
        assert connections == 1

        # 3rd call transparently reconnects after abrupt keep-alive drop.
        v3 = client.embed_texts(["c"])
        v4 = client.embed_texts(["d"])
        assert v3.shape == (1, config.EMBED_DIM)
        assert v4.shape == (1, config.EMBED_DIM)
        assert connections == 2
        assert requests_seen == 4

        for idx in range(10):
            err: list[BaseException] = []

            def worker(i: int = idx) -> None:
                try:
                    assert client.embed_texts([f"t{i}"]).shape == (1, config.EMBED_DIM)
                except BaseException as exc:
                    err.append(exc)

            wt = threading.Thread(target=worker)
            wt.start()
            wt.join()
            assert not err
        assert connections == 2
        assert len(client._pool) == 1

        vecs = client.embed_images([b"BMfakebmp", b"\x89PNGfakepng"], batch_size=4)
        assert len(vecs) == 2
        assert all(v.shape == (config.EMBED_DIM,) for v in vecs)
        assert requests_seen == 15
    finally:
        bad_client.close()
        client.close()
        assert len(client._pool) == 0
        srv.shutdown()
        srv.server_close()


def _write_fake_llama_script(path: Path) -> Path:
    script = f"""#!{sys.executable}
import hashlib, json, os, signal, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

args = sys.argv[1:]
assert "--api-key" not in args, "secret must never be passed via --api-key argv"
key_file = args[args.index("--api-key-file") + 1]
token = Path(key_file).read_text(encoding="utf-8").strip()
fail_device = os.environ.get("FAKE_LLAMA_FAIL_DEVICE", "")
if "--device" in args:
    dev = args[args.index("--device") + 1]
    if fail_device and dev == fail_device:
        print("simulated gpu init failure on", dev, flush=True)
        sys.exit(2)
reject_auth = os.environ.get("FAKE_LLAMA_REJECT_AUTH") == "1"

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/health":
            body = b'{{"status":"ok"}}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404); self.end_headers()
    def do_POST(self):
        if reject_auth or self.headers.get("Authorization") != f"Bearer {{token}}":
            body = b'{{"error":"unauthorized"}}'
            self.send_response(401)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        nbytes = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(nbytes))
        data = []
        for idx, item in enumerate(payload["input"]):
            raw = json.dumps(item, sort_keys=True).encode()
            h = hashlib.sha256(raw).digest()
            vec = [0.0] * {config.EMBED_DIM}
            vec[h[0] % {config.EMBED_DIM}] = 1.0
            vec[(h[1] + 17) % {config.EMBED_DIM}] = 0.5
            data.append({{"index": idx, "embedding": vec}})
        body = json.dumps({{"data": data}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
srv.daemon_threads = True
port = srv.server_address[1]
# Emit a decoy 127.0.0.1:0 line first to verify port parser skips port 0.
print("binding requested on 127.0.0.1:0", flush=True)
print(f"main: server is listening on http://127.0.0.1:{{port}}", flush=True)
signal.signal(signal.SIGTERM, lambda *a: os._exit(0))
srv.serve_forever()
"""
    path.write_text(script, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def _fake_cfg(tmp_path: Path, *, query_mode: str = "managed", idle_s: int = 300, ext_url: str | None = None):
    runtime_dir = tmp_path / "run"
    logs_dir = tmp_path / "logs"
    text_model = tmp_path / "embeddinggemma-2-Q8_0.gguf"
    mmproj_model = tmp_path / "mmproj-embeddinggemma-2-Q8_0.gguf"
    text_model.write_bytes(b"gguf")
    mmproj_model.write_bytes(b"mmproj")
    paths = SimpleNamespace(
        runtime_dir=runtime_dir,
        log_paths={
            "index_embed": logs_dir / "index-embed.log",
            "query_embed": logs_dir / "query-embed.log",
        },
    )
    return SimpleNamespace(
        paths=paths,
        logs_dir=logs_dir,
        bin_dir=tmp_path / "bin",
        llama_server=None,
        text_model=text_model,
        mmproj_model=mmproj_model,
        compute=SimpleNamespace(device="auto", embed_device="auto", ocr_device="auto"),
        daemon=SimpleNamespace(
            query_embedder=query_mode,
            query_embedder_idle_seconds=idle_s,
            external_embed_url=ext_url,
        ),
    )


def _cpu_plan() -> hardware.ComputePlan:
    return hardware.ComputePlan(
        embed_backend="cpu",
        embed_device_id=None,
        embed_ngl=0,
        embed_fa="off",
        embed_mmproj_offload=False,
        embed_threads=2,
        ocr_provider="CPUExecutionProvider",
        ocr_device_id=0,
        ocr_threads=2,
        text_batch=8,
        image_batch_frame=2,
        image_batch_full=1,
        rec_batch_num=6,
        prefetch=2,
        ffmpeg_threads=2,
        embed_strict=False,
        ocr_strict=False,
    )


@pytest.mark.skipif(os.name == "nt", reason="uses POSIX executable script shebang")
def test_index_server_auth_keyfile_and_gpu_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = _write_fake_llama_script(tmp_path / "fake-llama-server")
    cfg = _fake_cfg(tmp_path)

    # 1. Normal startup with --api-key-file, 3-step readiness, and key cleanup on exit.
    with llama.IndexServer(cfg, multimodal=True, plan=_cpu_plan(), llama_bin=str(fake_bin)) as client:  # type: ignore[arg-type]
        key_files = list(cfg.paths.runtime_dir.glob("index-embed-*.key"))
        assert len(key_files) == 1
        assert (key_files[0].stat().st_mode & 0o777) == 0o600
        vecs = client.embed_texts(["hello world"])
        assert vecs.shape == (1, config.EMBED_DIM)
        assert np.isclose(np.linalg.norm(vecs[0]), 1.0, atol=1e-4)
    assert list(cfg.paths.runtime_dir.glob("index-embed-*.key")) == []

    # 2. Failed authenticated /v1/embeddings fails readiness even when /health == 200.
    monkeypatch.setenv("FAKE_LLAMA_REJECT_AUTH", "1")
    with pytest.raises(llama.EmbedServerDown):
        with llama.IndexServer(cfg, multimodal=False, plan=_cpu_plan(), llama_bin=str(fake_bin)):  # type: ignore[arg-type]
            pass
    monkeypatch.delenv("FAKE_LLAMA_REJECT_AUTH")

    # 3. Non-strict embedder Vulkan failure falls back cleanly to CPU even when ocr_strict=True.
    vulkan_plan = hardware.ComputePlan(
        embed_backend="vulkan",
        embed_device_id="Vulkan0",
        embed_ngl=99,
        embed_fa="auto",
        embed_mmproj_offload=True,
        embed_threads=2,
        ocr_provider="DmlExecutionProvider",
        ocr_device_id=0,
        ocr_threads=2,
        text_batch=16,
        image_batch_frame=4,
        image_batch_full=2,
        rec_batch_num=6,
        prefetch=3,
        ffmpeg_threads=2,
        embed_strict=False,
        ocr_strict=True,
    )
    assert vulkan_plan.strict is True
    monkeypatch.setenv("FAKE_LLAMA_FAIL_DEVICE", "Vulkan0")
    srv = llama.IndexServer(cfg, multimodal=True, plan=vulkan_plan, llama_bin=str(fake_bin))  # type: ignore[arg-type]
    with srv as client:
        assert srv.active_plan is not None and srv.active_plan.embed_backend == "cpu"
        assert srv.fallback_warning is not None
        assert client.embed_texts(["fallback ok"]).shape == (1, config.EMBED_DIM)

    # 4. Strict embedder Vulkan failure does NOT fall back to CPU.
    strict_vulkan_plan = hardware.ComputePlan(
        embed_backend="vulkan",
        embed_device_id="Vulkan0",
        embed_ngl=99,
        embed_fa="auto",
        embed_mmproj_offload=True,
        embed_threads=2,
        ocr_provider="CPUExecutionProvider",
        ocr_device_id=0,
        ocr_threads=2,
        text_batch=16,
        image_batch_frame=4,
        image_batch_full=2,
        rec_batch_num=6,
        prefetch=3,
        ffmpeg_threads=2,
        embed_strict=True,
        ocr_strict=False,
    )
    with pytest.raises(llama.EmbedServerDown):
        with llama.IndexServer(cfg, multimodal=True, plan=strict_vulkan_plan, llama_bin=str(fake_bin)):  # type: ignore[arg-type]
            pass


@pytest.mark.skipif(os.name == "nt", reason="uses POSIX executable script shebang")
def test_query_server_modes_idle_unload_and_indexing_policy(tmp_path: Path) -> None:
    fake_bin = _write_fake_llama_script(tmp_path / "fake-llama-server")

    # Disabled mode fails fast.
    qs_off = llama.QueryServer(_fake_cfg(tmp_path, query_mode="disabled"))  # type: ignore[arg-type]
    with pytest.raises(llama.EmbedServerDown, match="disabled"):
        qs_off.embed_query("cat")
    qs_off.close()

    # Managed mode lazy-starts, answers query, and unloads when idle or indexing on mid-VRAM GPU.
    caps_mid = hardware.HardwareCaps(
        os="linux",
        arch="x86_64",
        cpu_cores=8,
        ram_mib=16384,
        llama_bin=str(fake_bin),
        llama_build=12977,
        embed_devices=(hardware.EmbedDevice("CUDA0", "cuda", "RTX 3060 6GB", 6144, 5200),),
        ort_providers=("CPUExecutionProvider",),
        ffmpeg_bin=None,
        ffprobe_bin=None,
    )
    mid_plan = hardware.resolve_plan(caps_mid, multimodal=False)
    assert hardware.query_embedder_policy(caps_mid, mid_plan) == "gpu_unload_during_index"

    qs = llama.QueryServer(
        _fake_cfg(tmp_path, query_mode="managed", idle_s=60),  # type: ignore[arg-type]
        plan=mid_plan,
        caps=caps_mid,
        llama_bin=str(fake_bin),
    )
    try:
        assert not qs.running
        v = qs.embed_query("cat on table")
        assert v.shape == (config.EMBED_DIM,)
        assert qs.running

        # Indexing start unloads warm GPU query server on 5 GiB card.
        qs.set_indexing(True)
        assert not qs.running
        # Mid-index query still works (switches to CPU plan automatically).
        v2 = qs.embed_query("dog")
        assert v2.shape == (config.EMBED_DIM,)
        assert qs.running
        assert qs._managed is not None and qs._managed.active_plan.embed_backend == "cpu"

        # Idle unload stops managed server.
        assert qs.unload_if_idle(now=time.monotonic() + 120.0) is True
        assert not qs.running
    finally:
        qs.close()


@pytest.mark.skipif(os.name == "nt", reason="uses POSIX executable script shebang")
def test_startup_keyboard_interrupt_terminates_proc_and_unlinks_keyfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _write_fake_llama_script(tmp_path / "fake-llama-server")
    cfg = _fake_cfg(tmp_path)

    captured: list[tuple[subprocess.Popen, Path]] = []

    def interrupt_during_health(self: llama._ManagedLlamaServer, base_url: str) -> None:
        assert self.proc is not None and self.proc.poll() is None
        assert self.key_file is not None and self.key_file.is_file()
        captured.append((self.proc, self.key_file))
        raise KeyboardInterrupt("simulated startup interrupt")

    monkeypatch.setattr(llama._ManagedLlamaServer, "_wait_health", interrupt_during_health)

    # 1. IndexServer.__enter__ interrupted by BaseException (KeyboardInterrupt).
    idx_srv = llama.IndexServer(cfg, multimodal=False, plan=_cpu_plan(), llama_bin=str(fake_bin))  # type: ignore[arg-type]
    with pytest.raises(KeyboardInterrupt, match="simulated startup interrupt"):
        idx_srv.__enter__()
    assert len(captured) == 1
    idx_proc, idx_key = captured[0]
    assert idx_proc.poll() is not None
    assert not idx_key.exists()
    assert idx_srv._managed is None
    assert idx_srv.client is None
    assert list(cfg.paths.runtime_dir.glob("*.key")) == []

    # 2. QueryServer startup interrupted by BaseException (KeyboardInterrupt).
    caps = hardware.HardwareCaps(
        os="linux",
        arch="x86_64",
        cpu_cores=4,
        ram_mib=8192,
        llama_bin=str(fake_bin),
        llama_build=12977,
        embed_devices=(),
        ort_providers=("CPUExecutionProvider",),
        ffmpeg_bin=None,
        ffprobe_bin=None,
    )
    qs = llama.QueryServer(cfg, plan=_cpu_plan(), caps=caps, llama_bin=str(fake_bin))  # type: ignore[arg-type]
    try:
        with pytest.raises(KeyboardInterrupt, match="simulated startup interrupt"):
            qs.ensure_client()
        assert len(captured) == 2
        q_proc, q_key = captured[1]
        assert q_proc.poll() is not None
        assert not q_key.exists()
        assert not qs.running
        assert qs._managed is None
        assert list(cfg.paths.runtime_dir.glob("*.key")) == []
    finally:
        qs.close()

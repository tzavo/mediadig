"""Loopback HTTP/1.1 llama-server client, IndexServer, and daemon-managed QueryServer."""

from __future__ import annotations

import base64
import http.client
import json
import os
import re
import secrets
import signal
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from mediadig import config
from mediadig.hardware import (
    ComputePlan,
    HardwareCaps,
    cpu_fallback_plan,
    find_llama_server,
    probe_hardware,
    query_embedder_policy,
    resolve_plan,
    run_embedding_canary,
)
from mediadig.platform_proc import ChildJobGroup, child_popen_kwargs
from mediadig.platform_sec import atomic_write_secret, ensure_private_dir

if TYPE_CHECKING:
    import numpy as np

TEXT_BATCH = 16
IMAGE_BATCH_FRAME = 8
IMAGE_BATCH_FULL = 3
_POOL_MAX = 8
_STALE_CONN_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_LISTEN_PORT_RE = re.compile(r"(?:http://)?127\.0\.0\.1:(\d+)")


def query_prompt(q: str) -> str:
    return f"task: search result | query: {q}"


def doc_prompt(title: str, chunk: str) -> str:
    return f"title: {title} | text: {chunk}"


class EmbedError(Exception):
    """The server answered, but not with a usable embedding (per-file error)."""


class EmbedServerDown(RuntimeError):
    """The server could not be reached or timed out (fatal for an index run)."""


def _parse_loopback_url(base_url: str) -> tuple[str, int]:
    parsed = urlsplit(base_url)
    if parsed.scheme != "http":
        raise ValueError(f"embed endpoint must use http://, got {base_url!r}")
    host = parsed.hostname or ""
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(f"refusing non-loopback embed host: {host!r}")
    if parsed.port is None:
        raise ValueError(f"embed endpoint missing port: {base_url!r}")
    return host, parsed.port


def request(
    base_url: str,
    method: str,
    url: str,
    body: bytes | None,
    timeout: float,
    bearer_token: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    """Perform a single loopback HTTP/1.1 request without importing numpy."""
    host, port = _parse_loopback_url(base_url)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        headers: dict[str, str] = {"Host": f"{host}:{port}"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if bearer_token:
            headers["Authorization"] = f"Bearer {bearer_token}"
        if extra_headers:
            headers.update(extra_headers)
        conn.request(method, url, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _check(vec: list[float]) -> np.ndarray:
    import numpy as np

    v = np.asarray(vec, dtype=np.float32)
    if v.shape != (config.EMBED_DIM,) or not np.isfinite(v).all():
        raise EmbedError("bad embedding")
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise EmbedError("bad embedding")
    return v / n


class EmbedClient:
    """Pooled keep-alive loopback HTTP/1.1 client for llama-server /v1/embeddings."""

    def __init__(self, base_url: str, timeout: float = 120.0, bearer_token: str | None = None):
        self.base_url = base_url.rstrip("/")
        self._host, self._port = _parse_loopback_url(self.base_url)
        self.timeout = timeout
        self.bearer_token = bearer_token
        self._lock = threading.Lock()
        self._pool: list[http.client.HTTPConnection] = []
        self._closed = False

    def _checkout(self) -> tuple[http.client.HTTPConnection, bool]:
        with self._lock:
            if self._pool:
                return self._pool.pop(), True
        return http.client.HTTPConnection(self._host, self._port, timeout=self.timeout), False

    def _checkin(self, conn: http.client.HTTPConnection, keep: bool) -> None:
        if keep:
            with self._lock:
                if not self._closed and len(self._pool) < _POOL_MAX:
                    self._pool.append(conn)
                    return
        conn.close()

    def _post(self, body: bytes) -> tuple[int, bytes]:
        headers: dict[str, str] = {
            "Host": f"{self._host}:{self._port}",
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        conn, reused = self._checkout()
        for attempt in range(2):
            try:
                conn.request("POST", "/v1/embeddings", body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                self._checkin(conn, keep=not resp.will_close)
                return resp.status, data
            except _STALE_CONN_ERRORS:
                self._checkin(conn, keep=False)
                if attempt == 0 and reused:
                    conn, reused = self._checkout()
                    continue
                raise
            except (OSError, http.client.HTTPException):
                self._checkin(conn, keep=False)
                raise
        raise AssertionError("unreachable")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            conns = list(self._pool)
            self._pool.clear()
        for conn in conns:
            conn.close()

    def _embed_body(self, body: bytes, expected: int) -> list[np.ndarray]:
        try:
            status, data = self._post(body)
        except (OSError, http.client.HTTPException) as e:
            raise EmbedServerDown(f"embed server unreachable: {e}") from e
        if status != 200:
            raise EmbedError(f"embed HTTP {status}: {data[:200].decode(errors='replace')}")
        try:
            items = sorted(json.loads(data)["data"], key=lambda d: d["index"])
            vecs = [_check(d["embedding"]) for d in items]
        except (ValueError, KeyError, TypeError) as e:
            raise EmbedError(f"bad embedding response: {e}") from e
        if len(vecs) != expected:
            raise EmbedError("bad embedding")
        return vecs

    def _embed(self, inputs: list[Any]) -> list[np.ndarray]:
        return self._embed_body(json.dumps({"input": inputs}).encode(), len(inputs))

    def embed_texts(self, texts: list[str], batch_size: int = TEXT_BATCH) -> np.ndarray:
        import numpy as np

        step = max(1, batch_size)
        out: list[np.ndarray] = []
        for i in range(0, len(texts), step):
            out.extend(self._embed(texts[i : i + step]))
        return np.stack(out) if out else np.zeros((0, config.EMBED_DIM), np.float32)

    def embed_images(self, images: list[bytes], batch_size: int = 1) -> list[np.ndarray]:
        """Embed BMP or PNG image payloads, assembling JSON bytes directly to skip str/json overhead."""
        out: list[np.ndarray] = []
        step = max(1, batch_size)
        for i in range(0, len(images), step):
            chunk = images[i : i + step]
            parts: list[bytes] = [b'{"input":[']
            for j, raw in enumerate(chunk):
                if j:
                    parts.append(b",")
                mime = b"image/bmp" if raw[:2] == b"BM" else b"image/png"
                parts.append(b'{"content":[{"type":"image_url","image_url":{"url":"data:')
                parts.append(mime)
                parts.append(b";base64,")
                parts.append(base64.b64encode(raw))
                parts.append(b'"}}]}')
            parts.append(b"]}")
            out.extend(self._embed_body(b"".join(parts), len(chunk)))
        return out

    def embed_image_png(self, png: bytes) -> np.ndarray:
        return self.embed_images([png], batch_size=1)[0]


def _terminate_proc(proc: subprocess.Popen[Any], wait_s: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    except OSError:
        pass


def _build_llama_argv(
    llama_bin: str,
    text_model: Path,
    mmproj_model: Path | None,
    key_file: Path,
    plan: ComputePlan,
    ctx_size: int,
    multimodal: bool,
) -> list[str]:
    argv = [
        llama_bin,
        "-m", str(text_model),
        "--embeddings",
        "-ngl", str(plan.embed_ngl),
        "-fa", plan.embed_fa,
        "-np", "1",
        "-c", str(ctx_size),
        "-b", str(ctx_size),
        "-ub", str(ctx_size),
        "-t", str(plan.embed_threads),
        "--no-webui",
        "--host", "127.0.0.1",
        "--port", "0",
        "--api-key-file", str(key_file),
    ]
    if plan.embed_backend == "cpu":
        argv += ["--device", "none"]
    elif plan.embed_device_id:
        argv += ["--device", plan.embed_device_id]

    if multimodal and mmproj_model is not None:
        argv += [
            "--mmproj", str(mmproj_model),
            "--image-min-tokens", "1",
            "--image-max-tokens", "1120",
        ]
        if not plan.embed_mmproj_offload:
            argv.append("--no-mmproj-offload")
    return argv


class _ManagedLlamaServer:
    """Shared loopback llama-server process wrapper with --api-key-file auth and 3-step readiness."""

    def __init__(
        self,
        llama_bin: str,
        text_model: Path,
        mmproj_model: Path | None,
        runtime_dir: Path,
        log_path: Path,
        plan: ComputePlan,
        *,
        multimodal: bool,
        ctx_size: int,
        client_timeout: float,
        start_timeout: float = 120.0,
        key_prefix: str = "llama-key",
        run_canary: bool = True,
    ):
        self.llama_bin = llama_bin
        self.text_model = Path(text_model)
        self.mmproj_model = Path(mmproj_model) if mmproj_model is not None else None
        self.runtime_dir = Path(runtime_dir)
        self.log_path = Path(log_path)
        self.plan = plan
        self.active_plan = plan
        self.multimodal = multimodal
        self.ctx_size = ctx_size
        self.client_timeout = client_timeout
        self.start_timeout = start_timeout
        self.key_prefix = key_prefix
        self.run_canary = run_canary

        self.proc: subprocess.Popen[Any] | None = None
        self.client: EmbedClient | None = None
        self.base_url: str | None = None
        self.token: str | None = None
        self.key_file: Path | None = None
        self.fallback_warning: str | None = None
        self._job: ChildJobGroup | None = None

    def _candidate_plans(self) -> list[ComputePlan]:
        plans = [self.plan]
        if self.plan.embed_strict or self.plan.embed_backend == "cpu":
            return plans
        # Step down: disable flash-attn (and mmproj offload on multimodal) before dropping to CPU.
        if self.plan.embed_fa != "off" or (self.multimodal and self.plan.embed_mmproj_offload):
            step = replace(
                self.plan,
                embed_fa="off",
                embed_mmproj_offload=False if self.multimodal else self.plan.embed_mmproj_offload,
                warnings=(*self.plan.warnings, f"{self.plan.embed_backend} retry with -fa off"),
            )
            plans.append(step)
        plans.append(cpu_fallback_plan(self.plan, f"{self.plan.embed_backend} failed; fell back to CPU"))
        return plans

    def start(self) -> EmbedClient:
        if not self.text_model.is_file():
            raise EmbedServerDown(f"text model not found: {self.text_model}")
        if self.multimodal and (self.mmproj_model is None or not self.mmproj_model.is_file()):
            raise EmbedServerDown(f"multimodal projector not found: {self.mmproj_model}")

        last_err: Exception | None = None
        candidates = self._candidate_plans()
        for idx, cand in enumerate(candidates):
            try:
                client = self._start_once(cand)
                self.active_plan = cand
                if idx > 0 and cand.warnings:
                    self.fallback_warning = cand.warnings[-1]
                return client
            except Exception as exc:
                last_err = exc
                self.stop()
            except BaseException:
                self.stop()
                raise
        raise EmbedServerDown(f"llama-server failed to start: {last_err}") from last_err

    def _start_once(self, plan: ComputePlan) -> EmbedClient:
        try:
            ensure_private_dir(self.runtime_dir)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            token = secrets.token_urlsafe(32)
            key_file = self.runtime_dir / f"{self.key_prefix}-{os.getpid()}-{secrets.token_hex(6)}.key"
            self.key_file = key_file
            atomic_write_secret(key_file, (token + "\n").encode("ascii"))
            self.token = token

            argv = _build_llama_argv(
                self.llama_bin,
                self.text_model,
                self.mmproj_model,
                key_file,
                plan,
                self.ctx_size,
                self.multimodal,
            )
            self._job = ChildJobGroup()
            with open(self.log_path, "wb") as log_f:
                self.proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    **child_popen_kwargs(),
                )
            self._job.assign(self.proc)

            port = self._wait_for_port()
            self.base_url = f"http://127.0.0.1:{port}"
            self._wait_health(self.base_url)

            client = EmbedClient(self.base_url, timeout=self.client_timeout, bearer_token=token)
            self.client = client
            self._verify_authenticated_embeddings(client, plan)
            return client
        except BaseException:
            self.stop()
            raise

    def _wait_for_port(self) -> int:
        assert self.proc is not None
        deadline = time.monotonic() + self.start_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (rc={self.proc.returncode}); see {self.log_path}")
            try:
                text = self.log_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
            for m in _LISTEN_PORT_RE.finditer(text):
                port = int(m.group(1))
                if 1 <= port <= 65535:
                    return port
            time.sleep(0.05)
        raise RuntimeError(f"llama-server did not log a listening port; see {self.log_path}")

    def _wait_health(self, base_url: str) -> None:
        assert self.proc is not None
        deadline = time.monotonic() + self.start_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited during startup (rc={self.proc.returncode}); see {self.log_path}")
            try:
                status, _ = request(base_url, "GET", "/health", None, timeout=2.0)
                if status == 200:
                    return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.1)
        raise RuntimeError(f"llama-server /health timed out; see {self.log_path}")

    def _verify_authenticated_embeddings(self, client: EmbedClient, plan: ComputePlan) -> None:
        # GET /health bypasses --api-key-file; verify authenticated /v1/embeddings explicitly.
        if self.run_canary and plan.embed_backend not in ("cuda", "cpu"):
            ok, details = run_embedding_canary(client, multimodal=self.multimodal)
            if not ok:
                raise RuntimeError(f"embedding canary failed on {plan.embed_backend}: {details}")
            return
        vecs = client.embed_texts([query_prompt("ok")])
        if vecs.shape != (1, config.EMBED_DIM):
            raise RuntimeError("authenticated embedding probe returned wrong shape")

    def stop(self) -> None:
        client = self.client
        proc = self.proc
        job = self._job
        key_file = self.key_file
        self.client = None
        self.proc = None
        self._job = None
        self.key_file = None
        self.base_url = None
        self.token = None
        try:
            if client is not None:
                client.close()
        finally:
            try:
                if proc is not None:
                    _terminate_proc(proc, wait_s=10.0)
            finally:
                try:
                    if job is not None:
                        job.close()
                finally:
                    if key_file is not None:
                        try:
                            key_file.unlink(missing_ok=True)
                        except OSError:
                            pass


class IndexServer:
    """Ephemeral loopback llama-server owned by one index run; stopped on exit to free VRAM."""

    def __init__(
        self,
        cfg: config.Config,
        multimodal: bool = True,
        plan: ComputePlan | None = None,
        llama_bin: str | None = None,
    ):
        self.cfg = cfg
        self.multimodal = multimodal
        self._plan = plan
        self._llama_bin = llama_bin
        self._managed: _ManagedLlamaServer | None = None
        self.client: EmbedClient | None = None

    @property
    def active_plan(self) -> ComputePlan | None:
        return self._managed.active_plan if self._managed is not None else self._plan

    @property
    def base_url(self) -> str | None:
        return self._managed.base_url if self._managed is not None else None

    @property
    def fallback_warning(self) -> str | None:
        return self._managed.fallback_warning if self._managed is not None else None

    def __enter__(self) -> EmbedClient:
        llama_bin = self._llama_bin or find_llama_server(self.cfg.llama_server, self.cfg.bin_dir)
        if not llama_bin:
            raise EmbedServerDown("llama-server binary not found")
        plan = self._plan
        if plan is None:
            caps = probe_hardware(llama_bin=llama_bin, bin_dir=self.cfg.bin_dir)
            plan = resolve_plan(
                caps,
                device=self.cfg.compute.device,
                embed_device=self.cfg.compute.embed_device,
                ocr_device=self.cfg.compute.ocr_device,
                multimodal=self.multimodal,
            )
        log_path = self.cfg.paths.log_paths.get("index_embed", self.cfg.logs_dir / "index-embed.log")
        self._managed = _ManagedLlamaServer(
            llama_bin=llama_bin,
            text_model=self.cfg.text_model,
            mmproj_model=self.cfg.mmproj_model if self.multimodal else None,
            runtime_dir=self.cfg.paths.runtime_dir,
            log_path=log_path,
            plan=plan,
            multimodal=self.multimodal,
            ctx_size=2048,
            client_timeout=120.0,
            key_prefix="index-embed",
            run_canary=True,
        )
        try:
            self.client = self._managed.start()
        except BaseException:
            self.stop()
            raise
        return self.client

    def stop(self) -> None:
        if self._managed is not None:
            self._managed.stop()
            self._managed = None
        self.client = None

    def __exit__(self, *exc: object) -> None:
        self.stop()


class QueryServer:
    """Daemon-managed text-only loopback llama-server with idle unload and VRAM-aware policy."""

    def __init__(
        self,
        cfg: config.Config,
        plan: ComputePlan | None = None,
        caps: HardwareCaps | None = None,
        idle_seconds: int | None = None,
        llama_bin: str | None = None,
    ):
        self.cfg = cfg
        self._caps = caps
        self._plan = plan
        self._llama_bin = llama_bin
        self.idle_seconds = (
            cfg.daemon.query_embedder_idle_seconds if idle_seconds is None else idle_seconds
        )
        self._lock = threading.Lock()
        self._managed: _ManagedLlamaServer | None = None
        self._external: EmbedClient | None = None
        self._last_used: float = 0.0
        self._indexing = False
        self._closed = False
        self._reaper: threading.Timer | None = None

    @property
    def mode(self) -> str:
        return self.cfg.daemon.query_embedder

    @property
    def running(self) -> bool:
        with self._lock:
            return self._managed is not None and self._managed.proc is not None and self._managed.proc.poll() is None

    @property
    def base_url(self) -> str | None:
        with self._lock:
            if self._managed is not None:
                return self._managed.base_url
            if self._external is not None:
                return self._external.base_url
            return None

    def _ensure_caps_and_plan(self) -> tuple[HardwareCaps, ComputePlan]:
        if self._caps is None:
            self._caps = probe_hardware(llama_bin=self._llama_bin or self.cfg.llama_server, bin_dir=self.cfg.bin_dir)
        if self._plan is None:
            self._plan = resolve_plan(
                self._caps,
                device=self.cfg.compute.device,
                embed_device=self.cfg.compute.embed_device,
                ocr_device=self.cfg.compute.ocr_device,
                multimodal=False,
            )
        return self._caps, self._plan

    def _effective_query_plan(self) -> ComputePlan:
        caps, plan = self._ensure_caps_and_plan()
        policy = query_embedder_policy(caps, plan)
        force_cpu = policy == "cpu_only" or (policy == "gpu_unload_during_index" and self._indexing)
        if force_cpu:
            return replace(
                plan,
                embed_backend="cpu",
                embed_device_id=None,
                embed_ngl=0,
                embed_fa="off",
                embed_mmproj_offload=False,
                embed_threads=max(1, min(4, caps.cpu_cores)),
                embed_strict=False,
            )
        return replace(plan, embed_mmproj_offload=False)

    def _schedule_reaper_locked(self) -> None:
        if self._reaper is not None:
            self._reaper.cancel()
            self._reaper = None
        if self._closed or self.idle_seconds <= 0 or self._managed is None:
            return
        delay = max(1.0, float(self.idle_seconds))
        t = threading.Timer(delay, self.unload_if_idle)
        t.daemon = True
        self._reaper = t
        t.start()

    def set_indexing(self, active: bool) -> None:
        """Notify query server when indexer starts/stops so low-VRAM GPUs yield VRAM cleanly."""
        with self._lock:
            prev = self._indexing
            self._indexing = active
            if prev == active or self.mode != "managed" or self._managed is None:
                return
            caps, plan = self._ensure_caps_and_plan()
            if query_embedder_policy(caps, plan) == "gpu_unload_during_index":
                # Unload GPU server when indexing starts, or CPU fallback server when indexing finishes.
                self._stop_managed_locked()

    def _stop_managed_locked(self) -> None:
        if self._reaper is not None:
            self._reaper.cancel()
            self._reaper = None
        if self._managed is not None:
            self._managed.stop()
            self._managed = None

    def ensure_client(self) -> EmbedClient:
        with self._lock:
            if self._closed:
                raise EmbedServerDown("query embedder closed")
            mode = self.mode
            if mode == "disabled":
                raise EmbedServerDown("query embedder disabled")
            if mode == "external":
                url = self.cfg.daemon.external_embed_url
                if not url:
                    raise EmbedServerDown("external_embed_url not configured")
                if self._external is None or self._external.base_url != url.rstrip("/"):
                    if self._external is not None:
                        self._external.close()
                    self._external = EmbedClient(url, timeout=1.0)
                return self._external

            # mode == "managed"
            if self._managed is not None:
                if self._managed.proc is not None and self._managed.proc.poll() is None and self._managed.client is not None:
                    self._last_used = time.monotonic()
                    self._schedule_reaper_locked()
                    return self._managed.client
                self._stop_managed_locked()

            llama_bin = self._llama_bin or find_llama_server(self.cfg.llama_server, self.cfg.bin_dir)
            if not llama_bin:
                raise EmbedServerDown("llama-server binary not found")
            qplan = self._effective_query_plan()
            log_path = self.cfg.paths.log_paths.get("query_embed", self.cfg.logs_dir / "query-embed.log")
            srv = _ManagedLlamaServer(
                llama_bin=llama_bin,
                text_model=self.cfg.text_model,
                mmproj_model=None,
                runtime_dir=self.cfg.paths.runtime_dir,
                log_path=log_path,
                plan=qplan,
                multimodal=False,
                ctx_size=512,
                client_timeout=5.0,
                key_prefix="query-embed",
                run_canary=False,
            )
            try:
                client = srv.start()
            except BaseException:
                srv.stop()
                raise
            self._managed = srv
            try:
                self._last_used = time.monotonic()
                self._schedule_reaper_locked()
            except BaseException:
                self._stop_managed_locked()
                raise
            return client

    def embed_query(self, q: str) -> np.ndarray:
        client = self.ensure_client()
        vec = client.embed_texts([query_prompt(q)])[0]
        with self._lock:
            self._last_used = time.monotonic()
            self._schedule_reaper_locked()
        return vec

    def unload_if_idle(self, now: float | None = None) -> bool:
        with self._lock:
            if self._managed is None or self.idle_seconds <= 0:
                return False
            cur = time.monotonic() if now is None else now
            if cur - self._last_used >= self.idle_seconds:
                self._stop_managed_locked()
                return True
            remaining = max(0.5, self.idle_seconds - (cur - self._last_used))
            if self._reaper is not None:
                self._reaper.cancel()
            if not self._closed:
                t = threading.Timer(remaining, self.unload_if_idle)
                t.daemon = True
                self._reaper = t
                t.start()
            return False

    def unload(self) -> None:
        with self._lock:
            self._stop_managed_locked()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._stop_managed_locked()
            if self._external is not None:
                self._external.close()
                self._external = None

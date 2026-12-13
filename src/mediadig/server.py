"""`mediadig daemon`: authenticated loopback HTTP/1.1 API, SSE broker, watcher, and indexer supervisor."""

from __future__ import annotations

import hashlib
import http.server
import json
import math
import os
import queue
import re
import signal
import socket
import socketserver
import sqlite3
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import watchfiles

from mediadig import auth, config, db, extract, hardware, platform_proc, sampling
from mediadig.llama import QueryServer
from mediadig.lock import FileLock
from mediadig.search import State, load_state, make_embedder, search, search_similar

DAEMON_VERSION = "1.1.0"
WATCH_DEBOUNCE_MS = 3200
ROOT_POLL_S = 5.0
RELOAD_EVERY = 30.0
RETRY_DEFERRED = 10.0
RETRY_FATAL = 300.0
STOP_WAIT = 30.0
MAX_REQUEST_BODY = 1024 * 1024  # 1 MiB
MAX_SSE_CLIENTS = 16
SSE_QUEUE_SIZE = 128
SSE_KEEPALIVE_S = 15.0
SSE_WRITE_TIMEOUT_S = 10.0
PROGRESS_THROTTLE_S = 0.18
LOG_RING_CAPACITY = 2000
PREVIEW_CACHE_MAX_BYTES = 512 * 1024 * 1024

_ROUTE_ROOT_ID = re.compile(r"^/v1/roots/(\d+)$")
_ROUTE_ROOT_REINDEX = re.compile(r"^/v1/roots/(\d+)/reindex$")
_ROUTE_FILE_ID = re.compile(r"^/v1/files/(\d+)$")
_ROUTE_FILE_ASSET = re.compile(r"^/v1/files/(\d+)/(thumb|frame|page)$")
_DEV_ID_RE = re.compile(r"^(cuda|rocm|hip|vulkan|mtl|metal|sycl)(\d+)$", re.IGNORECASE)
_EP_TO_SHORT = {
    "cudaexecutionprovider": "cuda",
    "dmlexecutionprovider": "dml",
    "migraphxexecutionprovider": "migraphx",
    "rocmexecutionprovider": "rocm",
    "coremlexecutionprovider": "coreml",
    "cpuexecutionprovider": "cpu",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_device_token(raw: str, *, is_ocr: bool = False) -> str:
    val = raw.strip()
    if not val:
        return "auto"
    low = val.lower()
    if is_ocr and low in _EP_TO_SHORT:
        return _EP_TO_SHORT[low]
    if low in _EP_TO_SHORT:
        return _EP_TO_SHORT[low]
    m = _DEV_ID_RE.match(low)
    if m:
        prefix, idx = m.group(1), m.group(2)
        if prefix == "mtl":
            prefix = "metal"
        elif prefix == "hip":
            prefix = "rocm"
        return f"{prefix}:{idx}"
    return low


class PreviewCache:
    """Bounded disk LRU cache under cfg.previews_dir for resized thumbs, frames, and PDF pages."""

    def __init__(self, root: Path, max_bytes: int = PREVIEW_CACHE_MAX_BYTES):
        self.root = root
        self.max_bytes = max_bytes
        self._lock = threading.Lock()

    def key_for(self, *parts: object) -> str:
        joined = "|".join(str(p) for p in parts)
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:32]

    def get(self, key: str, ext: str) -> bytes | None:
        p = self.root / f"{key}.{ext}"
        try:
            data = p.read_bytes()
        except OSError:
            return None
        try:
            os.utime(p, None)
        except OSError:
            pass
        return data

    def put(self, key: str, ext: str, data: bytes) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root / f"{key}.{ext}"
        tmp = self.root / f".{key}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp.write_bytes(data)
            os.replace(tmp, target)
        except OSError:
            tmp.unlink(missing_ok=True)
            return
        self._evict_if_needed()

    def _evict_if_needed(self) -> None:
        with self._lock:
            if not self.root.is_dir():
                return
            entries: list[tuple[float, int, Path]] = []
            total = 0
            for p in self.root.iterdir():
                if p.name.startswith("."):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                entries.append((st.st_mtime, st.st_size, p))
                total += st.st_size
            if total <= self.max_bytes:
                return
            entries.sort(key=lambda item: item[0])
            target_bytes = int(self.max_bytes * 0.8)
            for _mtime, sz, p in entries:
                if total <= target_bytes:
                    break
                try:
                    p.unlink(missing_ok=True)
                    total -= sz
                except OSError:
                    pass


class _SseSubscriber:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.q: queue.Queue[tuple[int, str, dict[str, Any]] | None] = queue.Queue(maxsize=SSE_QUEUE_SIZE)
        self.closed = threading.Event()


class SseBroker:
    """Thread-safe SSE publisher with monotonic event IDs, bounded queues, and clean shutdown."""

    def __init__(self, max_clients: int = MAX_SSE_CLIENTS):
        self._max_clients = max_clients
        self._lock = threading.Lock()
        self._seq = 0
        self._subs: set[_SseSubscriber] = set()

    def next_seq(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    @staticmethod
    def _enqueue_locked(
        sub: _SseSubscriber,
        item: tuple[int, str, dict[str, Any]] | None,
        *,
        coalescable: bool = False,
    ) -> None:
        if sub.closed.is_set() and item is not None:
            return
        try:
            sub.q.put_nowait(item)
        except queue.Full:
            if coalescable:
                return
            # Make room for critical state transitions by dropping one queued item.
            try:
                sub.q.get_nowait()
                sub.q.put_nowait(item)
            except (queue.Empty, queue.Full):
                sub.closed.set()

    def subscribe(self, sock: socket.socket) -> _SseSubscriber | None:
        with self._lock:
            if len(self._subs) >= self._max_clients:
                return None
            sub = _SseSubscriber(sock)
            self._subs.add(sub)
            return sub

    def subscribe_with_snapshot(
        self,
        sock: socket.socket,
        snapshot: dict[str, Any],
    ) -> _SseSubscriber | None:
        with self._lock:
            if len(self._subs) >= self._max_clients:
                return None
            sub = _SseSubscriber(sock)
            self._seq += 1
            seq = self._seq
            self._enqueue_locked(sub, (seq, "status.snapshot", snapshot), coalescable=False)
            self._subs.add(sub)
            return sub

    def unsubscribe(self, sub: _SseSubscriber) -> None:
        sub.closed.set()
        with self._lock:
            self._subs.discard(sub)

    def publish(self, event: str, data: dict[str, Any], *, coalescable: bool = False) -> int:
        with self._lock:
            self._seq += 1
            seq = self._seq
            item = (seq, event, data)
            for sub in list(self._subs):
                self._enqueue_locked(sub, item, coalescable=coalescable)
        return seq

    def close_all(self, stopping_payload: dict[str, Any] | None = None) -> None:
        with self._lock:
            if stopping_payload is not None:
                self._seq += 1
                item = (self._seq, "daemon.stopping", stopping_payload)
                for sub in list(self._subs):
                    self._enqueue_locked(sub, item, coalescable=False)
            for sub in list(self._subs):
                sub.closed.set()
                self._enqueue_locked(sub, None, coalescable=False)


class App:
    """Daemon application state: search index, hardware plan, query embedder, watcher, and worker supervisor."""

    def __init__(
        self,
        cfg: config.Config,
        *,
        mode: str = "standalone",
        passthrough: list[str] | None = None,
        idle_exit_seconds: float | None = None,
        start_indexer: bool | None = None,
        roots_override: bool = False,
    ):
        self.cfg = cfg
        self.mode = mode
        self.passthrough = list(passthrough or [])
        self.idle_exit_seconds = idle_exit_seconds
        self.start_indexer = (
            cfg.daemon.auto_index_on_start if start_indexer is None else bool(start_indexer)
        )
        self.roots_override = roots_override
        self._override_roots: tuple[Path, ...] | None = tuple(cfg.roots) if roots_override else None

        self.started_at_iso = _utc_now_iso()
        self.started_mono = time.monotonic()
        self.last_activity_mono = self.started_mono
        self.secret: auth.DaemonSecret | None = None

        self.state: State = State()
        self.state_loaded_at: str | None = None

        self.sse = SseBroker()
        self.previews = PreviewCache(cfg.previews_dir)

        self._log_lock = threading.Lock()
        self._log_ring: deque[str] = deque(maxlen=LOG_RING_CAPACITY)

        self._hw_lock = threading.Lock()
        self._caps: hardware.HardwareCaps = hardware.probe_hardware(
            llama_bin=cfg.llama_server,
            ffmpeg_bin=cfg.ffmpeg_path,
            ffprobe_bin=cfg.ffprobe_path,
            bin_dir=cfg.bin_dir,
        )
        self._plan: hardware.ComputePlan = hardware.resolve_plan(
            self._caps,
            device=cfg.compute.device,
            embed_device=cfg.compute.embed_device,
            ocr_device=cfg.compute.ocr_device,
            multimodal=True,
        )

        self.query_server = QueryServer(
            cfg,
            plan=self._plan,
            caps=self._caps,
            llama_bin=self._caps.llama_bin,
        )
        self.embed = make_embedder(self.query_server, timeout=5.0)

        self.dirty = threading.Event()
        self.stop = threading.Event()
        self._wake = threading.Event()
        self._watch_stop = threading.Event()
        self._db_write_lock = threading.Lock()
        self._ver_lock = threading.Lock()
        self._ver_con: sqlite3.Connection | None = None
        self._db_ino: tuple[int, int] | None = None
        self._data_version: int | None = None

        # Indexer supervisor state
        self._idx_lock = threading.Lock()
        self._job_group = platform_proc.ChildJobGroup()
        self.proc: subprocess.Popen[Any] | None = None
        self._paused = False
        self._stop_requested_for_run = False
        self._indexer_state = "idle"
        self._indexer_stage = "idle"
        self._run_id = 0
        self._run_started_at: str | None = None
        self._run_started_mono: float = 0.0
        self._last_finished_at: str | None = None
        self.last_exit: int | None = None
        self._run_queued = 0
        self._run_completed = 0
        self._run_failed = 0
        self._run_skipped = 0
        self._uncommitted_ok = 0
        self._uncommitted_err = 0
        self._uncommitted_skip = 0
        self._uncommitted_by_root: dict[int, list[int]] = {}
        self._active_file: dict[str, Any] | None = None
        self._last_active_ident: tuple[str, int, int] | None = None
        self._crash_counts: dict[tuple[str, int, int], int] = {}
        self._last_progress_emit = 0.0

    def touch_activity(self) -> None:
        self.last_activity_mono = time.monotonic()

    def log(self, msg: str, *, source: str = "daemon", emit_sse: bool = True) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        line = f"[{ts}] [{source}] {msg}"
        with self._log_lock:
            self._log_ring.append(line)
            log_path = self.cfg.log_paths.get(source, self.cfg.log_paths["daemon"])
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError:
                pass
        if source == "daemon" and sys.stderr is not None:
            try:
                sys.stderr.write(line + "\n")
                sys.stderr.flush()
            except (OSError, UnicodeEncodeError):
                pass
        if emit_sse:
            self.sse.publish("daemon.log_line", {"source": source, "line": line}, coalescable=True)

    def read_logs(self, source: str = "daemon", tail: int = 200) -> dict[str, Any]:
        if source not in self.cfg.log_paths:
            raise ValueError(f"unknown log source: {source!r}")
        limit = max(1, min(LOG_RING_CAPACITY, int(tail)))
        log_path = self.cfg.log_paths[source]
        lines: list[str] = []
        if log_path.is_file():
            try:
                raw = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                lines = raw[-limit:]
            except OSError:
                lines = []
        elif source in ("daemon", "indexer"):
            with self._log_lock:
                lines = list(self._log_ring)[-limit:]
        return {"source": source, "path": str(log_path), "lines": lines}

    def mark_dirty(self) -> None:
        self.dirty.set()
        self._wake.set()

    def request_stop(self) -> None:
        self.stop.set()
        self._watch_stop.set()
        self._wake.set()

    def notify_roots_changed(self) -> None:
        self._watch_stop.set()
        self.mark_dirty()

    def _close_ver_con_locked(self) -> None:
        if self._ver_con is not None:
            self._ver_con.close()
            self._ver_con = None
        self._db_ino = None
        self._data_version = None

    def close(self) -> None:
        self.sse.close_all({"reason": "shutdown"})
        with self._ver_lock:
            self._close_ver_con_locked()
        close_embed = getattr(self.embed, "close", None)
        if close_embed is not None:
            close_embed()
        self._job_group.close()

    def refresh_hardware(self) -> None:
        with self._hw_lock:
            self._caps = hardware.probe_hardware(
                llama_bin=self.cfg.llama_server,
                ffmpeg_bin=self.cfg.ffmpeg_path,
                ffprobe_bin=self.cfg.ffprobe_path,
                bin_dir=self.cfg.bin_dir,
            )
            self._plan = hardware.resolve_plan(
                self._caps,
                device=self.cfg.compute.device,
                embed_device=self.cfg.compute.embed_device,
                ocr_device=self.cfg.compute.ocr_device,
                multimodal=True,
            )
            self.query_server.unload()
            self.query_server.cfg = self.cfg
            self.query_server._caps = self._caps
            self.query_server._plan = hardware.resolve_plan(
                self._caps,
                device=self.cfg.compute.device,
                embed_device=self.cfg.compute.embed_device,
                ocr_device=self.cfg.compute.ocr_device,
                multimodal=False,
            )
            self.query_server.idle_seconds = self.cfg.daemon.query_embedder_idle_seconds
            clear_cache = getattr(self.embed, "clear_cache", None)
            if clear_cache is not None:
                clear_cache()

    def compute_status(self) -> dict[str, Any]:
        with self._hw_lock:
            caps, plan = self._caps, self._plan
        requested = {
            "device": self.cfg.compute.device,
            "embed_device": self.cfg.compute.embed_device,
            "ocr_device": self.cfg.compute.ocr_device,
        }
        return hardware.compute_status_dict(caps, plan, requested)

    def missing_components(self) -> list[str]:
        with self._hw_lock:
            caps = self._caps
        missing: list[str] = []
        if not caps.llama_bin:
            missing.append("llama-server")
        if not caps.ffmpeg_bin:
            missing.append("ffmpeg")
        if not caps.ort_providers:
            missing.append("onnxruntime")
        if not self.cfg.text_model.is_file():
            missing.append(config.TEXT_MODEL_NAME)
        if not self.cfg.mmproj_model.is_file():
            missing.append(config.MMPROJ_MODEL_NAME)
        return missing

    def semantic_available(self) -> bool:
        mode = self.cfg.daemon.query_embedder
        if mode == "disabled":
            return False
        if mode == "external":
            return bool(self.cfg.daemon.external_embed_url)
        with self._hw_lock:
            has_bin = bool(self._caps.llama_bin)
        return has_bin and self.cfg.text_model.is_file()

    def multimodal_available(self) -> bool:
        with self._hw_lock:
            has_bin = bool(self._caps.llama_bin)
        return has_bin and self.cfg.text_model.is_file() and self.cfg.mmproj_model.is_file()

    def reload(self, force: bool = False) -> bool:
        with self._ver_lock:
            if not self.cfg.db.exists():
                self._close_ver_con_locked()
                if force or self.state.files:
                    self.state = State()
                    self.state_loaded_at = _utc_now_iso()
                    return True
                return False
            try:
                st_stat = self.cfg.db.stat()
                ino = (st_stat.st_dev, st_stat.st_ino)
                if self._ver_con is None or self._db_ino != ino:
                    self._close_ver_con_locked()
                    self._ver_con = db.connect(self.cfg.db, readonly=True)
                    self._db_ino = ino
                    self._data_version = None
                ver = self._ver_con.execute("PRAGMA data_version").fetchone()[0]
            except (OSError, sqlite3.Error):
                self._close_ver_con_locked()
                ver = None
            if not force and ver is not None and ver == self._data_version:
                return False
            t0 = time.monotonic()
            try:
                st = load_state(self.cfg.db, strict=True, con=self._ver_con)
            except sqlite3.OperationalError as err:
                self._close_ver_con_locked()
                self.log(f"reload deferred: {err}")
                return False
            if self._ver_con is not None:
                try:
                    self._ver_con.execute("PRAGMA shrink_memory")
                except sqlite3.Error:
                    pass
            self.state = st
            self._data_version = ver
            self.state_loaded_at = _utc_now_iso()
            self.log(
                f"state loaded: files={len(st.files)} vectors={len(st.V)} texts={len(st.corpus)} "
                f"in {time.monotonic() - t0:.2f}s"
            )
            return True

    def _current_throughput_eta(self, pending_count: int) -> tuple[float | None, float | None]:
        elapsed = max(0.001, time.monotonic() - self._run_started_mono) if self._run_started_mono > 0 else 0.0
        if self._run_completed <= 0 or elapsed <= 0.0:
            return None, None
        rate = self._run_completed / elapsed
        rem = max(0, pending_count)
        eta = (rem / rate) if rate > 0 else None
        return round(rate, 3), (round(eta, 1) if eta is not None else None)

    def status_snapshot(self) -> dict[str, Any]:
        totals = {
            "discovered": 0,
            "indexed": 0,
            "pending": 0,
            "deferred": 0,
            "errors": 0,
            "skipped": 0,
            "segments": 0,
        }
        roots_list: list[dict[str, Any]] = []
        if self.cfg.db.exists():
            con = db.connect(self.cfg.db, readonly=True)
            try:
                totals = db.status_counts(con)["totals"]
                roots_list = db.list_roots(con)
            except sqlite3.Error:
                pass
            finally:
                con.close()

        with self._idx_lock:
            state = self._indexer_state
            paused = self._paused
            stage = self._indexer_stage
            run_id = self._run_id
            started_at = self._run_started_at
            last_finished = self._last_finished_at
            last_exit = self.last_exit
            queued = self._run_queued
            completed = self._run_completed
            failed = self._run_failed
            skipped = self._run_skipped
            unc_ok = self._uncommitted_ok
            unc_err = self._uncommitted_err
            unc_skip = self._uncommitted_skip
            unc_roots = {rid: list(vals) for rid, vals in self._uncommitted_by_root.items()}
            active_file = dict(self._active_file) if self._active_file is not None else None

            if state == "indexing" and (unc_ok or unc_err or unc_skip):
                totals = dict(totals)
                avail = max(0, int(totals["pending"]))
                add_ok = min(avail, unc_ok)
                avail -= add_ok
                add_err = min(avail, unc_err)
                avail -= add_err
                add_skip = min(avail, unc_skip)
                totals["indexed"] += add_ok
                totals["errors"] += add_err
                totals["skipped"] += add_skip
                totals["pending"] -= add_ok + add_err + add_skip
                if unc_roots:
                    updated_roots: list[dict[str, Any]] = []
                    for r in roots_list:
                        r_copy = dict(r)
                        rid = r_copy.get("id")
                        if isinstance(rid, int) and rid in unc_roots:
                            rok, rerr, rskip = unc_roots[rid]
                            rav = max(0, int(r_copy.get("pending", 0)))
                            a_ok = min(rav, rok)
                            rav -= a_ok
                            a_err = min(rav, rerr)
                            rav -= a_err
                            a_skip = min(rav, rskip)
                            r_copy["indexed"] = int(r_copy.get("indexed", 0)) + a_ok
                            r_copy["errors"] = int(r_copy.get("errors", 0)) + a_err
                            r_copy["skipped"] = int(r_copy.get("skipped", 0)) + a_skip
                            r_copy["pending"] = int(r_copy.get("pending", 0)) - (a_ok + a_err + a_skip)
                        updated_roots.append(r_copy)
                    roots_list = updated_roots

            rate, eta = (
                self._current_throughput_eta(totals["pending"])
                if state in ("scanning", "indexing")
                else (None, None)
            )

        active_block: dict[str, Any] | None = None
        if active_file is not None or state in ("scanning", "indexing"):
            active_block = {
                "stage": (active_file or {}).get("stage", stage),
                "path": (active_file or {}).get("path", ""),
                "root_id": (active_file or {}).get("root_id"),
                "kind": (active_file or {}).get("kind", ""),
                "sample_step": (active_file or {}).get("sample_step"),
                "frames_done": (active_file or {}).get("frames_done"),
                "frames_total": (active_file or {}).get("frames_total"),
                "current": completed,
                "total": queued,
                "rate_per_s": rate,
                "eta_s": eta,
                "started_at": started_at,
            }

        comp = self.compute_status()
        missing = self.missing_components()
        return {
            "daemon": {
                "pid": os.getpid(),
                "instance_id": self.secret.instance_id if self.secret else "",
                "mode": self.mode,
                "uptime_s": round(time.monotonic() - self.started_mono, 2),
                "state_loaded_at": self.state_loaded_at,
                "semantic_available": self.semantic_available(),
                "multimodal_query_available": self.multimodal_available(),
                "compute": comp,
                "log_paths": {k: str(v) for k, v in self.cfg.log_paths.items()},
                "missing_components": missing,
                "warnings": list(comp.get("warnings", [])),
            },
            "indexer": {
                "state": state,
                "paused": paused,
                "stage": stage,
                "run_id": run_id,
                "started_at": started_at,
                "last_finished_at": last_finished,
                "last_exit": last_exit,
                "last_exit_code": last_exit,
                "totals": totals,
                "active": active_block,
                "current_run": {
                    "queued": queued,
                    "completed": completed,
                    "failed": failed,
                    "skipped": skipped,
                    "active_file": active_file,
                    "throughput_files_per_sec": rate,
                    "eta_seconds": eta,
                },
            },
            "roots": roots_list,
        }

    def health_payload(self, nonce: str | None = None) -> dict[str, Any]:
        sec = self.secret
        proof: str | None = None
        if nonce is not None and sec is not None:
            proof = auth.compute_health_proof(sec.token, nonce, sec.instance_id, sec.pid, sec.port)
        comp = self.compute_status()
        return {
            "ok": True,
            "protocol_version": auth.PROTOCOL_VERSION,
            "daemon_version": DAEMON_VERSION,
            "pid": os.getpid(),
            "instance_id": sec.instance_id if sec else "",
            "data_dir": str(self.cfg.data_dir),
            "data_dir_id": self.cfg.data_dir_id,
            "mode": self.mode,
            "started_at": self.started_at_iso,
            "uptime_s": round(time.monotonic() - self.started_mono, 2),
            "semantic_available": self.semantic_available(),
            "multimodal_query_available": self.multimodal_available(),
            "compute": {
                "active_embed": comp["active_embed"],
                "active_ocr": comp["active_ocr"],
            },
            "proof": proof,
        }

    def _sync_db_back_to_config(self, con: sqlite3.Connection) -> None:
        if self.roots_override:
            return
        enabled_paths: list[Path] = []
        disabled_paths: list[Path] = []
        id_to_path: dict[int, str] = {}
        for rid, rpath, en in con.execute("SELECT id, path, enabled FROM roots ORDER BY id"):
            p_str = str(rpath)
            id_to_path[int(rid)] = p_str
            if en:
                enabled_paths.append(Path(p_str))
            else:
                disabled_paths.append(Path(p_str))
        rules = sampling.load_rules_from_db(con)
        self.cfg.roots = enabled_paths
        self.cfg.disabled_roots = disabled_paths
        self.cfg.sample_rates = sampling.config_from_rules(rules, id_to_path)
        config.save_config(self.cfg)

    def _emit_indexer_state(self) -> None:
        snap = self.status_snapshot()
        self.sse.publish(
            "indexer.state",
            {
                "state": snap["indexer"]["state"],
                "paused": snap["indexer"]["paused"],
                "stage": snap["indexer"]["stage"],
                "totals": snap["indexer"]["totals"],
                "active": snap["indexer"]["active"],
                "current_run": snap["indexer"]["current_run"],
                "last_exit": snap["indexer"]["last_exit"],
                "roots": snap["roots"],
            },
            coalescable=False,
        )

    def _emit_indexer_progress(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_progress_emit) < PROGRESS_THROTTLE_S:
            return
        self._last_progress_emit = now
        snap = self.status_snapshot()
        self.sse.publish(
            "indexer.progress",
            {
                "state": snap["indexer"]["state"],
                "totals": snap["indexer"]["totals"],
                "active": snap["indexer"]["active"],
                "current_run": snap["indexer"]["current_run"],
                "roots": snap["roots"],
            },
            coalescable=True,
        )

    def pause_indexer(self) -> dict[str, Any]:
        with self._idx_lock:
            self._paused = True
            self._stop_requested_for_run = True
            self._indexer_state = "paused"
            self._indexer_stage = "paused"
            proc = self.proc
        if proc is not None:
            self._send_worker_stop(proc)
        self._emit_indexer_state()
        return {"paused": True, "state": "paused"}

    def resume_indexer(self) -> dict[str, Any]:
        with self._idx_lock:
            self._paused = False
            self._indexer_state = "idle"
            self._indexer_stage = "idle"
        self.mark_dirty()
        self._emit_indexer_state()
        return {"paused": False, "state": self._indexer_state}

    def _send_worker_stop(self, proc: subprocess.Popen[Any]) -> None:
        if proc.poll() is not None:
            return
        stdin = proc.stdin
        if stdin is not None and not stdin.closed:
            try:
                stdin.write(b'{"cmd":"stop"}\n')
                stdin.flush()
            except (OSError, ValueError):
                pass
            try:
                stdin.close()
            except (OSError, ValueError):
                pass

    def stop_indexer(self) -> None:
        with self._idx_lock:
            self._stop_requested_for_run = True
            p = self.proc
        if p is None or p.poll() is not None:
            return
        self._send_worker_stop(p)
        try:
            p.wait(timeout=5.0)
            return
        except subprocess.TimeoutExpired:
            pass
        if os.name != "nt" and hasattr(signal, "SIGTERM"):
            try:
                p.send_signal(signal.SIGTERM)
            except OSError:
                pass
        try:
            p.wait(timeout=STOP_WAIT)
        except subprocess.TimeoutExpired:
            try:
                p.kill()
                p.wait(timeout=5.0)
            except OSError:
                pass

    # --- watcher -----------------------------------------------------------------

    def _enabled_watch_roots(self) -> tuple[Path, ...]:
        if not self.cfg.db.exists():
            return tuple(r for r in self.cfg.roots if r.is_dir())
        con = db.connect(self.cfg.db, readonly=True)
        try:
            rows = con.execute("SELECT path FROM roots WHERE enabled = 1 ORDER BY id").fetchall()
        except sqlite3.Error:
            return tuple(r for r in self.cfg.roots if r.is_dir())
        finally:
            con.close()
        return tuple(Path(str(r[0])) for r in rows if Path(str(r[0])).is_dir())

    def watch(self) -> None:
        force_polling = False
        while not self.stop.is_set():
            self._watch_stop.clear()
            roots = self._enabled_watch_roots()
            if not roots:
                self._watch_stop.wait(ROOT_POLL_S)
                continue
            try:
                for changes in watchfiles.watch(
                    *(str(r) for r in roots),
                    debounce=WATCH_DEBOUNCE_MS,
                    recursive=True,
                    stop_event=self._watch_stop,
                    force_polling=force_polling,
                ):
                    if self.stop.is_set() or self._watch_stop.is_set():
                        break
                    for change, path in changes:
                        if config.is_watched_path(
                            path,
                            roots,
                            is_deleted=(change == watchfiles.Change.deleted),
                        ):
                            self.mark_dirty()
                            break
            except OSError as exc:
                if not force_polling:
                    force_polling = True
                    self.log(f"file watcher OS error ({exc}); falling back to polling")
                else:
                    self.log(f"file watcher error: {exc}")
                    self._watch_stop.wait(ROOT_POLL_S)
            except Exception as exc:
                self.log(f"file watcher unexpected error: {exc}")
                self._watch_stop.wait(ROOT_POLL_S)

    # --- indexer worker supervision ----------------------------------------------

    def _handle_worker_event(self, ev: dict[str, Any]) -> None:
        kind = ev.get("event")
        if kind == "scan_start":
            with self._idx_lock:
                self._indexer_state = "scanning"
                self._indexer_stage = "scanning"
            self._emit_indexer_state()
        elif kind == "scan_complete":
            with self._idx_lock:
                self._run_queued = int(ev.get("queued") or 0)
                self._uncommitted_ok = 0
                self._uncommitted_err = 0
                self._uncommitted_skip = 0
                self._uncommitted_by_root.clear()
                self._indexer_state = "indexing" if self._run_queued > 0 else "idle"
                self._indexer_stage = "indexing" if self._run_queued > 0 else "idle"
            self._emit_indexer_state()
        elif kind == "file_start":
            with self._idx_lock:
                self._indexer_state = "indexing"
                self._indexer_stage = str(ev.get("stage") or "extract")
                self._active_file = {
                    "path": ev.get("path", ""),
                    "root_id": ev.get("root_id"),
                    "kind": ev.get("kind", ""),
                    "stage": self._indexer_stage,
                    "sample_step": ev.get("sample_step"),
                    "frames_done": None,
                    "frames_total": None,
                }
                if ev.get("path") and isinstance(ev.get("size"), int) and isinstance(ev.get("mtime_ns"), int):
                    self._last_active_ident = (str(ev["path"]), int(ev["size"]), int(ev["mtime_ns"]))
            self._emit_indexer_progress()
        elif kind == "frame_progress":
            with self._idx_lock:
                if self._active_file is not None and self._active_file.get("path") == ev.get("path"):
                    self._active_file["frames_done"] = ev.get("frames_done")
                    self._active_file["frames_total"] = ev.get("frames_total")
            self._emit_indexer_progress()
        elif kind == "file_done":
            with self._idx_lock:
                self._run_completed += 1
                self._uncommitted_ok += 1
                rid = ev.get("root_id")
                if isinstance(rid, int):
                    self._uncommitted_by_root.setdefault(rid, [0, 0, 0])[0] += 1
                if self._last_active_ident and self._last_active_ident[0] == ev.get("path"):
                    self._crash_counts.pop(self._last_active_ident, None)
                    self._last_active_ident = None
            self._emit_indexer_progress()
        elif kind == "file_error":
            with self._idx_lock:
                self._run_completed += 1
                self._run_failed += 1
                self._uncommitted_err += 1
                rid = ev.get("root_id")
                if isinstance(rid, int):
                    self._uncommitted_by_root.setdefault(rid, [0, 0, 0])[1] += 1
                if self._last_active_ident and self._last_active_ident[0] == ev.get("path"):
                    self._crash_counts.pop(self._last_active_ident, None)
                    self._last_active_ident = None
            self.sse.publish("indexer.file_failed", ev, coalescable=False)
            self._emit_indexer_progress()
        elif kind == "file_skipped":
            with self._idx_lock:
                self._run_completed += 1
                self._run_skipped += 1
                self._uncommitted_skip += 1
                rid = ev.get("root_id")
                if isinstance(rid, int):
                    self._uncommitted_by_root.setdefault(rid, [0, 0, 0])[2] += 1
                if self._last_active_ident and self._last_active_ident[0] == ev.get("path"):
                    self._crash_counts.pop(self._last_active_ident, None)
                    self._last_active_ident = None
            self.sse.publish("indexer.file_failed", ev, coalescable=False)
            self._emit_indexer_progress()
        elif kind == "batch_committed":
            with self._idx_lock:
                self._uncommitted_ok = 0
                self._uncommitted_err = 0
                self._uncommitted_skip = 0
                self._uncommitted_by_root.clear()
            self._emit_indexer_progress(force=True)

    def _record_poison_file_crash(self, ident: tuple[str, int, int], rc: int) -> bool:
        count = self._crash_counts.get(ident, 0) + 1
        self._crash_counts[ident] = count
        if count < 2:
            self.log(f"indexer worker crashed (rc={rc}) on {ident[0]} (strike {count}/2)")
            return False
        path_str, size, mtime_ns = ident
        msg = f"indexer worker crashed (exit {rc})"
        self.log(f"poison-file guard marking error after 2 crashes: {path_str}")
        now_s = int(time.time())
        quarantined = False
        with self._db_write_lock:
            con = db.connect(self.cfg.db)
            try:
                with db.transaction(con):
                    cur = con.execute(
                        "UPDATE files SET size = ?, mtime_ns = ?, status = 'error', error = ?, "
                        "thumb = NULL, sample_step_ms = NULL, needs_reindex = 0, indexed_at = ? "
                        "WHERE path = ?",
                        (size, mtime_ns, msg, now_s, path_str),
                    )
                    if cur.rowcount > 0:
                        row = con.execute("SELECT id FROM files WHERE path = ?", (path_str,)).fetchone()
                        if row is not None:
                            con.execute("DELETE FROM segments WHERE file_id = ?", (int(row[0]),))
                        quarantined = True
                    else:
                        ext = os.path.splitext(path_str)[1].lower()
                        kind = config.EXT_KIND.get(ext, "unknown")
                        enabled_roots = [
                            (int(rid), str(rpath))
                            for rid, rpath in con.execute(
                                "SELECT id, path FROM roots WHERE enabled = 1 ORDER BY id"
                            )
                        ]
                        rid = sampling.RootMatcher(enabled_roots).match(path_str) if enabled_roots else None
                        dev = ino = 0
                        try:
                            st = os.stat(platform_proc.win_long_path(path_str))
                            dev, ino = st.st_dev, st.st_ino
                        except OSError:
                            pass
                        cur_ins = con.execute(
                            "INSERT INTO files(path, root_id, kind, ext, size, mtime_ns, dev, ino, "
                            "status, error, thumb, sample_step_ms, needs_reindex, indexed_at) "
                            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'error', ?, NULL, NULL, 0, ?)",
                            (path_str, rid, kind, ext, size, mtime_ns, dev, ino, msg, now_s),
                        )
                        quarantined = cur_ins.rowcount > 0
            finally:
                con.close()
        if not quarantined:
            return False
        self._crash_counts.pop(ident, None)
        self.sse.publish("indexer.file_failed", {"path": path_str, "error": msg}, coalescable=False)
        return True

    def _run_worker_once(self) -> int:
        argv = [
            sys.executable,
            "-m",
            "mediadig",
            "index",
            "--worker-ipc",
            "--data-dir",
            str(self.cfg.data_dir),
            *self.passthrough,
        ]
        self.log(f"index run: {' '.join(argv)}")
        self.query_server.set_indexing(True)

        with self._idx_lock:
            self._run_id += 1
            self._run_started_at = _utc_now_iso()
            self._run_started_mono = time.monotonic()
            self._run_queued = 0
            self._run_completed = 0
            self._run_failed = 0
            self._run_skipped = 0
            self._uncommitted_ok = 0
            self._uncommitted_err = 0
            self._uncommitted_skip = 0
            self._uncommitted_by_root.clear()
            self._active_file = None
            self._last_active_ident = None
            self._stop_requested_for_run = False
            self._indexer_state = "scanning"
            self._indexer_stage = "scanning"

        self._emit_indexer_state()

        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **platform_proc.child_popen_kwargs(),
        )
        self._job_group.assign(proc)
        with self._idx_lock:
            self.proc = proc

        def _read_stderr() -> None:
            assert proc.stderr is not None
            for raw in iter(proc.stderr.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    self.log(line, source="indexer")

        def _read_stdout() -> None:
            assert proc.stdout is not None
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    self.log(line, source="indexer")
                    continue
                if isinstance(ev, dict):
                    self._handle_worker_event(ev)

        t_err = threading.Thread(target=_read_stderr, name="idx-stderr", daemon=True)
        t_out = threading.Thread(target=_read_stdout, name="idx-stdout", daemon=True)
        t_err.start()
        t_out.start()

        last_reload = time.monotonic()
        try:
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                if self.stop.is_set():
                    self.stop_indexer()
                    rc = proc.wait()
                    break
                now = time.monotonic()
                if now - last_reload >= RELOAD_EVERY:
                    if self.reload():
                        self.sse.publish("index.reloaded", {"totals": self.status_snapshot()["indexer"]["totals"]})
                    last_reload = now
                self.stop.wait(0.25)
        finally:
            t_out.join(timeout=5.0)
            t_err.join(timeout=5.0)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            self.query_server.set_indexing(False)

        rc = proc.returncode if proc.returncode is not None else config.EXIT_FATAL
        with self._idx_lock:
            self.proc = None
            self.last_exit = rc
            self._last_finished_at = _utc_now_iso()
            self._uncommitted_ok = 0
            self._uncommitted_err = 0
            self._uncommitted_skip = 0
            self._uncommitted_by_root.clear()
            self._active_file = None
            was_stopped = self._stop_requested_for_run or self.stop.is_set()
            last_ident = self._last_active_ident
            self._last_active_ident = None
            if self._paused:
                self._indexer_state = "paused"
                self._indexer_stage = "paused"
            elif rc in (config.EXIT_OK, config.EXIT_RETRY) or was_stopped:
                self._indexer_state = "idle"
                self._indexer_stage = "idle"
            else:
                self._indexer_state = "error"
                self._indexer_stage = "error"

        self.log(f"index run exited {rc}")
        if (
            not was_stopped
            and rc not in (config.EXIT_OK, config.EXIT_RETRY, config.EXIT_FATAL, 143)
            and last_ident is not None
        ):
            self._record_poison_file_crash(last_ident, rc)
            self.mark_dirty()

        if self.reload():
            self.sse.publish("index.reloaded", {"totals": self.status_snapshot()["indexer"]["totals"]})

        self._emit_indexer_state()
        return rc

    def schedule(self) -> None:
        run_now = self.start_indexer
        retry_at: float | None = None
        while not self.stop.is_set():
            self._wake.clear()
            if self.stop.is_set():
                break
            if self._paused:
                self._wake.wait(1.0)
                continue
            now = time.monotonic()
            if run_now or self.dirty.is_set() or (retry_at is not None and now >= retry_at):
                self.dirty.clear()
                run_now, retry_at = False, None
                rc = self._run_worker_once()
                if self._paused or self.stop.is_set():
                    continue
                if rc == config.EXIT_RETRY:
                    retry_at = time.monotonic() + RETRY_DEFERRED
                elif rc != config.EXIT_OK:
                    retry_at = time.monotonic() + RETRY_FATAL
                continue
            wait_s = max(0.05, retry_at - now) if retry_at is not None else 5.0
            self._wake.wait(wait_s)


def _parse_sample_rate_payload(
    con: sqlite3.Connection,
    payload: dict[str, Any],
) -> sampling.SampleRateRules:
    """Accept both canonical (global_default/by_root/default) and GUI (default_seconds/directories/default_seconds) keys."""
    if not isinstance(payload, dict):
        raise sampling.SampleRateError("invalid_sample_rate", "payload must be a JSON object")

    root_rows = [(int(r[0]), str(r[1])) for r in con.execute("SELECT id, path FROM roots")]
    valid_ids = {rid for rid, _ in root_rows}
    norm_path_to_id = {config.normalize_path(rpath): rid for rid, rpath in root_rows}

    raw_default = payload.get("global_default")
    if raw_default is None and "default_seconds" in payload:
        raw_default = payload["default_seconds"]
    if raw_default is None:
        raw_default = sampling.step_ms_to_seconds(config.DEFAULT_SAMPLE_STEP_MS)
    global_default_ms = sampling.validate_step_seconds(raw_default)

    raw_by_ext = payload.get("by_ext") if "by_ext" in payload else payload.get("extensions", {})
    if raw_by_ext is None:
        raw_by_ext = {}
    if not isinstance(raw_by_ext, dict):
        raise sampling.SampleRateError("invalid_sample_rate", "by_ext must be an object")
    by_ext: dict[str, int] = {}
    for k, v in raw_by_ext.items():
        if v is None:
            continue
        by_ext[sampling.validate_ext(k)] = sampling.validate_step_seconds(v)

    raw_roots = payload.get("by_root") if "by_root" in payload else payload.get("directories", {})
    if raw_roots is None:
        raw_roots = {}
    if not isinstance(raw_roots, dict):
        raise sampling.SampleRateError("invalid_sample_rate", "by_root/directories must be an object")

    by_root: dict[int, sampling.RootSampleRates] = {}
    for rkey, rval in raw_roots.items():
        rid: int | None = None
        if isinstance(rkey, int) and not isinstance(rkey, bool):
            rid = rkey if rkey in valid_ids else None
        elif isinstance(rkey, str):
            if rkey.isdigit() and int(rkey) in valid_ids:
                rid = int(rkey)
            else:
                rid = norm_path_to_id.get(config.normalize_path(rkey))
        if rid is None:
            raise sampling.SampleRateError("invalid_root", f"unknown root key: {rkey!r}")
        if rval is None:
            continue
        if not isinstance(rval, dict):
            raise sampling.SampleRateError("invalid_sample_rate", f"rule for root {rkey!r} must be an object")

        raw_rdef = rval["default"] if "default" in rval else rval.get("default_seconds")
        r_default = sampling.validate_step_seconds(raw_rdef) if raw_rdef is not None else None

        raw_rext = rval.get("by_ext") if "by_ext" in rval else rval.get("extensions", {})
        if raw_rext is None:
            raw_rext = {}
        if not isinstance(raw_rext, dict):
            raise sampling.SampleRateError("invalid_sample_rate", f"by_ext for root {rkey!r} must be an object")
        r_ext: dict[str, int] = {}
        for ek, ev in raw_rext.items():
            if ev is None:
                continue
            r_ext[sampling.validate_ext(ek)] = sampling.validate_step_seconds(ev)
        if r_default is not None or r_ext:
            by_root[rid] = sampling.RootSampleRates(default_ms=r_default, by_ext=r_ext)

    return sampling.SampleRateRules(global_default_ms=global_default_ms, by_ext=by_ext, by_root=by_root)


def _format_sample_rates_api(con: sqlite3.Connection, rules: sampling.SampleRateRules) -> dict[str, Any]:
    id_to_path = {int(r[0]): str(r[1]) for r in con.execute("SELECT id, path FROM roots")}
    base = sampling.rules_to_api_dict(rules)
    by_root_enriched: dict[str, dict[str, Any]] = {}
    directories: dict[str, dict[str, Any]] = {}
    for rid_str, entry in base["by_root"].items():
        rid = int(rid_str)
        by_root_enriched[rid_str] = {
            "default": entry["default"],
            "default_seconds": entry["default"],
            "by_ext": entry["by_ext"],
        }
        rpath = id_to_path.get(rid)
        if rpath is not None:
            directories[rpath] = {
                "default_seconds": entry["default"],
                "by_ext": entry["by_ext"],
            }
    return {
        "global_default": base["global_default"],
        "default_seconds": base["global_default"],
        "by_ext": base["by_ext"],
        "by_root": by_root_enriched,
        "directories": directories,
        "supported_extensions": sorted(config.SAMPLEABLE_EXTS),
    }


class LoopbackHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = False
    app: App

    def server_bind(self) -> None:
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: LoopbackHTTPServer

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(30.0)

    def log_message(self, format: str, *args: Any) -> None:
        # Never log Authorization headers or query parameters.
        path_only = urlsplit(getattr(self, "path", "")).path
        cmd = getattr(self, "command", "-")
        code = args[1] if len(args) >= 2 else "-"
        self.server.app.log(f"http {cmd} {path_only} -> {code}", emit_sse=False)

    def _send_security_headers(self, cache_control: str = "no-store") -> None:
        for k, v in auth.SECURITY_RESPONSE_HEADERS.items():
            if k == "Cache-Control":
                self.send_header(k, cache_control)
            else:
                self.send_header(k, v)

    def _json(self, code: int, obj: dict[str, Any], *, extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_security_headers()
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _error(
        self,
        status: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        err: dict[str, Any] = {"code": code, "message": message}
        if details is not None:
            err["details"] = details
        self._json(status, {"error": err}, extra_headers=extra_headers)

    def _binary(self, data: bytes, content_type: str, etag: str) -> None:
        inm = self.headers.get("If-None-Match")
        quoted_etag = f'"{etag}"'
        if inm and (inm.strip() == quoted_etag or inm.strip() == etag):
            self.send_response(304)
            self.send_header("ETag", quoted_etag)
            self.send_header("Content-Length", "0")
            self._send_security_headers("private, max-age=3600")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("ETag", quoted_etag)
        self._send_security_headers("private, max-age=3600")
        self.end_headers()
        self.wfile.write(data)

    def _preflight(self) -> tuple[str, dict[str, list[str]]] | None:
        app = self.server.app
        bound_port = int(self.server.server_address[1])

        host = self.headers.get("Host")
        if host is None:
            self._error(400, "missing_host", "Host header is required")
            return None
        if not auth.validate_host_header(host, bound_port):
            self._error(403, "invalid_host", "Host header does not match loopback bind address")
            return None
        if not auth.validate_origin_headers(self.headers):
            self._error(403, "origin_not_allowed", "Browser Origin and Sec-Fetch headers are not allowed")
            return None

        url = urlsplit(self.path)
        qs = parse_qs(url.query, keep_blank_values=True)
        if "token" in qs:
            self._error(
                401,
                "token_in_query_forbidden",
                "Bearer tokens must be sent in the Authorization header, never in URL queries",
                extra_headers={"WWW-Authenticate": 'Bearer realm="mediadig"'},
            )
            return None

        expected_token = app.secret.token if app.secret is not None else ""
        if not auth.verify_bearer(self.headers.get("Authorization"), expected_token):
            self._error(
                401,
                "unauthorized",
                "Valid Bearer token required",
                extra_headers={"WWW-Authenticate": 'Bearer realm="mediadig"'},
            )
            return None

        app.touch_activity()
        return url.path, qs

    def _read_json_body(self) -> dict[str, Any] | None:
        cl_raw = self.headers.get("Content-Length")
        if cl_raw is None:
            if self.headers.get("Transfer-Encoding"):
                self._error(411, "length_required", "Content-Length header is required")
                return None
            return {}
        try:
            length = int(cl_raw)
        except ValueError:
            self._error(400, "invalid_content_length", "Content-Length must be an integer")
            return None
        if length < 0:
            self._error(400, "invalid_content_length", "Content-Length must be non-negative")
            return None
        if length > MAX_REQUEST_BODY:
            self._error(413, "payload_too_large", f"Request body exceeds {MAX_REQUEST_BODY} bytes")
            return None
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._error(400, "invalid_json", f"Invalid JSON body: {exc}")
            return None
        if not isinstance(data, dict):
            self._error(400, "invalid_json", "JSON request body must be an object")
            return None
        return data

    # --- HTTP method entry points ------------------------------------------------

    def do_OPTIONS(self) -> None:
        self._error(403, "origin_not_allowed", "CORS preflight requests are not allowed")

    def do_GET(self) -> None:
        pre = self._preflight()
        if pre is None:
            return
        path, qs = pre
        app = self.server.app

        if path == "/v1/health":
            nonce = self.headers.get("X-Mediadig-Nonce")
            try:
                payload = app.health_payload(nonce=nonce)
            except ValueError as exc:
                return self._error(400, "invalid_nonce", str(exc))
            return self._json(200, payload)

        if path == "/v1/status":
            return self._json(200, app.status_snapshot())

        if path == "/v1/events":
            return self._handle_sse()

        if path == "/v1/daemon/logs":
            source = qs.get("source", ["daemon"])[0]
            try:
                tail = int(qs.get("tail", ["200"])[0])
                data = app.read_logs(source=source, tail=tail)
            except ValueError as exc:
                return self._error(400, "invalid_params", str(exc))
            return self._json(200, data)

        if path == "/v1/config":
            return self._handle_get_config()

        if path == "/v1/config/sample-rates":
            return self._handle_get_sample_rates()

        if path == "/v1/roots":
            con = db.connect(app.cfg.db, readonly=True)
            try:
                roots = db.list_roots(con)
            finally:
                con.close()
            return self._json(200, {"roots": roots})

        if path == "/v1/indexer/files":
            return self._handle_indexer_files(qs)

        if path == "/v1/search":
            return self._handle_search(qs)

        m_file = _ROUTE_FILE_ID.match(path)
        if m_file:
            return self._handle_get_file(int(m_file.group(1)))

        m_asset = _ROUTE_FILE_ASSET.match(path)
        if m_asset:
            return self._handle_file_asset(int(m_asset.group(1)), m_asset.group(2), qs)

        return self._error(404, "not_found", f"Unknown endpoint: {path}")

    def do_POST(self) -> None:
        pre = self._preflight()
        if pre is None:
            return
        path, _qs = pre
        body = self._read_json_body()
        if body is None:
            return
        app = self.server.app

        if path == "/v1/daemon/shutdown":
            # Never call srv.shutdown() inside a handler thread; wake the main loop instead.
            app.request_stop()
            return self._json(202, {"stopping": True})

        if path == "/v1/indexer/scan":
            return self._handle_indexer_scan(body)

        if path == "/v1/indexer/pause":
            return self._json(200, app.pause_indexer())

        if path == "/v1/indexer/resume":
            return self._json(200, app.resume_indexer())

        if path == "/v1/indexer/retry":
            return self._handle_indexer_retry(body)

        if path == "/v1/roots":
            return self._handle_add_root(body)

        m_reidx = _ROUTE_ROOT_REINDEX.match(path)
        if m_reidx:
            return self._handle_reindex_root(int(m_reidx.group(1)), body)

        if path == "/v1/config/sample-rates/preview":
            return self._handle_preview_sample_rates(body)

        if path == "/v1/config/reload":
            return self._handle_reload_config()

        if path == "/v1/search/similar":
            return self._handle_search_similar(body)

        return self._error(404, "not_found", f"Unknown endpoint: {path}")

    def do_PUT(self) -> None:
        pre = self._preflight()
        if pre is None:
            return
        path, _qs = pre
        body = self._read_json_body()
        if body is None:
            return

        if path == "/v1/config/sample-rates":
            return self._handle_put_sample_rates(body)

        return self._error(404, "not_found", f"Unknown endpoint: {path}")

    def do_PATCH(self) -> None:
        pre = self._preflight()
        if pre is None:
            return
        path, _qs = pre
        body = self._read_json_body()
        if body is None:
            return

        if path == "/v1/config":
            return self._handle_patch_config(body)

        m_root = _ROUTE_ROOT_ID.match(path)
        if m_root:
            return self._handle_patch_root(int(m_root.group(1)), body)

        return self._error(404, "not_found", f"Unknown endpoint: {path}")

    def do_DELETE(self) -> None:
        pre = self._preflight()
        if pre is None:
            return
        path, qs = pre

        m_root = _ROUTE_ROOT_ID.match(path)
        if m_root:
            purge = qs.get("purge", ["true"])[0].lower() not in ("0", "false", "no")
            return self._handle_delete_root(int(m_root.group(1)), purge=purge)

        return self._error(404, "not_found", f"Unknown endpoint: {path}")

    # --- Endpoint implementations ------------------------------------------------

    def _write_sse_chunk(self, payload: bytes) -> None:
        self.wfile.write(f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n")
        self.wfile.flush()

    def _handle_sse(self) -> None:
        app = self.server.app
        snapshot = app.status_snapshot()
        sub = app.sse.subscribe_with_snapshot(self.connection, snapshot)
        if sub is None:
            return self._error(503, "too_many_sse_clients", "Maximum concurrent SSE clients reached")

        try:
            self.connection.settimeout(SSE_WRITE_TIMEOUT_S)
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self._send_security_headers("no-cache, no-store")
            self.end_headers()

            while True:
                try:
                    item = sub.q.get(timeout=SSE_KEEPALIVE_S)
                except queue.Empty:
                    if app.stop.is_set() or sub.closed.is_set():
                        break
                    self._write_sse_chunk(b": keepalive\n\n")
                    continue
                if item is None:
                    break
                seq, ev_name, data = item
                frame = f"id: {seq}\nevent: {ev_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                self._write_sse_chunk(frame.encode("utf-8"))
                if ev_name == "daemon.stopping":
                    break
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                pass
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            pass
        finally:
            app.sse.unsubscribe(sub)

    def _handle_get_config(self) -> None:
        app = self.server.app
        con = db.connect(app.cfg.db, readonly=True)
        try:
            rules = sampling.load_rules_from_db(con)
            sr = _format_sample_rates_api(con, rules)
        finally:
            con.close()
        return self._json(
            200,
            {
                "sample_rates": sr,
                "sample_rate_bounds": sampling.sample_rate_bounds_dict(),
                "compute": {
                    "device": app.cfg.compute.device,
                    "embed_device": app.cfg.compute.embed_device,
                    "ocr_device": app.cfg.compute.ocr_device,
                    **app.compute_status(),
                },
                "daemon": {
                    "keep_running_on_gui_exit": app.cfg.daemon.keep_running_on_gui_exit,
                    "auto_index_on_start": app.cfg.daemon.auto_index_on_start,
                    "query_embedder": app.cfg.daemon.query_embedder,
                    "query_embedder_idle_seconds": app.cfg.daemon.query_embedder_idle_seconds,
                    "external_embed_url": app.cfg.daemon.external_embed_url,
                },
                "max_media_seconds": app.cfg.max_media_seconds,
            },
        )

    def _handle_get_sample_rates(self) -> None:
        app = self.server.app
        con = db.connect(app.cfg.db, readonly=True)
        try:
            rules = sampling.load_rules_from_db(con)
            sr = _format_sample_rates_api(con, rules)
        finally:
            con.close()
        return self._json(
            200,
            {
                "sample_rates": sr,
                "sample_rate_bounds": sampling.sample_rate_bounds_dict(),
                **sr,
            },
        )

    def _handle_preview_sample_rates(self, body: dict[str, Any]) -> None:
        app = self.server.app
        con = db.connect(app.cfg.db, readonly=True)
        try:
            try:
                proposed = _parse_sample_rate_payload(con, body)
            except sampling.SampleRateError as exc:
                return self._error(400, exc.code, exc.message)
            preview = sampling.preview_sample_rate_changes(con, proposed)
        finally:
            con.close()
        return self._json(200, preview)

    def _handle_put_sample_rates(self, body: dict[str, Any]) -> None:
        app = self.server.app
        apply_reindex = bool(body.get("apply_reindex", True))
        with app._db_write_lock:
            con = db.connect(app.cfg.db)
            try:
                try:
                    new_rules = _parse_sample_rate_payload(con, body)
                except sampling.SampleRateError as exc:
                    return self._error(400, exc.code, exc.message)
                preview = sampling.preview_sample_rate_changes(con, new_rules)
                with db.transaction(con):
                    sampling.save_rules_to_db(con, new_rules)
                    db.rebalance_roots_and_sample_rates(con, new_rules)
                app._sync_db_back_to_config(con)
                sr_api = _format_sample_rates_api(con, new_rules)
                totals = db.status_counts(con)["totals"]
                has_pending = (totals["pending"] + totals["deferred"]) > 0
            finally:
                con.close()

        app.sse.publish("config.changed", {"sample_rates": sr_api})
        app._emit_indexer_state()
        with app._idx_lock:
            proc = app.proc
            worker_active = proc is not None and (not hasattr(proc, "poll") or proc.poll() is None)
        if apply_reindex and (preview["affected_files"] > 0 or worker_active or has_pending):
            app.mark_dirty()
        return self._json(
            200,
            {
                "sample_rates": sr_api,
                "affected_files": preview["affected_files"],
                "affected_by_root": preview["affected_by_root"],
            },
        )

    def _handle_patch_config(self, body: dict[str, Any]) -> None:
        app = self.server.app
        new_compute = app.cfg.compute
        new_daemon = app.cfg.daemon

        if "compute" in body:
            ct = body["compute"]
            if not isinstance(ct, dict):
                return self._error(400, "invalid_config", "compute must be an object")
            dev = _normalize_device_token(str(ct.get("device", new_compute.device)))
            emb = _normalize_device_token(str(ct.get("embed_device", new_compute.embed_device)))
            ocr = _normalize_device_token(str(ct.get("ocr_device", new_compute.ocr_device)), is_ocr=True)
            with app._hw_lock:
                caps = app._caps
            try:
                hardware.resolve_plan(caps, device=dev, embed_device=emb, ocr_device=ocr, multimodal=True)
            except ValueError as exc:
                return self._error(400, "invalid_compute_device", str(exc))
            new_compute = config.ComputeConfig(device=dev, embed_device=emb, ocr_device=ocr)

        if "daemon" in body:
            dt = body["daemon"]
            if not isinstance(dt, dict):
                return self._error(400, "invalid_config", "daemon must be an object")
            keep = dt.get("keep_running_on_gui_exit", new_daemon.keep_running_on_gui_exit)
            if not isinstance(keep, bool):
                return self._error(400, "invalid_config", "keep_running_on_gui_exit must be boolean")
            auto_idx = dt.get("auto_index_on_start", new_daemon.auto_index_on_start)
            if not isinstance(auto_idx, bool):
                return self._error(400, "invalid_config", "auto_index_on_start must be boolean")
            qm = str(dt.get("query_embedder", new_daemon.query_embedder))
            if qm not in ("managed", "external", "disabled"):
                return self._error(400, "invalid_config", "invalid query_embedder mode")
            idle_s = dt.get("query_embedder_idle_seconds", new_daemon.query_embedder_idle_seconds)
            if isinstance(idle_s, bool) or not isinstance(idle_s, int) or idle_s < 0:
                return self._error(400, "invalid_config", "query_embedder_idle_seconds must be int >= 0")
            try:
                ext_url = config.validate_external_embed_url(
                    dt.get("external_embed_url", new_daemon.external_embed_url)
                )
            except config.ConfigError as exc:
                return self._error(400, "invalid_config", str(exc))
            new_daemon = config.DaemonConfig(
                keep_running_on_gui_exit=keep,
                auto_index_on_start=auto_idx,
                query_embedder=qm,
                query_embedder_idle_seconds=idle_s,
                external_embed_url=ext_url,
            )

        app.cfg.compute = new_compute
        app.cfg.daemon = new_daemon
        if not app.roots_override:
            config.save_config(app.cfg)
        app.refresh_hardware()
        comp = app.compute_status()
        app.sse.publish("config.changed", {"compute": comp})
        return self._handle_get_config()

    def _handle_reload_config(self) -> None:
        app = self.server.app
        try:
            fresh = config.load(
                data_dir=app.cfg.data_dir,
                roots_override=app._override_roots,
                models_dir=app.cfg.models_dir_override,
            )
        except (config.ConfigError, sampling.SampleRateError, OSError) as exc:
            return self._error(400, "invalid_config", str(exc))
        app.cfg = fresh
        with app._db_write_lock:
            con = db.connect(app.cfg.db)
            try:
                rebal = db.sync_config_to_db(
                    con,
                    app.cfg,
                    prune_removed_roots=not app.roots_override,
                    disable_unlisted_roots=app.roots_override,
                )
                roots = db.list_roots(con)
            finally:
                con.close()
        app.refresh_hardware()
        if app.reload(force=True):
            app.sse.publish("index.reloaded", {"totals": app.status_snapshot()["indexer"]["totals"]})
        app.notify_roots_changed()
        app.sse.publish("roots.changed", {"roots": roots})
        app.sse.publish("config.changed", {"compute": app.compute_status()})
        return self._json(200, {"reloaded": True, **rebal})

    def _handle_add_root(self, body: dict[str, Any]) -> None:
        app = self.server.app
        raw_path = body.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return self._error(400, "invalid_path", "path must be a non-empty string")
        enabled = body.get("enabled", True)
        if not isinstance(enabled, bool):
            return self._error(400, "invalid_params", "enabled must be a boolean")

        canon = str(config.canonical_path(raw_path))
        norm = config.normalize_path(canon)
        raw_sr = body.get("sample_rates")

        with app._db_write_lock:
            con = db.connect(app.cfg.db)
            try:
                for _rid, existing in con.execute("SELECT id, path FROM roots"):
                    if config.normalize_path(str(existing)) == norm:
                        return self._error(409, "duplicate_root", f"Root already configured: {canon}")

                with db.transaction(con):
                    rid, rebal = db.upsert_root(con, canon, enabled=enabled, rebalance=True)
                    if isinstance(raw_sr, dict):
                        rules = sampling.load_rules_from_db(con)
                        try:
                            r_def_raw = raw_sr["default"] if "default" in raw_sr else raw_sr.get("default_seconds")
                            r_def = sampling.validate_step_seconds(r_def_raw) if r_def_raw is not None else None
                            r_ext_raw = raw_sr.get("by_ext") or {}
                            if not isinstance(r_ext_raw, dict):
                                raise sampling.SampleRateError("invalid_sample_rate", "by_ext must be an object")
                            r_ext = {
                                sampling.validate_ext(k): sampling.validate_step_seconds(v)
                                for k, v in r_ext_raw.items()
                                if v is not None
                            }
                        except sampling.SampleRateError as exc:
                            raise exc
                        new_by_root = dict(rules.by_root)
                        if r_def is not None or r_ext:
                            new_by_root[rid] = sampling.RootSampleRates(default_ms=r_def, by_ext=r_ext)
                        updated = replace(rules, by_root=new_by_root)
                        sampling.save_rules_to_db(con, updated)
                        rebal = db.rebalance_roots_and_sample_rates(con, updated)
                app._sync_db_back_to_config(con)
                roots = db.list_roots(con)
            except sampling.SampleRateError as exc:
                return self._error(400, exc.code, exc.message)
            finally:
                con.close()

        created = next((r for r in roots if r["id"] == rid), {"id": rid, "path": canon})
        if rebal.get("reassigned_files", 0) > 0 and app.reload(force=True):
            app.sse.publish("index.reloaded", {"totals": app.status_snapshot()["indexer"]["totals"]})
        app.notify_roots_changed()
        app.sse.publish("roots.changed", {"roots": roots})
        return self._json(201, {"root": created, **rebal})

    def _handle_patch_root(self, root_id: int, body: dict[str, Any]) -> None:
        app = self.server.app
        apply_reindex = bool(body.get("apply_reindex", True))
        with app._db_write_lock:
            con = db.connect(app.cfg.db)
            try:
                row = con.execute("SELECT id, path, enabled FROM roots WHERE id = ?", (root_id,)).fetchone()
                if row is None:
                    return self._error(404, "root_not_found", f"Root {root_id} not found")
                old_enabled = int(row[2])
                new_enabled = old_enabled
                if "enabled" in body:
                    if not isinstance(body["enabled"], bool):
                        return self._error(400, "invalid_params", "enabled must be a boolean")
                    new_enabled = 1 if body["enabled"] else 0

                with db.transaction(con):
                    con.execute("UPDATE roots SET enabled = ? WHERE id = ?", (new_enabled, root_id))
                    rules = sampling.load_rules_from_db(con)
                    if "sample_rates" in body:
                        raw_sr = body["sample_rates"]
                        new_by_root = dict(rules.by_root)
                        if raw_sr is None:
                            new_by_root.pop(root_id, None)
                        elif isinstance(raw_sr, dict):
                            r_def_raw = raw_sr["default"] if "default" in raw_sr else raw_sr.get("default_seconds")
                            r_def = sampling.validate_step_seconds(r_def_raw) if r_def_raw is not None else None
                            r_ext_raw = raw_sr.get("by_ext") or {}
                            if not isinstance(r_ext_raw, dict):
                                raise sampling.SampleRateError("invalid_sample_rate", "by_ext must be an object")
                            r_ext = {
                                sampling.validate_ext(k): sampling.validate_step_seconds(v)
                                for k, v in r_ext_raw.items()
                                if v is not None
                            }
                            if r_def is not None or r_ext:
                                new_by_root[root_id] = sampling.RootSampleRates(default_ms=r_def, by_ext=r_ext)
                            else:
                                new_by_root.pop(root_id, None)
                        else:
                            raise sampling.SampleRateError("invalid_sample_rate", "sample_rates must be an object or null")
                        rules = replace(rules, by_root=new_by_root)
                        sampling.save_rules_to_db(con, rules)
                    rebal = db.rebalance_roots_and_sample_rates(con, rules)
                app._sync_db_back_to_config(con)
                roots = db.list_roots(con)
                totals = db.status_counts(con)["totals"]
                has_pending = (totals["pending"] + totals["deferred"]) > 0
            except sampling.SampleRateError as exc:
                return self._error(400, exc.code, exc.message)
            finally:
                con.close()

        updated_root = next((r for r in roots if r["id"] == root_id), {"id": root_id})
        if app.reload(force=True):
            app.sse.publish("index.reloaded", {"totals": app.status_snapshot()["indexer"]["totals"]})
        enabled_changed = new_enabled != old_enabled
        with app._idx_lock:
            proc = app.proc
            worker_active = proc is not None and (not hasattr(proc, "poll") or proc.poll() is None)
        if enabled_changed:
            app.notify_roots_changed()
        elif "sample_rates" in body and apply_reindex and (
            rebal["queued_reindex"] > 0 or worker_active or has_pending
        ):
            app.mark_dirty()
        app.sse.publish("roots.changed", {"roots": roots})
        app._emit_indexer_state()
        return self._json(200, {"root": updated_root, "reindex_queued": rebal["queued_reindex"], **rebal})

    def _handle_delete_root(self, root_id: int, *, purge: bool) -> None:
        app = self.server.app
        with app._db_write_lock:
            con = db.connect(app.cfg.db)
            try:
                try:
                    res = db.delete_root(con, root_id, purge=purge)
                except KeyError:
                    return self._error(404, "root_not_found", f"Root {root_id} not found")
                if purge and res["purged_files"] > 0:
                    from mediadig.indexer import delete_orphan_thumbs

                    delete_orphan_thumbs(con, app.cfg.thumbs_dir)
                app._sync_db_back_to_config(con)
                roots = db.list_roots(con)
            finally:
                con.close()

        if app.reload(force=True):
            app.sse.publish("index.reloaded", {"totals": app.status_snapshot()["indexer"]["totals"]})
        app.notify_roots_changed()
        app.sse.publish("roots.changed", {"roots": roots})
        return self._json(200, res)

    def _handle_reindex_root(self, root_id: int, body: dict[str, Any]) -> None:
        app = self.server.app
        kinds = body.get("kinds")
        include_errors = bool(body.get("include_errors", True))
        if kinds is not None and (not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds)):
            return self._error(400, "invalid_params", "kinds must be a list of strings")

        with app._db_write_lock:
            con = db.connect(app.cfg.db)
            try:
                if con.execute("SELECT 1 FROM roots WHERE id = ?", (root_id,)).fetchone() is None:
                    return self._error(404, "root_not_found", f"Root {root_id} not found")
                where = ["root_id = ?"]
                params: list[Any] = [root_id]
                if not include_errors:
                    where.append("status = 'ok'")
                if kinds:
                    ph = ",".join("?" for _ in kinds)
                    where.append(f"kind IN ({ph})")
                    params.extend(k.lower() for k in kinds)
                with db.transaction(con):
                    cur = con.execute(
                        f"UPDATE files SET needs_reindex = 2, error = NULL WHERE {' AND '.join(where)}",
                        params,
                    )
                    queued = cur.rowcount
            finally:
                con.close()

        app.mark_dirty()
        app._emit_indexer_state()
        return self._json(202, {"queued_files": queued})

    def _handle_indexer_files(self, qs: dict[str, list[str]]) -> None:
        app = self.server.app
        raw_status = qs.get("status", [None])[0]
        statuses = [s for s in raw_status.split(",") if s.strip()] if raw_status else None
        raw_rid = qs.get("root_id", [None])[0]
        try:
            root_id = int(raw_rid) if raw_rid not in (None, "") else None
            limit = int(qs.get("limit", ["100"])[0])
            offset = int(qs.get("offset", ["0"])[0])
        except ValueError:
            return self._error(400, "invalid_params", "root_id, limit, and offset must be integers")
        kind = qs.get("kind", [None])[0]
        q_str = qs.get("q", [None])[0]

        con = db.connect(app.cfg.db, readonly=True)
        try:
            try:
                data = db.query_files(
                    con,
                    statuses=statuses,
                    root_id=root_id,
                    kind=kind,
                    q=q_str,
                    limit=limit,
                    offset=offset,
                )
            except ValueError as exc:
                return self._error(400, "invalid_params", str(exc))
        finally:
            con.close()
        return self._json(200, data)

    def _handle_indexer_scan(self, body: dict[str, Any]) -> None:
        app = self.server.app
        resume = bool(body.get("resume", False))
        if app._paused and not resume:
            return self._error(409, "indexer_paused", "Indexer is paused; resume before scanning")
        if resume and app._paused:
            app.resume_indexer()

        force = bool(body.get("force", body.get("force_reindex", False)))
        root_ids: list[int] = []
        if isinstance(body.get("root_id"), int) and not isinstance(body.get("root_id"), bool):
            root_ids = [int(body["root_id"])]
        elif isinstance(body.get("root_ids"), list):
            root_ids = [int(x) for x in body["root_ids"] if isinstance(x, int) and not isinstance(x, bool)]

        if force:
            with app._db_write_lock:
                con = db.connect(app.cfg.db)
                try:
                    with db.transaction(con):
                        if root_ids:
                            ph = ",".join("?" for _ in root_ids)
                            con.execute(
                                f"UPDATE files SET needs_reindex = 2, error = NULL WHERE root_id IN ({ph})",
                                root_ids,
                            )
                        else:
                            con.execute("UPDATE files SET needs_reindex = 2, error = NULL")
                finally:
                    con.close()

        app.mark_dirty()
        app._emit_indexer_state()
        return self._json(202, {"accepted": True, "queued_run": True})

    def _handle_indexer_retry(self, body: dict[str, Any]) -> None:
        app = self.server.app
        file_ids = body.get("file_ids")
        root_id = body.get("root_id")
        statuses = body.get("statuses")
        all_errors = bool(body.get("all_errors", False))
        scope = body.get("scope")

        target_statuses: list[str] = []
        if scope == "errors" or all_errors:
            target_statuses = ["error"]
        elif scope == "skipped":
            target_statuses = ["skipped"]
        elif scope == "all":
            target_statuses = ["error", "skipped"]
        elif isinstance(statuses, list) and statuses:
            for s in statuses:
                if s not in ("error", "skipped"):
                    return self._error(400, "invalid_params", f"invalid retry status: {s!r}")
                target_statuses.append(s)

        with app._db_write_lock:
            con = db.connect(app.cfg.db)
            try:
                with db.transaction(con):
                    if isinstance(file_ids, list) and file_ids:
                        clean_ids = [int(x) for x in file_ids if isinstance(x, int) and not isinstance(x, bool)]
                        if not clean_ids:
                            return self._error(400, "invalid_params", "file_ids must contain integers")
                        ph = ",".join("?" for _ in clean_ids)
                        cur = con.execute(
                            f"UPDATE files SET needs_reindex = 2, error = NULL WHERE id IN ({ph})",
                            clean_ids,
                        )
                        queued = cur.rowcount
                    else:
                        if not target_statuses:
                            target_statuses = ["error"]
                        where = [f"status IN ({','.join('?' for _ in target_statuses)})"]
                        params: list[Any] = list(target_statuses)
                        if isinstance(root_id, int) and not isinstance(root_id, bool):
                            where.append("root_id = ?")
                            params.append(root_id)
                        cur = con.execute(
                            f"UPDATE files SET needs_reindex = 2, error = NULL WHERE {' AND '.join(where)}",
                            params,
                        )
                        queued = cur.rowcount
            finally:
                con.close()

        app.mark_dirty()
        app._emit_indexer_state()
        return self._json(202, {"queued_files": queued})

    def _handle_search(self, qs: dict[str, list[str]]) -> None:
        app = self.server.app
        q = qs.get("q", [None])[0]
        if q is None:
            return self._error(400, "missing_q", "Query parameter 'q' is required")
        try:
            n = max(1, min(200, int(qs.get("n", ["20"])[0])))
            min_score = float(qs.get("min", ["0"])[0])
            if not math.isfinite(min_score):
                raise ValueError("min must be finite")
            raw_rid = qs.get("root_id", [None])[0]
            root_id = int(raw_rid) if raw_rid not in (None, "") else None
        except ValueError:
            return self._error(400, "invalid_params", "Invalid n, min, or root_id parameter")

        raw_kinds = qs.get("kinds", [None])[0]
        kinds = [k.strip().lower() for k in raw_kinds.split(",") if k.strip()] if raw_kinds else None
        match_mode = qs.get("match", ["all"])[0]
        try:
            res = search(
                app.state,
                q,
                n,
                min_score,
                app.embed,
                kinds=kinds,
                root_id=root_id,
                match=match_mode,
            )
        except ValueError as exc:
            return self._error(400, "invalid_params", str(exc))
        return self._json(200, res)

    def _handle_search_similar(self, body: dict[str, Any]) -> None:
        app = self.server.app
        fid = body.get("file_id")
        if isinstance(fid, bool) or not isinstance(fid, int):
            return self._error(400, "invalid_params", "file_id must be an integer")
        seg_id = body.get("segment_id")
        if seg_id is not None and (isinstance(seg_id, bool) or not isinstance(seg_id, int)):
            return self._error(400, "invalid_params", "segment_id must be an integer")
        n_raw = body.get("n", 30)
        if isinstance(n_raw, bool) or not isinstance(n_raw, int):
            return self._error(400, "invalid_params", "n must be an integer")
        n = max(1, min(200, n_raw))
        kinds = body.get("kinds")
        if kinds is not None and (not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds)):
            return self._error(400, "invalid_params", "kinds must be a list of strings")
        rid = body.get("root_id")
        if rid is not None and (isinstance(rid, bool) or not isinstance(rid, int)):
            return self._error(400, "invalid_params", "root_id must be an integer")

        try:
            res = search_similar(app.state, fid, segment_id=seg_id, n=n, kinds=kinds, root_id=rid)
        except KeyError as exc:
            return self._error(404, "not_found", str(exc))
        return self._json(200, res)

    def _handle_get_file(self, file_id: int) -> None:
        app = self.server.app
        con = db.connect(app.cfg.db, readonly=True)
        try:
            row = con.execute(
                "SELECT f.id, f.path, f.root_id, f.kind, f.ext, f.size, f.mtime_ns, f.status, "
                "f.error, f.thumb, f.sample_step_ms, f.needs_reindex, f.indexed_at "
                "FROM files f JOIN roots r ON r.id = f.root_id WHERE f.id = ? AND r.enabled = 1",
                (file_id,),
            ).fetchone()
            if row is None:
                return self._error(404, "file_not_found", f"File {file_id} not found")
            rules = sampling.load_rules_from_db(con)
            seg_rows = con.execute(
                "SELECT id, kind, t, page, text FROM segments WHERE file_id = ? ORDER BY page, t, id",
                (file_id,),
            ).fetchall()
        finally:
            con.close()

        fid, fpath, rid, kind, ext, size, mtime_ns, status, err, thumb, step_ms, needs, idx_at = row
        resolved_sr = (
            sampling.resolve_sample_step(rid, ext or os.path.splitext(fpath)[1], rules)
            if kind in config.MEDIA_KINDS
            else None
        )
        eff_step = resolved_sr.seconds if resolved_sr is not None else None
        sample_rate_info = (
            {"effective_seconds": resolved_sr.seconds, "source": resolved_sr.source}
            if resolved_sr is not None
            else None
        )
        return self._json(
            200,
            {
                "id": int(fid),
                "path": str(fpath),
                "name": os.path.basename(str(fpath)),
                "root_id": int(rid),
                "kind": str(kind),
                "ext": str(ext),
                "size": int(size),
                "mtime_ns": int(mtime_ns),
                "status": str(status),
                "error": err,
                "thumb": thumb,
                "thumb_url": f"/v1/files/{fid}/thumb",
                "sample_step": None if step_ms is None else sampling.step_ms_to_seconds(int(step_ms)),
                "effective_sample_step": eff_step,
                "sample_rate": sample_rate_info,
                "needs_reindex": bool(needs),
                "indexed_at": int(idx_at),
                "segments": [
                    {"id": int(s[0]), "kind": str(s[1]), "t": s[2], "page": s[3], "text": str(s[4])}
                    for s in seg_rows
                ],
            },
        )

    def _lookup_enabled_file(self, file_id: int) -> tuple[str, str, int, str | None] | None:
        con = db.connect(self.server.app.cfg.db, readonly=True)
        try:
            row = con.execute(
                "SELECT f.path, f.kind, f.mtime_ns, f.thumb "
                "FROM files f JOIN roots r ON r.id = f.root_id "
                "WHERE f.id = ? AND r.enabled = 1",
                (file_id,),
            ).fetchone()
        finally:
            con.close()
        if row is None:
            return None
        return str(row[0]), str(row[1]), int(row[2]), row[3]

    def _handle_file_asset(self, file_id: int, asset: str, qs: dict[str, list[str]]) -> None:
        app = self.server.app
        info = self._lookup_enabled_file(file_id)
        if info is None:
            return self._error(404, "file_not_found", f"File {file_id} not found")
        fpath_str, kind, mtime_ns, thumb = info
        fpath = Path(fpath_str)

        if asset == "thumb":
            try:
                size = int(qs.get("size", ["96"])[0])
                size = max(96, min(512, size))
                raw_t = qs.get("t", [None])[0]
                t_val = float(raw_t) if raw_t not in (None, "") else None
                if t_val is not None and (not math.isfinite(t_val) or t_val < 0):
                    raise ValueError("invalid t")
                raw_p = qs.get("page", [None])[0]
                page_val = int(raw_p) if raw_p not in (None, "") else None
                if page_val is not None and page_val < 1:
                    raise ValueError("invalid page")
            except ValueError:
                return self._error(400, "invalid_params", "Invalid size, t, or page parameter")

            # Fast path: precomputed 96px thumbnail inside cfg.thumbs_dir
            if size <= 96 and t_val is None and page_val is None and thumb:
                try:
                    tp = Path(thumb).resolve(strict=True)
                    tdir = app.cfg.thumbs_dir.resolve()
                    if tp.is_relative_to(tdir):
                        return self._binary(tp.read_bytes(), "image/png", tp.stem)
                except OSError:
                    pass

            if not fpath.is_file():
                return self._error(404, "file_missing", "Media file is missing on disk")

            if kind in config.MEDIA_KINDS:
                t_seek = 0.0 if t_val is None else round(t_val, 2)
                key = app.previews.key_for("thumb-frame", file_id, mtime_ns, size, t_seek)
                cached = app.previews.get(key, "jpg")
                if cached is None:
                    try:
                        cached = extract.extract_single_frame(
                            fpath, t_seek, max_side=size, ffmpeg_bin=app._caps.ffmpeg_bin, bin_dir=app.cfg.bin_dir
                        )
                    except extract.ExtractError as exc:
                        return self._error(422, "preview_failed", str(exc))
                    app.previews.put(key, "jpg", cached)
                return self._binary(cached, "image/jpeg", key)

            if kind == "image":
                key = app.previews.key_for("thumb-img", file_id, mtime_ns, size)
                cached = app.previews.get(key, "png")
                if cached is None:
                    try:
                        cached = extract.render_image_thumb(fpath, size=size)
                    except Exception as exc:
                        return self._error(422, "preview_failed", str(exc))
                    app.previews.put(key, "png", cached)
                return self._binary(cached, "image/png", key)

            if kind == "pdf":
                pg = page_val or 1
                key = app.previews.key_for("thumb-pdf", file_id, mtime_ns, size, pg)
                cached = app.previews.get(key, "png")
                if cached is None:
                    try:
                        cached = extract.render_pdf_page(fpath, page=pg, width=max(128, size))
                    except Exception as exc:
                        return self._error(422, "preview_failed", str(exc))
                    app.previews.put(key, "png", cached)
                return self._binary(cached, "image/png", key)

            return self._error(404, "no_thumbnail", f"No thumbnail available for kind {kind}")

        if asset == "frame":
            if kind not in config.MEDIA_KINDS:
                return self._error(400, "not_media", "Frame extraction is only supported for video and gif")
            if not fpath.is_file():
                return self._error(404, "file_missing", "Media file is missing on disk")
            try:
                raw_t = qs.get("t", [None])[0]
                if raw_t in (None, ""):
                    raise ValueError("missing t")
                t_val = round(float(raw_t), 2)
                if not math.isfinite(t_val) or t_val < 0:
                    raise ValueError("invalid t")
                max_side = max(64, min(1280, int(qs.get("max_side", ["640"])[0])))
            except ValueError:
                return self._error(400, "invalid_params", "Valid non-negative timestamp t and max_side required")

            key = app.previews.key_for("frame", file_id, mtime_ns, t_val, max_side)
            cached = app.previews.get(key, "jpg")
            if cached is None:
                try:
                    cached = extract.extract_single_frame(
                        fpath, t_val, max_side=max_side, ffmpeg_bin=app._caps.ffmpeg_bin, bin_dir=app.cfg.bin_dir
                    )
                except extract.ExtractError as exc:
                    return self._error(422, "frame_failed", str(exc))
                app.previews.put(key, "jpg", cached)
            return self._binary(cached, "image/jpeg", key)

        if asset == "page":
            if kind != "pdf":
                return self._error(400, "not_pdf", "Page rendering is only supported for PDF files")
            if not fpath.is_file():
                return self._error(404, "file_missing", "PDF file is missing on disk")
            try:
                page_num = int(qs.get("page", ["1"])[0])
                width = max(128, min(2048, int(qs.get("width", ["1024"])[0])))
                if page_num < 1:
                    raise ValueError("page must be >= 1")
            except ValueError:
                return self._error(400, "invalid_params", "Valid page >= 1 and width required")

            key = app.previews.key_for("page", file_id, mtime_ns, page_num, width)
            cached = app.previews.get(key, "png")
            if cached is None:
                try:
                    cached = extract.render_pdf_page(fpath, page=page_num, width=width)
                except extract.ExtractError as exc:
                    return self._error(422, "page_failed", str(exc))
                app.previews.put(key, "png", cached)
            return self._binary(cached, "image/png", key)

        return self._error(404, "not_found", f"Unknown asset: {asset}")


def initialize_database(
    cfg: config.Config,
    *,
    prune_removed_roots: bool = True,
    disable_unlisted_roots: bool = False,
) -> None:
    """Open writable v3 DB once at daemon startup, sync config.toml, and rebalance roots/sample rates."""
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    con = db.connect(cfg.db, readonly=False)
    try:
        db.reset_if_fingerprint_mismatch(con, cfg.thumbs_dir)
        db.sync_config_to_db(
            con,
            cfg,
            prune_removed_roots=prune_removed_roots,
            disable_unlisted_roots=disable_unlisted_roots,
        )
    finally:
        con.close()


def serve(
    cfg: config.Config,
    *,
    mode: str = "standalone",
    passthrough: list[str] | None = None,
    idle_exit_seconds: float | None = None,
    start_indexer: bool | None = None,
    roots_override: bool = False,
) -> int:
    """Run the authenticated loopback mediadig daemon until stopped."""
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    cfg.thumbs_dir.mkdir(parents=True, exist_ok=True)
    cfg.previews_dir.mkdir(parents=True, exist_ok=True)

    lock = FileLock(cfg.daemon_lock)
    if not lock.acquire({"role": "daemon", "pid": os.getpid(), "mode": mode}):
        if sys.stderr is not None:
            print("mediadig: daemon already running", file=sys.stderr)
        return config.EXIT_ALREADY_RUNNING

    secret: auth.DaemonSecret | None = None
    srv: LoopbackHTTPServer | None = None
    app: App | None = None
    prev_term = None
    prev_int = None
    is_main = threading.current_thread() is threading.main_thread()

    try:
        initialize_database(
            cfg,
            prune_removed_roots=not roots_override,
            disable_unlisted_roots=roots_override,
        )
        app = App(
            cfg,
            mode=mode,
            passthrough=passthrough,
            idle_exit_seconds=idle_exit_seconds,
            start_indexer=start_indexer,
            roots_override=roots_override,
        )
        app.reload(force=True)

        srv = LoopbackHTTPServer(("127.0.0.1", 0), Handler)
        bound_port = int(srv.server_address[1])
        secret = auth.DaemonSecret.create(
            port=bound_port,
            data_dir=cfg.data_dir,
            data_dir_id=cfg.data_dir_id,
            mode=mode,
        )
        app.secret = secret
        srv.app = app

        if is_main:
            def _on_sig(signum: int, frame: Any) -> None:
                assert app is not None
                app.request_stop()

            if hasattr(signal, "SIGTERM"):
                prev_term = signal.signal(signal.SIGTERM, _on_sig)
            if hasattr(signal, "SIGINT"):
                prev_int = signal.signal(signal.SIGINT, _on_sig)

        http_thread = threading.Thread(target=srv.serve_forever, name="http", daemon=True)
        http_thread.start()

        # Publish secret file strictly AFTER socket is bound and serving.
        auth.write_daemon_secret(cfg.secret_file, secret)

        watch_thread = threading.Thread(target=app.watch, name="watch", daemon=True)
        sched_thread = threading.Thread(target=app.schedule, name="schedule", daemon=True)
        watch_thread.start()
        sched_thread.start()

        app.log(
            f"daemon serving on http://127.0.0.1:{bound_port} (mode={mode}, secret={cfg.secret_file})"
        )

        while not app.stop.is_set():
            app.stop.wait(0.25)
            if (
                idle_exit_seconds is not None
                and idle_exit_seconds > 0
                and app.proc is None
                and (time.monotonic() - app.last_activity_mono) >= idle_exit_seconds
            ):
                app.log(f"idle timeout ({idle_exit_seconds}s) reached; stopping")
                app.request_stop()

        app.log("stopping daemon")
        app.sse.close_all({"reason": "shutdown"})
        app.stop_indexer()
        sched_thread.join(timeout=5.0)
        watch_thread.join(timeout=2.0)
        srv.shutdown()
        srv.server_close()
        http_thread.join(timeout=5.0)
        app.close()
        auth.remove_daemon_secret(cfg.secret_file, secret.instance_id)
        return config.EXIT_OK
    finally:
        if is_main:
            if prev_term is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_term)
            if prev_int is not None and hasattr(signal, "SIGINT"):
                signal.signal(signal.SIGINT, prev_int)
        if secret is not None:
            auth.remove_daemon_secret(cfg.secret_file, secret.instance_id)
        lock.release()

"""`mediadig index`: cross-OS reconciliation, dynamic sampling, and staged indexing pipeline."""

from __future__ import annotations

import hashlib
import io
import json
import os
import queue
import shutil
import signal
import sqlite3
import stat
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mediadig import config, db, extract, hardware, platform_proc, sampling
from mediadig.llama import (
    IMAGE_BATCH_FRAME,
    IMAGE_BATCH_FULL,
    TEXT_BATCH,
    EmbedClient,
    EmbedError,
    EmbedServerDown,
    IndexServer,
)
from mediadig.lock import FileLock
from mediadig.ocr import Ocr, OcrInitError

EXIT_OK = config.EXIT_OK
EXIT_FATAL = config.EXIT_FATAL
EXIT_RETRY = config.EXIT_RETRY
RECENT_NS = 3_000_000_000
PREFETCH = 4
PIPELINE_DEPTH = 4
COMMIT_BATCH = 16
COMMIT_INTERVAL = 1.0
MEDIA_KINDS = config.MEDIA_KINDS
VISUAL_KINDS = frozenset({"image", "pdf", "gif", "video"})


@dataclass
class Entry:
    path: str
    kind: str
    size: int
    mtime_ns: int
    dev: int
    ino: int
    root_id: int | None = None
    ext: str = ""

    def __post_init__(self) -> None:
        if not self.ext:
            self.ext = os.path.splitext(self.path)[1].lower()


@dataclass
class _Extracted:
    n: int
    entry: Entry
    sample_step_ms: int | None = None
    segs: list[extract.Seg] | None = None
    thumb_png: bytes | None = None
    extract_s: float = 0.0
    error: Exception | None = None


def log(msg: str, *, worker_ipc: bool = False) -> None:
    stream = sys.stderr if worker_ipc else sys.stdout
    if stream is None:
        return
    try:
        print(msg, file=stream, flush=True)
    except UnicodeEncodeError:
        enc = getattr(stream, "encoding", None) or "ascii"
        safe = msg.encode(enc, errors="replace").decode(enc, errors="replace")
        try:
            print(safe, file=stream, flush=True)
        except OSError:
            pass
    except OSError:
        pass


def _emit_ipc(payload: dict[str, Any], lock: threading.Lock) -> None:
    line = json.dumps(payload, ensure_ascii=True) + "\n"
    raw = line.encode("utf-8")
    with lock:
        stdout = sys.stdout
        if stdout is None:
            return
        try:
            buf = getattr(stdout, "buffer", None)
            if buf is not None:
                stdout.flush()
                buf.write(raw)
                buf.flush()
            else:
                stdout.write(line)
                stdout.flush()
        except OSError:
            pass


def walk(roots: Sequence[Path] | Sequence[tuple[int, Path]]) -> dict[str, Entry]:
    """Recursively scan roots, assigning deepest owning root_id and skipping dot-dirs and symlink dirs."""
    root_pairs: list[tuple[int | None, Path]] = []
    for item in roots:
        if isinstance(item, tuple):
            root_pairs.append((item[0], config.canonical_path(item[1])))
        else:
            root_pairs.append((None, config.canonical_path(item)))

    id_pairs = [(rid, p) for rid, p in root_pairs if rid is not None]
    matcher = sampling.RootMatcher(id_pairs) if id_pairs else None

    found: dict[str, Entry] = {}
    seen_dirs: set[str] = set()
    stack = [str(p) for _, p in root_pairs]
    while stack:
        dirpath = stack.pop()
        norm_dir = config.normalize_path(dirpath)
        if norm_dir in seen_dirs:
            continue
        seen_dirs.add(norm_dir)
        try:
            it = os.scandir(platform_proc.win_long_path(dirpath))
        except OSError:
            continue
        with it:
            for de in it:
                name = de.name
                try:
                    if de.is_dir(follow_symlinks=False):
                        if not name.startswith("."):
                            stack.append(platform_proc.strip_win_long_path(de.path))
                        continue
                    ext = os.path.splitext(name)[1].lower()
                    kind = config.EXT_KIND.get(ext)
                    if kind is None:
                        continue
                    st = de.stat(follow_symlinks=True)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                clean_path = platform_proc.strip_win_long_path(de.path)
                rid = matcher.match(clean_path) if matcher is not None else None
                found[clean_path] = Entry(
                    path=clean_path,
                    kind=kind,
                    size=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    dev=st.st_dev,
                    ino=st.st_ino,
                    root_id=rid,
                    ext=ext,
                )
    return found


def thumb_name(e: Entry, sample_step_ms: int | None = None) -> str:
    """Content-keyed thumbnail filename with path fallback on (0,0) inodes and sample-step busting."""
    if e.dev == 0 and e.ino == 0:
        ident = f"path:{e.path}:{e.size}:{e.mtime_ns}"
    else:
        ident = f"{e.dev}:{e.ino}:{e.size}:{e.mtime_ns}"
    if sample_step_ms is not None and sample_step_ms != config.DEFAULT_SAMPLE_STEP_MS:
        ident = f"{ident}:{sample_step_ms}"
    return hashlib.sha1(ident.encode("utf-8")).hexdigest()[:20] + ".png"


def delete_orphan_thumbs(con: sqlite3.Connection, thumbs_dir: Path) -> None:
    if not thumbs_dir.is_dir():
        return
    keep = {r[0] for r in con.execute("SELECT thumb FROM files WHERE thumb IS NOT NULL")}
    for f in thumbs_dir.glob("*.png"):
        if str(f) not in keep:
            f.unlink(missing_ok=True)


def check_fingerprint(con: sqlite3.Connection, thumbs_dir: Path, *, worker_ipc: bool = False) -> None:
    if db.get_meta(con, "fingerprint") == config.FINGERPRINT:
        return
    log(f"fingerprint changed -> recreating fresh v3 index ({config.FINGERPRINT})", worker_ipc=worker_ipc)
    db.reset_if_fingerprint_mismatch(con, thumbs_dir)


def _under_roots(path: str, roots: Sequence[Path]) -> bool:
    norm_p = config.normalize_path(path)
    for r in roots:
        rs = config.normalize_path(r)
        prefix = rs if rs.endswith(os.sep) else rs + os.sep
        if norm_p == rs or norm_p.startswith(prefix):
            return True
    return False


def _refresh_win_inode(e: Entry) -> Entry:
    """On Windows, replace DirEntry.stat()'s (0, 0) dev/ino with real NTFS volume/file index."""
    if sys.platform != "win32" or (e.dev != 0 and e.ino != 0):
        return e
    try:
        st = os.stat(platform_proc.win_long_path(e.path))
        e.dev = st.st_dev
        e.ino = st.st_ino
        e.size = st.st_size
        e.mtime_ns = st.st_mtime_ns
    except OSError:
        pass
    return e


def _desired_step_for(e: Entry, rules: sampling.SampleRateRules) -> int | None:
    if e.kind not in MEDIA_KINDS:
        return None
    return sampling.resolve_sample_step(e.root_id, e.ext, rules).step_ms


def reconcile(
    con: sqlite3.Connection,
    walked: dict[str, Entry],
    *,
    rules: sampling.SampleRateRules | None = None,
    missing_roots: Sequence[Path] = (),
    live_root_ids: Sequence[int] | set[int] | frozenset[int] | None = None,
    worker_ipc: bool = False,
) -> tuple[list[tuple[Entry, int | None]], int, int]:
    """Reconcile walked files with SQLite, persisting newly discovered pending/deferred rows.

    Returns (ready_work, deferred_count, deleted_count) where ready_work holds (Entry, desired_step_ms).
    """
    active_rules = sampling.load_rules_from_db(con) if rules is None else rules
    if live_root_ids is None:
        walked_root_ids: set[int] = {
            int(rid)
            for rid, rpath in con.execute("SELECT id, path FROM roots WHERE enabled = 1")
            if not _under_roots(str(rpath), missing_roots)
        }
    else:
        walked_root_ids = {int(rid) for rid in live_root_ids}

    rows: dict[str, tuple[int, int | None, int, int, int, int, str, int | None, int]] = {
        str(r[0]): (int(r[1]), r[2], int(r[3]), int(r[4]), int(r[5]), int(r[6]), str(r[7]), r[8], int(r[9]))
        for r in con.execute(
            "SELECT path, id, root_id, size, mtime_ns, dev, ino, status, sample_step_ms, needs_reindex FROM files"
        )
    }

    missing = [
        p
        for p, row in rows.items()
        if p not in walked and row[1] in walked_root_ids and not _under_roots(p, missing_roots)
    ]
    new: dict[str, Entry] = {p: _refresh_win_inode(e) for p, e in walked.items() if p not in rows}

    # Build move-identity map only for entries with valid non-zero (dev, ino)
    by_ident: dict[tuple[int, int, int, int], str] = {}
    for p, e in new.items():
        if e.dev != 0 and e.ino != 0:
            by_ident[(e.dev, e.ino, e.size, e.mtime_ns)] = p

    now_ns = time.time_ns()
    now_s = int(time.time())
    moved = deleted = deferred = 0
    ready: list[tuple[Entry, int | None]] = []

    def _is_recent(mtime_ns: int) -> bool:
        return 0 <= now_ns - mtime_ns < RECENT_NS

    with db.transaction(con):
        for p in missing:
            fid, old_rid, size, mtime_ns, dev, ino, status, sample_step_ms, needs_reindex = rows[p]
            target = by_ident.pop((dev, ino, size, mtime_ns), None) if (dev != 0 and ino != 0) else None
            if target is not None:
                te = new.pop(target)
                desired_ms = _desired_step_for(te, active_rules)
                move_needs = needs_reindex
                if status == "ok" and te.kind in MEDIA_KINDS and sample_step_ms != desired_ms:
                    move_needs = max(move_needs, 1)
                con.execute(
                    "UPDATE files SET path = ?, root_id = ?, ext = ?, needs_reindex = ? WHERE id = ?",
                    (te.path, te.root_id, te.ext, move_needs, fid),
                )
                moved += 1
                if status in ("pending", "deferred") or move_needs > 0:
                    if _is_recent(te.mtime_ns):
                        if status == "pending":
                            con.execute("UPDATE files SET status = 'deferred' WHERE id = ?", (fid,))
                        deferred += 1
                    else:
                        if status == "deferred":
                            con.execute("UPDATE files SET status = 'pending' WHERE id = ?", (fid,))
                        ready.append((te, desired_ms))
            else:
                con.execute("DELETE FROM files WHERE id = ?", (fid,))
                deleted += 1

        # Insert remaining genuinely new files immediately as 'pending' or 'deferred'
        for p, e in new.items():
            desired_ms = _desired_step_for(e, active_rules)
            if _is_recent(e.mtime_ns):
                deferred += 1
                status_val = "deferred"
            else:
                status_val = "pending"
                ready.append((e, desired_ms))
            con.execute(
                "INSERT INTO files(path, root_id, kind, ext, size, mtime_ns, dev, ino, "
                "status, error, thumb, sample_step_ms, needs_reindex, indexed_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,NULL,NULL,NULL,0,0)",
                (e.path, e.root_id, e.kind, e.ext, e.size, e.mtime_ns, e.dev, e.ino, status_val),
            )

        # Check existing paths still present on disk
        for p, e in walked.items():
            row = rows.get(p)
            if row is None:
                continue
            fid, old_rid, size, mtime_ns, dev, ino, status, sample_step_ms, needs_reindex = row
            desired_ms = _desired_step_for(e, active_rules)
            changed = (size, mtime_ns) != (e.size, e.mtime_ns)
            if changed:
                _refresh_win_inode(e)

            if old_rid != e.root_id:
                con.execute("UPDATE files SET root_id = ? WHERE id = ?", (e.root_id, fid))

            sample_mismatch = status == "ok" and e.kind in MEDIA_KINDS and sample_step_ms != desired_ms
            if changed or status in ("pending", "deferred") or needs_reindex > 0 or sample_mismatch:
                if _is_recent(e.mtime_ns):
                    if status == "pending":
                        con.execute("UPDATE files SET status = 'deferred' WHERE id = ?", (fid,))
                    elif status == "ok" and (changed or sample_mismatch) and needs_reindex == 0:
                        con.execute("UPDATE files SET needs_reindex = 1 WHERE id = ?", (fid,))
                    deferred += 1
                else:
                    if status == "deferred":
                        con.execute("UPDATE files SET status = 'pending' WHERE id = ?", (fid,))
                    elif status == "ok" and (changed or sample_mismatch) and needs_reindex == 0:
                        con.execute("UPDATE files SET needs_reindex = 1 WHERE id = ?", (fid,))
                    ready.append((e, desired_ms))
            elif (dev, ino) != (e.dev, e.ino) and e.dev != 0 and e.ino != 0:
                con.execute("UPDATE files SET dev = ?, ino = ? WHERE id = ?", (e.dev, e.ino, fid))

        # Record per-root discovery counts and scan timestamps
        per_root_walked: dict[int, int] = {}
        for e in walked.values():
            if e.root_id is not None:
                per_root_walked[e.root_id] = per_root_walked.get(e.root_id, 0) + 1
        for (rid, rpath) in con.execute("SELECT id, path FROM roots WHERE enabled = 1"):
            if int(rid) in walked_root_ids and not _under_roots(str(rpath), missing_roots):
                con.execute(
                    "UPDATE roots SET last_scan_at = ?, last_discovered = ? WHERE id = ?",
                    (now_s, per_root_walked.get(int(rid), 0), int(rid)),
                )

    if moved or deleted or deferred:
        log(f"moved={moved} deleted={deleted} deferred={deferred}", worker_ipc=worker_ipc)
    order = {k: i for i, k in enumerate(config.KIND_ORDER)}
    ready.sort(key=lambda item: (order[item[0].kind], item[0].path))
    return ready, deferred, deleted


def _write_file_rows(
    con: sqlite3.Connection,
    e: Entry,
    status: str,
    error: str | None,
    thumb: str | None,
    segs: list[extract.Seg],
    vecs: list[np.ndarray | None],
    sample_step_ms: int | None = None,
) -> None:
    fid = con.execute(
        "INSERT INTO files(path, root_id, kind, ext, size, mtime_ns, dev, ino, "
        "status, error, thumb, sample_step_ms, needs_reindex, indexed_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,0,?) "
        "ON CONFLICT(path) DO UPDATE SET "
        "root_id=excluded.root_id, kind=excluded.kind, ext=excluded.ext, size=excluded.size, "
        "mtime_ns=excluded.mtime_ns, dev=excluded.dev, ino=excluded.ino, status=excluded.status, "
        "error=excluded.error, thumb=excluded.thumb, sample_step_ms=excluded.sample_step_ms, "
        "needs_reindex=0, indexed_at=excluded.indexed_at "
        "RETURNING id",
        (
            e.path,
            e.root_id,
            e.kind,
            e.ext,
            e.size,
            e.mtime_ns,
            e.dev,
            e.ino,
            status,
            error,
            thumb,
            sample_step_ms if status == "ok" else None,
            int(time.time()),
        ),
    ).fetchone()[0]
    con.execute("DELETE FROM segments WHERE file_id = ?", (fid,))
    if segs:
        con.executemany(
            "INSERT INTO segments(file_id, kind, t, page, text, vec) VALUES(?,?,?,?,?,?)",
            [
                (fid, s.kind, s.t, s.page, s.text, None if v is None else v.astype("<f2").tobytes())
                for s, v in zip(segs, vecs)
            ],
        )


def write_file(
    con: sqlite3.Connection,
    e: Entry,
    status: str,
    error: str | None,
    thumb: str | None,
    segs: list[extract.Seg],
    vecs: list[np.ndarray | None],
    sample_step_ms: int | None = None,
) -> None:
    with db.transaction(con):
        _write_file_rows(con, e, status, error, thumb, segs, vecs, sample_step_ms=sample_step_ms)


def _embed_image_group(client: EmbedClient, images: list[bytes], batch_size: int) -> list[np.ndarray]:
    if not hasattr(client, "embed_images"):
        return [client.embed_image_png(b) for b in images]
    step = max(1, batch_size)
    if step == 1 or len(images) <= 1:
        return client.embed_images(images, batch_size=1)
    out: list[np.ndarray] = []
    for i in range(0, len(images), step):
        chunk = images[i : i + step]
        try:
            out.extend(client.embed_images(chunk, batch_size=len(chunk)))
        except EmbedError:
            for b in chunk:
                out.extend(client.embed_images([b], batch_size=1))
    return out


def embed_segments(
    client: EmbedClient,
    segs: list[extract.Seg],
    *,
    image_batch_frame: int = IMAGE_BATCH_FRAME,
    image_batch_full: int = IMAGE_BATCH_FULL,
) -> list[np.ndarray | None]:
    vecs: list[np.ndarray | None] = [None] * len(segs)
    text_idx = [i for i, s in enumerate(segs) if s.doc_text is not None]
    if text_idx:
        tv = client.embed_texts([segs[i].doc_text for i in text_idx])  # type: ignore[misc]
        for i, v in zip(text_idx, tv):
            vecs[i] = v
    frame_idx = [i for i, s in enumerate(segs) if s.png is not None and s.kind == "frame"]
    if frame_idx:
        fv = _embed_image_group(client, [segs[i].png for i in frame_idx], image_batch_frame)  # type: ignore[misc]
        for i, v in zip(frame_idx, fv):
            vecs[i] = v
    full_idx = [i for i, s in enumerate(segs) if s.png is not None and s.kind != "frame"]
    if full_idx:
        iv = _embed_image_group(client, [segs[i].png for i in full_idx], image_batch_full)  # type: ignore[misc]
        for i, v in zip(full_idx, iv):
            vecs[i] = v
    return vecs


def _is_batchable_text(item: _Extracted, text_batch: int = TEXT_BATCH) -> bool:
    return (
        item.error is None
        and item.segs is not None
        and len(item.segs) > 0
        and len(item.segs) < text_batch
        and all(s.doc_text is not None and s.png is None for s in item.segs)
    )


def _sigterm(signum: int, frame: Any) -> None:
    raise SystemExit(143)


def _start_stdin_watchdog(cancel: threading.Event, tracker: extract.ChildTracker) -> threading.Thread:
    """Read NDJSON control commands from stdin; trigger graceful stop on 'stop'/'cancel' or parent EOF."""
    def _loop() -> None:
        try:
            while not cancel.is_set():
                line = sys.stdin.readline()
                if line == "":
                    # Parent daemon closed pipe or crashed.
                    cancel.set()
                    tracker.stop()
                    return
                try:
                    cmd = json.loads(line).get("cmd")
                except ValueError:
                    continue
                if cmd in ("stop", "cancel"):
                    cancel.set()
                    tracker.stop()
                    return
        except OSError:
            cancel.set()
            tracker.stop()

    t = threading.Thread(target=_loop, name="stdin-control", daemon=True)
    t.start()
    return t


def _build_ocr(cfg: config.Config, plan: hardware.ComputePlan) -> Ocr:
    try:
        return Ocr(cfg.ocr_models_dir, plan=plan, cache_dir=cfg.cache_dir)
    except TypeError:
        return Ocr(cfg.ocr_models_dir)


def _build_index_server(
    cfg: config.Config,
    *,
    multimodal: bool,
    plan: hardware.ComputePlan,
    llama_bin: str | None,
) -> IndexServer:
    try:
        return IndexServer(cfg, multimodal=multimodal, plan=plan, llama_bin=llama_bin)
    except TypeError:
        return IndexServer(cfg, multimodal=multimodal)


def run(
    cfg: config.Config,
    limit: int | None = None,
    *,
    worker_ipc: bool = False,
    cancel_event: threading.Event | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> int:
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(cfg.index_lock)
    if not lock.acquire({"role": "indexer", "pid": os.getpid()}):
        if sys.stderr is not None:
            print("mediadig: index already running", file=sys.stderr)
        return EXIT_RETRY

    ipc_lock = threading.Lock()

    def emit(payload: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(payload)
        if worker_ipc:
            _emit_ipc(payload, ipc_lock)

    prev_sig = None
    is_main = threading.current_thread() is threading.main_thread()
    if is_main and hasattr(signal, "SIGTERM"):
        prev_sig = signal.signal(signal.SIGTERM, _sigterm)

    try:
        con = db.connect(cfg.db)
        try:
            check_fingerprint(con, cfg.thumbs_dir, worker_ipc=worker_ipc)
            # Sync roots/rules from cfg only when not driven by daemon-managed DB (or when DB has no roots yet)
            if not worker_ipc:
                db.sync_config_to_db(con, cfg)

            emit({"event": "scan_start"})
            enabled_rows = [
                (int(rid), Path(str(rpath)))
                for rid, rpath in con.execute("SELECT id, path FROM roots WHERE enabled = 1 ORDER BY id")
            ]
            if not enabled_rows and cfg.roots:
                db.sync_config_to_db(con, cfg)
                enabled_rows = [
                    (int(rid), Path(str(rpath)))
                    for rid, rpath in con.execute("SELECT id, path FROM roots WHERE enabled = 1 ORDER BY id")
                ]

            live_roots = [(rid, p) for rid, p in enabled_rows if p.is_dir()]
            missing_roots = tuple(p for _, p in enabled_rows if not p.is_dir())
            for r in missing_roots:
                log(f"WARNING root missing (preserving existing entries): {r}", worker_ipc=worker_ipc)

            rules = sampling.load_rules_from_db(con)
            walked = walk(live_roots)
            work_queue, deferred, deleted = reconcile(
                con,
                walked,
                rules=rules,
                missing_roots=missing_roots,
                live_root_ids={rid for rid, _ in live_roots},
                worker_ipc=worker_ipc,
            )
            done_code = EXIT_RETRY if deferred else EXIT_OK
            if limit is not None:
                work_queue = work_queue[:limit]

            totals = db.status_counts(con)["totals"]
            emit({
                "event": "scan_complete",
                "walked": len(walked),
                "queued": len(work_queue),
                "deferred": deferred,
                "deleted": deleted,
                "totals": totals,
            })
            log(f"walked={len(walked)} queued={len(work_queue)}", worker_ipc=worker_ipc)
            if not work_queue:
                if deleted:
                    delete_orphan_thumbs(con, cfg.thumbs_dir)
                    db.optimize(con)
                emit({"event": "run_done", "exit_code": done_code, "elapsed_s": 0.0, "processed": 0})
                return done_code

            cfg.thumbs_dir.mkdir(parents=True, exist_ok=True)
            has_visual = any(e.kind in VISUAL_KINDS for e, _ in work_queue)
            caps = hardware.probe_hardware(
                llama_bin=cfg.llama_server,
                ffmpeg_bin=cfg.ffmpeg_path,
                ffprobe_bin=cfg.ffprobe_path,
                bin_dir=cfg.bin_dir,
            )
            plan = hardware.resolve_plan(
                caps,
                device=cfg.compute.device,
                embed_device=cfg.compute.embed_device,
                ocr_device=cfg.compute.ocr_device,
                multimodal=has_visual,
            )

            text_batch = max(1, plan.text_batch)
            image_batch_frame = max(1, plan.image_batch_frame)
            image_batch_full = max(1, plan.image_batch_full)

            media_steps = [step_ms for e, step_ms in work_queue if e.kind in MEDIA_KINDS and step_ms is not None]
            min_media_step = min(media_steps) if media_steps else config.DEFAULT_SAMPLE_STEP_MS
            effective_prefetch = max(1, min(PREFETCH, plan.prefetch, sampling.prefetch_for_min_step(min_media_step)))
            tmpfs_need = sampling.required_tmpfs_bytes(min_media_step, cfg.max_media_seconds)

            ocr = _build_ocr(cfg, plan)
            cancel = cancel_event or threading.Event()
            job_group = platform_proc.ChildJobGroup()
            tracker = extract.ChildTracker(job_group=job_group)
            if worker_ipc:
                _start_stdin_watchdog(cancel, tracker)

            media = deque(i for i, (e, _) in enumerate(work_queue) if e.kind in MEDIA_KINDS)
            first_media_idx = media[0] if media else None
            frames_dir: Path | None = None
            pool: ThreadPoolExecutor | None = None
            pool_lock = threading.Lock()
            pending: deque[tuple[int, Future]] = deque()
            touched_roots: set[int] = set()

            def ensure_media_pool() -> None:
                nonlocal frames_dir, pool
                with pool_lock:
                    if pool is not None or not media or cancel.is_set():
                        return
                    frames_dir = cfg.frames_dir_for(tmpfs_need)
                    shutil.rmtree(frames_dir, ignore_errors=True)
                    frames_dir.mkdir(parents=True, exist_ok=True)
                    pool = ThreadPoolExecutor(max_workers=effective_prefetch)
                refill()

            def refill() -> None:
                with pool_lock:
                    if pool is None or frames_dir is None or cancel.is_set():
                        return
                    while len(pending) < effective_prefetch and media:
                        i = media.popleft()
                        entry_i, step_i = work_queue[i]
                        eff_step = step_i or config.DEFAULT_SAMPLE_STEP_MS
                        pending.append((
                            i,
                            pool.submit(
                                extract.extract_frames,
                                Path(entry_i.path),
                                frames_dir,
                                eff_step,
                                tracker,
                                max_media_seconds=cfg.max_media_seconds,
                                ffmpeg_bin=caps.ffmpeg_bin,
                                ffprobe_bin=caps.ffprobe_bin,
                                bin_dir=cfg.bin_dir,
                            ),
                        ))

            t_start = time.monotonic()
            server: IndexServer | None = None
            client: EmbedClient | None = None

            def ensure_client() -> EmbedClient:
                nonlocal server, client
                if client is None:
                    server = _build_index_server(
                        cfg, multimodal=has_visual, plan=plan, llama_bin=caps.llama_bin
                    )
                    client = server.__enter__()
                return client

            pending_writes: list[
                tuple[Entry, str, str | None, str | None, list[extract.Seg], list[np.ndarray | None], int | None]
            ] = []
            last_commit = time.monotonic()
            wrote_any = False
            processed_count = 0

            def flush_writes(force: bool = False) -> None:
                nonlocal last_commit, wrote_any
                if not pending_writes:
                    return
                now = time.monotonic()
                if not force and len(pending_writes) < COMMIT_BATCH and (now - last_commit) < COMMIT_INTERVAL:
                    return
                batch_len = len(pending_writes)
                with db.transaction(con):
                    for row in pending_writes:
                        _write_file_rows(con, *row)
                        if row[0].root_id is not None:
                            touched_roots.add(row[0].root_id)
                pending_writes.clear()
                last_commit = now
                wrote_any = True
                emit({"event": "batch_committed", "count": batch_len})

            def save_thumb(e: Entry, thumb_png: bytes | None, step_ms: int | None) -> str | None:
                if thumb_png is None:
                    return None
                tp = cfg.thumbs_dir / thumb_name(e, step_ms)
                tp.write_bytes(thumb_png)
                return str(tp)

            def record_error(item: _Extracted, err: Exception) -> None:
                nonlocal processed_count
                e = item.entry
                processed_count += 1
                if isinstance(err, extract.Skipped):
                    reason = str(err)
                    pending_writes.append((e, "skipped", reason, None, [], [], None))
                    log(f"[{item.n}/{len(work_queue)}] SKIP {e.path}: {reason}", worker_ipc=worker_ipc)
                    emit({
                        "event": "file_skipped",
                        "path": e.path,
                        "root_id": e.root_id,
                        "kind": e.kind,
                        "reason": reason,
                        "current": item.n,
                        "total": len(work_queue),
                    })
                else:
                    msg = str(err).strip() or type(err).__name__
                    pending_writes.append((e, "error", msg[:500], None, [], [], None))
                    log(f"ERROR {e.path}: {msg[:300]}", worker_ipc=worker_ipc)
                    emit({
                        "event": "file_error",
                        "path": e.path,
                        "root_id": e.root_id,
                        "kind": e.kind,
                        "error": msg[:500],
                        "current": item.n,
                        "total": len(work_queue),
                    })
                flush_writes()

            try:
                out_q: queue.Queue[_Extracted | None] = queue.Queue(maxsize=PIPELINE_DEPTH)

                def _put(item: _Extracted | None) -> None:
                    while not cancel.is_set():
                        try:
                            out_q.put(item, timeout=0.1)
                            return
                        except queue.Full:
                            continue

                worker_exc: list[BaseException] = []

                def _extract_worker() -> None:
                    try:
                        for idx, (e, step_ms) in enumerate(work_queue):
                            if cancel.is_set():
                                return
                            if first_media_idx is not None and idx + effective_prefetch >= first_media_idx:
                                ensure_media_pool()
                            n = idx + 1
                            emit({
                                "event": "file_start",
                                "path": e.path,
                                "root_id": e.root_id,
                                "kind": e.kind,
                                "ext": e.ext,
                                "size": e.size,
                                "mtime_ns": e.mtime_ns,
                                "stage": "extract_frames" if e.kind in MEDIA_KINDS else "extract",
                                "sample_step": None if step_ms is None else sampling.step_ms_to_seconds(step_ms),
                                "current": n,
                                "total": len(work_queue),
                            })
                            t0 = time.monotonic()
                            frames = None
                            try:
                                if e.kind in MEDIA_KINDS:
                                    ensure_media_pool()
                                    if cancel.is_set() or not pending:
                                        return
                                    i, fut = pending.popleft()
                                    assert work_queue[i][0] is e
                                    refill()
                                    frames = fut.result()
                                    segs, thumb_img = extract.process_frames(
                                        frames,
                                        ocr,
                                        cancel=cancel,
                                        on_progress=lambda done, tot, p=e.path: emit({
                                            "event": "frame_progress",
                                            "path": p,
                                            "frames_done": done,
                                            "frames_total": tot,
                                        }),
                                    )
                                elif e.kind == "pdf":
                                    segs, thumb_img = extract.process_pdf(Path(e.path), ocr, cancel=cancel)
                                else:
                                    segs, thumb_img = extract.PROCESSORS[e.kind](Path(e.path), ocr)
                                thumb_png = None
                                if thumb_img is not None:
                                    buf = io.BytesIO()
                                    thumb_img.save(buf, format="PNG")
                                    thumb_png = buf.getvalue()
                                _put(
                                    _Extracted(
                                        n,
                                        e,
                                        sample_step_ms=step_ms,
                                        segs=segs,
                                        thumb_png=thumb_png,
                                        extract_s=time.monotonic() - t0,
                                    )
                                )
                            except OcrInitError as err:
                                _put(_Extracted(n, e, sample_step_ms=step_ms, extract_s=time.monotonic() - t0, error=err))
                                return
                            except Exception as err:
                                _put(_Extracted(n, e, sample_step_ms=step_ms, extract_s=time.monotonic() - t0, error=err))
                            finally:
                                if frames is not None:
                                    frames.cleanup()
                    except BaseException as exc:
                        worker_exc.append(exc)
                    finally:
                        _put(None)

                worker = threading.Thread(target=_extract_worker, name="extract", daemon=True)
                worker.start()
                lookahead: _Extracted | None = None
                eof = False
                try:
                    while not eof and not cancel.is_set():
                        if lookahead is not None:
                            item: _Extracted | None = lookahead
                            lookahead = None
                        else:
                            try:
                                item = out_q.get(timeout=0.2)
                            except queue.Empty:
                                if not worker.is_alive() and out_q.empty():
                                    break
                                continue
                        if item is None:
                            break
                        if cancel.is_set():
                            break

                        # Cross-file text batching: drain ready text-only items up to text_batch segments.
                        if _is_batchable_text(item, text_batch=text_batch):
                            batch = [item]
                            assert item.segs is not None
                            total_segs = len(item.segs)
                            while total_segs < text_batch:
                                try:
                                    nxt = out_q.get_nowait()
                                except queue.Empty:
                                    break
                                if nxt is None:
                                    eof = True
                                    break
                                if _is_batchable_text(nxt, text_batch=text_batch) and total_segs + len(nxt.segs or []) <= text_batch:
                                    batch.append(nxt)
                                    total_segs += len(nxt.segs or [])
                                else:
                                    lookahead = nxt
                                    break
                            try:
                                c = ensure_client()
                            except (RuntimeError, EmbedServerDown) as err:
                                log(f"FATAL {err}", worker_ipc=worker_ipc)
                                return EXIT_FATAL
                            t_emb = time.monotonic()
                            all_texts = [s.doc_text for it in batch for s in (it.segs or []) if s.doc_text is not None]
                            try:
                                all_vecs = c.embed_texts(all_texts)
                            except EmbedServerDown as err:
                                log(f"FATAL {err}", worker_ipc=worker_ipc)
                                return EXIT_FATAL
                            except EmbedError as batch_err:
                                if len(batch) == 1:
                                    record_error(batch[0], batch_err)
                                    continue
                                for it in batch:
                                    try:
                                        assert it.segs is not None
                                        t_one = time.monotonic()
                                        vecs = embed_segments(
                                            c,
                                            it.segs,
                                            image_batch_frame=image_batch_frame,
                                            image_batch_full=image_batch_full,
                                        )
                                        thumb = save_thumb(it.entry, it.thumb_png, it.sample_step_ms)
                                        pending_writes.append(
                                            (it.entry, "ok", None, thumb, it.segs, vecs, it.sample_step_ms)
                                        )
                                        processed_count += 1
                                        dt = it.extract_s + (time.monotonic() - t_one)
                                        log(
                                            f"[{it.n}/{len(work_queue)}] {it.entry.kind} {it.entry.path} segs={len(it.segs)} {dt:.2f}s",
                                            worker_ipc=worker_ipc,
                                        )
                                        emit({
                                            "event": "file_done",
                                            "path": it.entry.path,
                                            "root_id": it.entry.root_id,
                                            "kind": it.entry.kind,
                                            "segs": len(it.segs),
                                            "elapsed_s": round(dt, 3),
                                            "current": it.n,
                                            "total": len(work_queue),
                                        })
                                    except EmbedServerDown as err:
                                        log(f"FATAL {err}", worker_ipc=worker_ipc)
                                        return EXIT_FATAL
                                    except Exception as err:
                                        record_error(it, err)
                                        continue
                                    flush_writes()
                            else:
                                emb_per = (time.monotonic() - t_emb) / len(batch)
                                offset = 0
                                for it in batch:
                                    assert it.segs is not None
                                    k = len(it.segs)
                                    vecs = [all_vecs[offset + j] for j in range(k)]
                                    offset += k
                                    thumb = save_thumb(it.entry, it.thumb_png, it.sample_step_ms)
                                    pending_writes.append(
                                        (it.entry, "ok", None, thumb, it.segs, vecs, it.sample_step_ms)
                                    )
                                    processed_count += 1
                                    dt = it.extract_s + emb_per
                                    log(
                                        f"[{it.n}/{len(work_queue)}] {it.entry.kind} {it.entry.path} segs={k} {dt:.2f}s",
                                        worker_ipc=worker_ipc,
                                    )
                                    emit({
                                        "event": "file_done",
                                        "path": it.entry.path,
                                        "root_id": it.entry.root_id,
                                        "kind": it.entry.kind,
                                        "segs": k,
                                        "elapsed_s": round(dt, 3),
                                        "current": it.n,
                                        "total": len(work_queue),
                                    })
                                flush_writes()
                            continue

                        e = item.entry
                        try:
                            if item.error is not None:
                                raise item.error
                            assert item.segs is not None
                            t_emb = time.monotonic()
                            needs_embed = any(s.doc_text is not None or s.png is not None for s in item.segs)
                            if needs_embed:
                                try:
                                    c = ensure_client()
                                except (RuntimeError, EmbedServerDown) as err:
                                    log(f"FATAL {err}", worker_ipc=worker_ipc)
                                    return EXIT_FATAL
                                vecs = embed_segments(
                                    c,
                                    item.segs,
                                    image_batch_frame=image_batch_frame,
                                    image_batch_full=image_batch_full,
                                )
                            else:
                                vecs = [None] * len(item.segs)
                            thumb = save_thumb(e, item.thumb_png, item.sample_step_ms)
                            pending_writes.append(
                                (e, "ok", None, thumb, item.segs, vecs, item.sample_step_ms)
                            )
                            processed_count += 1
                            dt = item.extract_s + (time.monotonic() - t_emb)
                            log(
                                f"[{item.n}/{len(work_queue)}] {e.kind} {e.path} segs={len(item.segs)} {dt:.2f}s",
                                worker_ipc=worker_ipc,
                            )
                            emit({
                                "event": "file_done",
                                "path": e.path,
                                "root_id": e.root_id,
                                "kind": e.kind,
                                "segs": len(item.segs),
                                "elapsed_s": round(dt, 3),
                                "current": item.n,
                                "total": len(work_queue),
                            })
                        except (OcrInitError, EmbedServerDown) as err:
                            log(f"FATAL {err}", worker_ipc=worker_ipc)
                            return EXIT_FATAL
                        except Exception as err:
                            record_error(item, err)
                            continue
                        flush_writes()
                finally:
                    cancel.set()
                    tracker.stop()
                    try:
                        # Stop llama-server before joining extractor thread so SIGTERM cannot orphan GPU state.
                        if server is not None:
                            server.__exit__(None, None, None)
                    finally:
                        try:
                            while not out_q.empty():
                                try:
                                    out_q.get_nowait()
                                except queue.Empty:
                                    break
                            worker.join(timeout=30)
                        finally:
                            flush_writes(force=True)
                            if touched_roots:
                                now_s = int(time.time())
                                with db.transaction(con):
                                    con.executemany(
                                        "UPDATE roots SET last_indexed_at = ? WHERE id = ?",
                                        [(now_s, rid) for rid in touched_roots],
                                    )

                if worker_exc:
                    err = worker_exc[0]
                    log(f"FATAL extract worker failed: {err}", worker_ipc=worker_ipc)
                    return EXIT_FATAL

                delete_orphan_thumbs(con, cfg.thumbs_dir)
                if wrote_any or deleted:
                    db.optimize(con)
                elapsed = time.monotonic() - t_start
                log(f"done: {processed_count}/{len(work_queue)} files in {elapsed:.1f}s", worker_ipc=worker_ipc)
                emit({
                    "event": "run_done",
                    "exit_code": done_code,
                    "elapsed_s": round(elapsed, 3),
                    "processed": processed_count,
                })
                return done_code
            finally:
                cancel.set()
                tracker.stop()
                with pool_lock:
                    p_ref, f_dir = pool, frames_dir
                    pool, frames_dir = None, None
                if p_ref is not None:
                    p_ref.shutdown(wait=True, cancel_futures=True)
                if f_dir is not None:
                    shutil.rmtree(f_dir, ignore_errors=True)
                job_group.close()
        finally:
            con.close()
            if is_main and prev_sig is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_sig)
    finally:
        lock.release()

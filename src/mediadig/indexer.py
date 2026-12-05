"""`mediadig index`: reconcile the roots with the DB and process new or changed files."""

from __future__ import annotations

import fcntl
import hashlib
import io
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
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mediadig import config, db, extract
from mediadig.llama import (
    IMAGE_BATCH_FRAME,
    IMAGE_BATCH_FULL,
    TEXT_BATCH,
    EmbedClient,
    EmbedError,
    EmbedServerDown,
    IndexServer,
)
from mediadig.ocr import Ocr, OcrInitError

EXIT_OK = config.EXIT_OK
EXIT_FATAL = config.EXIT_FATAL
EXIT_RETRY = config.EXIT_RETRY
RECENT_NS = 3_000_000_000
PREFETCH = 4
PIPELINE_DEPTH = 4
COMMIT_BATCH = 16
COMMIT_INTERVAL = 1.0
MEDIA_KINDS = ("gif", "video")
VISUAL_KINDS = frozenset({"image", "pdf", "gif", "video"})


@dataclass
class Entry:
    path: str
    kind: str
    size: int
    mtime_ns: int
    dev: int
    ino: int


@dataclass
class _Extracted:
    n: int
    entry: Entry
    segs: list[extract.Seg] | None = None
    thumb_png: bytes | None = None
    extract_s: float = 0.0
    error: Exception | None = None


def log(msg: str) -> None:
    print(msg, flush=True)


def walk(roots: tuple[Path, ...]) -> dict[str, Entry]:
    found: dict[str, Entry] = {}
    stack = [str(r) for r in roots]
    while stack:
        dirpath = stack.pop()
        try:
            it = os.scandir(dirpath)
        except OSError:
            continue
        with it:
            for de in it:
                name = de.name
                try:
                    if de.is_dir(follow_symlinks=False):
                        if not name.startswith("."):
                            stack.append(de.path)
                        continue
                    kind = config.EXT_KIND.get(os.path.splitext(name)[1].lower())
                    if kind is None:
                        continue
                    st = de.stat(follow_symlinks=True)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                found[de.path] = Entry(de.path, kind, st.st_size, st.st_mtime_ns, st.st_dev, st.st_ino)
    return found


def thumb_name(e: Entry) -> str:
    return hashlib.sha1(f"{e.dev}:{e.ino}:{e.size}:{e.mtime_ns}".encode()).hexdigest()[:20] + ".png"


def delete_orphan_thumbs(con: sqlite3.Connection, thumbs_dir: Path) -> None:
    if not thumbs_dir.is_dir():
        return
    keep = {r[0] for r in con.execute("SELECT thumb FROM files WHERE thumb IS NOT NULL")}
    for f in thumbs_dir.glob("*.png"):
        if str(f) not in keep:
            f.unlink(missing_ok=True)


def check_fingerprint(con: sqlite3.Connection, thumbs_dir: Path) -> None:
    if db.get_meta(con, "fingerprint") == config.FINGERPRINT:
        return
    log(f"fingerprint changed -> clearing index ({config.FINGERPRINT})")
    with db.transaction(con):
        con.execute("DELETE FROM files")
        db.set_meta(con, "fingerprint", config.FINGERPRINT)
    db.optimize(con, truncate_wal=True)
    if thumbs_dir.is_dir():
        for f in thumbs_dir.glob("*.png"):
            f.unlink(missing_ok=True)


def _under_roots(path: str, roots: tuple[Path, ...]) -> bool:
    for r in roots:
        rs = str(r)
        if path == rs or path.startswith(rs if rs.endswith(os.sep) else rs + os.sep):
            return True
    return False


def reconcile(con: sqlite3.Connection, walked: dict[str, Entry],
              missing_roots: tuple[Path, ...] = ()) -> tuple[list[Entry], int, int]:
    """Apply moves and deletes; return (queue, deferred count, deleted count)."""
    rows = {r[0]: r[1:] for r in con.execute("SELECT path, id, size, mtime_ns, dev, ino FROM files")}
    missing = [p for p in rows if p not in walked and not _under_roots(p, missing_roots)]
    new = {p: e for p, e in walked.items() if p not in rows}
    by_ident = {(e.dev, e.ino, e.size, e.mtime_ns): p for p, e in new.items()}

    moved = deleted = 0
    work_queue: list[Entry] = []
    with db.transaction(con):
        for p in missing:
            fid, size, mtime_ns, dev, ino = rows[p]
            target = by_ident.pop((dev, ino, size, mtime_ns), None)
            if target is not None:
                con.execute("UPDATE files SET path=? WHERE id=?", (target, fid))
                del new[target]
                moved += 1
            else:
                con.execute("DELETE FROM files WHERE id=?", (fid,))
                deleted += 1
        for p, e in walked.items():
            row = rows.get(p)
            if p in new:
                work_queue.append(e)
            elif row is not None:
                fid, size, mtime_ns, dev, ino = row
                if (size, mtime_ns) != (e.size, e.mtime_ns):
                    work_queue.append(e)
                elif (dev, ino) != (e.dev, e.ino):
                    con.execute("UPDATE files SET dev=?, ino=? WHERE id=?", (e.dev, e.ino, fid))

    now = time.time_ns()
    # Defer only files modified within the last RECENT_NS; future mtimes are indexed immediately.
    ready = [e for e in work_queue if not (0 <= now - e.mtime_ns < RECENT_NS)]
    deferred = len(work_queue) - len(ready)
    if moved or deleted or deferred:
        log(f"moved={moved} deleted={deleted} deferred={deferred}")
    order = {k: i for i, k in enumerate(config.KIND_ORDER)}
    ready.sort(key=lambda e: (order[e.kind], e.path))
    return ready, deferred, deleted


def _write_file_rows(con: sqlite3.Connection, e: Entry, status: str, error: str | None, thumb: str | None,
                     segs: list[extract.Seg], vecs: list[np.ndarray | None]) -> None:
    fid = con.execute(
        "INSERT INTO files(path, kind, size, mtime_ns, dev, ino, status, error, thumb, indexed_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET kind=excluded.kind, size=excluded.size, "
        "mtime_ns=excluded.mtime_ns, dev=excluded.dev, ino=excluded.ino, status=excluded.status, "
        "error=excluded.error, thumb=excluded.thumb, indexed_at=excluded.indexed_at RETURNING id",
        (e.path, e.kind, e.size, e.mtime_ns, e.dev, e.ino, status, error, thumb, int(time.time())),
    ).fetchone()[0]
    con.execute("DELETE FROM segments WHERE file_id=?", (fid,))
    con.executemany(
        "INSERT INTO segments(file_id, kind, t, page, text, vec) VALUES(?,?,?,?,?,?)",
        [(fid, s.kind, s.t, s.page, s.text, None if v is None else v.astype("<f2").tobytes())
         for s, v in zip(segs, vecs)],
    )


def write_file(con: sqlite3.Connection, e: Entry, status: str, error: str | None, thumb: str | None,
               segs: list[extract.Seg], vecs: list[np.ndarray | None]) -> None:
    with db.transaction(con):
        _write_file_rows(con, e, status, error, thumb, segs, vecs)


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


def embed_segments(client: EmbedClient, segs: list[extract.Seg]) -> list[np.ndarray | None]:
    vecs: list[np.ndarray | None] = [None] * len(segs)
    text_idx = [i for i, s in enumerate(segs) if s.doc_text is not None]
    if text_idx:
        tv = client.embed_texts([segs[i].doc_text for i in text_idx])
        for i, v in zip(text_idx, tv):
            vecs[i] = v
    frame_idx = [i for i, s in enumerate(segs) if s.png is not None and s.kind == "frame"]
    if frame_idx:
        fv = _embed_image_group(client, [segs[i].png for i in frame_idx], IMAGE_BATCH_FRAME)
        for i, v in zip(frame_idx, fv):
            vecs[i] = v
    full_idx = [i for i, s in enumerate(segs) if s.png is not None and s.kind != "frame"]
    if full_idx:
        iv = _embed_image_group(client, [segs[i].png for i in full_idx], IMAGE_BATCH_FULL)
        for i, v in zip(full_idx, iv):
            vecs[i] = v
    return vecs


def _is_batchable_text(item: _Extracted) -> bool:
    return (
        item.error is None
        and item.segs is not None
        and len(item.segs) > 0
        and len(item.segs) < TEXT_BATCH
        and all(s.doc_text is not None and s.png is None for s in item.segs)
    )


def _sigterm(signum, frame):
    raise SystemExit(143)


def run(cfg: config.Config, limit: int | None = None) -> int:
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    lock_f = open(cfg.lock, "w")
    try:
        try:
            fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("mediadig: index already running", file=sys.stderr)
            return EXIT_RETRY
        prev_sig = None
        is_main = threading.current_thread() is threading.main_thread()
        if is_main:
            prev_sig = signal.signal(signal.SIGTERM, _sigterm)

        con = db.connect(cfg.db)
        try:
            check_fingerprint(con, cfg.thumbs_dir)
            roots = tuple(r for r in cfg.roots if r.is_dir())
            missing_roots = tuple(r for r in cfg.roots if r not in roots)
            for r in missing_roots:
                log(f"WARNING root missing (preserving existing entries): {r}")
            walked = walk(roots)
            work_queue, deferred, deleted = reconcile(con, walked, missing_roots=missing_roots)
            done_code = EXIT_RETRY if deferred else EXIT_OK
            if limit is not None:
                work_queue = work_queue[:limit]
            log(f"walked={len(walked)} queued={len(work_queue)}")
            if not work_queue:
                if deleted:
                    delete_orphan_thumbs(con, cfg.thumbs_dir)
                    db.optimize(con)
                return done_code

            cfg.thumbs_dir.mkdir(parents=True, exist_ok=True)
            ocr = Ocr(cfg.ocr_models)
            tracker = extract.ChildTracker()
            media = deque(i for i, e in enumerate(work_queue) if e.kind in MEDIA_KINDS)
            first_media_idx = media[0] if media else None
            has_visual = any(e.kind in VISUAL_KINDS for e in work_queue)
            frames_dir: Path | None = None
            pool: ThreadPoolExecutor | None = None
            pool_lock = threading.Lock()
            pending: deque[tuple[int, Future]] = deque()
            cancel = threading.Event()

            def ensure_media_pool() -> None:
                nonlocal frames_dir, pool
                with pool_lock:
                    if pool is not None or not media or cancel.is_set():
                        return
                    frames_dir = cfg.frames_dir
                    # Lock held: anything left here is from a run that was killed (SIGKILL, power loss).
                    shutil.rmtree(frames_dir, ignore_errors=True)
                    frames_dir.mkdir(parents=True, exist_ok=True)
                    pool = ThreadPoolExecutor(max_workers=PREFETCH)
                refill()

            def refill() -> None:
                with pool_lock:
                    if pool is None or frames_dir is None or cancel.is_set():
                        return
                    while len(pending) < PREFETCH and media:
                        i = media.popleft()
                        pending.append(
                            (i, pool.submit(extract.extract_frames, Path(work_queue[i].path), frames_dir, tracker))
                        )

            t_start = time.monotonic()
            server: IndexServer | None = None
            client: EmbedClient | None = None

            def ensure_client() -> EmbedClient:
                nonlocal server, client
                if client is None:
                    server = IndexServer(cfg, multimodal=has_visual)
                    client = server.__enter__()
                return client

            pending_writes: list[tuple[Entry, str, str | None, str | None, list[extract.Seg], list[np.ndarray | None]]] = []
            last_commit = time.monotonic()
            wrote_any = False

            def flush_writes(force: bool = False) -> None:
                nonlocal last_commit, wrote_any
                if not pending_writes:
                    return
                now = time.monotonic()
                if not force and len(pending_writes) < COMMIT_BATCH and (now - last_commit) < COMMIT_INTERVAL:
                    return
                with db.transaction(con):
                    for row in pending_writes:
                        _write_file_rows(con, *row)
                pending_writes.clear()
                last_commit = now
                wrote_any = True

            def save_thumb(e: Entry, thumb_png: bytes | None) -> str | None:
                if thumb_png is None:
                    return None
                tp = cfg.thumbs_dir / thumb_name(e)
                tp.write_bytes(thumb_png)
                return str(tp)

            def record_error(item: _Extracted, err: Exception) -> None:
                e = item.entry
                if isinstance(err, extract.Skipped):
                    pending_writes.append((e, "skipped", str(err), None, [], []))
                    log(f"[{item.n}/{len(work_queue)}] SKIP {e.path}: {err}")
                else:
                    msg = str(err).strip() or type(err).__name__
                    pending_writes.append((e, "error", msg[:500], None, [], []))
                    log(f"ERROR {e.path}: {msg[:300]}")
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

                def _extract_worker() -> None:
                    try:
                        for idx, e in enumerate(work_queue):
                            if cancel.is_set():
                                return
                            if first_media_idx is not None and idx + PREFETCH >= first_media_idx:
                                ensure_media_pool()
                            n = idx + 1
                            t0 = time.monotonic()
                            frames = None
                            try:
                                if e.kind in MEDIA_KINDS:
                                    ensure_media_pool()
                                    if cancel.is_set() or not pending:
                                        return
                                    i, fut = pending.popleft()
                                    assert work_queue[i] is e
                                    refill()
                                    frames = fut.result()
                                    segs, thumb_img = extract.process_frames(frames, ocr, cancel=cancel)
                                elif e.kind == "pdf":
                                    segs, thumb_img = extract.process_pdf(Path(e.path), ocr, cancel=cancel)
                                else:
                                    segs, thumb_img = extract.PROCESSORS[e.kind](Path(e.path), ocr)
                                thumb_png = None
                                if thumb_img is not None:
                                    buf = io.BytesIO()
                                    thumb_img.save(buf, format="PNG")
                                    thumb_png = buf.getvalue()
                                _put(_Extracted(n, e, segs=segs, thumb_png=thumb_png, extract_s=time.monotonic() - t0))
                            except OcrInitError as err:
                                _put(_Extracted(n, e, extract_s=time.monotonic() - t0, error=err))
                                return
                            except Exception as err:
                                _put(_Extracted(n, e, extract_s=time.monotonic() - t0, error=err))
                            finally:
                                if frames is not None:
                                    frames.cleanup()
                    finally:
                        _put(None)

                worker = threading.Thread(target=_extract_worker, name="extract", daemon=True)
                worker.start()
                lookahead: _Extracted | None = None
                eof = False
                try:
                    while not eof:
                        if lookahead is not None:
                            item: _Extracted | None = lookahead
                            lookahead = None
                        else:
                            item = out_q.get()
                        if item is None:
                            break

                        # Cross-file text batching: drain ready text-only items up to TEXT_BATCH segments.
                        if _is_batchable_text(item):
                            batch = [item]
                            assert item.segs is not None
                            total_segs = len(item.segs)
                            while total_segs < TEXT_BATCH:
                                try:
                                    nxt = out_q.get_nowait()
                                except queue.Empty:
                                    break
                                if nxt is None:
                                    eof = True
                                    break
                                if _is_batchable_text(nxt) and total_segs + len(nxt.segs or []) <= TEXT_BATCH:
                                    batch.append(nxt)
                                    total_segs += len(nxt.segs or [])
                                else:
                                    lookahead = nxt
                                    break
                            try:
                                c = ensure_client()
                            except RuntimeError as err:
                                log(f"FATAL {err}")
                                return EXIT_FATAL
                            t_emb = time.monotonic()
                            all_texts = [s.doc_text for it in batch for s in (it.segs or []) if s.doc_text is not None]
                            try:
                                all_vecs = c.embed_texts(all_texts)
                            except EmbedServerDown as err:
                                log(f"FATAL {err}")
                                return EXIT_FATAL
                            except EmbedError as batch_err:
                                if len(batch) == 1:
                                    record_error(batch[0], batch_err)
                                    continue
                                # Isolate batch errors per file so one bad file does not fail its neighbors.
                                for it in batch:
                                    try:
                                        assert it.segs is not None
                                        t_one = time.monotonic()
                                        vecs = embed_segments(c, it.segs)
                                        thumb = save_thumb(it.entry, it.thumb_png)
                                        pending_writes.append((it.entry, "ok", None, thumb, it.segs, vecs))
                                        dt = it.extract_s + (time.monotonic() - t_one)
                                        log(f"[{it.n}/{len(work_queue)}] {it.entry.kind} {it.entry.path} segs={len(it.segs)} {dt:.2f}s")
                                    except EmbedServerDown as err:
                                        log(f"FATAL {err}")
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
                                    thumb = save_thumb(it.entry, it.thumb_png)
                                    pending_writes.append((it.entry, "ok", None, thumb, it.segs, vecs))
                                    log(f"[{it.n}/{len(work_queue)}] {it.entry.kind} {it.entry.path} segs={k} {it.extract_s + emb_per:.2f}s")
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
                                except RuntimeError as err:
                                    log(f"FATAL {err}")
                                    return EXIT_FATAL
                                vecs = embed_segments(c, item.segs)
                            else:
                                vecs = [None] * len(item.segs)
                            thumb = save_thumb(e, item.thumb_png)
                            pending_writes.append((e, "ok", None, thumb, item.segs, vecs))
                            dt = item.extract_s + (time.monotonic() - t_emb)
                            log(f"[{item.n}/{len(work_queue)}] {e.kind} {e.path} segs={len(item.segs)} {dt:.2f}s")
                        except (OcrInitError, EmbedServerDown) as err:
                            log(f"FATAL {err}")
                            return EXIT_FATAL
                        except Exception as err:
                            record_error(item, err)
                            continue
                        flush_writes()
                finally:
                    cancel.set()
                    tracker.stop()
                    try:
                        # Stop llama-server before waiting on the extractor thread so SIGTERM cannot orphan GPU state.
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

                delete_orphan_thumbs(con, cfg.thumbs_dir)
                if wrote_any or deleted:
                    db.optimize(con)
                log(f"done: {len(work_queue)} files in {time.monotonic() - t_start:.1f}s")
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
        finally:
            con.close()
            if is_main and prev_sig is not None:
                signal.signal(signal.SIGTERM, prev_sig)
    finally:
        lock_f.close()

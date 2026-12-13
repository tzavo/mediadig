"""Tests for cross-OS indexer walk, reconcile, sample-rate re-indexing, and staged pipeline."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import numpy as np
from PIL import Image

from mediadig import config, db, extract, indexer, sampling
from mediadig.llama import EmbedError, EmbedServerDown


def _age(path: Path, seconds: float = 10.0) -> None:
    t = time.time() - seconds
    os.utime(path, (t, t))


def _make_cfg(roots: list[Path], data_dir: Path, sample_rates: sampling.SampleRateConfig | None = None) -> config.Config:
    return config.Config(
        paths=config.resolve_paths(data_dir=data_dir),
        roots=roots,
        sample_rates=sample_rates or sampling.SampleRateConfig(),
    )


def test_walk_skips_dotdirs_and_symlink_dirs_and_assigns_deepest_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    child = root / "ok"
    child.mkdir(parents=True)
    (root / ".git").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()

    f_img = child / "a.png"
    f_img.write_bytes(b"x")
    f_top = root / "top.txt"
    f_top.write_text("top")
    (root / ".git" / "ignored.png").write_bytes(b"x")
    (child / "notes.bin").write_bytes(b"x")
    ext_file = outside / "b.txt"
    ext_file.write_text("hi")
    (root / "link_dir").symlink_to(outside)
    (root / "link_file.txt").symlink_to(ext_file)
    (root / "broken.txt").symlink_to(tmp_path / "does_not_exist")

    found = indexer.walk([(1, root), (2, child)])
    assert found[str(f_img)].root_id == 2
    assert found[str(f_top)].root_id == 1
    assert str(root / "link_file.txt") in found
    assert str(root / ".git" / "ignored.png") not in found
    assert str(root / "link_dir" / "b.txt") not in found
    assert str(child / "notes.bin") not in found
    assert str(root / "broken.txt") not in found


def test_reconcile_persists_pending_deferred_moves_deletes_and_cross_root_resample(tmp_path: Path) -> None:
    r_slow = tmp_path / "slow"
    r_fast = tmp_path / "fast"
    r_slow.mkdir()
    r_fast.mkdir()

    a = r_slow / "a.txt"
    b = r_slow / "b.txt"
    clip = r_slow / "clip.mp4"
    fresh = r_slow / "fresh.txt"
    a.write_text("alpha")
    b.write_text("beta")
    clip.write_bytes(b"mp4")
    fresh.write_text("just written")
    for p in (a, b, clip):
        _age(p)

    con = db.connect(tmp_path / "idx.sqlite")
    try:
        id_slow, _ = db.upsert_root(con, r_slow)
        id_fast, _ = db.upsert_root(con, r_fast)
        rules = sampling.SampleRateRules(
            global_default_ms=2000,
            by_root={id_fast: sampling.RootSampleRates(default_ms=500)},
        )
        with db.transaction(con):
            sampling.save_rules_to_db(con, rules)

        walked = indexer.walk([(id_slow, r_slow), (id_fast, r_fast)])
        ready, deferred, deleted = indexer.reconcile(con, walked, rules=rules)
        assert {e.path for e, _ in ready} == {str(a), str(b), str(clip)}
        assert deferred == 1
        assert deleted == 0

        # Newly discovered files are persisted immediately so pause/crash keeps counts accurate
        st_before = db.status_counts(con)["totals"]
        assert st_before["discovered"] == 4
        assert st_before["pending"] == 3
        assert st_before["deferred"] == 1
        assert st_before["indexed"] == 0

        for e, step_ms in ready:
            indexer.write_file(con, e, "ok", None, None, [extract.Seg("chunk", text="t")], [None], sample_step_ms=step_ms)

        # Move a within same root, move clip from slow (2000ms) -> fast (500ms), delete b, age fresh
        a_moved = r_slow / "a_moved.txt"
        a.rename(a_moved)
        clip_moved = r_fast / "clip.mp4"
        clip.rename(clip_moved)
        b.unlink()
        _age(fresh)

        walked2 = indexer.walk([(id_slow, r_slow), (id_fast, r_fast)])
        ready2, deferred2, deleted2 = indexer.reconcile(con, walked2, rules=rules)
        ready_map = {e.path: step for e, step in ready2}
        assert set(ready_map) == {str(fresh), str(clip_moved)}
        assert ready_map[str(clip_moved)] == 500
        assert deferred2 == 0
        assert deleted2 == 1
        paths = {r[0] for r in con.execute("SELECT path FROM files")}
        assert str(a_moved) in paths
        assert str(b) not in paths
    finally:
        con.close()


def test_reconcile_preserves_missing_root_and_indexes_future_mtime(tmp_path: Path) -> None:
    root_a = tmp_path / "mounted"
    root_b = tmp_path / "unmounted"
    root_a.mkdir()
    root_b.mkdir()
    fa = root_a / "a.txt"
    fb = root_b / "b.txt"
    fa.write_text("alpha")
    fb.write_text("beta")
    _age(fa)
    _age(fb)

    future = root_a / "future.txt"
    future.write_text("from tomorrow")
    fut_ts = time.time() + 3600
    os.utime(future, (fut_ts, fut_ts))

    con = db.connect(tmp_path / "idx.sqlite")
    try:
        id_a, _ = db.upsert_root(con, root_a)
        id_b, _ = db.upsert_root(con, root_b)
        walked = indexer.walk([(id_a, root_a), (id_b, root_b)])
        ready, deferred, _ = indexer.reconcile(con, walked)
        assert deferred == 0
        assert str(future) in {e.path for e, _ in ready}
        for e, step_ms in ready:
            indexer.write_file(con, e, "ok", None, None, [extract.Seg("chunk", text="t")], [None], sample_step_ms=step_ms)

        walked_only_a = indexer.walk([(id_a, root_a)])
        _, _, deleted = indexer.reconcile(con, walked_only_a, missing_roots=(root_b,))
        assert deleted == 0
        paths = {r[0] for r in con.execute("SELECT path FROM files")}
        assert str(fb) in paths
    finally:
        con.close()


def test_staged_indexer_targeted_sample_rate_reindex_and_ipc_events(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "roots"
    root.mkdir()
    img_path = root / "meme.png"
    Image.new("RGB", (200, 120), color=(40, 120, 200)).save(img_path)
    gif_path = root / "anim.gif"
    gif_path.write_bytes(b"fake gif")
    mp4_path = root / "clip.mp4"
    mp4_path.write_bytes(b"fake mp4")
    txt_path = root / "note.txt"
    txt_path.write_text("Hello world from a test note about cats and dogs.")
    small_img = root / "tiny.png"
    Image.new("RGB", (8, 8), color=(0, 0, 0)).save(small_img)
    for p in (img_path, gif_path, mp4_path, txt_path, small_img):
        _age(p)

    extract_calls: list[tuple[str, int]] = []

    def fake_extract_frames(path: Path, work_dir: Path, step_ms: int = 2000, tracker=None, **kw) -> extract.Frames:
        extract_calls.append((path.name, step_ms))
        d = work_dir / f"{path.stem}_{step_ms}"
        d.mkdir(parents=True, exist_ok=True)
        frames = []
        n_frames = 2 if step_ms == 2000 else 4
        for idx in range(n_frames):
            fp = d / f"{idx:06d}.jpg"
            arr = np.full((64, 64, 3), 20, dtype=np.uint8)
            # Distinct spatial blocks per frame so perceptual aHash differs cleanly across frames
            arr[idx * 12 : idx * 12 + 16, (idx * 13) % 40 : (idx * 13) % 40 + 24] = 240
            Image.fromarray(arr).save(fp, format="JPEG")
            frames.append((idx * (step_ms / 1000.0), fp))
        return extract.Frames(d, frames)

    class FakeClient:
        def embed_texts(self, texts: list[str]) -> np.ndarray:
            v = np.zeros((len(texts), config.EMBED_DIM), np.float32)
            v[:, 0] = 1.0
            return v

        def embed_images(self, images: list[bytes], batch_size: int = 1) -> list[np.ndarray]:
            return [np.eye(1, config.EMBED_DIM, 1, dtype=np.float32)[0] for _ in images]

    class FakeServer:
        def __init__(self, cfg: config.Config, multimodal: bool = True, **kw):
            pass

        def __enter__(self) -> FakeClient:
            return FakeClient()

        def __exit__(self, *exc) -> None:
            pass

    class FakeOcr:
        def __init__(self, models_dir: Path, **kw):
            pass

        def text(self, img: Image.Image) -> str:
            return "MEME CAPTION"

    monkeypatch.setattr(extract, "extract_frames", fake_extract_frames)
    monkeypatch.setattr(indexer, "IndexServer", FakeServer)
    monkeypatch.setattr(indexer, "Ocr", FakeOcr)

    events: list[dict] = []
    cfg = _make_cfg([root], tmp_path / "data")
    assert indexer.run(cfg, on_event=events.append) == config.EXIT_OK
    assert any(ev.get("event") == "scan_complete" for ev in events)
    assert any(ev.get("event") == "run_done" for ev in events)
    assert sorted(extract_calls) == [("anim.gif", 2000), ("clip.mp4", 2000)]

    con = db.connect(cfg.db, readonly=True)
    try:
        rows = dict(con.execute("SELECT path, status FROM files"))
        assert rows[str(img_path)] == "ok"
        assert rows[str(gif_path)] == "ok"
        assert rows[str(mp4_path)] == "ok"
        assert rows[str(txt_path)] == "ok"
        assert rows[str(small_img)] == "error"
        gif_segs_before = con.execute(
            "SELECT COUNT(*) FROM segments s JOIN files f ON f.id = s.file_id WHERE f.path = ?",
            (str(gif_path),),
        ).fetchone()[0]
        assert gif_segs_before == 2
    finally:
        con.close()

    # Change ONLY .gif sample rate to 500ms: only anim.gif re-indexes, old 2 frames replaced by 4!
    extract_calls.clear()
    cfg2 = _make_cfg([root], tmp_path / "data", sampling.SampleRateConfig(by_ext={".gif": 500}))
    assert indexer.run(cfg2) == config.EXIT_OK
    assert extract_calls == [("anim.gif", 500)]

    con = db.connect(cfg.db, readonly=True)
    try:
        gif_step, gif_segs_after = con.execute(
            "SELECT f.sample_step_ms, COUNT(s.id) FROM files f "
            "JOIN segments s ON s.file_id = f.id WHERE f.path = ?",
            (str(gif_path),),
        ).fetchone()
        mp4_step = con.execute("SELECT sample_step_ms FROM files WHERE path = ?", (str(mp4_path),)).fetchone()[0]
        assert gif_step == 500
        assert gif_segs_after == 4
        assert mp4_step == 2000
    finally:
        con.close()


def test_media_prefetch_and_fatal_embed_cancellation(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "roots"
    root.mkdir()
    vid = root / "clip.mp4"
    vid.write_bytes(b"fake mp4")
    txt = root / "a.txt"
    txt.write_text("some text")
    _age(vid)
    _age(txt)

    def fake_extract_frames(path: Path, work_dir: Path, step_ms: int = 2000, tracker=None, **kw) -> extract.Frames:
        d = work_dir / "f0"
        d.mkdir(parents=True, exist_ok=True)
        fp = d / "000001.jpg"
        Image.new("RGB", (128, 128), color=(10, 200, 30)).save(fp, format="JPEG")
        return extract.Frames(d, [(0.5, fp)])

    exited = False

    class FailingClient:
        def embed_texts(self, texts: list[str]) -> np.ndarray:
            raise EmbedServerDown("gone")

        def embed_image_png(self, png: bytes) -> np.ndarray:
            v = np.zeros(config.EMBED_DIM, np.float32)
            v[0] = 1.0
            return v

    class TrackingServer:
        def __init__(self, cfg: config.Config, multimodal: bool = True, **kw):
            self.multimodal = multimodal

        def __enter__(self) -> FailingClient:
            return FailingClient()

        def __exit__(self, *exc) -> None:
            nonlocal exited
            exited = True

    class FakeOcr:
        def __init__(self, models_dir: Path, **kw):
            pass

        def text(self, img: Image.Image) -> str:
            return "frame text"

    monkeypatch.setattr(extract, "extract_frames", fake_extract_frames)
    monkeypatch.setattr(indexer, "IndexServer", TrackingServer)
    monkeypatch.setattr(indexer, "Ocr", FakeOcr)

    prev_handler = signal.getsignal(signal.SIGTERM)
    cfg = _make_cfg([root], tmp_path / "data")
    rc = indexer.run(cfg)
    assert rc == config.EXIT_FATAL
    assert exited is True
    assert signal.getsignal(signal.SIGTERM) is prev_handler


def test_lazy_index_server_text_only_batching_and_error_isolation(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "roots"
    root.mkdir()
    for i in range(6):
        p = root / f"doc_{i}.txt"
        p.write_text("POISON_FILE" if i == 2 else f"clean document number {i}")
        _age(p)

    server_starts: list[bool] = []

    class BatchClient:
        def embed_texts(self, texts: list[str]) -> np.ndarray:
            if any("POISON_FILE" in t for t in texts):
                raise EmbedError("bad text")
            v = np.zeros((len(texts), config.EMBED_DIM), np.float32)
            v[:, 0] = 1.0
            return v

    class TextOnlyServer:
        def __init__(self, cfg: config.Config, multimodal: bool = True, **kw):
            server_starts.append(multimodal)

        def __enter__(self) -> BatchClient:
            return BatchClient()

        def __exit__(self, *exc) -> None:
            pass

    monkeypatch.setattr(indexer, "IndexServer", TextOnlyServer)
    cfg = _make_cfg([root], tmp_path / "data")
    assert indexer.run(cfg) == config.EXIT_OK
    assert server_starts == [False]

    con = db.connect(cfg.db, readonly=True)
    try:
        rows = dict(con.execute("SELECT path, status FROM files"))
        assert rows[str(root / "doc_2.txt")] == "error"
        for i in (0, 1, 3, 4, 5):
            assert rows[str(root / f"doc_{i}.txt")] == "ok"
    finally:
        con.close()


def test_thumb_name_busts_on_step_and_zero_inode() -> None:
    e1 = indexer.Entry("/a/clip.mp4", "video", 100, 500, 1, 10)
    assert indexer.thumb_name(e1, 2000) == indexer.thumb_name(e1, None)
    assert indexer.thumb_name(e1, 500) != indexer.thumb_name(e1, 2000)

    z1 = indexer.Entry("/a/one.png", "image", 100, 500, 0, 0)
    z2 = indexer.Entry("/a/two.png", "image", 100, 500, 0, 0)
    assert indexer.thumb_name(z1) != indexer.thumb_name(z2)


def test_emit_ipc_handles_cp1252_stdout_with_czech_and_emoji_filenames(tmp_path: Path, monkeypatch) -> None:
    import io
    import json
    import sys
    import threading

    filename = "český_meme_😀.png"

    # 1. TextIOWrapper with strict cp1252 encoding AND underlying binary buffer (Windows console/pipe)
    raw_buf = io.BytesIO()
    cp1252_stream = io.TextIOWrapper(raw_buf, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", cp1252_stream)
    indexer._emit_ipc({"event": "file_start", "path": f"/media/{filename}"}, threading.Lock())
    line_bytes = raw_buf.getvalue()
    assert line_bytes.isascii()
    decoded = json.loads(line_bytes.decode("utf-8"))
    assert decoded["path"].endswith(filename)

    # 2. Pure text stream without .buffer that rejects non-cp1252 characters
    class StrictCp1252TextOnly:
        encoding = "cp1252"

        def __init__(self) -> None:
            self.parts: list[str] = []

        def write(self, s: str) -> int:
            s.encode("cp1252", errors="strict")
            self.parts.append(s)
            return len(s)

        def flush(self) -> None:
            pass

    text_only = StrictCp1252TextOnly()
    monkeypatch.setattr(sys, "stdout", text_only)
    indexer._emit_ipc({"event": "file_done", "path": f"/media/{filename}"}, threading.Lock())
    decoded2 = json.loads("".join(text_only.parts))
    assert decoded2["path"].endswith(filename)

    # 3. Full indexer.run(worker_ipc=True) with cp1252 stdout & stderr and Czech + emoji file on disk
    root = tmp_path / "roots"
    root.mkdir()
    img = root / filename
    Image.new("RGB", (120, 120), color=(30, 140, 220)).save(img)
    _age(img)

    class FakeClient:
        def embed_images(self, images: list[bytes], batch_size: int = 1) -> list[np.ndarray]:
            return [np.eye(1, config.EMBED_DIM, 0, dtype=np.float32)[0] for _ in images]

    class FakeServer:
        def __init__(self, cfg: config.Config, multimodal: bool = True, **kw):
            pass

        def __enter__(self) -> FakeClient:
            return FakeClient()

        def __exit__(self, *exc) -> None:
            pass

    class FakeOcr:
        def __init__(self, models_dir: Path, **kw):
            pass

        def text(self, im: Image.Image) -> str:
            return "český popisek"

    out_buf = io.BytesIO()
    err_buf = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(out_buf, encoding="cp1252", errors="strict"))
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(err_buf, encoding="cp1252", errors="strict"))
    monkeypatch.setattr(indexer, "_start_stdin_watchdog", lambda cancel, tracker: None)
    monkeypatch.setattr(indexer, "IndexServer", FakeServer)
    monkeypatch.setattr(indexer, "Ocr", FakeOcr)

    cfg = _make_cfg([root], tmp_path / "data")
    assert indexer.run(cfg, worker_ipc=True) == config.EXIT_OK

    ipc_events = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
    assert any(ev.get("event") == "file_done" and ev.get("path", "").endswith(filename) for ev in ipc_events)


def test_extract_worker_unexpected_exception_propagates_as_fatal(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "roots"
    root.mkdir()
    p = root / "note.txt"
    p.write_text("hello world", encoding="utf-8")
    _age(p)

    def exploding_on_event(ev: dict) -> None:
        if ev.get("event") == "file_start":
            raise RuntimeError("unexpected worker IPC failure")

    cfg = _make_cfg([root], tmp_path / "data")
    rc = indexer.run(cfg, on_event=exploding_on_event)
    assert rc == config.EXIT_FATAL


def test_consumer_drains_final_queued_items_after_empty_timeout_and_worker_exit(
    tmp_path: Path, monkeypatch
) -> None:
    import queue as std_queue

    root = tmp_path / "roots"
    root.mkdir()
    doc = root / "final_item.txt"
    doc.write_text("must not be abandoned on timeout race", encoding="utf-8")
    _age(doc)

    class FakeClient:
        def embed_texts(self, texts: list[str]) -> np.ndarray:
            v = np.zeros((len(texts), config.EMBED_DIM), np.float32)
            v[:, 0] = 1.0
            return v

    class FakeServer:
        def __init__(self, cfg: config.Config, multimodal: bool = True, **kw):
            pass

        def __enter__(self) -> FakeClient:
            return FakeClient()

        def __exit__(self, *exc) -> None:
            pass

    real_queue_cls = std_queue.Queue

    class RacingQueue(real_queue_cls):
        def __init__(self, maxsize: int = 0) -> None:
            super().__init__(maxsize=maxsize)
            self._injected_empty = False

        def get(self, block: bool = True, timeout: float | None = None):
            if not self._injected_empty:
                self._injected_empty = True
                # Wait until the worker has pushed BOTH the _Extracted item and the None sentinel
                # and exited (reproducing the exact queue.Empty + not worker.is_alive() race).
                deadline = time.monotonic() + 5.0
                while self.qsize() < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
                time.sleep(0.05)
                raise std_queue.Empty
            return super().get(block=block, timeout=timeout)

    monkeypatch.setattr(indexer.queue, "Queue", RacingQueue)
    monkeypatch.setattr(indexer, "IndexServer", FakeServer)

    cfg = _make_cfg([root], tmp_path / "data")
    assert indexer.run(cfg) == config.EXIT_OK

    con = db.connect(cfg.db, readonly=True)
    try:
        status = con.execute("SELECT status FROM files WHERE path = ?", (str(doc),)).fetchone()[0]
        assert status == "ok"
    finally:
        con.close()

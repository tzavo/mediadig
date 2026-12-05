"""Tests for indexer walk, reconcile, write_file, and staged run pipeline."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import numpy as np
from PIL import Image

from mediadig import config, db, extract, indexer
from mediadig.llama import EmbedError, EmbedServerDown


def _age(path: Path, seconds: float = 10.0) -> None:
    t = time.time() - seconds
    os.utime(path, (t, t))


def test_walk_skips_dotdirs_and_symlink_dirs(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "ok").mkdir(parents=True)
    (root / ".git").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()

    f_img = root / "ok" / "a.png"
    f_img.write_bytes(b"x")
    (root / ".git" / "ignored.png").write_bytes(b"x")
    (root / "ok" / "notes.bin").write_bytes(b"x")
    ext_file = outside / "b.txt"
    ext_file.write_text("hi")
    (root / "link_dir").symlink_to(outside)
    (root / "link_file.txt").symlink_to(ext_file)
    (root / "broken.txt").symlink_to(tmp_path / "does_not_exist")

    found = indexer.walk((root,))
    assert str(f_img) in found
    assert str(root / "link_file.txt") in found
    assert str(root / ".git" / "ignored.png") not in found
    assert str(root / "link_dir" / "b.txt") not in found
    assert str(root / "ok" / "notes.bin") not in found
    assert str(root / "broken.txt") not in found


def test_reconcile_moves_deletes_and_deferral(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    a = root / "a.txt"
    b = root / "b.txt"
    fresh = root / "fresh.txt"
    a.write_text("alpha")
    b.write_text("beta")
    fresh.write_text("just written")
    _age(a)
    _age(b)

    con = db.connect(tmp_path / "idx.sqlite")
    try:
        walked = indexer.walk((root,))
        ready, deferred, deleted = indexer.reconcile(con, walked)
        assert {e.path for e in ready} == {str(a), str(b)}
        assert deferred == 1
        assert deleted == 0

        # Persist a and b
        for e in ready:
            indexer.write_file(con, e, "ok", None, None, [extract.Seg("chunk", text="t")], [None])

        # Move a -> a_moved, delete b, age fresh
        a_moved = root / "a_moved.txt"
        a.rename(a_moved)
        b.unlink()
        _age(fresh)

        walked2 = indexer.walk((root,))
        ready2, deferred2, deleted2 = indexer.reconcile(con, walked2)
        assert [e.path for e in ready2] == [str(fresh)]
        assert deferred2 == 0
        assert deleted2 == 1
        paths = {r[0] for r in con.execute("SELECT path FROM files")}
        assert paths == {str(a_moved)}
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

    # File with a future timestamp (bad clock / ZIP skew) must NOT defer forever
    future = root_a / "future.txt"
    future.write_text("from tomorrow")
    fut_ts = time.time() + 3600
    os.utime(future, (fut_ts, fut_ts))

    con = db.connect(tmp_path / "idx.sqlite")
    try:
        walked = indexer.walk((root_a, root_b))
        ready, deferred, _ = indexer.reconcile(con, walked)
        assert deferred == 0
        assert str(future) in {e.path for e in ready}
        for e in ready:
            indexer.write_file(con, e, "ok", None, None, [extract.Seg("chunk", text="t")], [None])

        # Unmount root_b: rows under root_b must be preserved, not deleted
        walked_only_a = indexer.walk((root_a,))
        _, _, deleted = indexer.reconcile(con, walked_only_a, missing_roots=(root_b,))
        assert deleted == 0
        paths = {r[0] for r in con.execute("SELECT path FROM files")}
        assert str(fb) in paths
    finally:
        con.close()


def test_staged_indexer_run_end_to_end_and_reentrant(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "roots"
    root.mkdir()
    img_path = root / "meme.png"
    Image.new("RGB", (200, 120), color=(40, 120, 200)).save(img_path)
    txt_path = root / "note.txt"
    txt_path.write_text("Hello world from a test note about cats and dogs.")
    small_img = root / "tiny.png"
    Image.new("RGB", (8, 8), color=(0, 0, 0)).save(small_img)
    for p in (img_path, txt_path, small_img):
        _age(p)

    class FakeClient:
        def embed_texts(self, texts: list[str]) -> np.ndarray:
            v = np.zeros((len(texts), config.EMBED_DIM), np.float32)
            v[:, 0] = 1.0
            return v

        def embed_image_png(self, png: bytes) -> np.ndarray:
            v = np.zeros(config.EMBED_DIM, np.float32)
            v[1] = 1.0
            return v

    class FakeServer:
        def __init__(self, cfg: config.Config, multimodal: bool = True):
            self.cfg = cfg
            self.multimodal = multimodal

        def __enter__(self) -> FakeClient:
            return FakeClient()

        def __exit__(self, *exc) -> None:
            pass

    class FakeOcr:
        def __init__(self, models_dir: Path):
            pass

        def text(self, img: Image.Image) -> str:
            return "MEME CAPTION"

    monkeypatch.setattr(indexer, "IndexServer", FakeServer)
    monkeypatch.setattr(indexer, "Ocr", FakeOcr)

    cfg = config.Config((root,), tmp_path / "data", tmp_path / "data" / "thumbs")
    rc1 = indexer.run(cfg)
    assert rc1 == config.EXIT_OK

    # Second run in the same process verifies ChildTracker re-entrancy & idle fast path
    txt2 = root / "note2.txt"
    txt2.write_text("Second note added later.")
    _age(txt2)
    rc2 = indexer.run(cfg)
    assert rc2 == config.EXIT_OK

    con = db.connect(cfg.db, readonly=True)
    try:
        rows = dict(con.execute("SELECT path, status FROM files"))
        assert rows[str(img_path)] == "ok"
        assert rows[str(txt_path)] == "ok"
        assert rows[str(txt2)] == "ok"
        assert rows[str(small_img)] == "error"
        segs = con.execute("SELECT count(*) FROM segments").fetchone()[0]
        assert segs == 3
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

    def fake_extract_frames(path: Path, work_dir: Path, tracker=None) -> extract.Frames:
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
        def __init__(self, cfg: config.Config, multimodal: bool = True):
            self.multimodal = multimodal

        def __enter__(self) -> FailingClient:
            return FailingClient()

        def __exit__(self, *exc) -> None:
            nonlocal exited
            exited = True

    class FakeOcr:
        def __init__(self, models_dir: Path):
            pass

        def text(self, img: Image.Image) -> str:
            return "frame text"

    monkeypatch.setattr(extract, "extract_frames", fake_extract_frames)
    monkeypatch.setattr(indexer, "IndexServer", TrackingServer)
    monkeypatch.setattr(indexer, "Ocr", FakeOcr)

    prev_handler = signal.getsignal(signal.SIGTERM)
    cfg = config.Config((root,), tmp_path / "data", tmp_path / "data" / "thumbs")
    rc = indexer.run(cfg)
    assert rc == config.EXIT_FATAL
    assert exited is True
    assert signal.getsignal(signal.SIGTERM) is prev_handler
    assert not cfg.frames_dir.exists()


def test_lazy_index_server_text_only_batching_and_error_isolation(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "roots"
    root.mkdir()
    for i in range(6):
        p = root / f"doc_{i}.txt"
        p.write_text("POISON_FILE" if i == 2 else f"clean document number {i}")
        _age(p)

    server_starts: list[bool] = []
    batch_sizes: list[int] = []

    class BatchClient:
        def embed_texts(self, texts: list[str]) -> np.ndarray:
            batch_sizes.append(len(texts))
            if any("POISON_FILE" in t for t in texts):
                raise EmbedError("bad text")
            v = np.zeros((len(texts), config.EMBED_DIM), np.float32)
            v[:, 0] = 1.0
            return v

    class TextOnlyServer:
        def __init__(self, cfg: config.Config, multimodal: bool = True):
            server_starts.append(multimodal)

        def __enter__(self) -> BatchClient:
            return BatchClient()

        def __exit__(self, *exc) -> None:
            pass

    monkeypatch.setattr(indexer, "IndexServer", TextOnlyServer)
    cfg = config.Config((root,), tmp_path / "data", tmp_path / "data" / "thumbs")
    rc = indexer.run(cfg)
    assert rc == config.EXIT_OK
    # Text-only queue must boot IndexServer with multimodal=False (no --mmproj)
    assert server_starts == [False]

    con = db.connect(cfg.db, readonly=True)
    try:
        rows = dict(con.execute("SELECT path, status FROM files"))
        assert rows[str(root / "doc_2.txt")] == "error"
        for i in (0, 1, 3, 4, 5):
            assert rows[str(root / f"doc_{i}.txt")] == "ok"
    finally:
        con.close()


def test_lazy_index_server_skipped_when_all_files_fail(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "roots"
    root.mkdir()
    tiny = root / "tiny.png"
    Image.new("RGB", (4, 4)).save(tiny)
    _age(tiny)

    booted = False

    class NeverServer:
        def __init__(self, cfg: config.Config, multimodal: bool = True):
            nonlocal booted
            booted = True

    monkeypatch.setattr(indexer, "IndexServer", NeverServer)
    cfg = config.Config((root,), tmp_path / "data", tmp_path / "data" / "thumbs")
    assert indexer.run(cfg) == config.EXIT_OK
    assert booted is False


def test_process_frames_pixel_diff_skips_static_ocr_but_keeps_subtitle_changes(tmp_path: Path) -> None:
    d = tmp_path / "frames"
    d.mkdir()
    base = np.full((240, 320, 3), 40, dtype=np.uint8)
    f0, f1, f2 = d / "001.jpg", d / "002.jpg", d / "003.jpg"
    Image.fromarray(base).save(f0, format="JPEG", quality=95)
    Image.fromarray(base).save(f1, format="JPEG", quality=95)  # identical static frame
    sub = base.copy()
    sub[200:225, 60:260] = 245  # localized bright subtitle band on same background
    Image.fromarray(sub).save(f2, format="JPEG", quality=95)

    ocr_calls = 0

    class CountingOcr:
        def text(self, img: Image.Image) -> str:
            nonlocal ocr_calls
            ocr_calls += 1
            return "subtitle line" if ocr_calls == 2 else ""

    fr = extract.Frames(d, [(0.5, f0), (2.5, f1), (4.5, f2)])
    segs, thumb = extract.process_frames(fr, CountingOcr())  # type: ignore[arg-type]
    assert thumb is not None
    # Frame 1 (static duplicate) skipped OCR completely; frame 2 (subtitle) triggered OCR and was kept
    assert ocr_calls == 2
    assert [s.t for s in segs] == [0.5, 4.5]


def test_embed_image_group_retries_only_failing_chunk() -> None:
    calls: list[list[bytes]] = []

    class ChunkClient:
        def embed_images(self, images: list[bytes], batch_size: int = 1) -> list[np.ndarray]:
            calls.append(list(images))
            if len(images) > 1 and b"bad" in images:
                raise EmbedError("bad batch")
            return [np.ones(config.EMBED_DIM, np.float32) for _ in images]

    imgs = [b"a", b"b", b"c", b"bad"]
    vecs = indexer._embed_image_group(ChunkClient(), imgs, batch_size=2)  # type: ignore[arg-type]
    assert len(vecs) == 4
    # Chunk 1 ([a, b]) ran once and was NOT re-run when chunk 2 ([c, bad]) failed and split
    assert calls == [[b"a", b"b"], [b"c", b"bad"], [b"c"], [b"bad"]]

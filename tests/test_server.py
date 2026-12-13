"""Tests for daemon change-aware state reloads, status aggregation, and daemon.lock contention."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from mediadig import config, db, extract, indexer, server
from mediadig.lock import FileLock
from mediadig.server import App


def _cfg(root: Path, data_dir: Path) -> config.Config:
    return config.Config(paths=config.resolve_paths(data_dir=data_dir), roots=[root])


def test_app_reload_skips_noop_and_detects_writes_and_replacement(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, tmp_path / "data")
    cfg.data_dir.mkdir(parents=True)
    app = App(cfg, start_indexer=False)
    try:
        assert app.reload() is False

        con = db.connect(cfg.db)
        rid, _ = db.upsert_root(con, tmp_path)
        e1 = indexer.Entry(str(tmp_path / "a.txt"), "txt", 10, 100, 1, 1, root_id=rid)
        indexer.write_file(con, e1, "ok", None, None, [extract.Seg("chunk", text="alpha")], [None])
        con.close()

        assert app.reload() is True
        assert len(app.state.files) == 1
        assert app.reload() is False

        con = db.connect(cfg.db)
        e2 = indexer.Entry(str(tmp_path / "b.txt"), "txt", 12, 200, 1, 2, root_id=rid)
        indexer.write_file(con, e2, "ok", None, None, [extract.Seg("chunk", text="beta")], [None])
        e3 = indexer.Entry(str(tmp_path / "c.txt"), "txt", 5, 300, 1, 3, root_id=rid)
        indexer.write_file(con, e3, "error", "corrupt", None, [], [])
        e4 = indexer.Entry(str(tmp_path / "d.mp4"), "video", 99, 400, 1, 4, root_id=rid)
        indexer.write_file(con, e4, "skipped", "too long", None, [], [])
        con.close()

        assert app.reload() is True
        assert len(app.state.files) == 2

        snap = app.status_snapshot()
        totals = snap["indexer"]["totals"]
        assert totals["indexed"] == 2
        assert totals["errors"] == 1
        assert totals["skipped"] == 1
        assert totals["discovered"] == 4
        assert totals["segments"] == 2

        # Replace DB file with a fresh inode -> detected and reloaded
        # On Windows an open SQLite handle prevents unlinking the DB file.
        import os

        if os.name == "nt":
            app._close_ver_con_locked()
        cfg.db.unlink()
        for suffix in ("-wal", "-shm"):
            cfg.db.with_name(cfg.db.name + suffix).unlink(missing_ok=True)
        con = db.connect(cfg.db)
        rid2, _ = db.upsert_root(con, tmp_path)
        e1_new = indexer.Entry(str(tmp_path / "a.txt"), "txt", 10, 100, 1, 1, root_id=rid2)
        indexer.write_file(con, e1_new, "ok", None, None, [extract.Seg("chunk", text="only one")], [None])
        con.close()

        assert app.reload() is True
        assert len(app.state.files) == 1
    finally:
        app.close()


def test_app_reload_preserves_state_on_transient_operational_error(tmp_path: Path, monkeypatch) -> None:
    cfg = _cfg(tmp_path, tmp_path / "data")
    cfg.data_dir.mkdir(parents=True)
    con = db.connect(cfg.db)
    rid, _ = db.upsert_root(con, tmp_path)
    e1 = indexer.Entry(str(tmp_path / "a.txt"), "txt", 10, 100, 1, 1, root_id=rid)
    indexer.write_file(con, e1, "ok", None, None, [extract.Seg("chunk", text="alpha")], [None])
    con.close()

    app = App(cfg, start_indexer=False)
    try:
        assert app.reload() is True
        assert len(app.state.files) == 1

        con = db.connect(cfg.db)
        e2 = indexer.Entry(str(tmp_path / "b.txt"), "txt", 12, 200, 1, 2, root_id=rid)
        indexer.write_file(con, e2, "ok", None, None, [extract.Seg("chunk", text="beta")], [None])
        con.close()

        real_load = server.load_state
        monkeypatch.setattr(
            server, "load_state", lambda *a, **kw: (_ for _ in ()).throw(sqlite3.OperationalError("locked"))
        )
        assert app.reload() is False
        assert len(app.state.files) == 1

        monkeypatch.setattr(server, "load_state", real_load)
        assert app.reload() is True
        assert len(app.state.files) == 2
    finally:
        app.close()


def test_watch_debounce_and_daemon_lock_returns_already_running(tmp_path: Path) -> None:
    assert server.WATCH_DEBOUNCE_MS > indexer.RECENT_NS / 1_000_000

    cfg = _cfg(tmp_path, tmp_path / "data")
    cfg.data_dir.mkdir(parents=True)
    lock = FileLock(cfg.daemon_lock)
    assert lock.acquire({"pid": 1}) is True
    try:
        assert server.serve(cfg, start_indexer=False) == config.EXIT_ALREADY_RUNNING
    finally:
        lock.release()

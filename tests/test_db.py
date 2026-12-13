"""Tests for SQLite v3 schema, reset semantics, rebalancing, status buckets, file queries, and config."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from mediadig import config, db, sampling


def _insert_file(
    con: sqlite3.Connection,
    path: str,
    *,
    root_id: int | None,
    kind: str,
    ext: str,
    status: str = "ok",
    error: str | None = None,
    sample_step_ms: int | None = None,
    needs_reindex: int = 0,
    size: int = 100,
) -> int:
    return int(
        con.execute(
            "INSERT INTO files(path, root_id, kind, ext, size, mtime_ns, dev, ino, "
            "status, error, thumb, sample_step_ms, needs_reindex, indexed_at) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?) RETURNING id",
            (path, root_id, kind, ext, size, 1000, 1, hash(path) & 0xFFFFFFFF, status, error, sample_step_ms, needs_reindex, int(time.time())),
        ).fetchone()[0]
    )


def test_fresh_v3_schema_replaces_old_version_and_preserves_query_plan(tmp_path: Path) -> None:
    dbp = tmp_path / "legacy.sqlite"
    raw = sqlite3.connect(dbp)
    raw.executescript(
        """
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE files(id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL);
        INSERT INTO meta(key, value) VALUES('fingerprint', 'mediadig-v1 old');
        PRAGMA user_version = 2;
        """
    )
    raw.close()

    con = db.connect(dbp)
    try:
        assert con.execute("PRAGMA user_version").fetchone()[0] == db.SCHEMA_VERSION == 3
        assert db.get_meta(con, "fingerprint") == config.FINGERPRINT
        assert con.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert con.execute("PRAGMA synchronous").fetchone()[0] == 1

        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"meta", "roots", "sample_rate_rules", "files", "segments"} <= tables

        # CHECK constraint on files.status and sample_rate_rules.step_ms enforced directly
        with pytest.raises(sqlite3.IntegrityError):
            _insert_file(con, "/a.txt", root_id=None, kind="txt", ext=".txt", status="bogus")
        with pytest.raises(sqlite3.IntegrityError):
            con.execute(
                "INSERT INTO sample_rate_rules(root_id, ext, step_ms, updated_at) VALUES(NULL, '.gif', 100, 0)"
            )
        # COALESCE unique index prevents duplicate NULL scopes
        with pytest.raises(sqlite3.IntegrityError):
            con.execute(
                "INSERT INTO sample_rate_rules(root_id, ext, step_ms, updated_at) VALUES(NULL, NULL, 2000, 0)"
            )

        plan = [
            r[3]
            for r in con.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT f.id, f.root_id, f.path, f.kind, f.thumb, s.id, s.kind, s.t, s.page, s.text, s.vec "
                "FROM segments s JOIN files f ON f.id = s.file_id JOIN roots r ON r.id = f.root_id "
                "WHERE f.status = 'ok' AND r.enabled = 1 "
                "ORDER BY f.id, s.page, s.t, s.id"
            )
        ]
        assert not any("TEMP B-TREE" in step for step in plan), plan
    finally:
        con.close()


def test_transaction_and_readonly_and_fingerprint_reset(tmp_path: Path) -> None:
    dbp = tmp_path / "tx.sqlite"
    thumbs = tmp_path / "thumbs"
    thumbs.mkdir()
    (thumbs / "old.png").write_bytes(b"png")

    con = db.connect(dbp)
    try:
        with db.transaction(con):
            db.set_meta(con, "k", "v1")
        assert db.get_meta(con, "k") == "v1"

        with pytest.raises(RuntimeError):
            with db.transaction(con):
                db.set_meta(con, "k", "v2")
                raise RuntimeError("boom")
        assert db.get_meta(con, "k") == "v1"
        assert not con.in_transaction

        with db.transaction(con):
            db.set_meta(con, "fingerprint", "stale-fp")
        assert db.reset_if_fingerprint_mismatch(con, thumbs) is True
        assert db.get_meta(con, "fingerprint") == config.FINGERPRINT
        assert not (thumbs / "old.png").exists()
        assert db.reset_if_fingerprint_mismatch(con, thumbs) is False
    finally:
        con.close()

    ro = db.connect(dbp, readonly=True)
    try:
        with pytest.raises(sqlite3.OperationalError):
            db.set_meta(ro, "x", "y")
    finally:
        ro.close()


def test_nested_root_rebalance_delete_and_revert_sample_rate(tmp_path: Path) -> None:
    parent = tmp_path / "media"
    child = parent / "gifs"
    child.mkdir(parents=True)

    con = db.connect(tmp_path / "idx.sqlite")
    try:
        parent_id, _ = db.upsert_root(con, parent)
        with db.transaction(con):
            gif_id = _insert_file(
                con, str(child / "cat.gif"), root_id=parent_id, kind="gif", ext=".gif", sample_step_ms=2000
            )
            vid_id = _insert_file(
                con, str(parent / "clip.mp4"), root_id=parent_id, kind="video", ext=".mp4", sample_step_ms=2000
            )
            manual_id = _insert_file(
                con, str(parent / "manual.mp4"), root_id=parent_id, kind="video", ext=".mp4",
                sample_step_ms=2000, needs_reindex=2,
            )

        # Adding nested child root immediately reassigns cat.gif to child_id
        child_id, rebal = db.upsert_root(con, child)
        assert rebal["reassigned_files"] == 1
        assert con.execute("SELECT root_id FROM files WHERE id = ?", (gif_id,)).fetchone()[0] == child_id
        assert con.execute("SELECT root_id FROM files WHERE id = ?", (vid_id,)).fetchone()[0] == parent_id

        # Setting child root default to 500ms queues only cat.gif (needs_reindex=1)
        rules = sampling.SampleRateRules(
            global_default_ms=2000,
            by_root={child_id: sampling.RootSampleRates(default_ms=500)},
        )
        with db.transaction(con):
            sampling.save_rules_to_db(con, rules)
            res = db.rebalance_roots_and_sample_rates(con, rules)
        assert res["queued_reindex"] == 1
        assert con.execute("SELECT needs_reindex FROM files WHERE id = ?", (gif_id,)).fetchone()[0] == 1
        assert con.execute("SELECT needs_reindex FROM files WHERE id = ?", (vid_id,)).fetchone()[0] == 0
        assert con.execute("SELECT needs_reindex FROM files WHERE id = ?", (manual_id,)).fetchone()[0] == 2

        # Reverting child root back to 2000ms clears needs_reindex=1 on cat.gif, keeps needs_reindex=2 on manual.mp4
        rules_revert = sampling.SampleRateRules(global_default_ms=2000)
        with db.transaction(con):
            sampling.save_rules_to_db(con, rules_revert)
            res2 = db.rebalance_roots_and_sample_rates(con, rules_revert)
        assert res2["cleared_reindex"] == 1
        assert con.execute("SELECT needs_reindex FROM files WHERE id = ?", (gif_id,)).fetchone()[0] == 0
        assert con.execute("SELECT needs_reindex FROM files WHERE id = ?", (manual_id,)).fetchone()[0] == 2

        # Deleting child root reassigns cat.gif back to parent instead of purging it
        deleted = db.delete_root(con, child_id, purge=True)
        assert deleted["reassigned_files"] == 1
        assert deleted["purged_files"] == 0
        assert con.execute("SELECT root_id FROM files WHERE id = ?", (gif_id,)).fetchone()[0] == parent_id

        # Deleting parent root purges all now-uncovered files
        deleted_parent = db.delete_root(con, parent_id, purge=True)
        assert deleted_parent["purged_files"] == 3
        assert con.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 0
    finally:
        con.close()


def test_five_bucket_status_invariant_and_paginated_file_inspector(tmp_path: Path) -> None:
    r1 = tmp_path / "r1"
    r1.mkdir()
    con = db.connect(tmp_path / "status.sqlite")
    try:
        rid, _ = db.upsert_root(con, r1)
        with db.transaction(con):
            ok_id = _insert_file(con, str(r1 / "ok.png"), root_id=rid, kind="image", ext=".png", status="ok")
            _insert_file(
                con, str(r1 / "reidx.gif"), root_id=rid, kind="gif", ext=".gif",
                status="ok", sample_step_ms=2000, needs_reindex=1,
            )
            _insert_file(con, str(r1 / "new.mp4"), root_id=rid, kind="video", ext=".mp4", status="pending")
            _insert_file(con, str(r1 / "fresh.txt"), root_id=rid, kind="txt", ext=".txt", status="deferred")
            _insert_file(
                con, str(r1 / "český_bad.mkv"), root_id=rid, kind="video", ext=".mkv",
                status="error", error="Corrupt Červený stream",
            )
            _insert_file(
                con, str(r1 / "long.mp4"), root_id=rid, kind="video", ext=".mp4",
                status="skipped", error="longer than 10 min",
            )
            con.execute(
                "INSERT INTO segments(file_id, kind, text) VALUES(?, 'image', 'hello')",
                (ok_id,),
            )

        st = db.status_counts(con)
        t = st["totals"]
        assert t["discovered"] == 6
        assert t["indexed"] == 1
        assert t["pending"] == 2  # new.mp4 (pending) + reidx.gif (ok + needs_reindex=1)
        assert t["deferred"] == 1
        assert t["errors"] == 1
        assert t["skipped"] == 1
        assert t["segments"] == 1
        assert t["discovered"] == t["indexed"] + t["pending"] + t["deferred"] + t["errors"] + t["skipped"]

        # Disjoint status filters match exact buckets
        pend = db.query_files(con, statuses=["pending"])
        assert pend["total"] == 2
        assert {it["ext"] for it in pend["items"]} == {".gif", ".mp4"}

        ok_only = db.query_files(con, statuses=["ok"])
        assert ok_only["total"] == 1
        assert ok_only["items"][0]["ext"] == ".png"

        # Case-insensitive Unicode substring query over path and error
        q_err = db.query_files(con, statuses=["error", "skipped"], q="červený")
        assert q_err["total"] == 1
        assert q_err["items"][0]["status"] == "error"

        q_path = db.query_files(con, q="ČESKÝ_BAD")
        assert q_path["total"] == 1
    finally:
        con.close()


def test_config_roundtrip_isolation_and_legacy_rejection(tmp_path: Path, monkeypatch) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))

    data_dir = tmp_path / "custom-data"
    root_a = tmp_path / "Pics"
    root_b = tmp_path / "Vids"
    root_a.mkdir()
    root_b.mkdir()

    paths = config.resolve_paths(data_dir=data_dir)
    assert paths.config_file == data_dir / "config.toml"
    assert paths.logs_dir == data_dir / "logs"
    assert paths.secret_file == rt / f"daemon-{paths.data_dir_id}.json"
    assert set(paths.log_paths) == {"daemon", "indexer", "index_embed", "query_embed"}

    rates = sampling.SampleRateConfig(
        global_default_ms=2500,
        by_ext={".gif": 500},
        by_root={str(root_b): sampling.RootSampleRates(default_ms=1000, by_ext={".mkv": 5000})},
    )
    cfg = config.Config(
        paths=paths,
        roots=[root_a, root_b],
        sample_rates=rates,
        compute=config.ComputeConfig(device="cuda", embed_device="auto", ocr_device="cpu"),
        daemon=config.DaemonConfig(
            keep_running_on_gui_exit=False,
            query_embedder="external",
            query_embedder_idle_seconds=120,
            external_embed_url="http://127.0.0.1:8088",
        ),
        max_media_seconds=450,
    )
    config.save_config(cfg)

    loaded = config.load(data_dir=data_dir)
    assert loaded.roots == [root_a, root_b]
    assert loaded.max_media_seconds == 450
    assert loaded.sample_rates == rates
    assert loaded.compute == cfg.compute
    assert loaded.daemon == cfg.daemon

    # Legacy bare top-level roots is explicitly rejected
    legacy_data = tmp_path / "legacy-data"
    legacy_data.mkdir()
    (legacy_data / "config.toml").write_text('roots = ["/tmp/a"]\n', encoding="utf-8")
    with pytest.raises(config.ConfigError, match="legacy"):
        config.load(data_dir=legacy_data)

    # Non-loopback external_embed_url rejected
    with pytest.raises(config.ConfigError):
        config.validate_external_embed_url("http://192.168.1.5:8080")
    with pytest.raises(config.ConfigError):
        config.validate_external_embed_url("/run/user/1000/embed.sock")


def test_keep_files_root_removal_survives_reconcile_and_unrelated_purge(tmp_path: Path) -> None:
    from mediadig import indexer

    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    root_c = tmp_path / "root_c"
    for d in (root_a, root_b, root_c):
        d.mkdir()

    fa = root_a / "kept.txt"
    fb = root_b / "gone.txt"
    fc = root_c / "disabled_gone.txt"
    fa.write_text("keep me", encoding="utf-8")
    fb.write_text("purge me", encoding="utf-8")
    fc.write_text("disabled then purge", encoding="utf-8")

    con = db.connect(tmp_path / "keep.sqlite")
    try:
        id_a, _ = db.upsert_root(con, root_a)
        id_b, _ = db.upsert_root(con, root_b)
        id_c, _ = db.upsert_root(con, root_c)
        with db.transaction(con):
            fid_a = _insert_file(con, str(fa), root_id=id_a, kind="txt", ext=".txt", status="ok")
            fid_b = _insert_file(con, str(fb), root_id=id_b, kind="txt", ext=".txt", status="ok")
            fid_c = _insert_file(con, str(fc), root_id=id_c, kind="txt", ext=".txt", status="ok")
            con.execute("INSERT INTO segments(file_id, kind, text) VALUES(?, 'chunk', 'alpha kept')", (fid_a,))
            con.execute("INSERT INTO segments(file_id, kind, text) VALUES(?, 'chunk', 'beta gone')", (fid_b,))
            con.execute("INSERT INTO segments(file_id, kind, text) VALUES(?, 'chunk', 'gamma disabled')", (fid_c,))

        # 1. Remove root A with purge=False (--keep-files): files become detached (root_id IS NULL)
        del_a = db.delete_root(con, id_a, purge=False)
        assert del_a["purged_files"] == 0
        assert con.execute("SELECT root_id FROM files WHERE id = ?", (fid_a,)).fetchone()[0] is None
        assert con.execute("SELECT COUNT(*) FROM segments WHERE file_id = ?", (fid_a,)).fetchone()[0] == 1

        # Disable root C before reconciling
        db.upsert_root(con, root_c, enabled=False)

        # 2. Running reconcile() on live enabled root B must NOT delete root A's detached row or root C's row
        walked_b = indexer.walk([(id_b, root_b)])
        _ready, _deferred, deleted = indexer.reconcile(con, walked_b, live_root_ids={id_b})
        assert deleted == 0
        assert con.execute("SELECT COUNT(*) FROM files WHERE id = ?", (fid_a,)).fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM segments WHERE file_id = ?", (fid_a,)).fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM files WHERE id = ?", (fid_c,)).fetchone()[0] == 1

        # 3. Purging unrelated enabled root B must delete ONLY root B's rows, leaving root A's kept files intact
        del_b = db.delete_root(con, id_b, purge=True)
        assert del_b["purged_files"] == 1
        assert con.execute("SELECT COUNT(*) FROM files WHERE id = ?", (fid_b,)).fetchone()[0] == 0
        assert con.execute("SELECT COUNT(*) FROM segments WHERE file_id = ?", (fid_b,)).fetchone()[0] == 0
        assert con.execute("SELECT COUNT(*) FROM files WHERE id = ?", (fid_a,)).fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM segments WHERE file_id = ?", (fid_a,)).fetchone()[0] == 1

        # 4. Purging unrelated disabled root C must delete ONLY root C's rows, STILL leaving root A intact
        del_c = db.delete_root(con, id_c, purge=True)
        assert del_c["purged_files"] == 1
        assert con.execute("SELECT COUNT(*) FROM files WHERE id = ?", (fid_c,)).fetchone()[0] == 0
        assert con.execute("SELECT COUNT(*) FROM files WHERE id = ?", (fid_a,)).fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM segments WHERE file_id = ?", (fid_a,)).fetchone()[0] == 1

        # 5. Re-adding root A seamlessly re-attaches its kept file
        new_id_a, rebal = db.upsert_root(con, root_a)
        assert rebal["reassigned_files"] == 1
        assert con.execute("SELECT root_id FROM files WHERE id = ?", (fid_a,)).fetchone()[0] == new_id_a
    finally:
        con.close()

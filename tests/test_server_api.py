"""Integration tests for canonical /v1 REST endpoints, sample-rate preview/apply, and poison-file guard."""

from __future__ import annotations

import http.client
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mediadig import auth, client as md_client, config, db, extract, indexer, server


def _make_minimal_pdf(path: Path) -> None:
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(out))


def _start_daemon(cfg: config.Config) -> tuple[auth.DaemonSecret, threading.Thread]:
    t = threading.Thread(target=server.serve, kwargs={"cfg": cfg, "start_indexer": False}, daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if cfg.secret_file.exists():
            try:
                sec = auth.read_daemon_secret(cfg.secret_file)
                return sec, t
            except auth.SecretFileError:
                pass
        time.sleep(0.05)
    raise AssertionError("daemon did not start")


def _fetch_binary(sec: auth.DaemonSecret, path: str, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(sec.host, sec.port, timeout=5.0)
    try:
        req_hdrs = {
            "Host": f"{sec.host}:{sec.port}",
            "Authorization": f"Bearer {sec.token}",
            **(headers or {}),
        }
        conn.request("GET", path, headers=req_hdrs)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def test_full_v1_api_lifecycle_roots_sampling_search_assets_and_shutdown(tmp_path: Path, monkeypatch) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))

    data_dir = tmp_path / "data"
    r1 = tmp_path / "media"
    r1_gifs = r1 / "gifs"
    r1_gifs.mkdir(parents=True)

    img_file = r1 / "cat.png"
    Image.new("RGB", (300, 200), (50, 120, 200)).save(img_file)
    pdf_file = r1 / "doc.pdf"
    _make_minimal_pdf(pdf_file)
    gif_file = r1_gifs / "dance.gif"
    gif_file.write_bytes(b"fake")
    vid_file = r1 / "movie.mp4"
    vid_file.write_bytes(b"fake")

    cfg = config.Config(
        paths=config.resolve_paths(data_dir=data_dir),
        roots=[r1],
        daemon=config.DaemonConfig(query_embedder="disabled"),
    )
    config.save_config(cfg)

    # Pre-seed DB with realistic indexed files, segments, vectors, thumbnail, and one error file
    cfg.thumbs_dir.mkdir(parents=True, exist_ok=True)
    thumb_path = cfg.thumbs_dir / "cat_thumb.png"
    Image.new("RGB", (96, 64), (50, 120, 200)).save(thumb_path)

    con = db.connect(cfg.db)
    db.sync_config_to_db(con, cfg)
    r1_id = con.execute("SELECT id FROM roots WHERE path = ?", (str(r1),)).fetchone()[0]
    v_cat = np.zeros(config.EMBED_DIM, np.float32)
    v_cat[0] = 1.0
    v_similar = np.zeros(config.EMBED_DIM, np.float32)
    v_similar[0] = 0.99
    v_similar[1] = 0.14106736
    v_similar /= np.linalg.norm(v_similar)

    with db.transaction(con):
        indexer._write_file_rows(
            con,
            indexer.Entry(str(img_file), "image", 500, 1000, 1, 1, root_id=r1_id),
            "ok",
            None,
            str(thumb_path),
            [extract.Seg("image", text="orange cat on keyboard")],
            [v_cat],
        )
        indexer._write_file_rows(
            con,
            indexer.Entry(str(pdf_file), "pdf", 500, 1000, 1, 2, root_id=r1_id),
            "ok",
            None,
            None,
            [extract.Seg("chunk", page=1, text="quarterly invoice report")],
            [v_similar],
        )
        indexer._write_file_rows(
            con,
            indexer.Entry(str(gif_file), "gif", 500, 1000, 1, 3, root_id=r1_id),
            "ok",
            None,
            None,
            [extract.Seg("frame", t=0.5, text="dancing cat")],
            [v_similar],
            sample_step_ms=2000,
        )
        indexer._write_file_rows(
            con,
            indexer.Entry(str(vid_file), "video", 500, 1000, 1, 4, root_id=r1_id),
            "error",
            "corrupt moov atom",
            None,
            [],
            [],
        )
    cat_fid = con.execute("SELECT id FROM files WHERE path = ?", (str(img_file),)).fetchone()[0]
    pdf_fid = con.execute("SELECT id FROM files WHERE path = ?", (str(pdf_file),)).fetchone()[0]
    con.close()

    sec, thread = _start_daemon(cfg)
    c = md_client.DaemonClient(data_dir=data_dir)
    try:
        # 1. Verified /v1/health with HMAC proof
        h = c.health()
        assert h["ok"] is True
        assert h["instance_id"] == sec.instance_id
        assert h["data_dir_id"] == cfg.data_dir_id
        assert "uptime_s" in h
        assert "compute" in h

        # 2. /v1/status 5-bucket counting invariant + compute + log_paths
        st = c.status()
        totals = st["indexer"]["totals"]
        assert totals["discovered"] == 4
        assert totals["indexed"] == 3
        assert totals["errors"] == 1
        assert totals["discovered"] == (
            totals["indexed"] + totals["pending"] + totals["deferred"] + totals["errors"] + totals["skipped"]
        )
        assert set(st["daemon"]["log_paths"]) == {"daemon", "indexer", "index_embed", "query_embed"}
        assert "active_embed" in st["daemon"]["compute"]

        # 3. Roots CRUD: add nested child root -> immediately reassigns dance.gif
        created = c.add_root(str(r1_gifs))
        r2_id = created["root"]["id"]
        assert created["reassigned_files"] == 1

        # Duplicate root -> 409
        with pytest.raises(md_client.DaemonClientError) as exc_dup:
            c.add_root(str(r1_gifs))
        assert exc_dup.value.status == 409

        # 4. Sample-rate preview & apply using GUI payload shape (default_seconds + directories by path!)
        gui_payload = {
            "default_seconds": 2.0,
            "by_ext": {},
            "directories": {str(r1_gifs): {"default_seconds": 0.5, "by_ext": {}}},
            "apply_reindex": False,
        }
        prev = c.preview_sample_rates(gui_payload)
        assert prev["affected_files"] == 1
        assert prev["affected_by_root"][str(r2_id)] == 1

        applied = c.put_sample_rates(gui_payload)
        assert applied["affected_files"] == 1
        # dance.gif is now counted in pending (not indexed), preserving exact sum
        st_after = c.status()["indexer"]["totals"]
        assert st_after["indexed"] == 2
        assert st_after["pending"] == 1
        assert st_after["errors"] == 1
        assert st_after["discovered"] == 4

        # 5. GET /v1/config/sample-rates returns both canonical and GUI keys
        sr_get = c.get_sample_rates()
        assert sr_get["global_default"] == 2.0
        assert sr_get["default_seconds"] == 2.0
        assert sr_get["by_root"][str(r2_id)]["default"] == 0.5
        assert sr_get["directories"][str(r1_gifs)]["default_seconds"] == 0.5

        # 6. PATCH /v1/config accepts GUI provider strings ("CPUExecutionProvider") cleanly
        patched_cfg = c.patch_config({
            "compute": {"device": "cpu", "embed_device": "cpu", "ocr_device": "CPUExecutionProvider"},
            "daemon": {"keep_running_on_gui_exit": False, "query_embedder": "disabled"},
        })
        assert patched_cfg["daemon"]["keep_running_on_gui_exit"] is False
        assert patched_cfg["compute"]["ocr_device"] == "cpu"

        # 7. Indexer controls: pause -> scan 409 -> resume -> retry errors
        assert c.pause()["paused"] is True
        with pytest.raises(md_client.DaemonClientError) as exc_paused:
            c.scan(force=False, resume=False)
        assert exc_paused.value.status == 409
        assert c.resume()["paused"] is False

        err_files = c.request_json("GET", "/v1/indexer/files?status=error&q=MOOV")
        assert err_files["total"] == 1
        assert err_files["items"][0]["status"] == "error"

        retried = c.request_json("POST", "/v1/indexer/retry", {"scope": "errors"})
        assert retried["queued_files"] == 1

        # 8. Search, similarity search, file detail, thumbs (fast 96px + resized + 304 ETag), PDF page, logs
        srch = c.search("orange cat", n=10)
        assert srch["total_returned"] == 1
        assert srch["results"][0]["file_id"] == cat_fid
        assert srch["results"][0]["thumb_url"] == f"/v1/files/{cat_fid}/thumb"

        sim = c.request_json("POST", "/v1/search/similar", {"file_id": cat_fid, "n": 5})
        assert sim["semantic"] is True
        assert len(sim["results"]) >= 1

        detail = c.request_json("GET", f"/v1/files/{cat_fid}")
        assert detail["id"] == cat_fid
        assert detail["sample_rate"] is None
        assert len(detail["segments"]) == 1

        con_ro = db.connect(cfg.db, readonly=True)
        gif_fid = con_ro.execute("SELECT id FROM files WHERE path = ?", (str(gif_file),)).fetchone()[0]
        con_ro.close()
        gif_detail = c.request_json("GET", f"/v1/files/{gif_fid}")
        assert gif_detail["effective_sample_step"] == 0.5
        assert gif_detail["sample_rate"] == {"effective_seconds": 0.5, "source": "root_default"}

        # Fast 96px cached thumb + ETag 304
        code, hdrs, raw_png = _fetch_binary(sec, f"/v1/files/{cat_fid}/thumb")
        assert code == 200
        assert hdrs["content-type"] == "image/png"
        etag = hdrs["etag"]
        code304, _, body304 = _fetch_binary(sec, f"/v1/files/{cat_fid}/thumb", {"If-None-Match": etag})
        assert code304 == 304
        assert body304 == b""

        # Resized HiDPI thumb (256px)
        code2, _, raw_256 = _fetch_binary(sec, f"/v1/files/{cat_fid}/thumb?size=256")
        assert code2 == 200
        with Image.open(io.BytesIO(raw_256)) as im:
            assert max(im.size) == 256

        # PDF page rendering
        code_pdf, hdrs_pdf, raw_pdf = _fetch_binary(sec, f"/v1/files/{pdf_fid}/page?page=1&width=300")
        assert code_pdf == 200
        assert hdrs_pdf["content-type"] == "image/png"
        with Image.open(io.BytesIO(raw_pdf)) as im:
            assert max(im.size) == 300

        logs = c.request_json("GET", "/v1/daemon/logs?source=daemon&tail=50")
        assert logs["source"] == "daemon"
        assert isinstance(logs["lines"], list)

        # 9. Delete nested child root -> dance.gif reassigned back to parent r1, not purged
        del_res = c.remove_root(r2_id, purge=True)
        assert del_res["reassigned_files"] == 1
        assert del_res["purged_files"] == 0

        # 10. Graceful shutdown returns 202 and removes secret file
        sh = c.shutdown()
        assert sh == {"stopping": True}
    finally:
        thread.join(timeout=5.0)

    assert not thread.is_alive()
    assert not cfg.secret_file.exists()


def test_poison_file_crash_guard_marks_error_on_second_crash(tmp_path: Path) -> None:
    root = tmp_path / "r"
    root.mkdir()
    cfg = config.Config(
        paths=config.resolve_paths(data_dir=tmp_path / "data"),
        roots=[root],
        daemon=config.DaemonConfig(query_embedder="disabled"),
    )
    server.initialize_database(cfg)
    con = db.connect(cfg.db)
    rid = con.execute("SELECT id FROM roots").fetchone()[0]
    bad_path = str(root / "poison.mkv")
    with db.transaction(con):
        con.execute(
            "INSERT INTO files(path, root_id, kind, ext, size, mtime_ns, dev, ino, "
            "status, error, thumb, sample_step_ms, needs_reindex, indexed_at) "
            "VALUES(?, ?, 'video', '.mkv', 42, 9999, 1, 7, 'pending', NULL, NULL, NULL, 0, 0)",
            (bad_path, rid),
        )
    con.close()

    app = server.App(cfg, start_indexer=False)
    try:
        ident = (bad_path, 42, 9999)
        # First crash: strike 1/2 (stays pending for one retry)
        assert app._record_poison_file_crash(ident, -11) is False
        # Second crash on exact same file: marked status='error'
        assert app._record_poison_file_crash(ident, -11) is True

        con = db.connect(cfg.db, readonly=True)
        status, err = con.execute("SELECT status, error FROM files WHERE path = ?", (bad_path,)).fetchone()
        con.close()
        assert status == "error"
        assert "crashed" in (err or "")
    finally:
        app.close()


def test_default_no_auto_index_and_live_progress_payload(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(tmp_path / "run"))
    data_dir = tmp_path / "data"
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    cfg = config.load(data_dir=data_dir, roots_override=[media_dir])
    assert cfg.daemon.auto_index_on_start is False
    server.initialize_database(cfg)
    con = db.connect(cfg.db)
    rid = con.execute("SELECT id FROM roots").fetchone()[0]
    with db.transaction(con):
        for i in range(5):
            con.execute(
                "INSERT INTO files(path, root_id, kind, ext, size, mtime_ns, dev, ino, "
                "status, error, thumb, sample_step_ms, needs_reindex, indexed_at) "
                "VALUES(?, ?, 'image', '.jpg', 10, 100, 1, ?, 'pending', NULL, NULL, NULL, 0, 0)",
                (str(media_dir / f"img_{i}.jpg"), rid, i + 1),
            )
    con.close()

    app = server.App(cfg)
    try:
        assert app.start_indexer is False
        sub = app.sse.subscribe(None)
        assert sub is not None
        app._run_started_mono = 1.0
        app._handle_worker_event({"event": "scan_complete", "queued": 5})
        app._handle_worker_event(
            {"event": "file_start", "path": str(media_dir / "img_0.jpg"), "root_id": rid, "kind": "image", "stage": "extract"}
        )
        app._last_progress_emit = 0.0
        app._handle_worker_event({"event": "file_done", "path": str(media_dir / "img_0.jpg"), "root_id": rid, "kind": "image"})

        events = []
        while not sub.q.empty():
            events.append(sub.q.get_nowait())
        progress_payloads = [payload for item in events if item is not None for _seq, name, payload in [item] if name == "indexer.progress"]
        assert progress_payloads
        payload = progress_payloads[-1]
        assert payload["current_run"]["active_file"]["path"].endswith("img_0.jpg")
        assert payload["totals"]["indexed"] == 1
        assert payload["totals"]["pending"] == 4
        assert payload["totals"]["discovered"] == 5

        # batch_committed resets uncommitted counters and emits a forced progress tick
        app._handle_worker_event({"event": "batch_committed", "count": 1})
        assert app._uncommitted_ok == 0
    finally:
        app.close()


def test_poison_file_crash_guard_quarantines_modified_file_and_breaks_loop(tmp_path: Path) -> None:
    root = tmp_path / "r"
    root.mkdir()
    clip = root / "modified_poison.mkv"
    clip.write_bytes(b"v1 initial content")
    old_ts = time.time() - 30.0
    import os

    os.utime(clip, (old_ts, old_ts))

    cfg = config.Config(
        paths=config.resolve_paths(data_dir=tmp_path / "data"),
        roots=[root],
        daemon=config.DaemonConfig(query_embedder="disabled"),
    )
    server.initialize_database(cfg)
    con = db.connect(cfg.db)
    rid = con.execute("SELECT id FROM roots").fetchone()[0]
    st1 = clip.stat()
    with db.transaction(con):
        indexer._write_file_rows(
            con,
            indexer.Entry(str(clip), "video", st1.st_size, st1.st_mtime_ns, st1.st_dev, st1.st_ino, root_id=rid),
            "ok",
            None,
            None,
            [extract.Seg("frame", t=0.0, text="old frame")],
            [None],
            sample_step_ms=2000,
        )

    # Modify file on disk -> new (size, mtime_ns); reconcile() keeps old (size, mtime_ns) in DB until success!
    clip.write_bytes(b"v2 corrupted payload that crashes ffmpeg twice!!!")
    new_ts = time.time() - 10.0
    os.utime(clip, (new_ts, new_ts))
    st2 = clip.stat()
    assert (st2.st_size, st2.st_mtime_ns) != (st1.st_size, st1.st_mtime_ns)

    walked = indexer.walk([(rid, root)])
    ready, _, _ = indexer.reconcile(con, walked)
    assert len(ready) == 1
    # Confirm DB still holds OLD (size, mtime_ns)
    db_sz, db_mt, db_needs = con.execute(
        "SELECT size, mtime_ns, needs_reindex FROM files WHERE path = ?", (str(clip),)
    ).fetchone()
    assert (db_sz, db_mt, db_needs) == (st1.st_size, st1.st_mtime_ns, 1)
    con.close()

    app = server.App(cfg, start_indexer=False)
    try:
        ident = (str(clip), st2.st_size, st2.st_mtime_ns)
        assert app._record_poison_file_crash(ident, -11) is False
        assert app._record_poison_file_crash(ident, -11) is True
        assert ident not in app._crash_counts

        con = db.connect(cfg.db)
        try:
            row = con.execute(
                "SELECT size, mtime_ns, status, error, sample_step_ms, needs_reindex FROM files WHERE path = ?",
                (str(clip),),
            ).fetchone()
            assert row == (st2.st_size, st2.st_mtime_ns, "error", "indexer worker crashed (exit -11)", None, 0)
            seg_count = con.execute(
                "SELECT COUNT(*) FROM segments s JOIN files f ON f.id = s.file_id WHERE f.path = ?",
                (str(clip),),
            ).fetchone()[0]
            assert seg_count == 0

            # Subsequent reconcile MUST NOT re-queue the quarantined modified file!
            ready_after, _, _ = indexer.reconcile(con, indexer.walk([(rid, root)]))
            assert ready_after == []
        finally:
            con.close()

        # Also verify fallback insert when a crashing path is absent from files table
        absent_path = str(root / "ghost.mkv")
        absent_ident = (absent_path, 77, 12345)
        assert app._record_poison_file_crash(absent_ident, -6) is False
        assert app._record_poison_file_crash(absent_ident, -6) is True
        con = db.connect(cfg.db, readonly=True)
        try:
            g_row = con.execute(
                "SELECT root_id, size, mtime_ns, status, needs_reindex FROM files WHERE path = ?",
                (absent_path,),
            ).fetchone()
            assert g_row == (rid, 77, 12345, "error", 0)
        finally:
            con.close()
    finally:
        app.close()


def test_app_log_handles_none_stderr_under_pythonw(tmp_path: Path, monkeypatch) -> None:
    import sys

    cfg = config.Config(
        paths=config.resolve_paths(data_dir=tmp_path / "data"),
        roots=[],
        daemon=config.DaemonConfig(query_embedder="disabled"),
    )
    app = server.App(cfg, start_indexer=False)
    try:
        monkeypatch.setattr(sys, "stderr", None)
        app.log("running under pythonw without stderr")
        assert any("running under pythonw without stderr" in line for line in app._log_ring)
        assert "running under pythonw without stderr" in cfg.log_paths["daemon"].read_text(encoding="utf-8")
    finally:
        app.close()


def test_root_disable_keep_files_delete_and_config_reload_refresh_search_state(
    tmp_path: Path, monkeypatch
) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))

    data_dir = tmp_path / "data"
    r1 = tmp_path / "r1"
    r2 = tmp_path / "r2"
    r1.mkdir()
    r2.mkdir()
    f1 = r1 / "alpha.txt"
    f2 = r2 / "beta.txt"
    f1.write_text("flamingo alpha", encoding="utf-8")
    f2.write_text("penguin beta", encoding="utf-8")

    cfg = config.Config(
        paths=config.resolve_paths(data_dir=data_dir),
        roots=[r1, r2],
        daemon=config.DaemonConfig(query_embedder="disabled"),
    )
    config.save_config(cfg)
    con = db.connect(cfg.db)
    db.sync_config_to_db(con, cfg)
    r1_id = con.execute("SELECT id FROM roots WHERE path = ?", (str(r1),)).fetchone()[0]
    r2_id = con.execute("SELECT id FROM roots WHERE path = ?", (str(r2),)).fetchone()[0]
    with db.transaction(con):
        indexer._write_file_rows(
            con, indexer.Entry(str(f1), "txt", 10, 100, 1, 1, root_id=r1_id),
            "ok", None, None, [extract.Seg("chunk", text="flamingo alpha")], [None],
        )
        indexer._write_file_rows(
            con, indexer.Entry(str(f2), "txt", 10, 100, 1, 2, root_id=r2_id),
            "ok", None, None, [extract.Seg("chunk", text="penguin beta")], [None],
        )
    con.close()

    sec, thread = _start_daemon(cfg)
    c = md_client.DaemonClient(data_dir=data_dir)
    sse_conn = http.client.HTTPConnection(sec.host, sec.port, timeout=5.0)
    sse_conn.request(
        "GET",
        "/v1/events",
        headers={
            "Host": f"{sec.host}:{sec.port}",
            "Authorization": f"Bearer {sec.token}",
            "Accept": "text/event-stream",
        },
    )
    sse_resp = sse_conn.getresponse()
    assert sse_resp.status == 200

    def _wait_sse_event(target: str) -> dict:
        for _ in range(30):
            ev_name = "message"
            data_lines: list[str] = []
            while True:
                raw = sse_resp.readline()
                assert raw, f"SSE closed before receiving {target}"
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line == "":
                    if data_lines:
                        break
                    continue
                if line.startswith(":"):
                    continue
                k, _, v = line.partition(":")
                v = v.lstrip(" ")
                if k == "event":
                    ev_name = v
                elif k == "data":
                    data_lines.append(v)
            if ev_name == target:
                return json.loads("\n".join(data_lines))
        raise AssertionError(f"did not receive SSE event {target}")

    try:
        _wait_sse_event("status.snapshot")
        assert c.search("flamingo")["total_returned"] == 1
        assert c.search("penguin")["total_returned"] == 1

        # 1. PATCH /v1/roots/{r1} enabled=false immediately removes r1 from search and publishes index.reloaded
        c.request_json("PATCH", f"/v1/roots/{r1_id}", {"enabled": False})
        _wait_sse_event("index.reloaded")
        assert c.search("flamingo")["total_returned"] == 0
        assert c.search("penguin")["total_returned"] == 1

        # Re-enabling immediately restores r1 to search and publishes index.reloaded
        c.request_json("PATCH", f"/v1/roots/{r1_id}", {"enabled": True})
        _wait_sse_event("index.reloaded")
        assert c.search("flamingo")["total_returned"] == 1

        # 2. DELETE /v1/roots/{r1}?purge=false keeps DB row (root_id IS NULL) but removes from search & publishes index.reloaded
        del_res = c.remove_root(r1_id, purge=False)
        assert del_res["purged_files"] == 0
        _wait_sse_event("index.reloaded")
        assert c.search("flamingo")["total_returned"] == 0
        con_ro = db.connect(cfg.db, readonly=True)
        try:
            kept_row = con_ro.execute("SELECT root_id, status FROM files WHERE path = ?", (str(f1),)).fetchone()
            assert kept_row == (None, "ok")
        finally:
            con_ro.close()

        # 3. POST /v1/config/reload after disabling r2 in config.toml immediately drops r2 from search & publishes index.reloaded
        cfg_disabled = config.load(data_dir=data_dir)
        cfg_disabled.roots = []
        cfg_disabled.disabled_roots = [r2]
        config.save_config(cfg_disabled)
        c.request_json("POST", "/v1/config/reload", {})
        _wait_sse_event("index.reloaded")
        assert c.search("penguin")["total_returned"] == 0

        c.shutdown()
    finally:
        sse_conn.close()
        thread.join(timeout=5.0)
    assert not thread.is_alive()


def test_roots_override_isolates_startup_and_survives_config_reload(tmp_path: Path, monkeypatch) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))

    data_dir = tmp_path / "data"
    root_prod = tmp_path / "prod"
    root_ovr = tmp_path / "override"
    root_prod.mkdir()
    root_ovr.mkdir()
    f_prod = root_prod / "prod.txt"
    f_ovr = root_ovr / "ovr.txt"
    f_prod.write_text("production zebra", encoding="utf-8")
    f_ovr.write_text("override giraffe", encoding="utf-8")

    # Seed config.toml and DB with root_prod already enabled and indexed
    prod_cfg = config.Config(
        paths=config.resolve_paths(data_dir=data_dir),
        roots=[root_prod],
        daemon=config.DaemonConfig(query_embedder="disabled"),
        max_media_seconds=600,
    )
    config.save_config(prod_cfg)
    con = db.connect(prod_cfg.db)
    db.sync_config_to_db(con, prod_cfg)
    prod_id = con.execute("SELECT id FROM roots WHERE path = ?", (str(root_prod),)).fetchone()[0]
    with db.transaction(con):
        indexer._write_file_rows(
            con, indexer.Entry(str(f_prod), "txt", 10, 100, 1, 1, root_id=prod_id),
            "ok", None, None, [extract.Seg("chunk", text="production zebra")], [None],
        )
    con.close()

    # Now start daemon with --roots override pointing ONLY to root_ovr
    ovr_cfg = config.load(data_dir=data_dir, roots_override=[root_ovr])
    t = threading.Thread(
        target=server.serve,
        kwargs={"cfg": ovr_cfg, "start_indexer": False, "roots_override": True},
        daemon=True,
    )
    t.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not ovr_cfg.secret_file.exists():
        time.sleep(0.05)

    c = md_client.DaemonClient(data_dir=data_dir)
    try:
        # At startup, root_prod must NOT remain enabled and must NOT be searchable
        roots_before = {r["path"]: r["enabled"] for r in c.list_roots()["roots"]}
        assert roots_before[str(root_ovr)] is True
        assert roots_before[str(root_prod)] is False
        assert c.search("production zebra")["total_returned"] == 0

        # Edit unrelated field in config.toml and call POST /v1/config/reload
        disk_cfg = config.load(data_dir=data_dir)
        assert disk_cfg.roots == [root_prod]  # config.toml untouched by override
        disk_cfg.max_media_seconds = 333
        config.save_config(disk_cfg)

        c.request_json("POST", "/v1/config/reload", {})
        assert c.get_config()["max_media_seconds"] == 333

        # Override root must remain active and prod root must remain disabled after reload!
        roots_after = {r["path"]: r["enabled"] for r in c.list_roots()["roots"]}
        assert roots_after[str(root_ovr)] is True
        assert roots_after[str(root_prod)] is False
        assert c.search("production zebra")["total_returned"] == 0

        # config.toml on disk still preserves original prod root
        assert config.load(data_dir=data_dir).roots == [root_prod]

        c.shutdown()
    finally:
        t.join(timeout=5.0)
    assert not t.is_alive()


def test_sample_rate_change_marks_dirty_when_worker_active_or_files_pending(tmp_path: Path, monkeypatch) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))

    data_dir = tmp_path / "data"
    root = tmp_path / "media"
    root.mkdir()
    cfg = config.Config(
        paths=config.resolve_paths(data_dir=data_dir),
        roots=[root],
        daemon=config.DaemonConfig(query_embedder="disabled"),
    )
    config.save_config(cfg)
    server.initialize_database(cfg)
    con = db.connect(cfg.db)
    rid = con.execute("SELECT id FROM roots WHERE path = ?", (str(root),)).fetchone()[0]
    con.close()

    app = server.App(cfg, start_indexer=False)
    srv = server.LoopbackHTTPServer(("127.0.0.1", 0), server.Handler)
    bound_port = int(srv.server_address[1])
    sec = auth.DaemonSecret.create(
        port=bound_port, data_dir=cfg.data_dir, data_dir_id=cfg.data_dir_id, mode="standalone"
    )
    app.secret = sec
    srv.app = app
    auth.write_daemon_secret(cfg.secret_file, sec)
    http_t = threading.Thread(target=srv.serve_forever, daemon=True)
    http_t.start()

    class _DummyRunningProc:
        def poll(self):
            return None

    c = md_client.DaemonClient(data_dir=data_dir)
    try:
        # 1. Idle, 0 affected, 0 pending -> PUT sample-rates does NOT mark dirty
        app.dirty.clear()
        res = c.put_sample_rates({"global_default": 1.0, "by_ext": {}, "by_root": {}, "apply_reindex": True})
        assert res["affected_files"] == 0
        assert not app.dirty.is_set()

        # 2. Active worker (app.proc is not None), 0 affected -> PUT sample-rates MUST mark dirty!
        app.dirty.clear()
        app.proc = _DummyRunningProc()  # type: ignore[assignment]
        c.put_sample_rates({"global_default": 0.5, "by_ext": {}, "by_root": {}, "apply_reindex": True})
        assert app.dirty.is_set()

        # 3. Active worker with apply_reindex=False -> does NOT mark dirty
        app.dirty.clear()
        c.put_sample_rates({"global_default": 0.75, "by_ext": {}, "by_root": {}, "apply_reindex": False})
        assert not app.dirty.is_set()

        # 4. Active worker on PATCH /v1/roots/{id} sample_rates -> MUST mark dirty!
        app.dirty.clear()
        c.request_json("PATCH", f"/v1/roots/{rid}", {"sample_rates": {"default": 0.5}})
        assert app.dirty.is_set()
        app.proc = None

        # 5. Pending file in DB (worker idle), 0 ok affected -> PUT and PATCH MUST mark dirty!
        con = db.connect(cfg.db)
        with db.transaction(con):
            con.execute(
                "INSERT INTO files(path, root_id, kind, ext, size, mtime_ns, dev, ino, "
                "status, error, thumb, sample_step_ms, needs_reindex, indexed_at) "
                "VALUES(?, ?, 'video', '.mp4', 100, 100, 1, 1, 'pending', NULL, NULL, NULL, 0, 0)",
                (str(root / "pending.mp4"), rid),
            )
        con.close()

        app.dirty.clear()
        c.put_sample_rates({"global_default": 1.5, "by_ext": {}, "by_root": {}, "apply_reindex": True})
        assert app.dirty.is_set()

        app.dirty.clear()
        c.request_json("PATCH", f"/v1/roots/{rid}", {"sample_rates": {"default": 1.0}})
        assert app.dirty.is_set()
    finally:
        srv.shutdown()
        srv.server_close()
        http_t.join(timeout=5.0)
        app.close()
        auth.remove_daemon_secret(cfg.secret_file, sec.instance_id)

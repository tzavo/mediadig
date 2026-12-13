"""Live end-to-end GUI client integration test against the real mediadig.server daemon."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from mediadig import auth, config, db, extract, indexer, server
from mediadig.gui.client import DaemonClient
from mediadig.gui.state import SamplingDraftModel, StatusStore
from mediadig.gui.supervisor import STATE_CONNECTED, DaemonSupervisor


def _start_real_daemon(cfg: config.Config) -> tuple[auth.DaemonSecret, threading.Thread]:
    t = threading.Thread(
        target=server.serve,
        kwargs={"cfg": cfg, "start_indexer": False},
        daemon=True,
    )
    t.start()
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        if cfg.secret_file.exists():
            try:
                sec = auth.read_daemon_secret(cfg.secret_file)
                return sec, t
            except auth.SecretFileError:
                pass
        time.sleep(0.05)
    raise AssertionError("real mediadig daemon did not publish secret file in time")


def test_gui_stack_against_live_mediadig_daemon(qtbot, tmp_path: Path, monkeypatch) -> None:
    rt = tmp_path / "rt"
    rt.mkdir(mode=0o700)
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))

    data_dir = tmp_path / "data"
    root1 = tmp_path / "media_a"
    root2 = tmp_path / "media_b"
    root1.mkdir()
    root2.mkdir()

    img_path = root1 / "cat_meme.png"
    Image.new("RGB", (160, 120), (40, 100, 180)).save(img_path)
    vid_path = root1 / "clip.mp4"
    vid_path.write_bytes(b"fake-video-bytes")

    paths = config.resolve_paths(data_dir=data_dir)
    cfg = config.Config(
        paths=paths,
        roots=[root1],
        daemon=config.DaemonConfig(query_embedder="disabled"),
    )
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    config.save_config(cfg)

    # Seed SQLite with one indexed image and one indexed video so search, /v1/files/{id}, and preview work.
    con = db.connect(cfg.db)
    try:
        db.set_meta(con, "fingerprint", config.FINGERPRINT)
        r1_id, _ = db.upsert_root(con, root1)
        st_img = img_path.stat()
        e_img = indexer.Entry(
            str(img_path), "image", st_img.st_size, st_img.st_mtime_ns, st_img.st_dev, st_img.st_ino, r1_id, ".png"
        )
        indexer.write_file(
            con, e_img, "ok", None, None, [extract.Seg("image", text="orange cat on table")], [None], sample_step_ms=None
        )
        st_vid = vid_path.stat()
        e_vid = indexer.Entry(
            str(vid_path), "video", st_vid.st_size, st_vid.st_mtime_ns, st_vid.st_dev, st_vid.st_ino, r1_id, ".mp4"
        )
        indexer.write_file(
            con, e_vid, "ok", None, None, [extract.Seg("frame", t=4.0, text="cat jumps")], [None], sample_step_ms=2000
        )
        vid_id = int(con.execute("SELECT id FROM files WHERE path=?", (str(vid_path),)).fetchone()[0])
    finally:
        con.close()

    _sec, daemon_thread = _start_real_daemon(cfg)

    client = DaemonClient()
    store = StatusStore(coalesce_ms=20)
    draft = SamplingDraftModel()
    sup = DaemonSupervisor(
        client,
        data_dir=data_dir,
        autostart=False,
    )

    sse_events: list[tuple[str, dict[str, Any]]] = []
    sup.event_received.connect(lambda ev, data, _eid: (sse_events.append((ev, data)), store.apply_sse(ev, data)))

    try:
        # 1. HMAC /v1/health attach and initial SSE status.snapshot.
        sup.start()
        qtbot.waitUntil(lambda: sup.state == STATE_CONNECTED, timeout=5000)
        qtbot.waitUntil(lambda: any(ev == "status.snapshot" for ev, _ in sse_events), timeout=5000)
        assert store.snapshot["indexer"]["totals"]["indexed"] == 2

        # 2. POST /v1/roots -> live roots.changed SSE.
        added_roots: list[dict[str, Any]] = []
        client.add_root(str(root2), on_ok=added_roots.append, on_err=lambda s, m: pytest.fail(f"add_root {s}: {m}"))
        qtbot.waitUntil(
            lambda: bool(added_roots) and any(ev == "roots.changed" for ev, _ in sse_events),
            timeout=5000,
        )

        # 3. GET /v1/config/sample-rates -> preview -> PUT -> live config.changed SSE.
        loaded_sr: list[dict[str, Any]] = []
        client.get_sample_rates(on_ok=loaded_sr.append, on_err=lambda s, m: pytest.fail(f"get_sr {s}: {m}"))
        qtbot.waitUntil(lambda: bool(loaded_sr), timeout=4000)
        draft.load_from_api(loaded_sr[0])

        draft.set_ext_override(str(r1_id), ".mp4", 1.0)
        previews: list[dict[str, Any]] = []
        client.preview_sample_rates(
            draft.to_api_payload(),
            on_ok=previews.append,
            on_err=lambda s, m: pytest.fail(f"preview {s}: {m}"),
        )
        qtbot.waitUntil(lambda: bool(previews), timeout=4000)
        assert previews[0]["affected_files"] == 1
        assert previews[0]["affected_by_ext"] == {".mp4": 1}

        applied: list[dict[str, Any]] = []
        client.put_sample_rates(
            draft.to_api_payload(),
            on_ok=applied.append,
            on_err=lambda s, m: pytest.fail(f"put_sr {s}: {m}"),
        )
        qtbot.waitUntil(
            lambda: bool(applied) and any(ev == "config.changed" for ev, _ in sse_events),
            timeout=5000,
        )

        # 4. GET /v1/files/{id} and GET /v1/search against real daemon.
        file_details: list[dict[str, Any]] = []
        client.get_file(vid_id, on_ok=file_details.append, on_err=lambda s, m: pytest.fail(f"get_file {s}: {m}"))
        qtbot.waitUntil(lambda: bool(file_details), timeout=4000)
        assert file_details[0]["kind"] == "video"
        assert (
            file_details[0].get("effective_sample_step") == 1.0
            or (file_details[0].get("sample_rate") or {}).get("effective_seconds") == 1.0
        )

        search_hits: list[dict[str, Any]] = []
        client.search("orange cat", on_ok=search_hits.append, on_err=lambda s, m: pytest.fail(f"search {s}: {m}"))
        qtbot.waitUntil(lambda: bool(search_hits), timeout=4000)
        assert any(r["name"] == "cat_meme.png" for r in search_hits[0]["results"])

        # 5. POST /v1/daemon/shutdown cleanly stops the daemon and unlinks secret file.
        stopped: list[dict[str, Any]] = []
        client.shutdown_daemon(on_ok=stopped.append, on_err=lambda s, m: pytest.fail(f"shutdown {s}: {m}"))
        qtbot.waitUntil(lambda: bool(stopped), timeout=4000)
        daemon_thread.join(timeout=8.0)
        assert not daemon_thread.is_alive()
        assert not cfg.secret_file.exists()
    finally:
        sup.stop()
        if daemon_thread.is_alive():
            daemon_thread.join(timeout=5.0)

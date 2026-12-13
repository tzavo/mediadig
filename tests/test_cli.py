"""Tests for mediadig CLI subcommands, DaemonClient token rotation, and auto-spawn race handling."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from mediadig import auth, cli, client as md_client, config, server


def test_cli_drops_legacy_serve_subcommand() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve"])
    assert exc.value.code == 2


def test_cli_gui_minimized_and_index_device_passthrough(tmp_path: Path, monkeypatch) -> None:
    import types

    gui_seen: list[list[str]] = []
    fake_app = types.SimpleNamespace(main=lambda argv: (gui_seen.append(list(argv)), 0)[1])
    monkeypatch.setitem(__import__("sys").modules, "mediadig.gui.app", fake_app)
    assert cli.main(["gui", "--data-dir", str(tmp_path), "--no-autostart", "--minimized"]) == 0
    assert gui_seen == [["--data-dir", str(tmp_path), "--no-autostart", "--minimized"]]

    idx_seen: list[str] = []
    from mediadig import indexer

    monkeypatch.setattr(indexer, "run", lambda cfg, limit=None, worker_ipc=False: (idx_seen.append(cfg.compute.device), 0)[1])
    assert cli.main(["index", "--data-dir", str(tmp_path / "d"), "--device", "cpu"]) == 0
    assert idx_seen == ["cpu"]


def test_cli_daemon_start_forwards_mode_auto_index_and_idle_exit(tmp_path: Path, monkeypatch, capsys) -> None:
    calls: list[dict[str, object]] = []

    class FakeClient:
        def ensure_running(self, *, mode: str = "standalone", timeout: float = 10.0, extra_args=None):
            calls.append({"mode": mode, "extra_args": list(extra_args or [])})
            return {"ok": True, "mode": mode}

    monkeypatch.setattr(cli, "_make_client", lambda data_dir: FakeClient())
    r1 = tmp_path / "r1"
    m1 = tmp_path / "models"
    rc = cli.main([
        "daemon",
        "start",
        "--data-dir",
        str(tmp_path / "data"),
        "--mode",
        "gui-managed",
        "--auto-index",
        "--idle-exit-seconds",
        "45",
        "--roots",
        str(r1),
        "--models-dir",
        str(m1),
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"ok": True, "mode": "gui-managed"}
    assert calls == [
        {
            "mode": "gui-managed",
            "extra_args": [
                "--roots",
                str(r1),
                "--models-dir",
                str(m1),
                "--auto-index",
                "--idle-exit-seconds",
                "45.0",
            ],
        }
    ]


def test_cli_daemon_roots_config_status_and_doctor(tmp_path: Path, monkeypatch, capsys) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))

    data_dir = tmp_path / "data"
    r1 = tmp_path / "pics"
    r2 = tmp_path / "clips"
    r1.mkdir()
    r2.mkdir()

    cfg = config.Config(
        paths=config.resolve_paths(data_dir=data_dir),
        roots=[r1],
        daemon=config.DaemonConfig(query_embedder="disabled"),
    )
    config.save_config(cfg)

    t = threading.Thread(target=server.serve, kwargs={"cfg": cfg, "start_indexer": False}, daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not cfg.secret_file.exists():
        time.sleep(0.05)

    try:
        assert cli.main(["status", "--data-dir", str(data_dir)]) == 0
        st = json.loads(capsys.readouterr().out)
        assert "daemon" in st and "indexer" in st

        assert cli.main(["roots", "--data-dir", str(data_dir), "add", str(r2)]) == 0
        added = json.loads(capsys.readouterr().out)
        r2_id = added["root"]["id"]

        assert cli.main(["roots", "--data-dir", str(data_dir), "list"]) == 0
        listed = json.loads(capsys.readouterr().out)
        assert len(listed["roots"]) == 2

        assert cli.main([
            "config", "--data-dir", str(data_dir),
            "preview-sample-rate", "--ext", ".gif", "--seconds", "0.5",
        ]) == 0
        prev = json.loads(capsys.readouterr().out)
        assert "affected_files" in prev

        assert cli.main([
            "config", "--data-dir", str(data_dir),
            "set-sample-rate", "--root-id", str(r2_id), "--seconds", "1.0",
        ]) == 0
        applied = json.loads(capsys.readouterr().out)
        assert applied["sample_rates"]["by_root"][str(r2_id)]["default"] == 1.0

        assert cli.main(["daemon", "status", "--data-dir", str(data_dir)]) == 0
        health = json.loads(capsys.readouterr().out)
        assert health["ok"] is True

        assert cli.main(["daemon", "stop", "--data-dir", str(data_dir)]) == 0
        stopped = json.loads(capsys.readouterr().out)
        assert stopped == {"stopping": True}
    finally:
        t.join(timeout=5.0)
    assert not t.is_alive()

    # Doctor runs cleanly (rc 0 or 1 depending on host models) and prints diagnostic report
    rc_doc = cli.main(["doctor", "--data-dir", str(data_dir), "--no-smoke"])
    out_doc = capsys.readouterr().out
    assert rc_doc in (0, 1)
    assert "OS / Arch:" in out_doc
    assert "Compute plan:" in out_doc


def test_daemon_client_recovers_from_rotated_token(tmp_path: Path, monkeypatch) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))

    data_dir = tmp_path / "data"
    cfg = config.Config(
        paths=config.resolve_paths(data_dir=data_dir),
        roots=[],
        daemon=config.DaemonConfig(query_embedder="disabled"),
    )
    t = threading.Thread(target=server.serve, kwargs={"cfg": cfg, "start_indexer": False}, daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not cfg.secret_file.exists():
        time.sleep(0.05)

    try:
        c = md_client.DaemonClient(data_dir=data_dir)
        real_sec = auth.read_daemon_secret(cfg.secret_file)
        # Prime client with a stale cached token pointing to the live port -> 401 triggers re-read and retry!
        c._secret = auth.DaemonSecret(**{**real_sec.__dict__, "token": "A" * 43})
        st = c.status()
        assert st["daemon"]["instance_id"] == real_sec.instance_id
        assert c.secret is not None and c.secret.token == real_sec.token
        c.shutdown()
    finally:
        t.join(timeout=5.0)
    assert not t.is_alive()

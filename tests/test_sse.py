"""Tests for GET /v1/events SSE streaming, monotonic IDs, bounded queues, and clean shutdown."""

from __future__ import annotations

import http.client
import json
import threading
import time
from pathlib import Path

from mediadig import auth, client as md_client, config, server


def _read_sse_event(resp: http.client.HTTPResponse) -> tuple[str, str, dict]:
    ev_id = ""
    ev_name = "message"
    data_lines: list[str] = []
    while True:
        raw = resp.readline()
        if not raw:
            raise EOFError("SSE stream closed")
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if line == "":
            if data_lines:
                return ev_id, ev_name, json.loads("\n".join(data_lines))
            continue
        if line.startswith(":"):
            continue
        k, _, v = line.partition(":")
        v = v.lstrip(" ")
        if k == "id":
            ev_id = v
        elif k == "event":
            ev_name = v
        elif k == "data":
            data_lines.append(v)


def test_sse_snapshot_live_events_and_clean_shutdown_while_connected(tmp_path: Path, monkeypatch) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))

    root = tmp_path / "r1"
    root2 = tmp_path / "r2"
    root.mkdir()
    root2.mkdir()
    cfg = config.Config(
        paths=config.resolve_paths(data_dir=tmp_path / "data"),
        roots=[root],
        daemon=config.DaemonConfig(query_embedder="disabled"),
    )
    t = threading.Thread(target=server.serve, kwargs={"cfg": cfg, "start_indexer": False}, daemon=True)
    t.start()

    deadline = time.monotonic() + 5.0
    sec = None
    while time.monotonic() < deadline:
        if cfg.secret_file.exists():
            try:
                sec = auth.read_daemon_secret(cfg.secret_file)
                break
            except auth.SecretFileError:
                pass
        time.sleep(0.05)
    assert sec is not None

    conn = http.client.HTTPConnection(sec.host, sec.port, timeout=5.0)
    try:
        conn.request(
            "GET",
            "/v1/events",
            headers={
                "Host": f"{sec.host}:{sec.port}",
                "Authorization": f"Bearer {sec.token}",
                "Accept": "text/event-stream",
            },
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert "text/event-stream" in resp.getheader("Content-Type", "")

        # 1. Immediate initial status.snapshot with monotonic id
        id1, name1, data1 = _read_sse_event(resp)
        assert name1 == "status.snapshot"
        assert int(id1) >= 1
        assert "daemon" in data1 and "indexer" in data1 and "roots" in data1

        # 2. Trigger mutations via DaemonClient and receive live events with strictly increasing IDs
        c = md_client.DaemonClient(data_dir=cfg.data_dir)
        c.add_root(str(root2))
        c.pause()

        seen_names: list[str] = []
        last_id = int(id1)
        for _ in range(10):
            eid, ename, _edata = _read_sse_event(resp)
            assert int(eid) > last_id
            last_id = int(eid)
            seen_names.append(ename)
            if "roots.changed" in seen_names and "indexer.state" in seen_names:
                break
        assert "roots.changed" in seen_names
        assert "indexer.state" in seen_names

        # 3. Request daemon shutdown while SSE subscriber is STILL open -> receives daemon.stopping and exits cleanly!
        c.shutdown()
        got_stopping = False
        for _ in range(20):
            try:
                _eid, ename, _edata = _read_sse_event(resp)
            except EOFError:
                break
            if ename == "daemon.stopping":
                got_stopping = True
                break
        assert got_stopping is True
    finally:
        conn.close()
        t.join(timeout=5.0)

    assert not t.is_alive()


def test_sse_broker_bounded_queue_drops_coalescable_without_blocking() -> None:
    broker = server.SseBroker(max_clients=2)
    sub = broker.subscribe(None)  # type: ignore[arg-type]
    assert sub is not None
    # Fill queue beyond SSE_QUEUE_SIZE with coalescable progress events
    for i in range(server.SSE_QUEUE_SIZE + 50):
        broker.publish("indexer.progress", {"i": i}, coalescable=True)
    assert sub.q.qsize() == server.SSE_QUEUE_SIZE
    # Critical state event still gets queued by evicting one older item
    broker.publish("indexer.state", {"state": "paused"}, coalescable=False)
    items = []
    while not sub.q.empty():
        items.append(sub.q.get_nowait())
    assert items[-1][1] == "indexer.state"
    broker.unsubscribe(sub)


def test_sse_broker_concurrent_subscribe_with_snapshot_and_publish_strictly_monotonic() -> None:
    broker = server.SseBroker(max_clients=64)
    start_barrier = threading.Barrier(6)
    subscribers: list[server._SseSubscriber] = []
    sub_lock = threading.Lock()

    def _publisher(pub_id: int) -> None:
        start_barrier.wait()
        for i in range(60):
            broker.publish("indexer.progress", {"pub": pub_id, "i": i}, coalescable=False)

    def _subscriber(sub_id: int) -> None:
        start_barrier.wait()
        for j in range(6):
            sub = broker.subscribe_with_snapshot(None, {"sub": sub_id, "j": j})  # type: ignore[arg-type]
            assert sub is not None
            with sub_lock:
                subscribers.append(sub)
            time.sleep(0.001)

    threads = [
        *[threading.Thread(target=_publisher, args=(p,)) for p in range(4)],
        *[threading.Thread(target=_subscriber, args=(s,)) for s in range(2)],
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert len(subscribers) == 12
    for sub in subscribers:
        drained = []
        while not sub.q.empty():
            item = sub.q.get_nowait()
            assert item is not None
            drained.append(item)
        assert drained, "subscriber should at least have initial snapshot"
        # Snapshot is always delivered first unless evicted under extreme overflow,
        # and every sequence ID MUST be strictly monotonically increasing.
        seqs = [seq for seq, _ev, _data in drained]
        assert seqs == sorted(seqs)
        assert len(seqs) == len(set(seqs))
        if len(drained) < server.SSE_QUEUE_SIZE:
            assert drained[0][1] == "status.snapshot"
        broker.unsubscribe(sub)

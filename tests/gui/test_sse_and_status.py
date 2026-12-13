"""Tests for SSE streaming, 100ms progress coalescing, status bar, and Failed/Skipped retry drawer."""

from __future__ import annotations

from mediadig.gui.client import DaemonClient
from mediadig.gui.state import StatusStore
from mediadig.gui.supervisor import STATE_CONNECTED, STATE_RECONNECTING, DaemonSupervisor
from mediadig.gui.widgets.status_bar import IndexerStatusBar
from mediadig.gui.widgets.status_drawer import IndexerDrawer


def test_sse_progress_coalescing_and_status_bar_controls(qtbot, mock_daemon) -> None:
    client = DaemonClient()
    store = StatusStore(coalesce_ms=80)
    sup = DaemonSupervisor(
        client,
        secret_path=mock_daemon.secret_path,
        expected_data_dir_id=mock_daemon.data_dir_id,
        autostart=False,
    )
    sup.event_received.connect(lambda ev, data, _eid: store.apply_sse(ev, data))

    bar = IndexerStatusBar(store)
    qtbot.addWidget(bar)
    bar.pause_clicked.connect(lambda: client.indexer_pause())
    bar.resume_clicked.connect(lambda: client.indexer_resume())
    bar.scan_clicked.connect(lambda: client.indexer_scan(force=False))

    emissions = 0

    def _count(_snap) -> None:
        nonlocal emissions
        emissions += 1

    store.status_updated.connect(_count)

    try:
        sup.start()
        qtbot.waitUntil(lambda: sup.state == STATE_CONNECTED and bool(mock_daemon.sse_queues), timeout=4000)
        qtbot.waitUntil(lambda: store.snapshot["indexer"]["totals"]["discovered"] == 1150, timeout=3000)

        before = emissions
        # Burst 12 progress events rapidly using real daemon `current_run` shape; 80ms coalescer merges paints.
        for i in range(1, 13):
            mock_daemon.push_sse(
                "indexer.progress",
                {
                    "state": "indexing",
                    "totals": {
                        "discovered": 1150,
                        "indexed": 1135 + i,
                        "pending": 15 - i,
                        "deferred": 0,
                        "errors": 3,
                        "skipped": 4,
                        "segments": 9420 + i,
                    },
                    "current_run": {
                        "active_file": {
                            "path": f"/home/user/Videos/clip_{i}.mp4",
                            "root_id": 2,
                            "kind": "video",
                            "stage": "embedding",
                            "sample_step": 2.0,
                            "frames_done": i,
                            "frames_total": 12,
                        },
                        "throughput_files_per_sec": 4.0,
                        "eta_seconds": 3.0,
                    },
                },
            )
        qtbot.waitUntil(lambda: bar._counts_lbl.text() == "1,147 indexed", timeout=3000)
        assert (emissions - before) < 12
        assert "Embedding" in bar._stage_lbl.text()
        assert "/home/user/Videos/clip_12.mp4" in bar._stage_lbl.toolTip()
        assert "4.0 files/s" in bar._stage_lbl.toolTip()
        assert "ETA 3s" in bar._stage_lbl.toolTip()
        assert "CUDA0 (RTX 4080)" in bar._mode_btn.toolTip()
        assert "{" not in bar._mode_btn.toolTip()

        # Pause and scan buttons emit proper POST endpoints and canonical payloads.
        bar.pause_clicked.emit()
        bar.scan_clicked.emit()
        qtbot.waitUntil(
            lambda: any(m == "POST" and p == "/v1/indexer/pause" for m, p, _b in mock_daemon.requests)
            and any(
                m == "POST" and p == "/v1/indexer/scan" and b == {"force_reindex": False}
                for m, p, b in mock_daemon.requests
            ),
            timeout=3000,
        )
    finally:
        sup.stop()


def test_drawer_issues_filter_and_retry_actions(qtbot, mock_daemon) -> None:
    client = DaemonClient()
    client.configure("127.0.0.1", mock_daemon.port, mock_daemon.token)
    store = StatusStore()
    store.set_snapshot(mock_daemon.status_payload)

    drawer = IndexerDrawer(client, store)
    qtbot.addWidget(drawer)
    drawer.show()
    drawer.open_issues_tab("error,skipped")
    qtbot.waitUntil(lambda: drawer.issues_table.rowCount() == 2, timeout=3000)

    # Filter down to errors only.
    drawer.open_issues_tab("error")
    qtbot.waitUntil(lambda: drawer.issues_table.rowCount() == 1, timeout=3000)
    assert "corrupt_clip.mkv" in drawer.issues_table.item(0, 1).text()

    # Select row and click Retry Selected -> POST /v1/indexer/retry with file_ids=[901].
    drawer.issues_table.selectRow(0)
    drawer._retry_selected()
    qtbot.waitUntil(
        lambda: any(
            m == "POST" and p == "/v1/indexer/retry" and b == {"file_ids": [901]}
            for m, p, b in mock_daemon.requests
        ),
        timeout=3000,
    )

    # Retry All Failed -> POST /v1/indexer/retry with all_errors=True.
    drawer._retry_all_errors()
    qtbot.waitUntil(
        lambda: any(
            m == "POST" and p == "/v1/indexer/retry" and b == {"all_errors": True}
            for m, p, b in mock_daemon.requests
        ),
        timeout=3000,
    )
    client.close()


def test_sse_active_only_progress_updates_over_initial_current_run(qtbot) -> None:
    store = StatusStore(coalesce_ms=10)
    bar = IndexerStatusBar(store)
    qtbot.addWidget(bar)

    store.apply_sse(
        "status.snapshot",
        {
            "daemon": {"semantic_available": True, "compute": {}},
            "indexer": {
                "state": "indexing",
                "paused": False,
                "totals": {"discovered": 100, "indexed": 10, "pending": 90, "deferred": 0, "errors": 0, "skipped": 0, "segments": 10},
                "active": {"stage": "extract", "path": "/media/first.jpg", "rate_per_s": 2.0, "eta_s": 45.0},
                "current_run": {
                    "active_file": {"path": "/media/first.jpg", "stage": "extract"},
                    "throughput_files_per_sec": 2.0,
                    "eta_seconds": 45.0,
                },
            },
            "roots": [],
        },
    )
    assert "first.jpg" in bar._stage_lbl.toolTip()

    store.apply_sse(
        "indexer.progress",
        {
            "state": "indexing",
            "totals": {"discovered": 100, "indexed": 55, "pending": 45, "deferred": 0, "errors": 0, "skipped": 0, "segments": 55},
            "active": {
                "stage": "extract_frames",
                "path": "/media/second.mp4",
                "frames_done": 12,
                "frames_total": 30,
                "rate_per_s": 5.0,
                "eta_s": 9.0,
            },
        },
    )
    qtbot.waitUntil(lambda: "second.mp4" in bar._stage_lbl.toolTip(), timeout=2000)
    assert "12/30 frames" in bar._stage_lbl.toolTip()
    assert "first.jpg" not in bar._stage_lbl.toolTip()
    assert bar._counts_lbl.text() == "55 indexed"
    assert (bar._progress.value(), bar._progress.maximum()) == (55, 100)


def test_status_bar_ignores_late_progress_during_reconnect(qtbot) -> None:
    store = StatusStore()
    bar = IndexerStatusBar(store)
    qtbot.addWidget(bar)
    bar.set_connection_state(STATE_CONNECTED)
    snapshot = {
        "indexer": {
            "state": "indexing",
            "totals": {"indexed": 9998, "discovered": 10000, "errors": 1},
            "current_run": {"queued": 20, "completed": 19},
        },
        "roots": [{"enabled": True}, {"enabled": False}],
    }
    store.set_snapshot(snapshot)
    assert (bar._progress.value(), bar._progress.maximum()) == (19, 20)
    assert not bar._errors_btn.isHidden()

    bar.set_connection_state(STATE_RECONNECTING)
    bar.show_restart_hint(3)
    store.set_snapshot(snapshot)
    assert bar._stage_lbl.text() == "Reconnecting"
    assert not bar._restart_btn.isHidden()
    assert bar._progress.isHidden()
    assert bar._errors_btn.isHidden()
    assert not bar._scan_btn.isEnabled()

    bar.set_connection_state(STATE_CONNECTED)
    store.apply_sse("indexer.state", {"state": "idle"})
    assert bar._stage_lbl.text() == "Watching 1 folder"
    assert bar._counts_lbl.text() == "9,998 indexed"
    assert bar._progress.isHidden()
    assert bar._restart_btn.isHidden()
    assert bar._scan_btn.isEnabled()

"""Tests for 4-level hierarchical sample-rate resolution, validation, bulk video helper, and dry-run preview."""

from __future__ import annotations

import math

import pytest

from mediadig import sampling
from mediadig.gui.client import DaemonClient
from mediadig.gui.state import SamplingDraftModel, validate_step_seconds
from mediadig.gui.widgets.sampling_editor import SampleRateEditor


def test_sample_rate_validation_bounds_and_rejects_bad_types() -> None:
    assert validate_step_seconds(0.25) == 0.25
    assert validate_step_seconds(60.0) == 60.0
    for bad in (0.1, 61.0, math.nan, math.inf, -math.inf, True, False, "2.0"):
        with pytest.raises(ValueError):
            validate_step_seconds(bad)


def test_four_level_precedence_and_bulk_videos() -> None:
    draft = SamplingDraftModel()
    draft.load_from_api(
        {
            "sample_rates": {
                "global_default": 2.0,
                "by_ext": {".gif": 0.5},
                "by_root": {
                    "7": {"default": 5.0, "by_ext": {".webm": 3.0}},
                },
            },
            "sample_rate_bounds": sampling.sample_rate_bounds_dict(),
        }
    )

    # Level 1: global default
    r_mp4_global = draft.resolve(None, ".mp4")
    assert (r_mp4_global.step_s, r_mp4_global.source) == (2.0, "global_default")

    # Level 2: global .ext
    r_gif_global = draft.resolve(None, ".gif")
    assert (r_gif_global.step_s, r_gif_global.source) == (0.5, "global_ext")

    # Level 3: folder default beats global .ext when folder has no .gif override
    r_gif_lect = draft.resolve("7", ".gif")
    assert (r_gif_lect.step_s, r_gif_lect.source) == (5.0, "root_default")

    # Level 4: folder + .ext beats folder default
    r_webm_lect = draft.resolve("7", ".webm")
    assert (r_webm_lect.step_s, r_webm_lect.source) == (3.0, "root_ext")

    # Bulk video helper writes the 5 video extensions explicitly without touching .gif
    draft.set_all_video_extensions(None, 4.0)
    assert draft.resolve(None, ".mp4").step_s == 4.0
    assert draft.resolve(None, ".mkv").step_s == 4.0
    assert draft.resolve(None, ".gif").step_s == 0.5

    # Payload round-trips cleanly through the real backend sampling.rules_from_api_dict().
    parsed = sampling.rules_from_api_dict(draft.to_api_payload(), valid_root_ids=[7])
    assert parsed.global_default_ms == 2000
    assert parsed.by_ext[".gif"] == 500
    assert parsed.by_ext[".mp4"] == 4000
    assert parsed.by_root[7].default_ms == 5000
    assert parsed.by_root[7].by_ext[".webm"] == 3000


def test_sampling_editor_dry_run_preview_and_apply(qtbot, mock_daemon) -> None:
    client = DaemonClient()
    client.configure("127.0.0.1", mock_daemon.port, mock_daemon.token)
    draft = SamplingDraftModel()
    draft.load_from_api(
        {
            "sample_rates": mock_daemon.sample_rates,
            "sample_rate_bounds": mock_daemon.sample_rate_bounds,
        }
    )

    editor = SampleRateEditor(client, draft)
    qtbot.addWidget(editor)
    editor.set_roots(mock_daemon.roots)
    editor.show()
    assert editor.apply_bar.isVisible() is False

    # Mutate draft on Memes folder (root_id "1") -> triggers debounced POST /v1/config/sample-rates/preview.
    draft.set_scope_default("1", 1.0)
    draft.set_ext_override("1", ".gif", 0.5)
    assert editor.apply_bar.isVisible() is True

    qtbot.waitUntil(lambda: "queued for re-indexing" in editor.preview_label.text(), timeout=4000)
    assert "25 .gif" in editor.preview_label.text()
    assert any(m == "POST" and p == "/v1/config/sample-rates/preview" for m, p, _b in mock_daemon.requests)

    # Click Apply -> PUT /v1/config/sample-rates validated by real sampling.rules_from_api_dict().
    editor._apply_changes()
    qtbot.waitUntil(lambda: not draft.is_dirty(), timeout=4000)
    put_reqs = [b for m, p, b in mock_daemon.requests if m == "PUT" and p == "/v1/config/sample-rates"]
    assert put_reqs
    assert put_reqs[-1]["by_root"]["1"]["default"] == 1.0
    assert put_reqs[-1]["by_root"]["1"]["by_ext"][".gif"] == 0.5
    client.close()


def test_sampling_draft_preserves_dirty_edits_across_api_refresh(qtbot, mock_daemon) -> None:
    from mediadig.gui.state import StatusStore
    from mediadig.gui.widgets.folders_view import FoldersView

    draft = SamplingDraftModel()
    draft.load_from_api(
        {
            "sample_rates": {
                "global_default": 2.0,
                "by_ext": {".gif": 0.75},
                "by_root": {"1": {"default": 3.0, "by_ext": {}}},
            },
            "sample_rate_bounds": sampling.sample_rate_bounds_dict(),
        },
        force=True,
    )
    assert draft.is_dirty() is False

    # User makes unsaved edits including a root that will later be deleted.
    draft.set_global_default(4.5)
    draft.set_ext_override("2", ".mp4", 1.5)
    draft.set_scope_default("3", 6.0)
    assert draft.is_dirty() is True

    # Non-forced API reload updates saved baseline & extensions, preserves dirty draft, and prunes deleted root "3".
    draft.load_from_api(
        {
            "sample_rates": {
                "global_default": 2.5,
                "by_ext": {".gif": 0.5},
                "by_root": {"1": {"default": 3.0, "by_ext": {}}},
            },
            "sample_rate_bounds": {"supported_extensions": [".gif", ".mp4", ".mkv"]},
        },
        valid_root_keys={"1", "2"},
    )
    assert draft.is_dirty() is True
    assert draft.global_default() == 4.5
    assert draft.get_ext_override("2", ".mp4") == 1.5
    assert draft.get_scope_default_override("3") is None
    assert draft.extensions == (".gif", ".mkv", ".mp4")

    # Discard restores the latest server saved baseline.
    draft.discard()
    assert draft.is_dirty() is False
    assert draft.global_default() == 2.5
    assert draft.get_ext_override(None, ".gif") == 0.5

    # Forced reload overwrites even a dirty draft.
    draft.set_global_default(9.0)
    assert draft.is_dirty() is True
    draft.load_from_api(
        {
            "sample_rates": {"global_default": 2.0, "by_ext": {".gif": 0.75}, "by_root": {}},
            "sample_rate_bounds": sampling.sample_rate_bounds_dict(),
        },
        force=True,
    )
    assert draft.is_dirty() is False
    assert draft.global_default() == 2.0

    # End-to-end check: FoldersView.refresh_from_daemon() preserves unsaved dirty edits.
    client = DaemonClient()
    client.configure("127.0.0.1", mock_daemon.port, mock_daemon.token)
    store = StatusStore()
    view = FoldersView(client, store, draft)
    qtbot.addWidget(view)
    try:
        draft.set_global_default(7.5)
        draft.set_ext_override("1", ".mp4", 1.25)
        before_gets = sum(1 for m, p, _b in mock_daemon.requests if m == "GET" and p == "/v1/config/sample-rates")
        view.refresh_from_daemon()
        qtbot.waitUntil(
            lambda: sum(1 for m, p, _b in mock_daemon.requests if m == "GET" and p == "/v1/config/sample-rates")
            > before_gets,
            timeout=3000,
        )
        qtbot.wait(50)
        assert draft.is_dirty() is True
        assert draft.global_default() == 7.5
        assert draft.get_ext_override("1", ".mp4") == 1.25
    finally:
        client.close()


def test_folders_view_skips_editor_set_roots_during_indexing_progress(qtbot, mock_daemon) -> None:
    import copy

    from mediadig.gui.state import StatusStore
    from mediadig.gui.widgets.folders_view import FoldersView

    client = DaemonClient()
    store = StatusStore()
    draft = SamplingDraftModel()
    draft.load_from_api(
        {
            "sample_rates": mock_daemon.sample_rates,
            "sample_rate_bounds": mock_daemon.sample_rate_bounds,
        },
        force=True,
    )
    view = FoldersView(client, store, draft)
    qtbot.addWidget(view)

    set_roots_calls: list[list[dict]] = []
    orig_set_roots = view.sample_editor.set_roots

    def _spy_set_roots(roots):
        set_roots_calls.append(list(roots))
        return orig_set_roots(roots)

    view.sample_editor.set_roots = _spy_set_roots  # type: ignore[method-assign]

    # First snapshot establishes roots -> set_roots called once.
    snap1 = copy.deepcopy(mock_daemon.status_payload)
    store.set_snapshot(snap1)
    assert len(set_roots_calls) == 1

    # Select folder 1 and make unsaved edits on both roots 1 and 2.
    view.sample_editor.select_scope("1")
    draft.set_scope_default("1", 1.25)
    draft.set_scope_default("2", 3.5)

    # Simulate indexing progress ticks changing counts/status on the exact same roots.
    for tick in range(5):
        snap_tick = copy.deepcopy(snap1)
        snap_tick["roots"][1]["indexed"] = 300 + tick + 1
        snap_tick["roots"][1]["pending"] = max(0, 6 - tick)
        snap_tick["indexer"]["state"] = "indexing"
        store.set_snapshot(snap_tick)

    assert len(set_roots_calls) == 1
    assert view.sample_editor._current_scope == "1"

    # Removing root 2 changes root signature -> calls set_roots once more and prunes deleted root "2".
    snap_removed = copy.deepcopy(snap1)
    snap_removed["roots"] = [snap_removed["roots"][0]]
    store.set_snapshot(snap_removed)
    assert len(set_roots_calls) == 2
    assert draft.get_scope_default_override("1") == 1.25
    assert draft.get_scope_default_override("2") is None


def test_sampling_editor_updates_in_place_without_recreating_spinboxes(qtbot, mock_daemon) -> None:
    from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QLabel, QPushButton
    from shiboken6 import isValid

    client = DaemonClient()
    draft = SamplingDraftModel()
    draft.load_from_api(
        {
            "sample_rates": mock_daemon.sample_rates,
            "sample_rate_bounds": mock_daemon.sample_rate_bounds,
        },
        force=True,
    )
    editor = SampleRateEditor(client, draft)
    qtbot.addWidget(editor)
    editor.set_roots(mock_daemon.roots)
    editor.show()

    # All QDoubleSpinBox controls disable keyboard tracking.
    assert editor._def_spin.keyboardTracking() is False
    assert editor._bulk_spin.keyboardTracking() is False
    for row in range(editor.table.rowCount()):
        cell = editor.table.cellWidget(row, 3)
        spin = cell.findChild(QDoubleSpinBox)
        assert spin is not None
        assert spin.keyboardTracking() is False

    # Capture live widget handles for .gif (row 0) and .mp4 row.
    gif_rw = editor._row_widgets[".gif"]
    mp4_rw = editor._row_widgets[".mp4"]
    gif_spin = gif_rw.spin
    mp4_chk = mp4_rw.chk
    mp4_spin = mp4_rw.spin
    mp4_rst = mp4_rw.rst
    mp4_pill = mp4_rw.pill
    assert isinstance(mp4_chk, QCheckBox)
    assert isinstance(mp4_rst, QPushButton)
    assert isinstance(mp4_pill, QLabel)

    # Toggle override and edit spinboxes -> widgets are updated in place, NOT destroyed/recreated.
    mp4_chk.setChecked(True)
    mp4_spin.setValue(0.40)
    gif_spin.setValue(1.25)

    assert isValid(gif_spin) and editor._row_widgets[".gif"].spin is gif_spin
    assert isValid(mp4_spin) and editor._row_widgets[".mp4"].spin is mp4_spin
    assert isValid(mp4_chk) and editor._row_widgets[".mp4"].chk is mp4_chk
    assert isValid(mp4_rst) and editor._row_widgets[".mp4"].rst is mp4_rst
    assert isValid(mp4_pill) and editor._row_widgets[".mp4"].pill is mp4_pill

    assert "0.40 s/frame" in editor.table.item(mp4_rw.row, 1).text()
    assert mp4_pill.text() == "Global .mp4"
    assert mp4_rst.isVisible() is True
    assert editor._dense_warn.isVisible() is True

    # Editing global default also updates inherited rows in place without recreating spinboxes.
    editor._def_spin.setValue(3.5)
    assert editor._row_widgets[".mp4"].spin is mp4_spin
    assert editor._row_widgets[".gif"].spin is gif_spin
    assert "3.50 s/frame" in editor.table.item(editor._row_widgets[".mkv"].row, 1).text()

    # Switching scope rebuilds rows cleanly for the new scope.
    editor.select_scope("1")
    assert editor._row_widgets[".mp4"].spin is not mp4_spin

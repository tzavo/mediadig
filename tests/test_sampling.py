"""Tests for 4-level sample-rate precedence, strict validation, root matching, and dry-run preview."""

from __future__ import annotations

import math
import time
from pathlib import Path

import pytest

from mediadig import config, db, sampling


def test_validation_rejects_bool_nan_inf_bounds_and_unknown_exts() -> None:
    assert sampling.validate_step_seconds(0.25) == 250
    assert sampling.validate_step_seconds(2) == 2000
    assert sampling.validate_step_seconds(60.0) == 60000
    assert sampling.validate_ext(".GIF") == ".gif"
    assert sampling.validate_ext(" .Mp4 ") == ".mp4"

    for bad in (True, False, math.nan, math.inf, -math.inf, 0.0, -1.0, 0.24, 0.2499, 60.01, "2.0", None):
        with pytest.raises(sampling.SampleRateError) as exc:
            sampling.validate_step_seconds(bad)
        assert exc.value.code == "invalid_sample_rate"

    for bad_ms in (True, False, 249, 60001, 2000.0):
        with pytest.raises(sampling.SampleRateError):
            sampling.validate_step_ms(bad_ms)

    for bad_ext in (".png", ".pdf", "video", "gif", ".avi", "", 123):
        with pytest.raises(sampling.SampleRateError) as exc:
            sampling.validate_ext(bad_ext)
        assert exc.value.code == "invalid_filetype"


def test_four_level_precedence_and_provenance() -> None:
    rules = sampling.SampleRateRules(
        global_default_ms=2000,
        by_ext={".gif": 500, ".mkv": 5000},
        by_root={
            1: sampling.RootSampleRates(default_ms=1000, by_ext={".gif": 250}),
            2: sampling.RootSampleRates(default_ms=4000),
            3: sampling.RootSampleRates(by_ext={".mp4": 750}),
        },
    )

    # Level 4: root_ext wins over root_default, global_ext, global_default
    r = sampling.resolve_sample_step(1, ".gif", rules)
    assert (r.step_ms, r.source) == (250, "root_ext")

    # Level 3: root_default wins over global_ext and global_default
    r = sampling.resolve_sample_step(1, ".mkv", rules)
    assert (r.step_ms, r.source) == (1000, "root_default")
    r = sampling.resolve_sample_step(2, ".gif", rules)
    assert (r.step_ms, r.source) == (4000, "root_default")

    # Level 2: global_ext wins when root has no matching ext or root default
    r = sampling.resolve_sample_step(3, ".gif", rules)
    assert (r.step_ms, r.source) == (500, "global_ext")
    r = sampling.resolve_sample_step(None, ".mkv", rules)
    assert (r.step_ms, r.source) == (5000, "global_ext")

    # Level 1: global_default fallback
    r = sampling.resolve_sample_step(3, ".webm", rules)
    assert (r.step_ms, r.source) == (2000, "global_default")
    r = sampling.resolve_sample_step(99, ".mp4", rules)
    assert (r.step_ms, r.source) == (2000, "global_default")


def test_root_matcher_nested_and_prefix_boundary(tmp_path: Path) -> None:
    media = tmp_path / "media"
    media_gifs = media / "gifs"
    media2 = tmp_path / "media2"
    matcher = sampling.RootMatcher([(1, media), (2, media_gifs), (3, media2)])

    assert matcher.match(media / "a.mp4") == 1
    assert matcher.match(media_gifs / "b.gif") == 2
    assert matcher.match(media_gifs / "sub" / "c.gif") == 2
    assert matcher.match(media2 / "d.mp4") == 3
    assert matcher.match(tmp_path / "other" / "e.mp4") is None


def test_api_dict_roundtrip_and_dry_run_preview(tmp_path: Path) -> None:
    r1 = tmp_path / "pics"
    r2 = tmp_path / "clips"
    r1.mkdir()
    r2.mkdir()
    con = db.connect(tmp_path / "preview.sqlite")
    try:
        id1, _ = db.upsert_root(con, r1)
        id2, _ = db.upsert_root(con, r2)
        now = int(time.time())
        with db.transaction(con):
            con.executemany(
                "INSERT INTO files(path, root_id, kind, ext, size, mtime_ns, dev, ino, "
                "status, error, thumb, sample_step_ms, needs_reindex, indexed_at) "
                "VALUES(?,?,?,?,100,100,1,?,?,NULL,NULL,?,0,?)",
                [
                    (str(r1 / "a.gif"), id1, "gif", ".gif", 1, "ok", 2000, now),
                    (str(r1 / "b.mp4"), id1, "video", ".mp4", 2, "ok", 2000, now),
                    (str(r1 / "c.png"), id1, "image", ".png", 3, "ok", None, now),
                    (str(r1 / "skip.mp4"), id1, "video", ".mp4", 4, "skipped", None, now),
                    (str(r1 / "err.gif"), id1, "gif", ".gif", 5, "error", None, now),
                    (str(r2 / "d.gif"), id2, "gif", ".gif", 6, "ok", 2000, now),
                ],
            )

        payload = {
            "global_default": 2.0,
            "by_ext": {".gif": 0.5},
            "by_root": {str(id2): {"default": 2.0}},  # keeps r2/d.gif at 2.0s!
        }
        proposed = sampling.rules_from_api_dict(payload, valid_root_ids=[id1, id2])
        assert sampling.rules_to_api_dict(proposed) == {
            "global_default": 2.0,
            "by_ext": {".gif": 0.5},
            "by_root": {str(id2): {"default": 2.0, "by_ext": {}}},
        }

        prev = sampling.preview_sample_rate_changes(con, proposed)
        # Only r1/a.gif changes; r1/b.mp4, r1/c.png, and r2/d.gif stay untouched; skipped/error excluded
        assert prev["affected_files"] == 1
        assert prev["untouched_files"] == 3
        assert prev["affected_by_root"] == {str(id1): 1, str(id2): 0}
        assert prev["affected_by_ext"] == {".gif": 1}
        assert prev["effective_matrix"]["by_root"][str(id1)][".gif"]["source"] == "global_ext"
        assert prev["effective_matrix"]["by_root"][str(id2)][".gif"]["source"] == "root_default"

        # Preview must be strictly read-only
        assert con.execute("SELECT COUNT(*) FROM files WHERE needs_reindex > 0").fetchone()[0] == 0

        # Unknown root_id rejected
        with pytest.raises(sampling.SampleRateError) as exc:
            sampling.rules_from_api_dict({"by_root": {"999": {"default": 1.0}}}, valid_root_ids=[id1, id2])
        assert exc.value.code == "invalid_root"
    finally:
        con.close()


def test_dynamic_frame_cap_and_scratch_sizing() -> None:
    assert sampling.max_frames_for_step(2000) == 305
    assert sampling.max_frames_for_step(500) == 1205
    assert sampling.max_frames_for_step(250) == config.HARD_MAX_MEDIA_FRAMES == 2400

    assert sampling.prefetch_for_min_step(2000) == 4
    assert sampling.prefetch_for_min_step(1000) == 4
    assert sampling.prefetch_for_min_step(500) == 2
    assert sampling.prefetch_for_min_step(250) == 1

    assert sampling.required_tmpfs_bytes(250) > config.MIN_TMPFS_FREE

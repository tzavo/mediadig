"""Cross-OS filesystem, path isolation, SQLite Windows pragmas, and Unicode ffmpeg smoke tests."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from mediadig import config, db, extract, hardware, platform_proc


def test_platformdirs_default_vs_custom_data_dir_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MEDIADIG_RUNTIME_DIR", raising=False)

    default_paths = config.resolve_paths()
    assert default_paths.secret_file.name == "daemon.json"
    assert set(default_paths.log_paths) == {"daemon", "indexer", "index_embed", "query_embed"}

    custom_dir = tmp_path / "isolated_profile"
    custom_paths = config.resolve_paths(data_dir=custom_dir)
    assert custom_paths.data_dir == config.canonical_path(custom_dir)
    assert custom_paths.config_file == custom_paths.data_dir / "config.toml"
    assert custom_paths.db_path == custom_paths.data_dir / "index.sqlite"
    assert custom_paths.thumbs_dir == custom_paths.data_dir / "thumbs"
    assert custom_paths.previews_dir == custom_paths.data_dir / "previews"
    assert custom_paths.logs_dir == custom_paths.data_dir / "logs"
    assert custom_paths.ocr_models_dir == custom_paths.data_dir / "ocr-models"
    assert custom_paths.daemon_lock == custom_paths.data_dir / "daemon.lock"
    assert custom_paths.index_lock == custom_paths.data_dir / "index.lock"
    assert custom_paths.secret_file.name == f"daemon-{custom_paths.data_dir_id}.json"
    assert len(custom_paths.data_dir_id) == 12
    # Global GGUF models stay shared unless explicitly overridden.
    assert custom_paths.models_dir == default_paths.models_dir

    override_models = tmp_path / "custom_models"
    override_paths = config.resolve_paths(data_dir=custom_dir, models_dir=override_models)
    assert override_paths.models_dir == config.canonical_path(override_models)


def test_linux_runtime_dir_falls_back_to_data_dir_run_when_xdg_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MEDIADIG_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(config.sys, "platform", "linux")

    paths = config.resolve_paths(data_dir=tmp_path / "state")
    assert paths.runtime_dir == config.canonical_path(tmp_path / "state" / "run")
    assert "/tmp/" not in str(paths.secret_file) or str(tmp_path) in str(paths.secret_file)


def test_win_long_path_and_strip_roundtrip() -> None:
    short = "C:\\Users\\user\\Pictures\\cat.png"
    assert platform_proc._format_win_long_path(short) == short

    long_local = "C:\\" + ("nested_folder\\" * 20) + "český_meme_😀.png"
    assert len(long_local) >= 248
    prefixed = platform_proc._format_win_long_path(long_local)
    assert prefixed == "\\\\?\\" + long_local
    # Idempotent on already-prefixed path.
    assert platform_proc._format_win_long_path(prefixed) == prefixed
    assert platform_proc.strip_win_long_path(prefixed) == long_local

    long_unc = "\\\\fileserver\\media\\" + ("subdir\\" * 36) + "clip.mp4"
    assert len(long_unc) >= 248
    prefixed_unc = platform_proc._format_win_long_path(long_unc)
    assert prefixed_unc == "\\\\?\\UNC\\" + long_unc[2:]
    assert platform_proc.strip_win_long_path(prefixed_unc) == long_unc


def test_windows_sqlite_disables_mmap_and_raises_busy_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "win_index.sqlite"
    monkeypatch.setattr(db.sys, "platform", "win32")

    wcon = db.connect(db_path, readonly=False)
    try:
        assert wcon.execute("PRAGMA mmap_size").fetchone()[0] == 0
        assert wcon.execute("PRAGMA busy_timeout").fetchone()[0] == 15000
        assert wcon.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        wcon.close()

    rcon = db.connect(db_path, readonly=True)
    try:
        assert rcon.execute("PRAGMA mmap_size").fetchone()[0] == 0
        assert rcon.execute("PRAGMA busy_timeout").fetchone()[0] == 15000
        assert rcon.execute("PRAGMA query_only").fetchone()[0] == 1
    finally:
        rcon.close()


def test_normalize_path_and_is_watched_path_case_and_unicode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "MediaRoot"
    root.mkdir()
    sub = root / "Podsložka"
    sub.mkdir()
    img = sub / "český_obrázek.PNG"
    img.write_bytes(b"png")

    # Simulate case-insensitive OS (Windows/macOS APFS) via os.path.normcase.
    monkeypatch.setattr(config.os.path, "normcase", lambda s: s.lower())
    assert config.normalize_path(str(root).upper()) == config.normalize_path(str(root).lower())

    mixed_case_img = str(root).lower() + os.sep + "podsložka" + os.sep + "ČESKÝ_OBRÁZEK.PNG"
    assert config.is_watched_path(mixed_case_img, [root]) is True

    # Dot-directories and temporary delete extensions are ignored.
    hidden_img = root / ".hidden" / "meme.jpg"
    assert config.is_watched_path(hidden_img, [root]) is False
    tmp_del = root / "download.crdownload"
    assert config.is_watched_path(tmp_del, [root], is_deleted=True) is False
    known_del = root / "removed.mp4"
    assert config.is_watched_path(known_del, [root], is_deleted=True) is True


def test_ffmpeg_unicode_mp4_and_static_gif_smoke(tmp_path: Path) -> None:
    ffmpeg_bin, _ = hardware.find_ffmpeg()
    if not ffmpeg_bin:
        pytest.skip("ffmpeg binary not available")

    work_dir = tmp_path / "frames"
    work_dir.mkdir()

    # 1. Generate a 3-second synthetic MP4 with a Unicode filename.
    mp4_path = tmp_path / "český_meme_😀.mp4"
    r = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=3:size=160x120:rate=10",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ],
        capture_output=True,
        timeout=30,
        check=False,
        **platform_proc.child_popen_kwargs(),
    )
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert mp4_path.is_file()

    # Probe duration via ffmpeg -i stderr fallback (no ffprobe).
    dur = extract.probe_duration(mp4_path, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=None)
    assert dur is not None and 2.5 <= dur <= 3.5

    # Extract sampled frames at 1.0s step.
    frames = extract.extract_frames(mp4_path, work_dir, step_ms=1000, ffmpeg_bin=ffmpeg_bin)
    try:
        assert len(frames.frames) >= 2
        timestamps = [t for t, _ in frames.frames]
        assert timestamps == sorted(timestamps)
        assert all(p.is_file() and p.stat().st_size > 0 for _, p in frames.frames)
    finally:
        frames.cleanup()
    assert not frames.dir.exists()

    # Extract a single seeked JPEG frame at t=1.5s.
    jpeg_bytes = extract.extract_single_frame(mp4_path, t=1.5, max_side=120, ffmpeg_bin=ffmpeg_bin)
    assert jpeg_bytes[:2] == b"\xff\xd8"
    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        assert max(im.size) <= 120

    # 2. Generate a 1-frame static GIF with a Unicode filename and verify single-frame fallback.
    gif_path = tmp_path / "český_meme_😀.gif"
    Image.new("RGB", (96, 64), (40, 140, 220)).save(gif_path, format="GIF")
    gif_frames = extract.extract_frames(gif_path, work_dir, step_ms=2000, ffmpeg_bin=ffmpeg_bin)
    try:
        assert len(gif_frames.frames) == 1
        assert gif_frames.frames[0][0] == 0.0
        assert gif_frames.frames[0][1].is_file()
    finally:
        gif_frames.cleanup()

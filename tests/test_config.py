"""Tests for config path isolation, frames_dir tmpfs selection, and watched-path filtering."""

from __future__ import annotations

from pathlib import Path

from mediadig import config


def test_secret_file_isolation(tmp_path: Path, monkeypatch) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))

    default_paths = config.resolve_paths(None)
    assert default_paths.secret_file == rt / "daemon.json"
    assert default_paths.secret_file == config.resolve_paths(default_paths.data_dir).secret_file

    a = config.resolve_paths(tmp_path / "dev-a")
    b = config.resolve_paths(tmp_path / "dev-b")
    assert a.secret_file != default_paths.secret_file
    assert b.secret_file != default_paths.secret_file
    assert a.secret_file != b.secret_file
    assert a.secret_file == config.resolve_paths(str(tmp_path / "sub" / ".." / "dev-a")).secret_file
    assert a.secret_file.name == f"daemon-{a.data_dir_id}.json"


def test_is_watched_path(tmp_path: Path) -> None:
    root = tmp_path / ".outer-dot" / "roots"
    root.mkdir(parents=True)
    roots = (root,)

    # Supported files inside normal dirs (even when root itself has a dot ancestor)
    assert config.is_watched_path(root / "cat.jpg", roots)
    assert config.is_watched_path(root / "sub" / "clip.MP4", roots)
    assert config.is_watched_path(root / "sub" / ".hidden.png", roots)

    # Unsupported extensions ignored
    assert not config.is_watched_path(root / "notes.tmp", roots)
    assert not config.is_watched_path(root / "archive.zip", roots)

    # Dot-directories under root ignored
    assert not config.is_watched_path(root / ".git" / "objects" / "ab", roots)
    assert not config.is_watched_path(root / ".thumbnails" / "thumb.png", roots)
    assert not config.is_watched_path(root / "sub" / ".Trash" / "old.jpg", roots)
    assert not config.is_watched_path(root / ".hidden_dir", roots)

    # Extensionless regular files ignored, but directories and deleted paths trigger reconcile
    extless_file = root / "Makefile"
    extless_file.write_text("all:\n")
    assert not config.is_watched_path(extless_file, roots)

    sub_dir = root / "memes"
    sub_dir.mkdir()
    assert config.is_watched_path(sub_dir, roots)
    assert config.is_watched_path(root / "deleted_dir", roots)

    # Dotted non-hidden directories must still trigger; hidden dotted dirs must not
    dotted_dir = root / "photos.2025"
    dotted_dir.mkdir()
    assert config.is_watched_path(dotted_dir, roots)
    hidden_dotted = root / ".hidden.2025"
    hidden_dotted.mkdir()
    assert not config.is_watched_path(hidden_dotted, roots)

    # Deleting a dotted directory triggers reconcile, while temp file deletes and hidden dirs are ignored
    assert config.is_watched_path(root / "deleted.2025", roots, is_deleted=True)
    assert not config.is_watched_path(root / ".deleted_hidden", roots, is_deleted=True)
    assert not config.is_watched_path(root / "save.tmp", roots, is_deleted=True)


def test_frames_dir_prefers_tmpfs_and_falls_back(tmp_path: Path, monkeypatch) -> None:
    rt = tmp_path / "run"
    rt.mkdir()
    monkeypatch.setenv("MEDIADIG_RUNTIME_DIR", str(rt))
    monkeypatch.setattr(config.sys, "platform", "linux")

    class _Usage:
        def __init__(self, free: int):
            self.free = free

    monkeypatch.setattr(config.shutil, "disk_usage", lambda _p: _Usage(config.MIN_TMPFS_FREE + 1))
    cfg = config.load(data_dir=tmp_path / "data", roots_override=[tmp_path])
    assert str(cfg.frames_dir).startswith(str(rt))
    assert str(cfg.frames_dir_for(config.MIN_TMPFS_FREE + 100)) == str(cfg.data_dir / "frames")

    monkeypatch.setattr(config.shutil, "disk_usage", lambda _p: _Usage(config.MIN_TMPFS_FREE - 1))
    cfg2 = config.load(data_dir=tmp_path / "data", roots_override=[tmp_path])
    assert cfg2.frames_dir == cfg2.data_dir / "frames"


def test_cli_models_dir_override_is_not_persisted_on_config_save(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ephemeral_models = tmp_path / "ephemeral-models"
    configured_models = tmp_path / "configured-models"

    # Case 1: config.toml has no [paths].models_dir; CLI --models-dir override must not be written on save
    cfg = config.load(data_dir=data_dir, models_dir=ephemeral_models)
    assert cfg.models_dir == config.canonical_path(ephemeral_models)
    assert cfg.persisted_models_dir is None
    assert cfg.models_dir_override == str(config.canonical_path(ephemeral_models))

    cfg.max_media_seconds = 321
    config.save_config(cfg)

    toml_text = cfg.config_file.read_text(encoding="utf-8")
    assert "models_dir" not in toml_text
    reloaded = config.load(data_dir=data_dir)
    assert reloaded.max_media_seconds == 321
    assert reloaded.persisted_models_dir is None
    assert reloaded.models_dir == config.resolve_paths(data_dir=data_dir).models_dir

    # Case 2: config.toml has an explicit [paths].models_dir; temporary CLI override must preserve it
    cfg_persisted = config.Config(
        paths=config.resolve_paths(data_dir=data_dir, models_dir=configured_models),
        persisted_models_dir=str(configured_models),
    )
    config.save_config(cfg_persisted)

    cfg_cli = config.load(data_dir=data_dir, models_dir=ephemeral_models)
    assert cfg_cli.models_dir == config.canonical_path(ephemeral_models)
    assert cfg_cli.persisted_models_dir == str(configured_models)
    cfg_cli.max_media_seconds = 444
    config.save_config(cfg_cli)

    reloaded2 = config.load(data_dir=data_dir)
    assert reloaded2.max_media_seconds == 444
    assert reloaded2.persisted_models_dir == str(configured_models)
    assert reloaded2.models_dir == config.canonical_path(configured_models)

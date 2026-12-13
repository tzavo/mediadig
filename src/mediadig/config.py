"""Cross-OS paths, structured configuration, and shared constants."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import platformdirs

if TYPE_CHECKING:
    from mediadig.sampling import SampleRateConfig

FINGERPRINT = "mediadig-v2 eg2-q8 img560 frame140 page560 chunk1800/200 ocr=ppocrv6-medium-cs"

EXIT_OK = 0
EXIT_FATAL = 1
EXIT_RETRY = 75
EXIT_ALREADY_RUNNING = 10

EMBED_DIM = 768
IMAGE_BUDGET = 560
FRAME_BUDGET = 140
PAGE_BUDGET = 560
MAX_MEDIA_SECONDS = 600

DEFAULT_SAMPLE_STEP_MS = 2000
MIN_SAMPLE_STEP_MS = 250
MAX_SAMPLE_STEP_MS = 60000
HARD_MAX_MEDIA_FRAMES = 2400

MIN_TMPFS_FREE = 512 * 1024 * 1024

TEXT_MODEL_NAME = "embeddinggemma-2-Q8_0.gguf"
MMPROJ_MODEL_NAME = "mmproj-embeddinggemma-2-Q8_0.gguf"

EXT_KIND: dict[str, str] = {
    ".jpg": "image",
    ".jpeg": "image",
    ".jfif": "image",
    ".png": "image",
    ".webp": "image",
    ".gif": "gif",
    ".mp4": "video",
    ".webm": "video",
    ".mov": "video",
    ".mkv": "video",
    ".m4v": "video",
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
}
KIND_ORDER = ("image", "pdf", "docx", "txt", "gif", "video")
MEDIA_KINDS = frozenset({"video", "gif"})
SAMPLEABLE_EXTS = frozenset({".gif", ".mp4", ".webm", ".mov", ".mkv", ".m4v"})

_IGNORE_DELETE_EXTS = frozenset({".tmp", ".part", ".swp", ".swx", ".crdownload", ".bak"})
_VALID_QUERY_EMBEDDER_MODES = frozenset({"managed", "external", "disabled"})


class ConfigError(ValueError):
    """Invalid configuration file or setting."""


def canonical_path(p: Path | str) -> Path:
    """Expand user home and resolve relative path segments without requiring existence."""
    return Path(os.path.normpath(os.path.abspath(os.path.expanduser(str(p)))))


def normalize_path(p: Path | str) -> str:
    """Return a canonical, OS-case-normalized path string for comparisons."""
    return os.path.normcase(str(canonical_path(p)))


def _data_dir_id(data_dir: Path) -> str:
    real = os.path.normcase(os.path.realpath(str(data_dir)))
    return hashlib.sha256(real.encode("utf-8")).hexdigest()[:12]


def _select_runtime_dir(data_dir: Path) -> tuple[Path, bool]:
    """Return (runtime_dir, is_tmpfs_preferred)."""
    override = os.environ.get("MEDIADIG_RUNTIME_DIR")
    if override:
        return canonical_path(override), sys.platform == "linux"
    if sys.platform == "linux":
        xdg = os.environ.get("XDG_RUNTIME_DIR")
        if xdg:
            xdg_path = canonical_path(xdg)
            if xdg_path.is_dir():
                return xdg_path / "mediadig", True
    return data_dir / "run", False


def select_frames_dir(
    runtime_dir: Path,
    fallback_dir: Path,
    *,
    tag: str | None = None,
    prefer_tmpfs: bool = False,
    min_free_bytes: int = MIN_TMPFS_FREE,
) -> Path:
    """Choose scratch space for sampled video frames, preferring runtime tmpfs when space allows."""
    if prefer_tmpfs:
        probe = runtime_dir if runtime_dir.is_dir() else runtime_dir.parent
        try:
            if probe.is_dir() and shutil.disk_usage(probe).free >= min_free_bytes:
                name = "frames" if tag is None else f"frames-{tag}"
                return runtime_dir / name
        except OSError:
            pass
    return fallback_dir


@dataclass(frozen=True)
class Paths:
    config_file: Path
    data_dir: Path
    db_path: Path
    models_dir: Path
    ocr_models_dir: Path
    cache_dir: Path
    thumbs_dir: Path
    previews_dir: Path
    logs_dir: Path
    runtime_dir: Path
    secret_file: Path
    daemon_lock: Path
    index_lock: Path
    frames_dir: Path
    bin_dir: Path
    data_dir_id: str
    log_paths: dict[str, Path]


def resolve_paths(
    data_dir: Path | str | None = None,
    models_dir: Path | str | None = None,
) -> Paths:
    """Resolve all OS-standard or --data-dir-isolated paths."""
    default_data_dir = canonical_path(platformdirs.user_data_path("mediadig", appauthor=False))
    resolved_data_dir = canonical_path(data_dir) if data_dir is not None else default_data_dir

    default_id = _data_dir_id(default_data_dir)
    data_id = _data_dir_id(resolved_data_dir)
    is_custom = data_dir is not None and data_id != default_id

    resolved_models_dir = (
        canonical_path(models_dir) if models_dir is not None else (default_data_dir / "models")
    )

    if is_custom:
        config_file = resolved_data_dir / "config.toml"
        cache_dir = resolved_data_dir / "cache"
        thumbs_dir = resolved_data_dir / "thumbs"
        previews_dir = resolved_data_dir / "previews"
        logs_dir = resolved_data_dir / "logs"
        frames_fallback = resolved_data_dir / "frames"
    else:
        config_file = canonical_path(platformdirs.user_config_path("mediadig", appauthor=False)) / "config.toml"
        cache_dir = canonical_path(platformdirs.user_cache_path("mediadig", appauthor=False))
        thumbs_dir = cache_dir / "thumbs"
        previews_dir = cache_dir / "previews"
        logs_dir = canonical_path(platformdirs.user_log_path("mediadig", appauthor=False))
        frames_fallback = cache_dir / "frames"

    runtime_dir, prefer_tmpfs = _select_runtime_dir(resolved_data_dir)
    secret_name = f"daemon-{data_id}.json" if is_custom else "daemon.json"
    secret_file = runtime_dir / secret_name
    frames_dir = select_frames_dir(
        runtime_dir,
        frames_fallback,
        tag=data_id if is_custom else None,
        prefer_tmpfs=prefer_tmpfs,
    )

    log_paths = {
        "daemon": logs_dir / "daemon.log",
        "indexer": logs_dir / "indexer.log",
        "index_embed": logs_dir / "index-embed.log",
        "query_embed": logs_dir / "query-embed.log",
    }

    return Paths(
        config_file=config_file,
        data_dir=resolved_data_dir,
        db_path=resolved_data_dir / "index.sqlite",
        models_dir=resolved_models_dir,
        ocr_models_dir=resolved_data_dir / "ocr-models",
        cache_dir=cache_dir,
        thumbs_dir=thumbs_dir,
        previews_dir=previews_dir,
        logs_dir=logs_dir,
        runtime_dir=runtime_dir,
        secret_file=secret_file,
        daemon_lock=resolved_data_dir / "daemon.lock",
        index_lock=resolved_data_dir / "index.lock",
        frames_dir=frames_dir,
        bin_dir=default_data_dir / "bin",
        data_dir_id=data_id,
        log_paths=log_paths,
    )


@dataclass(frozen=True)
class ComputeConfig:
    device: str = "auto"
    embed_device: str = "auto"
    ocr_device: str = "auto"


@dataclass(frozen=True)
class DaemonConfig:
    keep_running_on_gui_exit: bool = True
    auto_index_on_start: bool = False
    query_embedder: str = "managed"
    query_embedder_idle_seconds: int = 300
    external_embed_url: str | None = None


def _default_sample_rates() -> SampleRateConfig:
    from mediadig.sampling import SampleRateConfig

    return SampleRateConfig()


def validate_external_embed_url(url: str | None) -> str | None:
    """Validate that an external embedder URL targets loopback HTTP only."""
    if url is None or url == "":
        return None
    if not isinstance(url, str):
        raise ConfigError("daemon.external_embed_url must be a string")
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.port is None:
        raise ConfigError("daemon.external_embed_url must be an http://127.0.0.1:<port> URL")
    if parsed.username is not None or parsed.password is not None:
        raise ConfigError("daemon.external_embed_url must not contain credentials")
    return url.rstrip("/")


@dataclass
class Config:
    paths: Paths
    roots: list[Path] = field(default_factory=list)
    disabled_roots: list[Path] = field(default_factory=list)
    sample_rates: Any = field(default_factory=_default_sample_rates)
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    daemon: DaemonConfig = field(default_factory=DaemonConfig)
    llama_server: str | None = None
    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
    max_media_seconds: int = MAX_MEDIA_SECONDS
    persisted_models_dir: str | None = None
    models_dir_override: str | None = None

    @property
    def db(self) -> Path:
        return self.paths.db_path

    @property
    def thumbs_dir(self) -> Path:
        return self.paths.thumbs_dir

    @property
    def previews_dir(self) -> Path:
        return self.paths.previews_dir

    @property
    def ocr_models_dir(self) -> Path:
        return self.paths.ocr_models_dir

    @property
    def text_model(self) -> Path:
        return self.paths.models_dir / TEXT_MODEL_NAME

    @property
    def mmproj_model(self) -> Path:
        return self.paths.models_dir / MMPROJ_MODEL_NAME

    @property
    def secret_file(self) -> Path:
        return self.paths.secret_file

    @property
    def frames_dir(self) -> Path:
        return self.paths.frames_dir

    @property
    def logs_dir(self) -> Path:
        return self.paths.logs_dir

    @property
    def daemon_lock(self) -> Path:
        return self.paths.daemon_lock

    @property
    def index_lock(self) -> Path:
        return self.paths.index_lock

    @property
    def models_dir(self) -> Path:
        return self.paths.models_dir

    @property
    def data_dir(self) -> Path:
        return self.paths.data_dir

    @property
    def data_dir_id(self) -> str:
        return self.paths.data_dir_id

    @property
    def config_file(self) -> Path:
        return self.paths.config_file

    @property
    def bin_dir(self) -> Path:
        return self.paths.bin_dir

    @property
    def cache_dir(self) -> Path:
        return self.paths.cache_dir

    @property
    def log_paths(self) -> dict[str, Path]:
        return self.paths.log_paths

    def frames_dir_for(self, min_free_bytes: int = MIN_TMPFS_FREE) -> Path:
        """Select scratch frames directory given a dynamic free-space requirement."""
        runtime_dir, prefer_tmpfs = _select_runtime_dir(self.paths.data_dir)
        is_custom = self.paths.secret_file.name != "daemon.json"
        fallback = self.paths.data_dir / "frames" if is_custom else self.paths.cache_dir / "frames"
        return select_frames_dir(
            runtime_dir,
            fallback,
            tag=self.paths.data_dir_id if is_custom else None,
            prefer_tmpfs=prefer_tmpfs,
            min_free_bytes=min_free_bytes,
        )


def is_watched_path(path: Path | str, roots: Sequence[Path], is_deleted: bool = False) -> bool:
    """Return True if a watchfiles event path can affect the index (matches indexer.walk rules)."""
    p_raw = str(path)
    p_norm = normalize_path(p_raw)
    ext = os.path.splitext(p_norm)[1].lower()
    is_known_ext = ext in EXT_KIND
    if is_deleted:
        if not is_known_ext and ext in _IGNORE_DELETE_EXTS:
            return False
        is_dir = False
    else:
        is_dir = os.path.isdir(p_raw)
        if not is_known_ext and not is_dir and (ext != "" or os.path.isfile(p_raw)):
            return False
    for root in roots:
        r_norm = normalize_path(root)
        if p_norm == r_norm:
            return not is_known_ext
        prefix = r_norm if r_norm.endswith(os.sep) else r_norm + os.sep
        if p_norm.startswith(prefix):
            parts = p_norm[len(prefix) :].split(os.sep)
            check = parts[:-1] if (is_known_ext and not is_dir) else parts
            return not any(part.startswith(".") for part in check)
    return True


def _parse_int(val: object, name: str, minimum: int, maximum: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ConfigError(f"{name} must be an integer")
    if val < minimum or (maximum is not None and val > maximum):
        bound = f">= {minimum}" if maximum is None else f"in [{minimum}, {maximum}]"
        raise ConfigError(f"{name} must be {bound}")
    return val


def _parse_bool(val: object, name: str) -> bool:
    if not isinstance(val, bool):
        raise ConfigError(f"{name} must be a boolean")
    return val


def _parse_opt_str(val: object, name: str) -> str | None:
    if val is None or val == "":
        return None
    if not isinstance(val, str):
        raise ConfigError(f"{name} must be a string")
    return val


def load(
    data_dir: Path | str | None = None,
    roots_override: Sequence[str | Path] | None = None,
    models_dir: Path | str | None = None,
) -> Config:
    """Load structured TOML config for the default or --data-dir-isolated profile."""
    from mediadig.sampling import SampleRateConfig, parse_sample_rates_toml

    base_paths = resolve_paths(data_dir=data_dir, models_dir=models_dir)
    raw: dict[str, Any] = {}
    if base_paths.config_file.exists():
        with base_paths.config_file.open("rb") as f:
            raw = tomllib.load(f)
        if "roots" in raw:
            raise ConfigError(
                "legacy top-level 'roots' in config.toml is unsupported; move roots under [index]"
            )

    paths_tbl = raw.get("paths", {})
    if not isinstance(paths_tbl, dict):
        raise ConfigError("[paths] must be a table")
    cfg_models_dir = _parse_opt_str(paths_tbl.get("models_dir"), "paths.models_dir")
    resolved_paths = (
        resolve_paths(data_dir=data_dir, models_dir=cfg_models_dir)
        if models_dir is None and cfg_models_dir is not None
        else base_paths
    )

    index_tbl = raw.get("index", {})
    if not isinstance(index_tbl, dict):
        raise ConfigError("[index] must be a table")
    if roots_override is not None:
        raw_roots = list(roots_override)
    else:
        raw_roots = index_tbl.get("roots", [])
        if not isinstance(raw_roots, list) or not all(isinstance(r, str) for r in raw_roots):
            raise ConfigError("index.roots must be a list of path strings")

    roots: list[Path] = []
    seen_roots: set[str] = set()
    for r in raw_roots:
        cp = canonical_path(r)
        key = normalize_path(cp)
        if key not in seen_roots:
            seen_roots.add(key)
            roots.append(cp)

    disabled_roots: list[Path] = []
    if roots_override is None:
        raw_disabled = index_tbl.get("disabled_roots", [])
        if not isinstance(raw_disabled, list) or not all(isinstance(r, str) for r in raw_disabled):
            raise ConfigError("index.disabled_roots must be a list of path strings")
        for r in raw_disabled:
            cp = canonical_path(r)
            key = normalize_path(cp)
            if key not in seen_roots:
                seen_roots.add(key)
                disabled_roots.append(cp)

    max_media_seconds = _parse_int(
        index_tbl.get("max_media_seconds", MAX_MEDIA_SECONDS),
        "index.max_media_seconds",
        1,
    )

    sample_tbl = raw.get("sample_rates", {})
    if not isinstance(sample_tbl, dict):
        raise ConfigError("[sample_rates] must be a table")
    sample_rates: SampleRateConfig = parse_sample_rates_toml(sample_tbl)

    compute_tbl = raw.get("compute", {})
    if not isinstance(compute_tbl, dict):
        raise ConfigError("[compute] must be a table")
    compute = ComputeConfig(
        device=_parse_opt_str(compute_tbl.get("device"), "compute.device") or "auto",
        embed_device=_parse_opt_str(compute_tbl.get("embed_device"), "compute.embed_device") or "auto",
        ocr_device=_parse_opt_str(compute_tbl.get("ocr_device"), "compute.ocr_device") or "auto",
    )

    daemon_tbl = raw.get("daemon", {})
    if not isinstance(daemon_tbl, dict):
        raise ConfigError("[daemon] must be a table")
    keep_running = _parse_bool(
        daemon_tbl.get("keep_running_on_gui_exit", True),
        "daemon.keep_running_on_gui_exit",
    )
    auto_index = _parse_bool(
        daemon_tbl.get("auto_index_on_start", False),
        "daemon.auto_index_on_start",
    )
    query_embedder = _parse_opt_str(daemon_tbl.get("query_embedder"), "daemon.query_embedder") or "managed"
    if query_embedder not in _VALID_QUERY_EMBEDDER_MODES:
        raise ConfigError(
            f"daemon.query_embedder must be one of {sorted(_VALID_QUERY_EMBEDDER_MODES)}"
        )
    idle_s = _parse_int(
        daemon_tbl.get("query_embedder_idle_seconds", 300),
        "daemon.query_embedder_idle_seconds",
        0,
    )
    ext_url = validate_external_embed_url(daemon_tbl.get("external_embed_url"))
    daemon = DaemonConfig(
        keep_running_on_gui_exit=keep_running,
        auto_index_on_start=auto_index,
        query_embedder=query_embedder,
        query_embedder_idle_seconds=idle_s,
        external_embed_url=ext_url,
    )

    llama_server = _parse_opt_str(paths_tbl.get("llama_server"), "paths.llama_server")
    ffmpeg_path = _parse_opt_str(paths_tbl.get("ffmpeg"), "paths.ffmpeg")
    ffprobe_path = _parse_opt_str(paths_tbl.get("ffprobe"), "paths.ffprobe")

    return Config(
        paths=resolved_paths,
        roots=roots,
        disabled_roots=disabled_roots,
        sample_rates=sample_rates,
        compute=compute,
        daemon=daemon,
        llama_server=llama_server,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        max_media_seconds=max_media_seconds,
        persisted_models_dir=cfg_models_dir,
        models_dir_override=str(canonical_path(models_dir)) if models_dir is not None else None,
    )


def save_config(cfg: Config) -> None:
    """Atomically write structured TOML config to cfg.config_file."""
    from mediadig.sampling import serialize_config_toml

    text = serialize_config_toml(cfg)
    target = cfg.config_file
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".config.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

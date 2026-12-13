"""Four-level sample-rate model, validation, root matching, dry-run preview, and TOML serialization."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mediadig import config


class SampleRateError(ValueError):
    """Raised when a sample-rate rule or extension fails validation."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def validate_ext(ext: object) -> str:
    """Validate and normalize a sampleable media extension (for example '.gif', '.mp4')."""
    if not isinstance(ext, str):
        raise SampleRateError("invalid_filetype", "extension must be a string")
    norm = ext.strip().lower()
    if norm not in config.SAMPLEABLE_EXTS:
        allowed = ", ".join(sorted(config.SAMPLEABLE_EXTS))
        raise SampleRateError("invalid_filetype", f"unsupported extension {ext!r}; allowed: {allowed}")
    return norm


def validate_step_seconds(val: object) -> int:
    """Validate a sample interval in seconds [0.25, 60.0] and convert to integer milliseconds."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SampleRateError("invalid_sample_rate", "sample_step must be a finite number in seconds")
    fval = float(val)
    if not math.isfinite(fval):
        raise SampleRateError("invalid_sample_rate", "sample_step must be finite (no NaN or Inf)")
    min_s = config.MIN_SAMPLE_STEP_MS / 1000.0
    max_s = config.MAX_SAMPLE_STEP_MS / 1000.0
    if fval < min_s or fval > max_s:
        raise SampleRateError(
            "invalid_sample_rate",
            f"sample_step must be between {min_s:g} and {max_s:g} seconds",
        )
    step_ms = round(fval * 1000.0)
    if not (config.MIN_SAMPLE_STEP_MS <= step_ms <= config.MAX_SAMPLE_STEP_MS):
        raise SampleRateError(
            "invalid_sample_rate",
            f"sample_step must be between {min_s:g} and {max_s:g} seconds",
        )
    return step_ms


def validate_step_ms(val: object) -> int:
    """Validate an integer sample interval in milliseconds [250, 60000]."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise SampleRateError("invalid_sample_rate", "step_ms must be an integer")
    if not (config.MIN_SAMPLE_STEP_MS <= val <= config.MAX_SAMPLE_STEP_MS):
        raise SampleRateError(
            "invalid_sample_rate",
            f"step_ms must be between {config.MIN_SAMPLE_STEP_MS} and {config.MAX_SAMPLE_STEP_MS}",
        )
    return val


def step_ms_to_seconds(step_ms: int) -> float:
    return round(step_ms / 1000.0, 3)


def max_frames_for_step(step_ms: int, max_media_seconds: int = config.MAX_MEDIA_SECONDS) -> int:
    """Dynamic per-file ffmpeg frame cap scaled to step_ms and bounded by HARD_MAX_MEDIA_FRAMES."""
    step_ms = validate_step_ms(step_ms)
    return min(math.ceil(max_media_seconds * 1000 / step_ms) + 5, config.HARD_MAX_MEDIA_FRAMES)


def prefetch_for_min_step(min_step_ms: int) -> int:
    """Cap concurrent ffmpeg media prefetch workers when dense sub-second sampling is active."""
    if min_step_ms >= 1000:
        return 4
    if min_step_ms >= 500:
        return 2
    return 1


def required_tmpfs_bytes(min_step_ms: int, max_media_seconds: int = config.MAX_MEDIA_SECONDS) -> int:
    """Minimum free tmpfs bytes required before using runtime tmpfs for sampled frames."""
    prefetch = prefetch_for_min_step(min_step_ms)
    est_per_video = max_frames_for_step(min_step_ms, max_media_seconds) * 150 * 1024
    return max(config.MIN_TMPFS_FREE, prefetch * est_per_video + 256 * 1024 * 1024)


def sample_rate_bounds_dict() -> dict[str, Any]:
    return {
        "min_seconds": step_ms_to_seconds(config.MIN_SAMPLE_STEP_MS),
        "max_seconds": step_ms_to_seconds(config.MAX_SAMPLE_STEP_MS),
        "default_seconds": step_ms_to_seconds(config.DEFAULT_SAMPLE_STEP_MS),
        "supported_extensions": sorted(config.SAMPLEABLE_EXTS),
    }


@dataclass(frozen=True)
class RootSampleRates:
    default_ms: int | None = None
    by_ext: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class SampleRateConfig:
    """TOML/config representation keyed by canonical directory path string."""

    global_default_ms: int = config.DEFAULT_SAMPLE_STEP_MS
    by_ext: dict[str, int] = field(default_factory=dict)
    by_root: dict[str, RootSampleRates] = field(default_factory=dict)


@dataclass(frozen=True)
class SampleRateRules:
    """Database/API representation keyed by integer root_id."""

    global_default_ms: int = config.DEFAULT_SAMPLE_STEP_MS
    by_ext: dict[str, int] = field(default_factory=dict)
    by_root: dict[int, RootSampleRates] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedSampleRate:
    step_ms: int
    source: str  # "root_ext" | "root_default" | "global_ext" | "global_default"

    @property
    def seconds(self) -> float:
        return step_ms_to_seconds(self.step_ms)


def resolve_sample_step(
    root_id: int | None,
    ext: str,
    rules: SampleRateRules,
) -> ResolvedSampleRate:
    """Resolve effective sample interval using 4-level precedence.

    Precedence (highest to lowest):
      1. root_ext: per-directory + exact extension
      2. root_default: per-directory default
      3. global_ext: global + exact extension
      4. global_default: global default
    """
    norm_ext = ext.lower()
    if root_id is not None:
        root_rules = rules.by_root.get(root_id)
        if root_rules is not None:
            if norm_ext in root_rules.by_ext:
                return ResolvedSampleRate(root_rules.by_ext[norm_ext], "root_ext")
            if root_rules.default_ms is not None:
                return ResolvedSampleRate(root_rules.default_ms, "root_default")
    if norm_ext in rules.by_ext:
        return ResolvedSampleRate(rules.by_ext[norm_ext], "global_ext")
    return ResolvedSampleRate(rules.global_default_ms, "global_default")


class RootMatcher:
    """Longest-prefix matcher mapping file paths to their deepest owning enabled root_id."""

    def __init__(self, roots: Sequence[tuple[int, str | Path]]):
        entries: list[tuple[int, str, str]] = []
        for root_id, raw_path in roots:
            norm = config.normalize_path(raw_path)
            prefix = norm if norm.endswith(os.sep) else norm + os.sep
            entries.append((root_id, norm, prefix))
        entries.sort(key=lambda item: len(item[1]), reverse=True)
        self._entries = entries

    def match(self, path: Path | str) -> int | None:
        norm = config.normalize_path(path)
        for root_id, root_norm, prefix in self._entries:
            if norm == root_norm or norm.startswith(prefix):
                return root_id
        return None


def match_root_id(path: Path | str, roots: Sequence[tuple[int, str | Path]]) -> int | None:
    """Return the deepest root_id containing path, or None."""
    return RootMatcher(roots).match(path)


def parse_sample_rates_toml(tbl: Mapping[str, Any]) -> SampleRateConfig:
    """Parse the [sample_rates] TOML table into a validated SampleRateConfig."""
    default_ms = (
        validate_step_seconds(tbl["default"])
        if "default" in tbl and tbl["default"] is not None
        else config.DEFAULT_SAMPLE_STEP_MS
    )

    by_ext: dict[str, int] = {}
    ext_tbl = tbl.get("extensions", {})
    if not isinstance(ext_tbl, Mapping):
        raise SampleRateError("invalid_sample_rate", "[sample_rates.extensions] must be a table")
    for k, v in ext_tbl.items():
        if v is None:
            continue
        by_ext[validate_ext(k)] = validate_step_seconds(v)

    by_root: dict[str, RootSampleRates] = {}
    dirs_tbl = tbl.get("directories", {})
    if not isinstance(dirs_tbl, Mapping):
        raise SampleRateError("invalid_sample_rate", "[sample_rates.directories] must be a table")
    for raw_dir, dir_cfg in dirs_tbl.items():
        if not isinstance(raw_dir, str) or not isinstance(dir_cfg, Mapping):
            raise SampleRateError("invalid_sample_rate", "each directory rule must be a table")
        r_default = (
            validate_step_seconds(dir_cfg["default"])
            if "default" in dir_cfg and dir_cfg["default"] is not None
            else None
        )
        r_ext: dict[str, int] = {}
        r_ext_tbl = dir_cfg.get("extensions", {})
        if not isinstance(r_ext_tbl, Mapping):
            raise SampleRateError("invalid_sample_rate", "directory extensions rule must be a table")
        for k, v in r_ext_tbl.items():
            if v is None:
                continue
            r_ext[validate_ext(k)] = validate_step_seconds(v)
        if r_default is not None or r_ext:
            key = str(config.canonical_path(raw_dir))
            by_root[key] = RootSampleRates(default_ms=r_default, by_ext=r_ext)

    return SampleRateConfig(global_default_ms=default_ms, by_ext=by_ext, by_root=by_root)


def rules_from_config(
    cfg_rates: SampleRateConfig,
    root_path_to_id: Mapping[str, int],
) -> SampleRateRules:
    """Convert path-keyed SampleRateConfig into root_id-keyed SampleRateRules."""
    norm_map = {config.normalize_path(p): rid for p, rid in root_path_to_id.items()}
    by_root: dict[int, RootSampleRates] = {}
    for raw_path, root_rates in cfg_rates.by_root.items():
        rid = norm_map.get(config.normalize_path(raw_path))
        if rid is not None and (root_rates.default_ms is not None or root_rates.by_ext):
            by_root[rid] = RootSampleRates(
                default_ms=root_rates.default_ms,
                by_ext=dict(root_rates.by_ext),
            )
    return SampleRateRules(
        global_default_ms=cfg_rates.global_default_ms,
        by_ext=dict(cfg_rates.by_ext),
        by_root=by_root,
    )


def config_from_rules(
    rules: SampleRateRules,
    root_id_to_path: Mapping[int, str],
) -> SampleRateConfig:
    """Convert root_id-keyed SampleRateRules into path-keyed SampleRateConfig for config.toml."""
    by_root: dict[str, RootSampleRates] = {}
    for rid, root_rates in rules.by_root.items():
        rpath = root_id_to_path.get(rid)
        if rpath is not None and (root_rates.default_ms is not None or root_rates.by_ext):
            by_root[rpath] = RootSampleRates(
                default_ms=root_rates.default_ms,
                by_ext=dict(root_rates.by_ext),
            )
    return SampleRateConfig(
        global_default_ms=rules.global_default_ms,
        by_ext=dict(rules.by_ext),
        by_root=by_root,
    )


def rules_to_api_dict(rules: SampleRateRules) -> dict[str, Any]:
    """Serialize SampleRateRules for GET/PUT /v1/config/sample-rates."""
    by_root_out: dict[str, dict[str, Any]] = {}
    for rid in sorted(rules.by_root):
        rr = rules.by_root[rid]
        if rr.default_ms is None and not rr.by_ext:
            continue
        by_root_out[str(rid)] = {
            "default": None if rr.default_ms is None else step_ms_to_seconds(rr.default_ms),
            "by_ext": {ext: step_ms_to_seconds(ms) for ext, ms in sorted(rr.by_ext.items())},
        }
    return {
        "global_default": step_ms_to_seconds(rules.global_default_ms),
        "by_ext": {ext: step_ms_to_seconds(ms) for ext, ms in sorted(rules.by_ext.items())},
        "by_root": by_root_out,
    }


def rules_from_api_dict(
    payload: Mapping[str, Any],
    valid_root_ids: Iterable[int],
) -> SampleRateRules:
    """Validate and parse a JSON payload for PUT /v1/config/sample-rates or preview."""
    if not isinstance(payload, Mapping):
        raise SampleRateError("invalid_sample_rate", "sample_rates payload must be a JSON object")
    valid_ids = set(valid_root_ids)

    raw_default = payload.get("global_default", step_ms_to_seconds(config.DEFAULT_SAMPLE_STEP_MS))
    global_default_ms = validate_step_seconds(raw_default)

    raw_by_ext = payload.get("by_ext", {})
    if not isinstance(raw_by_ext, Mapping):
        raise SampleRateError("invalid_sample_rate", "by_ext must be an object")
    by_ext: dict[str, int] = {}
    for ext_k, val in raw_by_ext.items():
        if val is None:
            continue
        by_ext[validate_ext(ext_k)] = validate_step_seconds(val)

    raw_by_root = payload.get("by_root", {})
    if not isinstance(raw_by_root, Mapping):
        raise SampleRateError("invalid_sample_rate", "by_root must be an object")
    by_root: dict[int, RootSampleRates] = {}
    for rid_key, rval in raw_by_root.items():
        try:
            if isinstance(rid_key, bool):
                raise ValueError
            rid = int(rid_key)
        except (TypeError, ValueError):
            raise SampleRateError("invalid_root", f"invalid root_id key: {rid_key!r}") from None
        if rid not in valid_ids:
            raise SampleRateError("invalid_root", f"unknown root_id: {rid}")
        if rval is None:
            continue
        if not isinstance(rval, Mapping):
            raise SampleRateError("invalid_sample_rate", f"by_root[{rid}] must be an object")
        r_default = (
            validate_step_seconds(rval["default"])
            if "default" in rval and rval["default"] is not None
            else None
        )
        r_ext_raw = rval.get("by_ext", {})
        if not isinstance(r_ext_raw, Mapping):
            raise SampleRateError("invalid_sample_rate", f"by_root[{rid}].by_ext must be an object")
        r_ext: dict[str, int] = {}
        for ext_k, val in r_ext_raw.items():
            if val is None:
                continue
            r_ext[validate_ext(ext_k)] = validate_step_seconds(val)
        if r_default is not None or r_ext:
            by_root[rid] = RootSampleRates(default_ms=r_default, by_ext=r_ext)

    return SampleRateRules(global_default_ms=global_default_ms, by_ext=by_ext, by_root=by_root)


def load_rules_from_db(con: sqlite3.Connection) -> SampleRateRules:
    """Read normalized sample-rate rules from SQLite."""
    global_default_ms = config.DEFAULT_SAMPLE_STEP_MS
    by_ext: dict[str, int] = {}
    root_defaults: dict[int, int] = {}
    root_exts: dict[int, dict[str, int]] = {}

    for root_id, ext, step_ms in con.execute("SELECT root_id, ext, step_ms FROM sample_rate_rules"):
        if root_id is None and ext is None:
            global_default_ms = int(step_ms)
        elif root_id is None and ext is not None:
            by_ext[str(ext).lower()] = int(step_ms)
        elif root_id is not None and ext is None:
            root_defaults[int(root_id)] = int(step_ms)
        elif root_id is not None and ext is not None:
            root_exts.setdefault(int(root_id), {})[str(ext).lower()] = int(step_ms)

    by_root: dict[int, RootSampleRates] = {}
    for rid in set(root_defaults) | set(root_exts):
        by_root[rid] = RootSampleRates(
            default_ms=root_defaults.get(rid),
            by_ext=root_exts.get(rid, {}),
        )
    return SampleRateRules(global_default_ms=global_default_ms, by_ext=by_ext, by_root=by_root)


def save_rules_to_db(con: sqlite3.Connection, rules: SampleRateRules) -> None:
    """Replace all rows in sample_rate_rules (caller manages transaction when desired)."""
    now = int(time.time())
    rows: list[tuple[int | None, str | None, int, int]] = [
        (None, None, validate_step_ms(rules.global_default_ms), now)
    ]
    for ext, step_ms in sorted(rules.by_ext.items()):
        rows.append((None, validate_ext(ext), validate_step_ms(step_ms), now))
    for rid, rr in sorted(rules.by_root.items()):
        if rr.default_ms is not None:
            rows.append((rid, None, validate_step_ms(rr.default_ms), now))
        for ext, step_ms in sorted(rr.by_ext.items()):
            rows.append((rid, validate_ext(ext), validate_step_ms(step_ms), now))

    con.execute("DELETE FROM sample_rate_rules")
    con.executemany(
        "INSERT INTO sample_rate_rules(root_id, ext, step_ms, updated_at) VALUES(?,?,?,?)",
        rows,
    )


def preview_sample_rate_changes(
    con: sqlite3.Connection,
    proposed_rules: SampleRateRules,
) -> dict[str, Any]:
    """Read-only dry-run impact preview for a proposed sample-rate hierarchy."""
    enabled_roots = [
        (int(rid), str(path))
        for rid, path in con.execute("SELECT id, path FROM roots WHERE enabled = 1 ORDER BY id")
    ]
    enabled_ids = {rid for rid, _ in enabled_roots}

    affected_files = 0
    untouched_files = 0
    affected_by_root: dict[str, int] = {str(rid): 0 for rid, _ in enabled_roots}
    affected_by_ext: dict[str, int] = {}

    cur = con.execute(
        "SELECT root_id, kind, ext, sample_step_ms FROM files "
        "WHERE status = 'ok' AND root_id IS NOT NULL"
    )
    for root_id, kind, ext, current_step_ms in cur:
        if root_id not in enabled_ids:
            continue
        if kind not in config.MEDIA_KINDS:
            untouched_files += 1
            continue
        norm_ext = (ext or "").lower()
        desired = resolve_sample_step(root_id, norm_ext, proposed_rules)
        if current_step_ms != desired.step_ms:
            affected_files += 1
            key = str(root_id)
            affected_by_root[key] = affected_by_root.get(key, 0) + 1
            affected_by_ext[norm_ext] = affected_by_ext.get(norm_ext, 0) + 1
        else:
            untouched_files += 1

    exts = sorted(config.SAMPLEABLE_EXTS)
    global_matrix = {}
    for ext in exts:
        res = resolve_sample_step(None, ext, proposed_rules)
        global_matrix[ext] = {"seconds": res.seconds, "step_ms": res.step_ms, "source": res.source}

    root_matrix: dict[str, dict[str, dict[str, Any]]] = {}
    for rid, _ in enabled_roots:
        rm: dict[str, dict[str, Any]] = {}
        for ext in exts:
            res = resolve_sample_step(rid, ext, proposed_rules)
            rm[ext] = {"seconds": res.seconds, "step_ms": res.step_ms, "source": res.source}
        root_matrix[str(rid)] = rm

    return {
        "affected_files": affected_files,
        "untouched_files": untouched_files,
        "affected_by_root": affected_by_root,
        "affected_by_ext": dict(sorted(affected_by_ext.items())),
        "effective_matrix": {
            "global": global_matrix,
            "by_root": root_matrix,
        },
    }


def _toml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def _toml_float(ms: int) -> str:
    val = step_ms_to_seconds(ms)
    s = f"{val:.3f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def serialize_config_toml(cfg: config.Config) -> str:
    """Serialize Config deterministically to structured v2 TOML."""
    rates: SampleRateConfig = cfg.sample_rates
    lines: list[str] = ["version = 2", ""]

    lines.append("[index]")
    roots_lit = ", ".join(_toml_str(str(r)) for r in cfg.roots)
    lines.append(f"roots = [{roots_lit}]")
    if cfg.disabled_roots:
        disabled_lit = ", ".join(_toml_str(str(r)) for r in cfg.disabled_roots)
        lines.append(f"disabled_roots = [{disabled_lit}]")
    lines.append(f"max_media_seconds = {int(cfg.max_media_seconds)}")
    lines.append("")

    lines.append("[sample_rates]")
    lines.append(f"default = {_toml_float(rates.global_default_ms)}")
    lines.append("")

    if rates.by_ext:
        lines.append("[sample_rates.extensions]")
        for ext in sorted(rates.by_ext):
            lines.append(f"{_toml_str(ext)} = {_toml_float(rates.by_ext[ext])}")
        lines.append("")

    for dir_path in sorted(rates.by_root):
        rr = rates.by_root[dir_path]
        if rr.default_ms is None and not rr.by_ext:
            continue
        qdir = _toml_str(dir_path)
        if rr.default_ms is not None:
            lines.append(f"[sample_rates.directories.{qdir}]")
            lines.append(f"default = {_toml_float(rr.default_ms)}")
            lines.append("")
        if rr.by_ext:
            lines.append(f"[sample_rates.directories.{qdir}.extensions]")
            for ext in sorted(rr.by_ext):
                lines.append(f"{_toml_str(ext)} = {_toml_float(rr.by_ext[ext])}")
            lines.append("")

    lines.append("[compute]")
    lines.append(f"device = {_toml_str(cfg.compute.device)}")
    lines.append(f"embed_device = {_toml_str(cfg.compute.embed_device)}")
    lines.append(f"ocr_device = {_toml_str(cfg.compute.ocr_device)}")
    lines.append("")

    lines.append("[daemon]")
    keep = "true" if cfg.daemon.keep_running_on_gui_exit else "false"
    lines.append(f"keep_running_on_gui_exit = {keep}")
    auto_idx = "true" if cfg.daemon.auto_index_on_start else "false"
    lines.append(f"auto_index_on_start = {auto_idx}")
    lines.append(f"query_embedder = {_toml_str(cfg.daemon.query_embedder)}")
    lines.append(f"query_embedder_idle_seconds = {int(cfg.daemon.query_embedder_idle_seconds)}")
    if cfg.daemon.external_embed_url:
        lines.append(f"external_embed_url = {_toml_str(cfg.daemon.external_embed_url)}")
    lines.append("")

    path_entries: list[tuple[str, str]] = []
    if cfg.persisted_models_dir:
        path_entries.append(("models_dir", cfg.persisted_models_dir))
    if cfg.llama_server:
        path_entries.append(("llama_server", cfg.llama_server))
    if cfg.ffmpeg_path:
        path_entries.append(("ffmpeg", cfg.ffmpeg_path))
    if cfg.ffprobe_path:
        path_entries.append(("ffprobe", cfg.ffprobe_path))
    if path_entries:
        lines.append("[paths]")
        for k, v in path_entries:
            lines.append(f"{k} = {_toml_str(v)}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"

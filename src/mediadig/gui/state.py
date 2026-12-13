"""Reactive Qt state stores: 100ms-coalesced StatusStore, 4-level SamplingDraftModel, AppSettings."""

from __future__ import annotations

import copy
import math
import re
from collections import deque
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, QSettings, QTimer, Signal

SAMPLEABLE_EXTENSIONS: tuple[str, ...] = (".gif", ".mp4", ".mkv", ".webm", ".mov", ".m4v")
VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mkv", ".webm", ".mov", ".m4v")
MIN_STEP_S = 0.25
MAX_STEP_S = 60.0
DEFAULT_STEP_S = 2.0
LOG_RING_CAPACITY = 2000

_OCR_EP_TO_SPEC: dict[str, str] = {
    "CUDAExecutionProvider": "cuda",
    "DmlExecutionProvider": "dml",
    "MIGraphXExecutionProvider": "migraphx",
    "ROCMExecutionProvider": "rocm",
    "CoreMLExecutionProvider": "coreml",
    "CPUExecutionProvider": "cpu",
}
_OCR_EP_TO_SHORT: dict[str, str] = {
    "CUDAExecutionProvider": "CUDA",
    "DmlExecutionProvider": "DirectML",
    "MIGraphXExecutionProvider": "MIGraphX",
    "ROCMExecutionProvider": "ROCm",
    "CoreMLExecutionProvider": "CoreML",
    "CPUExecutionProvider": "CPU",
}
_TRAILING_INT_RE = re.compile(r"(\d+)$")


def embed_device_to_spec(dev: dict[str, Any]) -> str:
    """Map hardware.py available_embed_devices entry to resolve_plan() `backend:index` spec."""
    backend = str(dev.get("backend") or "cpu").strip().lower()
    if backend == "cpu":
        return "cpu"
    dev_id = str(dev.get("id") or "")
    m = _TRAILING_INT_RE.search(dev_id)
    idx = int(m.group(1)) if m else 0
    return f"{backend}:{idx}"


def ocr_provider_to_spec(provider: str) -> str:
    """Map ONNX Runtime provider name to hardware.resolve_plan() short ocr_device spec."""
    p = provider.strip()
    if p in _OCR_EP_TO_SPEC:
        return _OCR_EP_TO_SPEC[p]
    return p.lower()


def format_active_embed(compute: dict[str, Any]) -> str:
    """Format daemon.compute.active_embed dict (from hardware.compute_status_dict) for UI display."""
    raw = compute.get("active_embed")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if not isinstance(raw, dict) or not raw:
        return "CPU"
    backend = str(raw.get("backend") or "cpu").strip()
    dev_id = raw.get("device_id")
    if not dev_id or str(dev_id).lower() == "none" or backend.lower() == "cpu":
        return "CPU" if backend.lower() == "cpu" else backend.upper()
    dev_id_s = str(dev_id)
    for avail in compute.get("available_embed_devices") or []:
        if isinstance(avail, dict) and str(avail.get("id") or "") == dev_id_s:
            name = str(avail.get("name") or "").strip()
            if name and name != dev_id_s:
                return f"{dev_id_s} ({name})"
    return dev_id_s


def format_active_ocr(compute: dict[str, Any]) -> tuple[str, str]:
    """Return (short_label, full_provider) from daemon.compute.active_ocr dict."""
    raw = compute.get("active_ocr")
    if isinstance(raw, dict):
        prov = str(raw.get("provider") or "")
    elif isinstance(raw, str):
        prov = raw
    else:
        prov = ""
    if not prov:
        return ("", "")
    short = _OCR_EP_TO_SHORT.get(prov, prov.replace("ExecutionProvider", "").strip() or prov)
    return (short, prov)


def extract_active_run(indexer: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize either real daemon `indexer.current_run` or flat `indexer.active` into one dict."""
    cur = indexer.get("current_run")
    if isinstance(cur, dict) and cur:
        af = cur.get("active_file") if isinstance(cur.get("active_file"), dict) else {}
        stage = af.get("stage") or cur.get("stage") or indexer.get("state") or ""
        path = af.get("path") or cur.get("path") or ""
        kind = af.get("kind") or cur.get("kind") or ""
        rate = cur.get("throughput_files_per_sec")
        if rate is None:
            rate = cur.get("rate_per_s")
        eta = cur.get("eta_seconds")
        if eta is None:
            eta = cur.get("eta_s")
        return {
            "stage": str(stage),
            "path": str(path),
            "kind": str(kind),
            "rate_per_s": float(rate) if isinstance(rate, (int, float)) else None,
            "eta_s": float(eta) if isinstance(eta, (int, float)) else None,
            "frames_done": af.get("frames_done"),
            "frames_total": af.get("frames_total"),
            "sample_step": af.get("sample_step"),
        }
    active = indexer.get("active")
    if isinstance(active, dict) and active:
        rate = active.get("rate_per_s", active.get("throughput_files_per_sec"))
        eta = active.get("eta_s", active.get("eta_seconds"))
        return {
            "stage": str(active.get("stage") or indexer.get("state") or ""),
            "path": str(active.get("path") or ""),
            "kind": str(active.get("kind") or ""),
            "rate_per_s": float(rate) if isinstance(rate, (int, float)) else None,
            "eta_s": float(eta) if isinstance(eta, (int, float)) else None,
            "frames_done": active.get("frames_done"),
            "frames_total": active.get("frames_total"),
            "sample_step": active.get("sample_step"),
        }
    return None


@dataclass(frozen=True)
class EffectiveRate:
    step_s: float
    source: str  # "global_default" | "global_ext" | "root_default" | "root_ext"
    overridden_here: bool


def validate_step_seconds(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("sample rate must be a finite number")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError("sample rate must be finite")
    if val < MIN_STEP_S or val > MAX_STEP_S:
        raise ValueError(f"sample rate must be between {MIN_STEP_S:.2f}s and {MAX_STEP_S:.2f}s")
    return round(val, 3)


def format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return ""
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def format_timestamp(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return ""
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


class StatusStore(QObject):
    """Stores daemon/indexer/root status with 100ms UI coalescing for progress ticks."""

    status_updated = Signal(dict)
    roots_changed = Signal()
    config_changed = Signal()
    index_reloaded = Signal()
    file_failed = Signal(dict)
    log_appended = Signal(str)

    def __init__(self, coalesce_ms: int = 100, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._snapshot: dict[str, Any] = {
            "daemon": {
                "semantic_available": False,
                "multimodal_query_available": False,
                "compute": {},
                "log_paths": {},
                "warnings": [],
            },
            "indexer": {
                "state": "idle",
                "paused": False,
                "totals": {
                    "discovered": 0,
                    "indexed": 0,
                    "pending": 0,
                    "deferred": 0,
                    "errors": 0,
                    "skipped": 0,
                    "segments": 0,
                },
                "active": None,
            },
            "roots": [],
        }
        self._logs: deque[str] = deque(maxlen=LOG_RING_CAPACITY)
        self._ema_rate: float | None = None
        self._dirty = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(coalesce_ms)
        self._timer.timeout.connect(self._flush)

    @property
    def snapshot(self) -> dict[str, Any]:
        return self._snapshot

    @property
    def logs(self) -> list[str]:
        return list(self._logs)

    @property
    def ema_rate(self) -> float | None:
        return self._ema_rate

    def set_snapshot(self, data: dict[str, Any]) -> None:
        self._snapshot = copy.deepcopy(data)
        self._update_ema_from_active(extract_active_run(self._snapshot.get("indexer") or {}))
        self._dirty = False
        self._timer.stop()
        self.status_updated.emit(self._snapshot)

    def apply_sse(self, event_name: str, payload: dict[str, Any]) -> None:
        if event_name == "status.snapshot":
            self.set_snapshot(payload)
            return
        if event_name == "indexer.state":
            idx = self._snapshot.setdefault("indexer", {})
            for key in ("state", "paused", "totals", "current_run", "active", "last_exit"):
                if key in payload:
                    idx[key] = payload[key]
            if "active" in payload and "current_run" not in payload:
                idx.pop("current_run", None)
            if "roots" in payload and isinstance(payload["roots"], list):
                self._snapshot["roots"] = payload["roots"]
            if idx.get("state") not in ("scanning", "indexing", "running"):
                self._ema_rate = None
            else:
                self._update_ema_from_active(extract_active_run(idx))
            self._dirty = False
            self._timer.stop()
            self.status_updated.emit(self._snapshot)
            return
        if event_name == "indexer.progress":
            idx = self._snapshot.setdefault("indexer", {})
            if "state" in payload:
                idx["state"] = payload["state"]
            if "totals" in payload:
                idx["totals"] = payload["totals"]
            if "current_run" in payload:
                idx["current_run"] = payload["current_run"]
                if "active" in payload:
                    idx["active"] = payload["active"]
                self._update_ema_from_active(extract_active_run(idx))
            elif "active" in payload:
                idx["active"] = payload["active"]
                idx.pop("current_run", None)
                self._update_ema_from_active(extract_active_run(idx))
            elif any(
                k in payload
                for k in (
                    "active_file",
                    "stage",
                    "path",
                    "kind",
                    "rate_per_s",
                    "eta_s",
                    "throughput_files_per_sec",
                    "eta_seconds",
                )
            ):
                cur = dict(idx.get("current_run") or {})
                if isinstance(payload.get("active_file"), dict):
                    cur["active_file"] = payload["active_file"]
                else:
                    af = dict(cur.get("active_file") or {})
                    for k in ("stage", "path", "kind", "frames_done", "frames_total", "sample_step"):
                        if k in payload:
                            af[k] = payload[k]
                    if af:
                        cur["active_file"] = af
                if "throughput_files_per_sec" in payload:
                    cur["throughput_files_per_sec"] = payload["throughput_files_per_sec"]
                elif "rate_per_s" in payload:
                    cur["throughput_files_per_sec"] = payload["rate_per_s"]
                if "eta_seconds" in payload:
                    cur["eta_seconds"] = payload["eta_seconds"]
                elif "eta_s" in payload:
                    cur["eta_seconds"] = payload["eta_s"]
                idx["current_run"] = cur
                self._update_ema_from_active(extract_active_run(idx))
            if "roots" in payload and isinstance(payload["roots"], list):
                self._snapshot["roots"] = payload["roots"]
            self._schedule_flush()
            return
        if event_name == "indexer.file_failed":
            self.file_failed.emit(payload)
            self._schedule_flush()
            return
        if event_name == "index.reloaded":
            if "totals" in payload:
                self._snapshot.setdefault("indexer", {})["totals"] = payload["totals"]
            self.index_reloaded.emit()
            self.status_updated.emit(self._snapshot)
            return
        if event_name == "roots.changed":
            if "roots" in payload and isinstance(payload["roots"], list):
                self._snapshot["roots"] = payload["roots"]
            self.roots_changed.emit()
            self.status_updated.emit(self._snapshot)
            return
        if event_name == "config.changed":
            if "compute" in payload:
                self._snapshot.setdefault("daemon", {})["compute"] = payload["compute"]
            self.config_changed.emit()
            self.status_updated.emit(self._snapshot)
            return
        if event_name == "daemon.log_line":
            line = str(payload.get("line") or payload.get("message") or "").rstrip("\r\n")
            if line:
                self._logs.append(line)
                self.log_appended.emit(line)
            return

    def set_log_lines(self, lines: list[str]) -> None:
        self._logs.clear()
        for line in lines[-LOG_RING_CAPACITY:]:
            self._logs.append(str(line).rstrip("\r\n"))

    def _update_ema_from_active(self, active: dict[str, Any] | None) -> None:
        if not isinstance(active, dict):
            self._ema_rate = None
            return
        raw = active.get("rate_per_s")
        if isinstance(raw, (int, float)) and math.isfinite(raw) and raw > 0:
            if self._ema_rate is None:
                self._ema_rate = float(raw)
            else:
                self._ema_rate = 0.3 * float(raw) + 0.7 * self._ema_rate

    def active_run(self) -> dict[str, Any] | None:
        return extract_active_run(self._snapshot.get("indexer") or {})

    def computed_eta_s(self) -> float | None:
        idx = self._snapshot.get("indexer") or {}
        active = extract_active_run(idx) or {}
        if isinstance(active.get("eta_s"), (int, float)) and active["eta_s"] >= 0:
            if self._ema_rate and self._ema_rate > 0:
                pending = int((idx.get("totals") or {}).get("pending", 0))
                if pending > 0:
                    return pending / self._ema_rate
            return float(active["eta_s"])
        pending = int((idx.get("totals") or {}).get("pending", 0))
        if pending > 0 and self._ema_rate and self._ema_rate > 0:
            return pending / self._ema_rate
        return None

    def _schedule_flush(self) -> None:
        self._dirty = True
        if not self._timer.isActive():
            self._timer.start()

    def _flush(self) -> None:
        if self._dirty:
            self._dirty = False
            self.status_updated.emit(self._snapshot)


class SamplingDraftModel(QObject):
    """4-level hierarchical sample-rate draft model with exact precedence resolution."""

    draft_changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._saved = self._empty_rules()
        self._draft = self._empty_rules()
        self._extensions: tuple[str, ...] = SAMPLEABLE_EXTENSIONS

    @staticmethod
    def _empty_rules() -> dict[str, Any]:
        return {
            "global_default": DEFAULT_STEP_S,
            "by_ext": {},
            "by_root": {},  # str(root_id) -> {"default": float|None, "by_ext": {}}
        }

    @property
    def extensions(self) -> tuple[str, ...]:
        return self._extensions

    def load_from_api(
        self,
        payload: dict[str, Any],
        force: bool = False,
        *,
        valid_root_keys: set[str] | None = None,
    ) -> None:
        was_dirty = self.is_dirty()
        old_extensions = self._extensions
        old_draft = copy.deepcopy(self._draft)

        sr = payload.get("sample_rates", payload)
        bounds = payload.get("sample_rate_bounds") or {}
        exts = bounds.get("supported_extensions") or sr.get("supported_extensions")
        if isinstance(exts, list) and exts:
            # Keep .gif first for scannability, followed by sorted video extensions.
            norm_exts = [str(e).lower() for e in exts]
            ordered = ([".gif"] if ".gif" in norm_exts else []) + sorted(e for e in norm_exts if e != ".gif")
            self._extensions = tuple(ordered)
        normalized = self._normalize_rules(sr)
        self._saved = copy.deepcopy(normalized)

        if force or not was_dirty:
            self._draft = copy.deepcopy(normalized)
            self.draft_changed.emit()
            return

        # Preserve unsaved draft edits; only prune root keys explicitly known to be deleted.
        effective_valid = valid_root_keys
        if effective_valid is None:
            raw_roots = payload.get("roots")
            if isinstance(raw_roots, list):
                effective_valid = set()
                for r in raw_roots:
                    if isinstance(r, dict):
                        rid = r.get("id", r.get("root_id"))
                        effective_valid.add(str(rid) if rid is not None else str(r.get("path") or ""))
                    else:
                        effective_valid.add(str(r))
            elif isinstance(payload.get("valid_root_ids"), list):
                effective_valid = {str(rid) for rid in payload["valid_root_ids"]}
        if effective_valid is not None:
            for rk in list(self._draft["by_root"]):
                if rk not in effective_valid:
                    self._draft["by_root"].pop(rk, None)

        if (
            self._draft != old_draft
            or self._extensions != old_extensions
            or self.is_dirty() != was_dirty
        ):
            self.draft_changed.emit()

    def prune_missing_roots(self, valid_root_keys: set[str]) -> bool:
        """Drop draft entries for roots that were deleted without touching other unsaved edits."""
        removed = False
        for rk in list(self._draft["by_root"]):
            if rk not in valid_root_keys:
                self._draft["by_root"].pop(rk, None)
                removed = True
        if removed:
            self.draft_changed.emit()
        return removed

    def _normalize_rules(self, sr: dict[str, Any]) -> dict[str, Any]:
        raw_def = sr.get("global_default", sr.get("default_seconds", DEFAULT_STEP_S))
        default_s = float(raw_def if raw_def is not None else DEFAULT_STEP_S)
        raw_ext = sr.get("by_ext") or sr.get("extensions") or {}
        by_ext = {str(k).lower(): float(v) for k, v in raw_ext.items() if v is not None}
        by_root: dict[str, dict[str, Any]] = {}
        raw_roots = sr.get("by_root") or sr.get("directories") or {}
        for k, entry in raw_roots.items():
            if not isinstance(entry, dict):
                continue
            d_def = entry.get("default", entry.get("default_seconds"))
            d_ext_raw = entry.get("by_ext") or entry.get("extensions") or {}
            d_ext = {str(ek).lower(): float(ev) for ek, ev in d_ext_raw.items() if ev is not None}
            if d_def is not None or d_ext:
                by_root[str(k)] = {
                    "default": float(d_def) if d_def is not None else None,
                    "by_ext": d_ext,
                }
        return {"global_default": default_s, "by_ext": by_ext, "by_root": by_root}

    def is_dirty(self) -> bool:
        return self._draft != self._saved

    def discard(self) -> None:
        self._draft = copy.deepcopy(self._saved)
        self.draft_changed.emit()

    def mark_saved(self) -> None:
        self._saved = copy.deepcopy(self._draft)
        self.draft_changed.emit()

    def global_default(self) -> float:
        return float(self._draft["global_default"])

    def set_global_default(self, value: float) -> None:
        self._draft["global_default"] = validate_step_seconds(value)
        self.draft_changed.emit()

    def get_scope_default_override(self, root_key: str | None) -> float | None:
        if root_key is None:
            return float(self._draft["global_default"])
        entry = self._draft["by_root"].get(str(root_key))
        return None if not entry else entry.get("default")

    def set_scope_default(self, root_key: str | None, value: float | None) -> None:
        if root_key is None:
            if value is None:
                raise ValueError("global default cannot be cleared")
            self.set_global_default(value)
            return
        rk = str(root_key)
        entry = self._draft["by_root"].setdefault(rk, {"default": None, "by_ext": {}})
        entry["default"] = None if value is None else validate_step_seconds(value)
        self._prune_dir(rk)
        self.draft_changed.emit()

    def get_ext_override(self, root_key: str | None, ext: str) -> float | None:
        ext_l = ext.lower()
        if root_key is None:
            return self._draft["by_ext"].get(ext_l)
        entry = self._draft["by_root"].get(str(root_key))
        return None if not entry else entry["by_ext"].get(ext_l)

    def set_ext_override(self, root_key: str | None, ext: str, value: float | None) -> None:
        ext_l = ext.lower()
        if root_key is None:
            if value is None:
                self._draft["by_ext"].pop(ext_l, None)
            else:
                self._draft["by_ext"][ext_l] = validate_step_seconds(value)
        else:
            rk = str(root_key)
            entry = self._draft["by_root"].setdefault(rk, {"default": None, "by_ext": {}})
            if value is None:
                entry["by_ext"].pop(ext_l, None)
            else:
                entry["by_ext"][ext_l] = validate_step_seconds(value)
            self._prune_dir(rk)
        self.draft_changed.emit()

    def set_all_video_extensions(self, root_key: str | None, value: float | None) -> None:
        validated = None if value is None else validate_step_seconds(value)
        for ext in VIDEO_EXTENSIONS:
            if ext not in self._extensions:
                continue
            if root_key is None:
                if validated is None:
                    self._draft["by_ext"].pop(ext, None)
                else:
                    self._draft["by_ext"][ext] = validated
            else:
                rk = str(root_key)
                entry = self._draft["by_root"].setdefault(rk, {"default": None, "by_ext": {}})
                if validated is None:
                    entry["by_ext"].pop(ext, None)
                else:
                    entry["by_ext"][ext] = validated
        if root_key is not None:
            self._prune_dir(str(root_key))
        self.draft_changed.emit()

    def resolve(self, root_key: str | None, ext: str) -> EffectiveRate:
        """Resolve effective sample rate using exact 4-level precedence (#13, #16)."""
        ext_l = ext.lower()
        if root_key is not None:
            entry = self._draft["by_root"].get(str(root_key))
            if entry:
                if ext_l in entry["by_ext"]:
                    return EffectiveRate(float(entry["by_ext"][ext_l]), "root_ext", True)
                if entry.get("default") is not None:
                    return EffectiveRate(float(entry["default"]), "root_default", False)
        if ext_l in self._draft["by_ext"]:
            return EffectiveRate(float(self._draft["by_ext"][ext_l]), "global_ext", root_key is None)
        return EffectiveRate(float(self._draft["global_default"]), "global_default", False)

    def root_summary(self, root_key: str) -> str:
        entry = self._draft["by_root"].get(str(root_key))
        if not entry:
            return f"Global ({self.global_default():.2g}s)"
        parts: list[str] = []
        if entry.get("default") is not None:
            parts.append(f"{entry['default']:.2g}s")
        for ext in sorted(entry.get("by_ext", {})):
            parts.append(f"{ext} {entry['by_ext'][ext]:.2g}s")
        return ", ".join(parts)

    def to_api_payload(self) -> dict[str, Any]:
        """Serialize to canonical `sampling.rules_from_api_dict()` payload."""
        by_root_out: dict[str, Any] = {}
        for k, entry in self._draft["by_root"].items():
            if entry.get("default") is None and not entry.get("by_ext"):
                continue
            by_root_out[str(k)] = {
                "default": entry.get("default"),
                "by_ext": dict(entry.get("by_ext") or {}),
            }
        return {
            "global_default": self._draft["global_default"],
            "by_ext": dict(self._draft["by_ext"]),
            "by_root": by_root_out,
        }

    def _prune_dir(self, root_key: str) -> None:
        entry = self._draft["by_root"].get(root_key)
        if entry and entry.get("default") is None and not entry.get("by_ext"):
            self._draft["by_root"].pop(root_key, None)


class AppSettings:
    """Local UI-only preferences persisted in QSettings (never stores daemon secrets or config.toml keys)."""

    def __init__(self, settings: QSettings | None = None) -> None:
        self._s = settings or QSettings("mediadig", "mediadig-gui")

    @property
    def theme(self) -> str:
        return str(self._s.value("ui/theme", "system"))

    @theme.setter
    def theme(self, value: str) -> None:
        self._s.setValue("ui/theme", value)

    @property
    def show_tray(self) -> bool:
        return str(self._s.value("ui/show_tray", "true")).lower() in ("true", "1", "yes")

    @show_tray.setter
    def show_tray(self, value: bool) -> None:
        self._s.setValue("ui/show_tray", bool(value))

    @property
    def close_to_tray(self) -> bool:
        return str(self._s.value("ui/close_to_tray", "false")).lower() in ("true", "1", "yes")

    @close_to_tray.setter
    def close_to_tray(self, value: bool) -> None:
        self._s.setValue("ui/close_to_tray", bool(value))

    @property
    def view_mode(self) -> str:
        return str(self._s.value("search/view_mode", "grid"))

    @view_mode.setter
    def view_mode(self, value: str) -> None:
        self._s.setValue("search/view_mode", value)

    @property
    def card_size(self) -> str:
        return str(self._s.value("search/card_size", "M"))

    @card_size.setter
    def card_size(self, value: str) -> None:
        self._s.setValue("search/card_size", value)

    @property
    def video_player(self) -> str:
        return str(self._s.value("media/video_player", "auto"))

    @video_player.setter
    def video_player(self, value: str) -> None:
        self._s.setValue("media/video_player", value)

    @property
    def video_lead_in_s(self) -> float:
        try:
            return float(self._s.value("media/video_lead_in_s", 5.0))
        except (TypeError, ValueError):
            return 5.0

    @video_lead_in_s.setter
    def video_lead_in_s(self, value: float) -> None:
        self._s.setValue("media/video_lead_in_s", float(value))

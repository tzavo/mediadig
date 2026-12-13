"""Hardware probing, compute backend selection, VRAM/CPU tuning, parity canary, and doctor checks."""

from __future__ import annotations

import io
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mediadig.platform_proc import child_popen_kwargs

if TYPE_CHECKING:
    from mediadig.config import Config

MIN_LLAMA_BUILD = 11454
EMBED_DIM = 768
CANARY_TEXT_MIN_COS = 0.999
CANARY_IMAGE_MIN_COS = 0.995
CANARY_HARD_FAIL_COS = 0.98

_DEVICE_LINE_RE = re.compile(
    r"^\s*([A-Za-z]+)(\d+)\s*:\s*(.+?)(?:\s*\((\d+)\s*MiB(?:,\s*(\d+)\s*MiB\s*free)?\))?\s*$"
)
_BUILD_RE = re.compile(r"(?:\bbuild\s+|\bb)(\d+)\b", re.IGNORECASE)

_BACKEND_MAP = {
    "cuda": "cuda",
    "rocm": "rocm",
    "hip": "rocm",
    "vulkan": "vulkan",
    "mtl": "metal",
    "metal": "metal",
    "sycl": "sycl",
}

_BACKEND_CANON_PREFIX = {
    "cuda": "CUDA",
    "rocm": "ROCm",
    "vulkan": "Vulkan",
    "metal": "MTL",
    "sycl": "SYCL",
}

_EMBED_AUTO_ORDER = ("cuda", "rocm", "metal", "vulkan")
_OCR_NAME_TO_EP = {
    "cuda": "CUDAExecutionProvider",
    "dml": "DmlExecutionProvider",
    "directml": "DmlExecutionProvider",
    "migraphx": "MIGraphXExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "cpu": "CPUExecutionProvider",
}


@dataclass(frozen=True)
class EmbedDevice:
    id: str
    backend: str
    name: str
    total_mib: int
    free_mib: int


@dataclass(frozen=True)
class HardwareCaps:
    os: str
    arch: str
    cpu_cores: int
    ram_mib: int
    llama_bin: str | None
    llama_build: int | None
    embed_devices: tuple[EmbedDevice, ...]
    ort_providers: tuple[str, ...]
    ffmpeg_bin: str | None
    ffprobe_bin: str | None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ComputePlan:
    embed_backend: str
    embed_device_id: str | None
    embed_ngl: int
    embed_fa: str
    embed_mmproj_offload: bool
    embed_threads: int
    ocr_provider: str
    ocr_device_id: int
    ocr_threads: int
    text_batch: int
    image_batch_frame: int
    image_batch_full: int
    rec_batch_num: int
    prefetch: int
    ffmpeg_threads: int
    embed_strict: bool = False
    ocr_strict: bool = False
    warnings: tuple[str, ...] = ()

    @property
    def strict(self) -> bool:
        return self.embed_strict or self.ocr_strict


def _exe_name(stem: str) -> str:
    return f"{stem}.exe" if os.name == "nt" else stem


def _resolve_configured_bin(configured: str | None) -> str | None:
    if not configured:
        return None
    p = Path(configured).expanduser()
    if p.is_file():
        return str(p)
    return shutil.which(configured)


def find_llama_server(configured: str | None = None, bin_dir: Path | None = None) -> str | None:
    """Locate llama-server: configured path -> bin_dir -> PATH -> NixOS system fallback."""
    found = _resolve_configured_bin(configured)
    if found:
        return found
    if bin_dir is not None:
        cand = Path(bin_dir) / _exe_name("llama-server")
        if cand.is_file():
            return str(cand)
    found = shutil.which("llama-server")
    if found:
        return found
    if sys.platform.startswith("linux"):
        nixos = Path("/run/current-system/sw/bin/llama-server")
        if nixos.is_file():
            return str(nixos)
    return None


def find_ffmpeg(configured: str | None = None, bin_dir: Path | None = None) -> tuple[str | None, str | None]:
    """Locate (ffmpeg, ffprobe): configured -> bin_dir -> PATH -> optional imageio-ffmpeg."""
    ffmpeg = _resolve_configured_bin(configured)
    if not ffmpeg and bin_dir is not None:
        cand = Path(bin_dir) / _exe_name("ffmpeg")
        if cand.is_file():
            ffmpeg = str(cand)
    if not ffmpeg:
        ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg  # type: ignore[import-not-found]

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            if exe and Path(exe).is_file():
                ffmpeg = exe
        except Exception:
            pass

    ffprobe: str | None = None
    if ffmpeg:
        sib = Path(ffmpeg).with_name(_exe_name("ffprobe"))
        if sib.is_file():
            ffprobe = str(sib)
    if not ffprobe and bin_dir is not None:
        cand = Path(bin_dir) / _exe_name("ffprobe")
        if cand.is_file():
            ffprobe = str(cand)
    if not ffprobe:
        ffprobe = shutil.which("ffprobe")
    return ffmpeg, ffprobe


def _detect_ram_mib() -> int:
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return int(ms.ullTotalPhys // (1024 * 1024))
        elif sys.platform == "darwin":
            r = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if r.returncode == 0 and r.stdout.strip().isdigit():
                return int(r.stdout.strip()) // (1024 * 1024)
        else:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int((pages * page_size) // (1024 * 1024))
    except Exception:
        pass
    return 0


def parse_llama_version(text: str) -> int | None:
    m = _BUILD_RE.search(text)
    return int(m.group(1)) if m else None


def parse_llama_devices(text: str) -> tuple[EmbedDevice, ...]:
    devices: list[EmbedDevice] = []
    for line in text.splitlines():
        m = _DEVICE_LINE_RE.match(line)
        if not m:
            continue
        prefix, idx, name, total_s, free_s = m.groups()
        backend = _BACKEND_MAP.get(prefix.lower())
        if backend is None:
            continue
        total = int(total_s) if total_s else 0
        free = int(free_s) if free_s else total
        devices.append(
            EmbedDevice(
                id=f"{prefix}{idx}",
                backend=backend,
                name=name.strip(),
                total_mib=total,
                free_mib=free,
            )
        )
    return tuple(devices)


def _probe_llama(llama_bin: str) -> tuple[int | None, tuple[EmbedDevice, ...], list[str]]:
    warnings: list[str] = []
    build: int | None = None
    devices: tuple[EmbedDevice, ...] = ()
    kwargs = child_popen_kwargs()
    try:
        rv = subprocess.run(
            [llama_bin, "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            **kwargs,
        )
        build = parse_llama_version((rv.stdout or "") + "\n" + (rv.stderr or ""))
        if build is not None and build < MIN_LLAMA_BUILD:
            warnings.append(
                f"llama-server build {build} is older than minimum {MIN_LLAMA_BUILD} for EmbeddingGemma 2"
            )
    except Exception as e:
        warnings.append(f"llama-server --version failed: {e}")

    try:
        rd = subprocess.run(
            [llama_bin, "--list-devices"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            **kwargs,
        )
        devices = parse_llama_devices((rd.stdout or "") + "\n" + (rd.stderr or ""))
    except Exception as e:
        warnings.append(f"llama-server --list-devices failed: {e}")
    return build, devices, warnings


def _probe_ort() -> tuple[tuple[str, ...], list[str]]:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError:
        return (
            (),
            [
                "onnxruntime is not installed; install an extra: "
                "uv sync --extra cuda | --extra directml | --extra cpu"
            ],
        )
    try:
        return tuple(ort.get_available_providers()), []
    except Exception as e:
        return (), [f"onnxruntime provider probe failed: {e}"]


def probe_hardware(
    llama_bin: str | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    bin_dir: Path | None = None,
) -> HardwareCaps:
    """Probe CPU, RAM, llama-server devices/version, ONNX Runtime EPs, and ffmpeg/ffprobe."""
    warnings: list[str] = []
    resolved_llama = find_llama_server(llama_bin, bin_dir)
    resolved_ffmpeg, auto_ffprobe = find_ffmpeg(ffmpeg_bin, bin_dir)
    resolved_ffprobe = _resolve_configured_bin(ffprobe_bin) if ffprobe_bin else auto_ffprobe

    llama_build: int | None = None
    embed_devices: tuple[EmbedDevice, ...] = ()
    if resolved_llama:
        llama_build, embed_devices, llama_warns = _probe_llama(resolved_llama)
        warnings.extend(llama_warns)
    else:
        warnings.append("llama-server not found on PATH; semantic search and embedding indexing unavailable")

    if not resolved_ffmpeg:
        warnings.append("ffmpeg not found; video and GIF indexing unavailable")

    ort_providers, ort_warns = _probe_ort()
    warnings.extend(ort_warns)

    return HardwareCaps(
        os=sys.platform,
        arch=platform.machine().lower(),
        cpu_cores=os.cpu_count() or 4,
        ram_mib=_detect_ram_mib(),
        llama_bin=resolved_llama,
        llama_build=llama_build,
        embed_devices=embed_devices,
        ort_providers=ort_providers,
        ffmpeg_bin=resolved_ffmpeg,
        ffprobe_bin=resolved_ffprobe,
        warnings=tuple(warnings),
    )


def _parse_device_spec(spec: str | None) -> tuple[str, int | None]:
    raw = (spec or "auto").strip().lower()
    if not raw:
        return "auto", None
    if ":" in raw:
        name, idx_s = raw.split(":", 1)
        try:
            idx = int(idx_s)
        except ValueError as e:
            raise ValueError(f"invalid device index in {spec!r}") from e
        if idx < 0:
            raise ValueError(f"negative device index in {spec!r}")
        return name.strip(), idx
    return raw, None


def _pick_embed_device(
    caps: HardwareCaps,
    backend: str,
    idx: int | None,
) -> EmbedDevice | None:
    matching = [d for d in caps.embed_devices if d.backend == backend]
    if not matching:
        return None
    if idx is not None:
        return matching[idx] if idx < len(matching) else None
    return max(matching, key=lambda d: (d.free_mib, d.total_mib))


def _ocr_auto_chain(os_name: str) -> tuple[str, ...]:
    if os_name == "win32":
        return ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
    if os_name == "darwin":
        # PP-OCRv6 has fully dynamic shapes; CPU Accelerate/NEON is the deterministic default.
        return ("CPUExecutionProvider",)
    return (
        "CUDAExecutionProvider",
        "MIGraphXExecutionProvider",
        "ROCMExecutionProvider",
        "CPUExecutionProvider",
    )


def _effective_vram_mib(caps: HardwareCaps, dev: EmbedDevice | None, backend: str) -> int:
    if backend == "cpu":
        return 0
    if backend == "metal":
        if dev is not None and dev.free_mib > 0:
            return dev.free_mib
        return caps.ram_mib // 2 if caps.ram_mib > 0 else 8192
    if dev is None:
        return 0
    return dev.free_mib if dev.free_mib > 0 else dev.total_mib


def resolve_plan(
    caps: HardwareCaps,
    device: str = "auto",
    embed_device: str = "auto",
    ocr_device: str = "auto",
    multimodal: bool = True,
) -> ComputePlan:
    """Resolve concrete llama-server and ONNX Runtime execution parameters and batch budgets."""
    warnings: list[str] = []
    uni_name, uni_idx = _parse_device_spec(device)
    emb_override_name, emb_override_idx = _parse_device_spec(embed_device)
    ocr_override_name, ocr_override_idx = _parse_device_spec(ocr_device)

    emb_explicit = emb_override_name != "auto"
    ocr_explicit = ocr_override_name != "auto"
    emb_req_name, emb_req_idx = (
        (emb_override_name, emb_override_idx) if emb_explicit else (uni_name, uni_idx)
    )
    ocr_req_name, ocr_req_idx = (
        (ocr_override_name, ocr_override_idx) if ocr_explicit else (uni_name, uni_idx)
    )

    embed_strict = emb_req_name not in ("auto", "gpu", "cpu", "dml", "directml", "migraphx", "coreml")
    ocr_strict = ocr_req_name not in ("auto", "gpu", "cpu", "vulkan", "metal", "sycl")

    # 1. Resolve embedding backend (llama-server).
    # Unified "dml" or "migraphx" or "coreml" targets OCR only; let embedder pick best GPU.
    embed_auto_fallback = emb_req_name in ("auto", "gpu", "dml", "directml", "migraphx", "coreml")
    chosen_dev: EmbedDevice | None = None
    embed_backend = "cpu"
    min_vram = 1200 if multimodal else 500

    if emb_req_name == "cpu":
        embed_backend = "cpu"
    elif embed_auto_fallback:
        for cand_backend in _EMBED_AUTO_ORDER:
            dev = _pick_embed_device(caps, cand_backend, None)
            if dev is None:
                continue
            avail = _effective_vram_mib(caps, dev, cand_backend)
            if avail > 0 and avail < min_vram:
                warnings.append(
                    f"skipping {dev.id} ({avail} MiB free < {min_vram} MiB required); trying fallback"
                )
                continue
            chosen_dev = dev
            embed_backend = cand_backend
            break
        if chosen_dev is None and emb_req_name == "gpu":
            warnings.append("no suitable GPU device reported by llama-server; using CPU")
    else:
        mapped = _BACKEND_MAP.get(emb_req_name)
        if mapped is None:
            raise ValueError(f"unsupported compute device: {device!r}")
        chosen_dev = _pick_embed_device(caps, mapped, emb_req_idx)
        if chosen_dev is not None:
            embed_backend = mapped
        else:
            embed_backend = mapped
            warnings.append(
                f"requested embed device {emb_req_name} not listed by llama-server --list-devices"
            )

    # 2. Resolve OCR execution provider (ONNX Runtime).
    ocr_provider = "CPUExecutionProvider"
    ocr_device_id = ocr_req_idx if ocr_req_idx is not None else 0
    avail_eps = set(caps.ort_providers)

    if ocr_req_name == "cpu":
        ocr_provider = "CPUExecutionProvider"
    elif ocr_req_name in ("auto", "gpu", "vulkan", "metal", "sycl"):
        for ep in _ocr_auto_chain(caps.os):
            if ep in avail_eps:
                ocr_provider = ep
                break
    elif ocr_req_name == "rocm":
        for ep in ("MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"):
            if ep in avail_eps:
                ocr_provider = ep
                break
    else:
        target_ep = _OCR_NAME_TO_EP.get(ocr_req_name)
        if target_ep is None:
            raise ValueError(f"unsupported OCR device: {ocr_req_name!r}")
        ocr_provider = target_ep
        if avail_eps and target_ep not in avail_eps:
            warnings.append(f"requested OCR provider {target_ep} not in available providers {list(caps.ort_providers)}")

    # 3. Compute VRAM/unified-memory tier and batch/thread budgets.
    avail_mib = _effective_vram_mib(caps, chosen_dev, embed_backend)
    cores = max(1, caps.cpu_cores)
    ffmpeg_threads = max(1, cores // 4)

    if embed_backend == "cpu":
        text_batch, frame_batch, full_batch, rec_batch, prefetch = 8, 2, 1, 6, 2
    elif embed_backend == "metal":
        if caps.ram_mib > 0 and caps.ram_mib <= 10_240:
            text_batch, frame_batch, full_batch, rec_batch, prefetch = 8, 2, 1, 4, 2
        elif caps.ram_mib > 0 and caps.ram_mib <= 18_432:
            text_batch, frame_batch, full_batch, rec_batch, prefetch = 16, 4, 2, 8, 3
        else:
            text_batch, frame_batch, full_batch, rec_batch, prefetch = 16, 8, 3, 16, 4
    elif avail_mib > 0 and avail_mib < 2000:
        text_batch, frame_batch, full_batch, rec_batch, prefetch = 8, 2, 1, 6, 2
    elif avail_mib > 0 and avail_mib < 4000:
        text_batch, frame_batch, full_batch, rec_batch, prefetch = 8, 2, 1, 4, 2
        # Avoid OOM contention between ORT GPU arena and multimodal llama-server on <= 4 GiB dGPUs.
        if (
            multimodal
            and not ocr_explicit
            and uni_name in ("auto", "gpu")
            and ocr_provider != "CPUExecutionProvider"
        ):
            warnings.append(
                f"low VRAM ({avail_mib} MiB free): placing OCR on CPU to reserve VRAM for llama-server"
            )
            ocr_provider = "CPUExecutionProvider"
    elif avail_mib > 0 and avail_mib < 8000:
        text_batch, frame_batch, full_batch, rec_batch, prefetch = 16, 4, 2, 8, 3
    else:
        text_batch, frame_batch, full_batch, rec_batch, prefetch = 16, 8, 3, 16, 4

    if ocr_provider == "CPUExecutionProvider":
        rec_batch = min(rec_batch, 6)
        ocr_threads = max(1, min(6, cores // 2))
    else:
        ocr_threads = 1

    if embed_backend == "cuda":
        embed_fa = "on"
    elif embed_backend == "cpu":
        embed_fa = "off"
    else:
        embed_fa = "auto"

    embed_ngl = 0 if embed_backend == "cpu" else 99
    embed_mmproj_offload = embed_backend != "cpu"
    embed_threads = max(1, cores - 1) if embed_backend == "cpu" else max(1, min(4, cores // 2))
    embed_device_id = (
        chosen_dev.id
        if chosen_dev is not None
        else (
            f"{_BACKEND_CANON_PREFIX.get(embed_backend, embed_backend.upper())}{emb_req_idx or 0}"
            if embed_backend != "cpu"
            else None
        )
    )

    return ComputePlan(
        embed_backend=embed_backend,
        embed_device_id=embed_device_id,
        embed_ngl=embed_ngl,
        embed_fa=embed_fa,
        embed_mmproj_offload=embed_mmproj_offload,
        embed_threads=embed_threads,
        ocr_provider=ocr_provider,
        ocr_device_id=ocr_device_id,
        ocr_threads=ocr_threads,
        text_batch=text_batch,
        image_batch_frame=frame_batch,
        image_batch_full=full_batch,
        rec_batch_num=rec_batch,
        prefetch=prefetch,
        ffmpeg_threads=ffmpeg_threads,
        embed_strict=embed_strict,
        ocr_strict=ocr_strict,
        warnings=tuple(warnings),
    )


def cpu_fallback_plan(plan: ComputePlan, reason: str) -> ComputePlan:
    """Return a CPU-only embedder copy of `plan` with `reason` appended to warnings."""
    return replace(
        plan,
        embed_backend="cpu",
        embed_device_id=None,
        embed_ngl=0,
        embed_fa="off",
        embed_mmproj_offload=False,
        text_batch=min(plan.text_batch, 8),
        image_batch_frame=min(plan.image_batch_frame, 2),
        image_batch_full=1,
        prefetch=min(plan.prefetch, 2),
        warnings=(*plan.warnings, reason),
    )


def query_embedder_policy(caps: HardwareCaps, plan: ComputePlan) -> str:
    """Choose whether managed query llama-server coexists on GPU, unloads during index, or runs on CPU."""
    if plan.embed_backend == "cpu":
        return "cpu_only"
    if plan.embed_backend == "metal":
        if caps.ram_mib > 0 and caps.ram_mib <= 10_240:
            return "cpu_only"
        return "gpu_coexist"
    dev = next((d for d in caps.embed_devices if d.id == plan.embed_device_id), None)
    vram_mib = _effective_vram_mib(caps, dev, plan.embed_backend)
    if vram_mib > 0 and vram_mib < 4000:
        return "cpu_only"
    if vram_mib > 0 and vram_mib < 6000:
        return "gpu_unload_during_index"
    return "gpu_coexist"


def compute_status_dict(
    caps: HardwareCaps,
    plan: ComputePlan,
    requested: dict[str, Any],
) -> dict[str, Any]:
    """Build the canonical `/v1/status` `daemon.compute` payload."""
    merged_warnings = list(dict.fromkeys([*caps.warnings, *plan.warnings]))
    return {
        "requested": dict(requested),
        "active_embed": {
            "backend": plan.embed_backend,
            "device_id": plan.embed_device_id,
            "ngl": plan.embed_ngl,
            "flash_attn": plan.embed_fa,
            "mmproj_offload": plan.embed_mmproj_offload,
        },
        "active_ocr": {
            "provider": plan.ocr_provider,
            "device_id": plan.ocr_device_id,
            "rec_batch_num": plan.rec_batch_num,
        },
        "available_embed_devices": [
            {
                "id": d.id,
                "backend": d.backend,
                "name": d.name,
                "total_mib": d.total_mib,
                "free_mib": d.free_mib,
            }
            for d in caps.embed_devices
        ],
        "available_ocr_providers": list(caps.ort_providers),
        "query_embedder_policy": query_embedder_policy(caps, plan),
        "binaries": {
            "llama_server": caps.llama_bin,
            "llama_build": caps.llama_build,
            "ffmpeg": caps.ffmpeg_bin,
            "ffprobe": caps.ffprobe_bin,
        },
        "warnings": merged_warnings,
    }


def _make_canary_bmp() -> bytes:
    """Build a deterministic 144x144 RGB BMP test pattern for vision projector canary checks."""
    import numpy as np
    from PIL import Image

    arr = np.zeros((144, 144, 3), dtype=np.uint8)
    y, x = np.ogrid[:144, :144]
    arr[:, :, 0] = (x * 255 // 143).astype(np.uint8)
    arr[:, :, 1] = (y * 255 // 143).astype(np.uint8)
    arr[24:96, 32:112, 2] = 220
    arr[48:72, 48:96, 0] = 30
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="BMP")
    return buf.getvalue()


def run_embedding_canary(
    client: Any,
    multimodal: bool = True,
    ref_vectors: dict[str, Any] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Run a deterministic 3-input embedding health and parity check against `client`."""
    import numpy as np

    en_prompt = "title: canary | text: A cat sitting on a wooden desk next to a coffee mug."
    cs_prompt = "title: ukazka | text: Příliš žluťoučký kůň úpěl ďábelské ódy."
    details: dict[str, Any] = {"multimodal": multimodal}

    try:
        text_vecs = client.embed_texts([en_prompt, cs_prompt])
        en_vec = np.asarray(text_vecs[0], dtype=np.float32)
        cs_vec = np.asarray(text_vecs[1], dtype=np.float32)
    except Exception as e:
        return False, {**details, "error": f"text canary failed: {e}"}

    for label, vec in (("text_en", en_vec), ("text_cs", cs_vec)):
        if vec.shape != (EMBED_DIM,) or not np.isfinite(vec).all():
            return False, {**details, "error": f"{label} invalid shape/finite"}
        norm = float(np.linalg.norm(vec))
        details[f"{label}_norm"] = round(norm, 6)
        if not (0.98 <= norm <= 1.02):
            return False, {**details, "error": f"{label} non-unit norm {norm}"}

    cross_cos = float(np.dot(en_vec, cs_vec))
    details["text_en_cs_cos"] = round(cross_cos, 6)
    if cross_cos >= 0.9995:
        return False, {**details, "error": f"degenerate identical text embeddings (cos={cross_cos:.6f})"}

    if ref_vectors:
        for key, vec in (("text_en", en_vec), ("text_cs", cs_vec)):
            if key in ref_vectors:
                ref = np.asarray(ref_vectors[key], dtype=np.float32)
                cos = float(np.dot(vec, ref))
                details[f"{key}_ref_cos"] = round(cos, 6)
                if cos < CANARY_HARD_FAIL_COS:
                    return False, {**details, "error": f"{key} parity drift (cos={cos:.4f} < {CANARY_HARD_FAIL_COS})"}

    if multimodal:
        try:
            bmp = _make_canary_bmp()
            img_vec = np.asarray(client.embed_images([bmp], batch_size=1)[0], dtype=np.float32)
        except Exception as e:
            return False, {**details, "error": f"image canary failed: {e}"}
        if img_vec.shape != (EMBED_DIM,) or not np.isfinite(img_vec).all():
            return False, {**details, "error": "image invalid shape/finite"}
        inorm = float(np.linalg.norm(img_vec))
        details["image_norm"] = round(inorm, 6)
        if not (0.98 <= inorm <= 1.02):
            return False, {**details, "error": f"image non-unit norm {inorm}"}
        if ref_vectors and "image" in ref_vectors:
            ref = np.asarray(ref_vectors["image"], dtype=np.float32)
            icos = float(np.dot(img_vec, ref))
            details["image_ref_cos"] = round(icos, 6)
            if icos < CANARY_HARD_FAIL_COS:
                return False, {**details, "error": f"image parity drift (cos={icos:.4f} < {CANARY_HARD_FAIL_COS})"}

    return True, details


def run_doctor(cfg: Config, smoke: bool = True) -> tuple[int, str]:
    """Run environment, hardware, binary, model, and optional smoke checks; return (exit_code, report)."""
    caps = probe_hardware(
        llama_bin=cfg.llama_server,
        ffmpeg_bin=cfg.ffmpeg_path,
        ffprobe_bin=cfg.ffprobe_path,
        bin_dir=cfg.bin_dir,
    )
    plan = resolve_plan(
        caps,
        device=cfg.compute.device,
        embed_device=cfg.compute.embed_device,
        ocr_device=cfg.compute.ocr_device,
        multimodal=True,
    )
    policy = query_embedder_policy(caps, plan)

    issues: list[str] = []
    lines = [
        f"OS / Arch:       {caps.os} / {caps.arch} ({caps.cpu_cores} cores, {caps.ram_mib} MiB RAM)",
        f"llama-server:    {caps.llama_bin or 'MISSING'} (build={caps.llama_build or 'unknown'})",
        f"ffmpeg / probe:  {caps.ffmpeg_bin or 'MISSING'} / {caps.ffprobe_bin or 'missing (ffmpeg fallback)'}",
        f"Embed devices:   {', '.join(f'{d.id} ({d.name}, {d.free_mib}/{d.total_mib} MiB)' for d in caps.embed_devices) or 'none (CPU only)'}",
        f"ORT providers:   {', '.join(caps.ort_providers) or 'onnxruntime NOT installed'}",
        f"Compute plan:    embed={plan.embed_backend} ({plan.embed_device_id or 'cpu'}, ngl={plan.embed_ngl}, fa={plan.embed_fa}), "
        f"ocr={plan.ocr_provider} (batch={plan.rec_batch_num}), query_policy={policy}",
        f"Text model:      {cfg.text_model} ({'OK' if cfg.text_model.is_file() else 'MISSING'})",
        f"MMProj model:    {cfg.mmproj_model} ({'OK' if cfg.mmproj_model.is_file() else 'MISSING'})",
        f"OCR models dir:  {cfg.ocr_models_dir}",
    ]

    if not caps.llama_bin:
        issues.append("llama-server binary not found")
    if not caps.ort_providers:
        issues.append("onnxruntime is not installed (run uv sync --extra cuda|directml|cpu)")
    if not cfg.text_model.is_file():
        issues.append(f"missing text model: {cfg.text_model}")
    if not cfg.mmproj_model.is_file():
        issues.append(f"missing multimodal projector: {cfg.mmproj_model}")
    if not caps.ffmpeg_bin:
        issues.append("ffmpeg not found (video/GIF indexing disabled)")

    if smoke and caps.ort_providers and cfg.ocr_models_dir.is_dir():
        has_ocr = any(cfg.ocr_models_dir.glob("*.onnx"))
        if has_ocr:
            try:
                from PIL import Image

                from mediadig.ocr import Ocr

                ocr = Ocr(cfg.ocr_models_dir, plan=plan, cache_dir=cfg.cache_dir)
                ocr.text(Image.new("RGB", (64, 64), (255, 255, 255)))
                lines.append(f"OCR smoke:       OK ({ocr.active_provider})")
                if ocr.fallback_warning:
                    lines.append(f"OCR notice:      {ocr.fallback_warning}")
            except Exception as e:
                lines.append(f"OCR smoke:       FAILED ({e})")
                issues.append(f"OCR smoke failed: {e}")

    for w in dict.fromkeys([*caps.warnings, *plan.warnings]):
        lines.append(f"Warning:         {w}")

    if issues:
        lines.append(f"Doctor status:   FAIL ({len(issues)} issue(s))")
        return 1, "\n".join(lines)
    lines.append("Doctor status:   OK")
    return 0, "\n".join(lines)

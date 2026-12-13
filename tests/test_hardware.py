"""Tests for hardware probing, compute planning, VRAM tiers, parity canary, and doctor."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mediadig import hardware


def _make_caps(
    *,
    os_name: str = "linux",
    arch: str = "x86_64",
    cpu_cores: int = 16,
    ram_mib: int = 32768,
    devices: tuple[hardware.EmbedDevice, ...] = (),
    ort_providers: tuple[str, ...] = ("CPUExecutionProvider",),
    llama_bin: str | None = "/usr/bin/llama-server",
    llama_build: int | None = 12977,
    ffmpeg_bin: str | None = "/usr/bin/ffmpeg",
    ffprobe_bin: str | None = "/usr/bin/ffprobe",
) -> hardware.HardwareCaps:
    return hardware.HardwareCaps(
        os=os_name,
        arch=arch,
        cpu_cores=cpu_cores,
        ram_mib=ram_mib,
        llama_bin=llama_bin,
        llama_build=llama_build,
        embed_devices=devices,
        ort_providers=ort_providers,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )


def test_parse_llama_version_and_devices() -> None:
    assert hardware.parse_llama_version("version: 1.1.1 (build 12977, commit 1579b02)") == 12977
    assert hardware.parse_llama_version("llama-server b11454 (abc)") == 11454
    assert hardware.parse_llama_version("no version here") is None

    sample = (
        "Available devices:\n"
        "  CUDA0: NVIDIA GeForce RTX 3090 (24136 MiB, 21830 MiB free)\n"
        "  ROCm0: AMD Radeon RX 7900 XTX (24560 MiB, 23000 MiB free)\n"
        "  Vulkan0: AMD Radeon Graphics (512 MiB, 400 MiB free)\n"
        "  Vulkan1: AMD Radeon RX 7800 XT (16384 MiB, 15200 MiB free)\n"
        "  MTL0: Apple M3 Pro (18432 MiB)\n"
        "  CPU: Intel Core\n"
    )
    devs = hardware.parse_llama_devices(sample)
    assert [(d.id, d.backend, d.total_mib, d.free_mib) for d in devs] == [
        ("CUDA0", "cuda", 24136, 21830),
        ("ROCm0", "rocm", 24560, 23000),
        ("Vulkan0", "vulkan", 512, 400),
        ("Vulkan1", "vulkan", 16384, 15200),
        ("MTL0", "metal", 18432, 18432),
    ]


def test_resolve_plan_across_all_six_os_hardware_targets() -> None:
    # 1. Linux / NVIDIA CUDA (24 GiB)
    caps = _make_caps(
        os_name="linux",
        devices=(hardware.EmbedDevice("CUDA0", "cuda", "RTX 3090", 24136, 21830),),
        ort_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    plan = hardware.resolve_plan(caps)
    assert plan.embed_backend == "cuda"
    assert plan.embed_device_id == "CUDA0"
    assert plan.embed_fa == "on"
    assert plan.ocr_provider == "CUDAExecutionProvider"
    assert (plan.text_batch, plan.image_batch_frame, plan.image_batch_full, plan.rec_batch_num) == (16, 8, 3, 16)
    assert hardware.query_embedder_policy(caps, plan) == "gpu_coexist"

    # 2. Linux / AMD (Vulkan + CPU OCR, or MIGraphX when installed)
    caps_amd_linux = _make_caps(
        os_name="linux",
        devices=(
            hardware.EmbedDevice("Vulkan0", "vulkan", "iGPU", 512, 400),
            hardware.EmbedDevice("Vulkan1", "vulkan", "RX 7800 XT", 16384, 15000),
        ),
        ort_providers=("MIGraphXExecutionProvider", "CPUExecutionProvider"),
    )
    plan_amd = hardware.resolve_plan(caps_amd_linux)
    assert plan_amd.embed_backend == "vulkan"
    assert plan_amd.embed_device_id == "Vulkan1"
    assert plan_amd.embed_fa == "auto"
    assert plan_amd.ocr_provider == "MIGraphXExecutionProvider"

    # 3. Windows / AMD (Vulkan embeddings + DirectML OCR)
    caps_win_amd = _make_caps(
        os_name="win32",
        devices=(hardware.EmbedDevice("Vulkan0", "vulkan", "RX 6700 XT", 12288, 11000),),
        ort_providers=("DmlExecutionProvider", "CPUExecutionProvider"),
    )
    plan_win_amd = hardware.resolve_plan(caps_win_amd)
    assert plan_win_amd.embed_backend == "vulkan"
    assert plan_win_amd.ocr_provider == "DmlExecutionProvider"
    assert plan_win_amd.embed_strict is False
    assert plan_win_amd.ocr_strict is False
    assert plan_win_amd.strict is False

    # Unified device="dml" routes OCR to DML while embedder still uses best GPU (Vulkan).
    plan_dml = hardware.resolve_plan(caps_win_amd, device="dml")
    assert plan_dml.ocr_provider == "DmlExecutionProvider"
    assert plan_dml.embed_backend == "vulkan"
    assert plan_dml.embed_strict is False
    assert plan_dml.ocr_strict is True
    assert plan_dml.strict is True

    # 4. Low-VRAM 3 GiB discrete GPU reserves VRAM for llama-server and puts OCR on CPU.
    caps_low_vram = _make_caps(
        os_name="win32",
        devices=(hardware.EmbedDevice("CUDA0", "cuda", "GTX 1650", 4096, 3200),),
        ort_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    plan_low = hardware.resolve_plan(caps_low_vram, multimodal=True)
    assert plan_low.embed_backend == "cuda"
    assert plan_low.ocr_provider == "CPUExecutionProvider"
    assert (plan_low.text_batch, plan_low.image_batch_frame, plan_low.image_batch_full) == (8, 2, 1)
    assert hardware.query_embedder_policy(caps_low_vram, plan_low) == "cpu_only"

    # 5. Mid-VRAM 5 GiB discrete GPU uses gpu_unload_during_index policy.
    caps_mid = _make_caps(
        os_name="linux",
        devices=(hardware.EmbedDevice("CUDA0", "cuda", "RTX 3060 6GB", 6144, 5200),),
        ort_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    plan_mid = hardware.resolve_plan(caps_mid)
    assert (plan_mid.image_batch_frame, plan_mid.image_batch_full, plan_mid.rec_batch_num) == (4, 2, 8)
    assert hardware.query_embedder_policy(caps_mid, plan_mid) == "gpu_unload_during_index"

    # 6. macOS Apple Silicon (8 GiB vs 16 GiB): Metal embeddings, CPU OCR default, opt-in CoreML.
    caps_mac8 = _make_caps(
        os_name="darwin",
        arch="arm64",
        cpu_cores=8,
        ram_mib=8192,
        devices=(hardware.EmbedDevice("MTL0", "metal", "Apple M2", 8192, 5400),),
        ort_providers=("CoreMLExecutionProvider", "CPUExecutionProvider"),
    )
    plan_mac8 = hardware.resolve_plan(caps_mac8)
    assert plan_mac8.embed_backend == "metal"
    assert plan_mac8.ocr_provider == "CPUExecutionProvider"
    assert (plan_mac8.image_batch_frame, plan_mac8.image_batch_full) == (2, 1)
    assert hardware.query_embedder_policy(caps_mac8, plan_mac8) == "cpu_only"

    plan_mac_coreml = hardware.resolve_plan(caps_mac8, ocr_device="coreml")
    assert plan_mac_coreml.ocr_provider == "CoreMLExecutionProvider"
    assert plan_mac_coreml.embed_strict is False
    assert plan_mac_coreml.ocr_strict is True
    assert plan_mac_coreml.strict is True

    caps_mac16 = _make_caps(
        os_name="darwin",
        arch="arm64",
        cpu_cores=10,
        ram_mib=16384,
        devices=(hardware.EmbedDevice("MTL0", "metal", "Apple M3 Pro", 16384, 12000),),
        ort_providers=("CoreMLExecutionProvider", "CPUExecutionProvider"),
    )
    plan_mac16 = hardware.resolve_plan(caps_mac16)
    assert hardware.query_embedder_policy(caps_mac16, plan_mac16) == "gpu_coexist"

    # 7. CPU-only fallback.
    caps_cpu = _make_caps(os_name="win32", devices=(), ort_providers=("CPUExecutionProvider",))
    plan_cpu = hardware.resolve_plan(caps_cpu)
    assert plan_cpu.embed_backend == "cpu"
    assert plan_cpu.embed_ngl == 0
    assert plan_cpu.embed_fa == "off"
    assert plan_cpu.ocr_provider == "CPUExecutionProvider"
    assert hardware.query_embedder_policy(caps_cpu, plan_cpu) == "cpu_only"

    with pytest.raises(ValueError):
        hardware.resolve_plan(caps_cpu, device="tpu_fantasy")


def test_independent_embed_and_ocr_strict_flags() -> None:
    caps_win = _make_caps(
        os_name="win32",
        devices=(
            hardware.EmbedDevice("CUDA0", "cuda", "RTX 4070", 12288, 11000),
            hardware.EmbedDevice("Vulkan0", "vulkan", "RTX 4070", 12288, 11000),
        ),
        ort_providers=("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"),
    )

    # Pinning OCR to CPU must not disable embedder auto-fallback.
    p_ocr_cpu = hardware.resolve_plan(caps_win, embed_device="auto", ocr_device="cpu")
    assert p_ocr_cpu.embed_backend == "cuda"
    assert p_ocr_cpu.ocr_provider == "CPUExecutionProvider"
    assert p_ocr_cpu.embed_strict is False
    assert p_ocr_cpu.ocr_strict is False

    # Pinning OCR to a strict EP must not make embedder strict when embed_device="auto".
    p_ocr_dml = hardware.resolve_plan(caps_win, embed_device="auto", ocr_device="dml")
    assert p_ocr_dml.ocr_provider == "DmlExecutionProvider"
    assert p_ocr_dml.embed_strict is False
    assert p_ocr_dml.ocr_strict is True
    assert p_ocr_dml.strict is True

    # Pinning embedder to Vulkan or CUDA must not make OCR strict when ocr_device="auto".
    p_emb_vk = hardware.resolve_plan(caps_win, embed_device="vulkan", ocr_device="auto")
    assert p_emb_vk.embed_backend == "vulkan"
    assert p_emb_vk.embed_strict is True
    assert p_emb_vk.ocr_strict is False
    assert p_emb_vk.strict is True

    p_uni_vk = hardware.resolve_plan(caps_win, device="vulkan")
    assert p_uni_vk.embed_backend == "vulkan"
    assert p_uni_vk.embed_strict is True
    assert p_uni_vk.ocr_strict is False

    # Unified device="cuda" pins both; overriding ocr_device="cpu" relaxes OCR only.
    p_uni_cuda = hardware.resolve_plan(caps_win, device="cuda")
    assert p_uni_cuda.embed_strict is True
    assert p_uni_cuda.ocr_strict is True

    p_cuda_ocr_cpu = hardware.resolve_plan(caps_win, device="cuda", ocr_device="cpu")
    assert p_cuda_ocr_cpu.embed_backend == "cuda"
    assert p_cuda_ocr_cpu.ocr_provider == "CPUExecutionProvider"
    assert p_cuda_ocr_cpu.embed_strict is True
    assert p_cuda_ocr_cpu.ocr_strict is False


def test_compute_status_dict_schema() -> None:
    caps = _make_caps(
        devices=(hardware.EmbedDevice("CUDA0", "cuda", "RTX 3090", 24136, 21830),),
        ort_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    plan = hardware.resolve_plan(caps)
    st = hardware.compute_status_dict(caps, plan, {"device": "auto", "embed_device": "auto", "ocr_device": "auto"})
    assert st["requested"]["device"] == "auto"
    assert st["active_embed"]["backend"] == "cuda"
    assert st["active_ocr"]["provider"] == "CUDAExecutionProvider"
    assert len(st["available_embed_devices"]) == 1
    assert "CUDAExecutionProvider" in st["available_ocr_providers"]
    assert st["query_embedder_policy"] == "gpu_coexist"


def test_embedding_canary_pass_and_failures() -> None:
    rng = np.random.default_rng(42)
    v_en = rng.standard_normal(hardware.EMBED_DIM).astype(np.float32)
    v_en /= np.linalg.norm(v_en)
    v_cs = rng.standard_normal(hardware.EMBED_DIM).astype(np.float32)
    v_cs /= np.linalg.norm(v_cs)
    v_img = rng.standard_normal(hardware.EMBED_DIM).astype(np.float32)
    v_img /= np.linalg.norm(v_img)

    class GoodClient:
        def embed_texts(self, texts: list[str]) -> np.ndarray:
            assert len(texts) == 2
            return np.stack([v_en, v_cs])

        def embed_images(self, imgs: list[bytes], batch_size: int = 1) -> list[np.ndarray]:
            assert imgs[0][:2] == b"BM"
            return [v_img]

    ok, info = hardware.run_embedding_canary(
        GoodClient(),
        multimodal=True,
        ref_vectors={"text_en": v_en, "text_cs": v_cs, "image": v_img},
    )
    assert ok is True
    assert info["image_ref_cos"] > 0.999

    # Drift below 0.98 fails canary.
    bad_ref = -v_img
    ok_drift, info_drift = hardware.run_embedding_canary(
        GoodClient(), multimodal=True, ref_vectors={"image": bad_ref}
    )
    assert ok_drift is False
    assert "parity drift" in info_drift["error"]

    # Degenerate identical embeddings fail canary.
    class ConstantClient:
        def embed_texts(self, texts: list[str]) -> np.ndarray:
            return np.stack([v_en, v_en])

    ok_deg, info_deg = hardware.run_embedding_canary(ConstantClient(), multimodal=False)
    assert ok_deg is False
    assert "degenerate" in info_deg["error"]


def test_find_binaries_and_run_doctor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_llama = bin_dir / ("llama-server.exe" if hardware.os.name == "nt" else "llama-server")
    fake_llama.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_ffmpeg = bin_dir / ("ffmpeg.exe" if hardware.os.name == "nt" else "ffmpeg")
    fake_ffmpeg.write_text("#!/bin/sh\n", encoding="utf-8")

    assert hardware.find_llama_server(None, bin_dir) == str(fake_llama)
    ff, _ = hardware.find_ffmpeg(None, bin_dir)
    assert ff == str(fake_ffmpeg)

    # Doctor reports missing models cleanly (uses only #16 Config contract attributes).
    monkeypatch.setattr(
        hardware,
        "probe_hardware",
        lambda **kw: _make_caps(ort_providers=("CPUExecutionProvider",)),
    )
    cfg = SimpleNamespace(
        llama_server=None,
        ffmpeg_path=None,
        ffprobe_path=None,
        bin_dir=bin_dir,
        compute=SimpleNamespace(device="auto", embed_device="auto", ocr_device="auto"),
        text_model=tmp_path / "missing-text.gguf",
        mmproj_model=tmp_path / "missing-mmproj.gguf",
        ocr_models_dir=tmp_path / "ocr",
        cache_dir=tmp_path / "cache",
    )
    rc, report = hardware.run_doctor(cfg, smoke=False)  # type: ignore[arg-type]
    assert rc == 1
    assert "MISSING" in report
    assert "Doctor status:   FAIL" in report

    cfg.text_model.write_bytes(b"gguf")
    cfg.mmproj_model.write_bytes(b"mmproj")
    rc2, report2 = hardware.run_doctor(cfg, smoke=False)  # type: ignore[arg-type]
    assert rc2 == 0
    assert "Doctor status:   OK" in report2

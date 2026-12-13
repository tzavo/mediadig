"""Tests for multi-EP RapidOCR custom session injection, DirectML options, and CPU fallback."""

from __future__ import annotations

import builtins
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from mediadig import hardware, ocr


def _plan(
    provider: str,
    *,
    embed_strict: bool = False,
    ocr_strict: bool = False,
    rec_batch: int = 16,
    threads: int = 4,
) -> hardware.ComputePlan:
    return hardware.ComputePlan(
        embed_backend="cpu",
        embed_device_id=None,
        embed_ngl=0,
        embed_fa="off",
        embed_mmproj_offload=False,
        embed_threads=4,
        ocr_provider=provider,
        ocr_device_id=0,
        ocr_threads=threads,
        text_batch=8,
        image_batch_frame=2,
        image_batch_full=1,
        rec_batch_num=rec_batch,
        prefetch=2,
        ffmpeg_threads=2,
        embed_strict=embed_strict,
        ocr_strict=ocr_strict,
    )


def test_missing_onnxruntime_raises_actionable_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args, **kwargs):
        if name == "onnxruntime":
            raise ImportError("No module named 'onnxruntime'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    engine = ocr.Ocr(tmp_path, plan=_plan("CPUExecutionProvider"))
    with pytest.raises(ocr.OcrInitError, match=r"uv sync --extra cuda"):
        engine.text(Image.new("RGB", (64, 64), (255, 255, 255)))


def test_session_options_and_provider_configs(tmp_path: Path) -> None:
    import onnxruntime as ort

    so_dml = ocr._build_session_options(ort, "DmlExecutionProvider", threads=4)
    assert so_dml.enable_mem_pattern is False
    assert so_dml.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL

    so_cpu = ocr._build_session_options(ort, "CPUExecutionProvider", threads=3)
    assert so_cpu.intra_op_num_threads == 3
    assert so_cpu.inter_op_num_threads == 1
    assert so_cpu.enable_cpu_mem_arena is True

    dml_provs = ocr._build_provider_list("DmlExecutionProvider", 1, tmp_path)
    assert dml_provs == [("DmlExecutionProvider", {"device_id": 1}), "CPUExecutionProvider"]
    # Must never leak cpu_ep_cfg's arena_extend_strategy into DirectML.
    assert "arena_extend_strategy" not in dml_provs[0][1]

    mgx_provs = ocr._build_provider_list("MIGraphXExecutionProvider", 0, tmp_path)
    assert mgx_provs[0][0] == "MIGraphXExecutionProvider"
    assert mgx_provs[0][1]["migraphx_fp16_enable"] is False
    assert "migraphx-cache" in mgx_provs[0][1]["migraphx_model_cache_dir"]

    cml_provs = ocr._build_provider_list("CoreMLExecutionProvider", 0, tmp_path)
    assert cml_provs[0][0] == "CoreMLExecutionProvider"
    assert cml_provs[0][1]["MLComputeUnits"] == "CPU_AND_GPU"
    assert "coreml-cache" in cml_provs[0][1]["ModelCacheDirectory"]
    assert "/tmp/RapidOCR" not in cml_provs[0][1]["ModelCacheDirectory"]


def test_ocr_auto_fallback_and_strict_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort
    from rapidocr.inference_engine.onnxruntime import main as ort_main

    det_file = tmp_path / "PP-OCRv6_det_medium.onnx"
    rec_file = tmp_path / "PP-OCRv6_rec_medium.onnx"
    det_file.write_bytes(b"det")
    rec_file.write_bytes(b"rec")

    monkeypatch.setattr(
        ocr,
        "_resolve_model_file",
        lambda models_dir, et, ver, task, lang, mt: det_file if task.value == "det" else rec_file,
    )

    real_session_cls = ort.InferenceSession

    class FakeSession(real_session_cls):
        def __init__(self, path: str, sess_options=None, providers=None):
            self._provs = ["CPUExecutionProvider"]
            if providers and isinstance(providers[0], tuple) and providers[0][0] == "DmlExecutionProvider":
                raise RuntimeError("dml driver error")

        def get_providers(self):
            return list(self._provs)

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={"character": "a\nb\nc"})

        def get_inputs(self):
            return [SimpleNamespace(name="x")]

        def get_outputs(self):
            return [SimpleNamespace(name="y")]

    assert ort_main.InferenceSession is real_session_cls
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)

    # Non-strict OCR mode falls back cleanly from broken DML to CPU even when embed_strict=True.
    engine = ocr.Ocr(
        tmp_path,
        plan=_plan("DmlExecutionProvider", embed_strict=True, ocr_strict=False),
        cache_dir=tmp_path,
    )
    assert engine.plan is not None and engine.plan.strict is True
    built = engine._build()
    assert engine.active_provider == "CPUExecutionProvider"
    assert engine.fallback_warning is not None and "falling back to CPU" in engine.fallback_warning
    assert built.text_det is not None and built.text_rec is not None

    # Strict OCR mode raises OcrInitError instead of silently falling back.
    strict_engine = ocr.Ocr(
        tmp_path,
        plan=_plan("DmlExecutionProvider", embed_strict=False, ocr_strict=True),
        cache_dir=tmp_path,
    )
    with pytest.raises(ocr.OcrInitError):
        strict_engine._build()

    # Runtime inference failure on a GPU provider falls back to CPU when ocr_strict=False (even if embed_strict=True).
    rt_engine = ocr.Ocr(
        tmp_path,
        plan=_plan("CUDAExecutionProvider", embed_strict=True, ocr_strict=False),
        cache_dir=tmp_path,
    )
    rt_engine.active_provider = "CUDAExecutionProvider"
    rebuilt_calls = 0

    def fake_build(force_cpu: bool = False):
        nonlocal rebuilt_calls
        rebuilt_calls += 1
        rt_engine.active_provider = "CPUExecutionProvider"
        return lambda arr: SimpleNamespace(txts=["hello"], scores=[0.95])

    rt_engine._engine = lambda arr: (_ for _ in ()).throw(RuntimeError("gpu oom"))
    monkeypatch.setattr(rt_engine, "_build", fake_build)
    assert rt_engine.text(Image.new("RGB", (64, 64), (255, 255, 255))) == "hello"
    assert rebuilt_calls == 1
    assert rt_engine.active_provider == "CPUExecutionProvider"

    # Runtime failure with ocr_strict=True re-raises without falling back.
    rt_strict = ocr.Ocr(
        tmp_path,
        plan=_plan("CUDAExecutionProvider", embed_strict=False, ocr_strict=True),
        cache_dir=tmp_path,
    )
    rt_strict.active_provider = "CUDAExecutionProvider"
    rt_strict._engine = lambda arr: (_ for _ in ()).throw(RuntimeError("gpu oom"))
    with pytest.raises(RuntimeError, match="gpu oom"):
        rt_strict.text(Image.new("RGB", (64, 64), (255, 255, 255)))


def test_real_rapidocr_custom_cpu_session_injection_if_models_present() -> None:
    models_dir = Path.home() / ".local/share/mediadig/ocr-models"
    if not (models_dir / "PP-OCRv6_det_medium.onnx").is_file() or not (models_dir / "PP-OCRv6_rec_medium.onnx").is_file():
        pytest.skip("local PP-OCRv6 models not present")
    engine = ocr.Ocr(models_dir, plan=_plan("CPUExecutionProvider", ocr_strict=True, rec_batch=4, threads=2))
    text = engine.text(Image.new("RGB", (128, 64), (255, 255, 255)))
    assert isinstance(text, str)
    assert engine.active_provider == "CPUExecutionProvider"
    assert engine._engine.text_rec.rec_batch_num == 4

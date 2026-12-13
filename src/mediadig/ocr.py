"""Lazy multi-backend RapidOCR (PP-OCRv6 medium) wrapper with custom ONNX Runtime session injection."""

from __future__ import annotations

import threading
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from mediadig.hardware import ComputePlan, probe_hardware, resolve_plan
from mediadig.sizing import fit_down

MAX_SIDE = 1600
MIN_SCORE = 0.5
REC_BATCH_NUM = 16


class OcrInitError(RuntimeError):
    """The OCR engine could not be built on the required execution provider (fatal)."""


class _Lang(str, Enum):
    # RapidOCR's LangDet/LangRec enums lack PP-OCRv6 multilingual codes; any Enum passes
    # its param check and normalize_lang() routes "cs" to the multi_PP-OCRv6_* models.
    CS = "cs"


class _AttrDict(dict):
    """Dict with attribute access for RapidOCR TextDetector/TextRecognizer custom session configs."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _build_session_options(ort: Any, provider: str, threads: int) -> Any:
    so = ort.SessionOptions()
    so.log_severity_level = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if provider == "DmlExecutionProvider":
        # Mandatory for DirectML stability on dynamic-shape OCR models.
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    elif provider == "CPUExecutionProvider":
        so.enable_cpu_mem_arena = True
        if threads > 0:
            so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    else:
        so.enable_cpu_mem_arena = False
    return so


def _build_provider_list(
    provider: str,
    device_id: int,
    cache_dir: Path | None,
) -> list[Any]:
    if provider == "CUDAExecutionProvider":
        return [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": device_id,
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "arena_extend_strategy": "kSameAsRequested",
                },
            ),
            "CPUExecutionProvider",
        ]
    if provider == "DmlExecutionProvider":
        return [
            ("DmlExecutionProvider", {"device_id": device_id}),
            "CPUExecutionProvider",
        ]
    if provider == "MIGraphXExecutionProvider":
        opts: dict[str, Any] = {
            "device_id": device_id,
            "migraphx_fp16_enable": False,
        }
        if cache_dir is not None:
            mc = cache_dir / "migraphx-cache"
            mc.mkdir(parents=True, exist_ok=True)
            opts["migraphx_model_cache_dir"] = str(mc)
        return [("MIGraphXExecutionProvider", opts), "CPUExecutionProvider"]
    if provider == "ROCMExecutionProvider":
        return [
            ("ROCMExecutionProvider", {"device_id": device_id}),
            "CPUExecutionProvider",
        ]
    if provider == "CoreMLExecutionProvider":
        opts = {
            "ModelFormat": "MLProgram",
            "MLComputeUnits": "CPU_AND_GPU",
            "RequireStaticInputShapes": "0",
        }
        if cache_dir is not None:
            cc = cache_dir / "coreml-cache"
            cc.mkdir(parents=True, exist_ok=True)
            opts["ModelCacheDirectory"] = str(cc)
        return [("CoreMLExecutionProvider", opts), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _resolve_model_file(
    models_dir: Path,
    engine_type: Any,
    ocr_version: Any,
    task_type: Any,
    lang_type: Any,
    model_type: Any,
) -> Path:
    from rapidocr.inference_engine.base import FileInfo
    from rapidocr.inference_engine.onnxruntime.main import OrtInferSession
    from rapidocr.utils.download_file import DownloadFile, DownloadFileInput
    from rapidocr.utils.log import logger

    info = OrtInferSession.get_model_url(
        FileInfo(
            engine_type=engine_type,
            ocr_version=ocr_version,
            task_type=task_type,
            lang_type=lang_type,
            model_type=model_type,
        )
    )
    model_path = models_dir / Path(info["model_dir"]).name
    if not model_path.is_file():
        DownloadFile.run(
            DownloadFileInput(
                file_url=info["model_dir"],
                sha256=info["SHA256"],
                save_path=model_path,
                logger=logger,
            )
        )
    return model_path


class Ocr:
    """Lazy RapidOCR engine supporting CUDA, DirectML, MIGraphX, ROCm, CoreML, and CPU."""

    def __init__(
        self,
        models_dir: Path,
        plan: ComputePlan | None = None,
        cache_dir: Path | None = None,
        strict: bool | None = None,
    ):
        self.models_dir = Path(models_dir)
        self.plan = plan
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.strict = strict
        self._engine: Any = None
        self._lock = threading.Lock()
        self.active_provider: str | None = None
        self.fallback_warning: str | None = None

    def _effective_plan(self) -> ComputePlan:
        if self.plan is not None:
            return self.plan
        caps = probe_hardware()
        return resolve_plan(caps)

    def _create_sessions(
        self,
        ort: Any,
        det_path: Path,
        rec_path: Path,
        provider: str,
        device_id: int,
        threads: int,
    ) -> tuple[Any, Any, str]:
        if provider == "CUDAExecutionProvider" and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        so = _build_session_options(ort, provider, threads)
        providers = _build_provider_list(provider, device_id, self.cache_dir)
        det_sess = ort.InferenceSession(str(det_path), sess_options=so, providers=providers)
        rec_sess = ort.InferenceSession(str(rec_path), sess_options=so, providers=providers)
        det_provs = det_sess.get_providers()
        rec_provs = rec_sess.get_providers()
        actual = det_provs[0] if det_provs else "CPUExecutionProvider"
        if not rec_provs or rec_provs[0] != actual:
            actual = "CPUExecutionProvider"
        return det_sess, rec_sess, actual

    def _build(self, force_cpu: bool = False) -> Any:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as e:
            raise OcrInitError(
                "onnxruntime is not installed. Install an inference extra: "
                "uv sync --extra cuda (NVIDIA), uv sync --extra directml (Windows AMD), "
                "or uv sync --extra cpu (CPU/macOS)."
            ) from e

        try:
            from omegaconf import OmegaConf
            from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR
            from rapidocr.ch_ppocr_det import TextDetector
            from rapidocr.ch_ppocr_rec import TextRecognizer
            from rapidocr.utils.typings import TaskType

            plan = self._effective_plan()
            strict = plan.ocr_strict if self.strict is None else self.strict
            target = "CPUExecutionProvider" if force_cpu else plan.ocr_provider
            threads = plan.ocr_threads
            rec_batch = min(plan.rec_batch_num, 6) if target == "CPUExecutionProvider" else plan.rec_batch_num

            self.models_dir.mkdir(parents=True, exist_ok=True)
            det_path = _resolve_model_file(
                self.models_dir, EngineType.ONNXRUNTIME, OCRVersion.PPOCRV6, TaskType.DET, _Lang.CS, ModelType.MEDIUM
            )
            rec_path = _resolve_model_file(
                self.models_dir, EngineType.ONNXRUNTIME, OCRVersion.PPOCRV6, TaskType.REC, _Lang.CS, ModelType.MEDIUM
            )

            try:
                det_sess, rec_sess, actual = self._create_sessions(
                    ort, det_path, rec_path, target, plan.ocr_device_id, threads
                )
                if target != "CPUExecutionProvider" and actual != target:
                    if strict:
                        raise OcrInitError(
                            f"OCR not running on requested {target} (active={actual}, providers={det_sess.get_providers()})"
                        )
                    self.fallback_warning = f"OCR {target} unavailable (got {actual}); falling back to CPU"
                    det_sess, rec_sess, actual = self._create_sessions(
                        ort, det_path, rec_path, "CPUExecutionProvider", 0, max(1, threads)
                    )
                    rec_batch = min(rec_batch, 6)
            except OcrInitError:
                raise
            except Exception as exc:
                if strict or target == "CPUExecutionProvider":
                    raise OcrInitError(f"OCR session init failed on {target}: {exc}") from exc
                self.fallback_warning = f"OCR {target} failed ({exc}); falling back to CPU"
                det_sess, rec_sess, actual = self._create_sessions(
                    ort, det_path, rec_path, "CPUExecutionProvider", 0, max(1, threads)
                )
                rec_batch = min(rec_batch, 6)

            engine = RapidOCR(
                params={
                    "Global.use_cls": False,
                    "Global.model_root_dir": str(self.models_dir),
                    "Global.log_level": "error",
                    "Global.text_score": MIN_SCORE,
                    "Det.engine_type": EngineType.ONNXRUNTIME,
                    "Det.ocr_version": OCRVersion.PPOCRV6,
                    "Det.lang_type": _Lang.CS,
                    "Det.model_type": ModelType.MEDIUM,
                    "Rec.engine_type": EngineType.ONNXRUNTIME,
                    "Rec.ocr_version": OCRVersion.PPOCRV6,
                    "Rec.lang_type": _Lang.CS,
                    "Rec.model_type": ModelType.MEDIUM,
                    "Rec.rec_batch_num": rec_batch,
                }
            )

            # Seed plain _AttrDict from OmegaConf so all default RapidOCR keys survive alongside custom sessions.
            det_cfg = _AttrDict(OmegaConf.to_container(engine.cfg.Det, resolve=True))
            det_cfg["model_root_dir"] = str(self.models_dir)
            det_cfg["session"] = det_sess

            rec_cfg = _AttrDict(OmegaConf.to_container(engine.cfg.Rec, resolve=True))
            rec_cfg["model_root_dir"] = str(self.models_dir)
            rec_cfg["font_path"] = engine.cfg.Global.font_path
            rec_cfg["session"] = rec_sess

            engine.text_det = TextDetector(det_cfg)
            engine.text_rec = TextRecognizer(rec_cfg)
            self.active_provider = actual
            return engine
        except OcrInitError:
            raise
        except Exception as e:
            raise OcrInitError(f"OCR engine failed to build: {e}") from e

    def text(self, img: Image.Image) -> str:
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = fit_down(img, (MAX_SIDE, MAX_SIDE), Image.Resampling.BICUBIC)
        arr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
        with self._lock:
            if self._engine is None:
                self._engine = self._build()
            try:
                out = self._engine(arr)
            except Exception as exc:
                plan = self._effective_plan()
                strict = plan.ocr_strict if self.strict is None else self.strict
                if not strict and self.active_provider != "CPUExecutionProvider":
                    self.fallback_warning = f"OCR runtime error on {self.active_provider} ({exc}); switched to CPU"
                    self._engine = self._build(force_cpu=True)
                    out = self._engine(arr)
                else:
                    raise
        if out.txts is None:
            return ""
        return "\n".join(t for t, s in zip(out.txts, out.scores) if s >= MIN_SCORE)

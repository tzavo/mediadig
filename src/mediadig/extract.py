"""Per-kind processors, dynamic ffmpeg frame extraction, and on-demand preview helpers."""

from __future__ import annotations

import io
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile, ImageOps
from rapidfuzz import fuzz

from mediadig import config, platform_proc, sampling
from mediadig.llama import doc_prompt
from mediadig.ocr import MAX_SIDE as OCR_MAX_SIDE, Ocr
from mediadig.sizing import fit_down, prepare_bmp, prepare_png
from mediadig.textnorm import chunk_text, normalize

# Accept PNGs with a bad CRC in an ancillary chunk (e.g. iCCP) and truncated files; other
# viewers open them, and a partly decoded image is still searchable.
ImageFile.LOAD_TRUNCATED_IMAGES = True

THUMB_SIZE = (96, 96)
FFMPEG_TIMEOUT = 600
FFMPEG_THREADS = max(1, (os.cpu_count() or 4) // 4)
STATIC_FRAME_SIDE = 160
STATIC_FRAME_MAX_DIFF = 6
PDF_MAX_PAGES = 500
PDF_MIN_PAGE_TEXT = 200
PDF_RENDER_SIDE = 1400
TXT_MAX_BYTES = 5 * 1024 * 1024
HASH_KEEP_DISTANCE = 4
TEXT_KEEP_RATIO = 90

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_PDFIUM_LOCK = threading.Lock()
logger = logging.getLogger(__name__)


class ExtractError(Exception):
    pass


class Skipped(ExtractError):
    """The file is deliberately not indexed (kept as status='skipped' until it changes)."""


@dataclass
class Seg:
    kind: str  # 'image' | 'frame' | 'page_image' | 'chunk'
    t: float | None = None
    page: int | None = None
    text: str = ""
    png: bytes | None = None  # image to embed, already sized for its budget
    doc_text: str | None = None  # text to embed


Result = tuple[list[Seg], Image.Image | None]


def make_thumb(img: Image.Image) -> Image.Image:
    out = fit_down(img, THUMB_SIZE, Image.Resampling.LANCZOS)
    return out.copy() if out is img else out


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def process_image(path: Path, ocr: Ocr) -> Result:
    with Image.open(platform_proc.win_long_path(path)) as im:
        ImageOps.exif_transpose(im, in_place=True)
        img = _to_rgb(im)
        if max(img.size) < 32:
            raise ExtractError("too small")
        thumb_src = fit_down(img, (OCR_MAX_SIDE, OCR_MAX_SIDE), Image.Resampling.BICUBIC)
        seg = Seg("image", text=ocr.text(thumb_src), png=prepare_bmp(img, config.IMAGE_BUDGET))
        return [seg], make_thumb(thumb_src)


def render_image_thumb(path: Path, size: int = 256) -> bytes:
    """Render an RGB PNG thumbnail of an image file clamped to [64, 512] px."""
    side = max(64, min(512, int(size)))
    with Image.open(platform_proc.win_long_path(path)) as im:
        ImageOps.exif_transpose(im, in_place=True)
        img = _to_rgb(im)
        resized = fit_down(img, (side, side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()


# --- video and gif -------------------------------------------------------------


class ChildTracker:
    """Tracks running ffmpeg/ffprobe children for one index run."""

    def __init__(self, job_group: Any | None = None) -> None:
        self._procs: set[subprocess.Popen] = set()
        self._lock = threading.Lock()
        self._stopping = False
        self._job_group = job_group

    def stop(self) -> None:
        """Kill running children and refuse new ones."""
        with self._lock:
            self._stopping = True
            procs = list(self._procs)
        for p in procs:
            if p.poll() is None:
                p.kill()

    def run(self, argv: list[str], timeout: float) -> subprocess.CompletedProcess:
        popen_kw = platform_proc.child_popen_kwargs()
        with self._lock:
            if self._stopping:
                raise ExtractError("index run stopping")
            p = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **popen_kw,
            )
            if self._job_group is not None:
                self._job_group.assign(p)
            self._procs.add(p)
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            raise
        finally:
            with self._lock:
                self._procs.discard(p)
        return subprocess.CompletedProcess(argv, p.returncode, out, err)


def _resolve_ffmpeg(
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    bin_dir: Path | None = None,
) -> tuple[str, str | None]:
    if ffmpeg_bin is not None:
        return ffmpeg_bin, ffprobe_bin
    from mediadig import hardware

    found_ffmpeg, found_ffprobe = hardware.find_ffmpeg(configured=ffmpeg_bin, bin_dir=bin_dir)
    if not found_ffmpeg:
        raise ExtractError("ffmpeg not found; install ffmpeg on PATH or uv sync --extra ffmpeg")
    return found_ffmpeg, (ffprobe_bin or found_ffprobe)


def _parse_ffmpeg_duration(stderr_bytes: bytes) -> float | None:
    text = stderr_bytes.decode(errors="replace")
    m = _DURATION_RE.search(text)
    if not m:
        return None
    hours, minutes, seconds = int(m.group(1)), int(m.group(2)), float(m.group(3))
    val = hours * 3600.0 + minutes * 60.0 + seconds
    return val if val > 0 else None


def probe_duration(
    path: Path,
    tracker: ChildTracker | None = None,
    *,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    bin_dir: Path | None = None,
) -> float | None:
    """Probe media duration via ffprobe, falling back to `ffmpeg -i` stderr when ffprobe is absent."""
    tr = tracker or ChildTracker()
    ff_path, fp_path = _resolve_ffmpeg(ffmpeg_bin, ffprobe_bin, bin_dir)
    fs_path = platform_proc.win_long_path(path)

    if fp_path:
        try:
            r = tr.run(
                [
                    fp_path,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "format=duration:stream=duration",
                    "-of",
                    "csv=p=0",
                    fs_path,
                ],
                60,
            )
        except (subprocess.TimeoutExpired, OSError):
            r = None
        if r is not None:
            for line in r.stdout.decode(errors="replace").splitlines():
                for field in line.split(","):
                    try:
                        val = float(field.strip())
                        if math.isfinite(val) and val > 0:
                            return val
                    except ValueError:
                        continue

    try:
        r_ff = tr.run([ff_path, "-nostdin", "-hide_banner", "-i", fs_path], 60)
    except (subprocess.TimeoutExpired, OSError):
        return None
    return _parse_ffmpeg_duration(r_ff.stderr)


@dataclass
class Frames:
    dir: Path
    frames: list[tuple[float, Path]]
    effective_step_ms: int | None = None

    def cleanup(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


def _fps_filter_expr_ms(step_ms: int, start_time: float) -> str:
    frac = Fraction(step_ms, 1000)
    return f"fps=fps={frac.denominator}/{frac.numerator}:start_time={start_time:.6f}:round=up"


def fps_filter_expr(step_ms: int, start_time: float) -> str:
    """Build exact rational ffmpeg fps filter expression from integer step_ms."""
    valid_ms = sampling.validate_step_ms(step_ms)
    return _fps_filter_expr_ms(valid_ms, start_time)


def _ffmpeg_frames(
    path: Path,
    out_dir: str,
    vf: str,
    extra: list[str],
    tracker: ChildTracker,
    *,
    frame_cap: int,
    ffmpeg_bin: str,
) -> list[Path]:
    # format=yuvj420p: GIFs decode to bgra, which the mjpeg encoder rejects otherwise.
    cap_args = [] if "-frames:v" in extra else ["-frames:v", str(frame_cap)]
    argv = [
        ffmpeg_bin,
        "-nostdin",
        "-v",
        "error",
        "-threads",
        str(FFMPEG_THREADS),
        "-i",
        platform_proc.win_long_path(path),
        "-an",
        "-sn",
        "-vf",
        f"{vf},scale=1024:1024:force_original_aspect_ratio=decrease,format=yuvj420p",
        *extra,
        *cap_args,
        "-q:v",
        "3",
        "-f",
        "image2",
        os.path.join(out_dir, "%06d.jpg"),
    ]
    try:
        r = tracker.run(argv, FFMPEG_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise ExtractError("ffmpeg timeout") from None
    if r.returncode != 0:
        raise ExtractError(r.stderr.decode(errors="replace")[-300:].strip() or f"ffmpeg exit {r.returncode}")
    return sorted(Path(out_dir).glob("*.jpg"))


def extract_frames(
    path: Path,
    work_dir: Path,
    step_ms: int = config.DEFAULT_SAMPLE_STEP_MS,
    tracker: ChildTracker | None = None,
    *,
    max_media_seconds: int = config.MAX_MEDIA_SECONDS,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    bin_dir: Path | None = None,
) -> Frames:
    """Sample frames to JPEGs in a fresh directory under work_dir at interval step_ms."""
    valid_ms = sampling.validate_step_ms(step_ms)
    ff_path, fp_path = _resolve_ffmpeg(ffmpeg_bin, ffprobe_bin, bin_dir)
    tr = tracker or ChildTracker()
    dur = probe_duration(path, tr, ffmpeg_bin=ff_path, ffprobe_bin=fp_path)
    if dur and dur > max_media_seconds:
        raise Skipped(f"longer than {max_media_seconds // 60} min ({dur / 60:.0f} min)")

    effective_step_ms = valid_ms
    if dur and dur > 0:
        min_step_ms = math.ceil(dur * 1000 / config.HARD_MAX_MEDIA_FRAMES)
        if min_step_ms > effective_step_ms:
            logger.warning(
                "adjusting sample step for %s from %dms to %dms (duration=%.1fs, hard_max_frames=%d)",
                path.name,
                effective_step_ms,
                min_step_ms,
                dur,
                config.HARD_MAX_MEDIA_FRAMES,
            )
            effective_step_ms = min_step_ms

    step = effective_step_ms / 1000.0
    first = min(0.5, step / 2.0, dur / 2.0) if dur else 0.0
    if effective_step_ms <= config.MAX_SAMPLE_STEP_MS:
        frame_cap = sampling.max_frames_for_step(effective_step_ms, max_media_seconds)
    else:
        frame_cap = min(
            math.ceil(max_media_seconds * 1000 / effective_step_ms) + 5,
            config.HARD_MAX_MEDIA_FRAMES,
        )
    out = Path(tempfile.mkdtemp(dir=work_dir))
    try:
        vf = _fps_filter_expr_ms(effective_step_ms, first)
        files = _ffmpeg_frames(path, str(out), vf, [], tr, frame_cap=frame_cap, ffmpeg_bin=ff_path)
        if not files:
            # Single-frame clips (static GIFs) have no frame at or after `first`: take frame 0.
            first = 0.0
            files = _ffmpeg_frames(
                path, str(out), "null", ["-frames:v", "1"], tr, frame_cap=1, ffmpeg_bin=ff_path
            )
        if not files:
            raise ExtractError("no frames")
        return Frames(
            out,
            [(round(first + k * step, 4), f) for k, f in enumerate(files)],
            effective_step_ms=effective_step_ms,
        )
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise


def extract_single_frame(
    path: Path,
    t: float,
    max_side: int = 640,
    tracker: ChildTracker | None = None,
    *,
    ffmpeg_bin: str | None = None,
    bin_dir: Path | None = None,
) -> bytes:
    """Fast-seek and extract a single JPEG frame at timestamp t for HTTP frame/thumb endpoints."""
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
        raise ExtractError("timestamp t must be a finite non-negative number")
    side = max(64, min(1280, int(max_side)))
    ff_path, _ = _resolve_ffmpeg(ffmpeg_bin, None, bin_dir)
    tr = tracker or ChildTracker()
    fs_path = platform_proc.win_long_path(path)
    vf = f"scale='min({side},iw)':'min({side},ih)':force_original_aspect_ratio=decrease,format=yuvj420p"

    def _grab(seek: float | None) -> bytes:
        argv = [ff_path, "-nostdin", "-v", "error"]
        if seek is not None and seek > 0:
            argv += ["-ss", f"{seek:.3f}"]
        argv += [
            "-i",
            fs_path,
            "-an",
            "-sn",
            "-frames:v",
            "1",
            "-vf",
            vf,
            "-q:v",
            "3",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ]
        try:
            r = tr.run(argv, 30)
        except subprocess.TimeoutExpired:
            raise ExtractError("ffmpeg frame seek timeout") from None
        if r.returncode != 0:
            raise ExtractError(r.stderr.decode(errors="replace")[-300:].strip() or f"ffmpeg exit {r.returncode}")
        return r.stdout

    data = _grab(float(t))
    if not data and t > 0:
        data = _grab(None)
    if not data:
        raise ExtractError("no frame extracted")
    return data


def _ahash(img: Image.Image) -> int:
    a = np.asarray(img.convert("L").resize((8, 8), Image.Resampling.BOX), dtype=np.float32)
    return int.from_bytes(np.packbits(a > a.mean()).tobytes(), "big")


def _frame_gray(img: Image.Image) -> np.ndarray:
    return np.asarray(
        img.convert("L").resize((STATIC_FRAME_SIDE, STATIC_FRAME_SIDE), Image.Resampling.BOX),
        dtype=np.int16,
    )


def process_frames(
    fr: Frames,
    ocr: Ocr,
    cancel: threading.Event | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Result:
    segs: list[Seg] = []
    thumb = None
    total = len(fr.frames)
    thumb_idx = round(0.1 * (total - 1)) if total else 0
    last_hash = 0
    last_tn = ""
    last_gray: np.ndarray | None = None
    for k, (t, f) in enumerate(fr.frames):
        if cancel is not None and cancel.is_set():
            raise ExtractError("index run stopping")
        with Image.open(f) as im:
            img = im if im.mode == "RGB" else im.convert("RGB")
            if k == thumb_idx:
                thumb = make_thumb(img)
            gray = _frame_gray(img)
            if k > 0 and last_gray is not None and int(np.abs(gray - last_gray).max()) <= STATIC_FRAME_MAX_DIFF:
                if on_progress is not None:
                    on_progress(k + 1, total)
                continue
            text = ocr.text(img)
            tn = normalize(text)
            h = _ahash(img)
            keep = (
                k == 0
                or (h ^ last_hash).bit_count() > HASH_KEEP_DISTANCE
                or (tn and fuzz.ratio(tn, last_tn) < TEXT_KEEP_RATIO)
            )
            if keep:
                segs.append(Seg("frame", t=round(t, 2), text=text, png=prepare_bmp(img, config.FRAME_BUDGET)))
                last_hash, last_tn, last_gray = h, tn, gray
        if on_progress is not None:
            on_progress(k + 1, total)
    return segs, thumb


# --- documents -----------------------------------------------------------------


def _chunks(path: Path, text: str, page: int | None = None) -> list[Seg]:
    return [Seg("chunk", page=page, text=c, doc_text=doc_prompt(path.stem, c)) for c in chunk_text(text)]


def render_pdf_page(path: Path, page: int, width: int = 1024) -> bytes:
    """Render a 1-indexed PDF page to RGB PNG bytes scaled to max side `width` (128..2048)."""
    import pypdfium2 as pdfium

    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ExtractError("page must be a positive integer")
    target = max(128, min(2048, int(width)))
    fs_path = platform_proc.win_long_path(path)
    try:
        with _PDFIUM_LOCK:
            pdf = pdfium.PdfDocument(fs_path)
            try:
                page_count = len(pdf)
                if page > page_count:
                    raise ExtractError(f"page {page} out of range (1..{page_count})")
                pg = pdf[page - 1]
                try:
                    max_side = max(pg.get_size())
                    if max_side <= 0:
                        raise ExtractError("invalid PDF page dimensions")
                    bm = pg.render(scale=target / max_side)
                    try:
                        pil_img = bm.to_pil()
                        img = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img.copy()
                    finally:
                        bm.close()
                finally:
                    pg.close()
            finally:
                pdf.close()
    except ExtractError:
        raise
    except (pdfium.PdfiumError, OSError, RuntimeError, ValueError, IndexError) as exc:
        raise ExtractError(f"PDF page render failed: {exc}") from exc
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def process_pdf(path: Path, ocr: Ocr, cancel: threading.Event | None = None) -> Result:
    import pypdfium2 as pdfium

    segs: list[Seg] = []
    fs_path = platform_proc.win_long_path(path)
    pdf: Any = None
    try:
        try:
            with _PDFIUM_LOCK:
                pdf = pdfium.PdfDocument(fs_path)
                page_count = min(len(pdf), PDF_MAX_PAGES)
        except ExtractError:
            raise
        except (pdfium.PdfiumError, OSError, RuntimeError, ValueError, IndexError) as exc:
            raise ExtractError(f"PDF open failed: {exc}") from exc

        for i in range(page_count):
            if cancel is not None and cancel.is_set():
                raise ExtractError("index run stopping")
            text = ""
            img: Image.Image | None = None
            try:
                with _PDFIUM_LOCK:
                    page = pdf[i]
                    try:
                        tp = page.get_textpage()
                        try:
                            text = tp.get_text_bounded()
                        finally:
                            tp.close()
                        if len(text.strip()) < PDF_MIN_PAGE_TEXT:
                            max_side = max(page.get_size())
                            if max_side > 0:
                                bm = page.render(scale=PDF_RENDER_SIDE / max_side)
                                try:
                                    pil_img = bm.to_pil()
                                    img = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img.copy()
                                finally:
                                    bm.close()
                    finally:
                        page.close()
            except ExtractError:
                raise
            except (pdfium.PdfiumError, OSError, RuntimeError, ValueError, IndexError) as exc:
                raise ExtractError(f"PDF page {i + 1} failed: {exc}") from exc

            if len(text.strip()) >= PDF_MIN_PAGE_TEXT:
                segs.extend(_chunks(path, text, page=i + 1))
            elif img is not None:
                segs.append(
                    Seg(
                        "page_image",
                        page=i + 1,
                        text=ocr.text(img),
                        png=prepare_png(img, config.PAGE_BUDGET),
                    )
                )
    finally:
        if pdf is not None:
            with _PDFIUM_LOCK:
                try:
                    pdf.close()
                except Exception:
                    pass
    return segs, None


def process_docx(path: Path, ocr: Ocr) -> Result:
    import docx

    d = docx.Document(platform_proc.win_long_path(path))
    parts = [p.text for p in d.paragraphs]
    for table in d.tables:
        for row in table.rows:
            parts.extend(cell.text for cell in row.cells)
    return _chunks(path, "\n".join(parts)), None


def process_txt(path: Path, ocr: Ocr) -> Result:
    fs_path = platform_proc.win_long_path(path)
    if os.stat(fs_path).st_size > TXT_MAX_BYTES:
        raise ExtractError("too large")
    with open(fs_path, "rb") as f:
        raw = f.read()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):  # Windows Notepad "Unicode"
        text = raw.decode("utf-16", errors="replace")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = raw.decode("cp1250")
            except UnicodeDecodeError:
                text = raw.decode("latin-1")
    return _chunks(path, text), None


PROCESSORS = {
    "image": process_image,
    "pdf": process_pdf,
    "docx": process_docx,
    "txt": process_txt,
}

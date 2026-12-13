"""Two-tier async HiDPI thumbnail cache using QNetworkAccessManager + QThreadPool Pillow decode."""

from __future__ import annotations

import io
import queue
import threading
from collections import OrderedDict

from PIL import Image, ImageOps
from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtNetwork import QNetworkReply

from mediadig.gui.client import DaemonClient

DEFAULT_CACHE_BUDGET_BYTES = 128 * 1024 * 1024  # 128 MiB


class _DecodeTask(QRunnable):
    """Decodes and downscales image bytes off the GUI thread using Pillow without touching Qt objects."""

    def __init__(
        self,
        key: str,
        raw: bytes,
        target_px: int,
        dpr: float,
        epoch: int,
        out_q: queue.Queue[tuple[str, int, int, bytes, float, int] | tuple[str, None]],
        cancel_ev: threading.Event,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self._key = key
        self._raw = raw
        self._target_px = target_px
        self._dpr = dpr
        self._epoch = epoch
        self._out_q = out_q
        self._cancel = cancel_ev

    def run(self) -> None:
        if self._cancel.is_set():
            return
        try:
            with Image.open(io.BytesIO(self._raw)) as im:
                ImageOps.exif_transpose(im, in_place=True)
                if self._target_px > 0:
                    phys = max(1, int(round(self._target_px * self._dpr)))
                    if max(im.size) > phys:
                        im.thumbnail((phys, phys), Image.Resampling.LANCZOS)
                rgba = im.convert("RGBA")
                w, h = rgba.size
                data = rgba.tobytes("raw", "RGBA")
            if not self._cancel.is_set():
                self._out_q.put((self._key, w, h, data, self._dpr, self._epoch))
        except Exception:
            if not self._cancel.is_set():
                self._out_q.put((self._key, None))


class ThumbnailCache(QObject):
    """Bounded L1 QPixmap LRU with viewport request deduplication and off-thread QThreadPool decode."""

    ready = Signal(str, QPixmap)

    def __init__(
        self,
        client: DaemonClient,
        *,
        max_bytes: int = DEFAULT_CACHE_BUDGET_BYTES,
        max_workers: int = 3,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._client = client
        self._max_bytes = max(1024 * 1024, int(max_bytes))
        self._used_bytes = 0
        self._index_epoch = 0
        self._lru: OrderedDict[str, tuple[QPixmap, int]] = OrderedDict()
        self._inflight: dict[str, QNetworkReply] = {}
        self._decoding: dict[str, _DecodeTask] = {}
        self._cancel = threading.Event()
        self._out_q: queue.Queue[tuple[str, int, int, bytes, float, int] | tuple[str, None]] = queue.Queue()
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max_workers)
        self._drain_timer = QTimer(self)
        self._drain_timer.setInterval(16)
        self._drain_timer.timeout.connect(self._drain_decoded)

    @property
    def index_epoch(self) -> int:
        return self._index_epoch

    def invalidate_index(self) -> int:
        """Increment content epoch and evict cached/in-flight thumbnails after index reload."""
        self._index_epoch += 1
        self.clear_all()
        return self._index_epoch

    def make_key(
        self,
        file_id: int,
        size: int,
        *,
        t: float | None = None,
        page: int | None = None,
        dpr: float = 1.0,
        version: str | None = None,
        epoch: int | None = None,
    ) -> str:
        t_part = "" if t is None else f"{t:.2f}"
        p_part = "" if page is None else str(int(page))
        ep = self._index_epoch if epoch is None else int(epoch)
        ver = "" if not version else str(version)
        return f"{file_id}:{size}:{t_part}:{p_part}:{dpr:.2f}:e{ep}:{ver}"

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def get(self, key: str) -> QPixmap | None:
        entry = self._lru.get(key)
        if entry is None:
            return None
        self._lru.move_to_end(key)
        return entry[0]

    def request(
        self,
        file_id: int,
        *,
        size: int = 320,
        t: float | None = None,
        page: int | None = None,
        dpr: float = 1.0,
        version: str | None = None,
    ) -> tuple[str, QPixmap | None]:
        req_epoch = self._index_epoch
        key = self.make_key(file_id, size, t=t, page=page, dpr=dpr, version=version, epoch=req_epoch)
        cached = self.get(key)
        if cached is not None:
            return key, cached
        if key in self._inflight or key in self._decoding or not self._client.configured:
            return key, None

        phys_req = max(96, min(512, int(round(size * max(1.0, dpr)))))
        url = self._client.thumb_url(file_id, size=phys_req, t=t, page=page)

        def _on_ok(raw: bytes, _headers: dict[str, str]) -> None:
            self._inflight.pop(key, None)
            if not raw or self._cancel.is_set() or req_epoch != self._index_epoch:
                return
            task = _DecodeTask(key, raw, size, dpr, req_epoch, self._out_q, self._cancel)
            self._decoding[key] = task
            self._pool.start(task)
            if not self._drain_timer.isActive():
                self._drain_timer.start()

        def _on_err(_status: int, _msg: str) -> None:
            self._inflight.pop(key, None)

        reply = self._client.fetch_binary(url, on_ok=_on_ok, on_err=_on_err)
        if reply is not None:
            self._inflight[key] = reply
        return key, None

    def _drain_decoded(self) -> None:
        while True:
            try:
                item = self._out_q.get_nowait()
            except queue.Empty:
                break
            key = item[0]
            self._decoding.pop(key, None)
            if len(item) == 2 or self._cancel.is_set():
                continue
            _, w, h, rgba_bytes, dpr, item_epoch = item
            if item_epoch != self._index_epoch:
                continue
            qimg = QImage(rgba_bytes, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
            if qimg.isNull():
                continue
            pm = QPixmap.fromImage(qimg)
            if pm.isNull():
                continue
            pm.setDevicePixelRatio(max(1.0, dpr))
            self.put(key, pm)
            self.ready.emit(key, pm)
        if not self._decoding:
            self._drain_timer.stop()

    def put(self, key: str, pm: QPixmap) -> None:
        cost = max(1, pm.width() * pm.height() * 4)
        old = self._lru.pop(key, None)
        if old is not None:
            self._used_bytes -= old[1]
        self._lru[key] = (pm, cost)
        self._used_bytes += cost
        while self._used_bytes > self._max_bytes and len(self._lru) > 1:
            _, (_, evicted_cost) = self._lru.popitem(last=False)
            self._used_bytes -= evicted_cost

    def cancel_except(self, keep_keys: set[str]) -> None:
        for key in list(self._inflight):
            if key not in keep_keys:
                reply = self._inflight.pop(key)
                self._client.abort_reply(reply)

    def clear_inflight(self) -> None:
        for reply in list(self._inflight.values()):
            self._client.abort_reply(reply)
        self._inflight.clear()

    def clear_all(self) -> None:
        self.clear_inflight()
        self._lru.clear()
        self._used_bytes = 0

    def shutdown(self) -> None:
        self._cancel.set()
        self._drain_timer.stop()
        self.clear_inflight()
        self._pool.clear()
        self._pool.waitForDone(3000)
        self._decoding.clear()
        while not self._out_q.empty():
            try:
                self._out_q.get_nowait()
            except queue.Empty:
                break

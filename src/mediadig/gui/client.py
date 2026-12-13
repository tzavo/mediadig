"""Non-blocking Qt HTTP/1.1 client for the mediadig loopback daemon."""

from __future__ import annotations

import json
import time
from typing import Any, Callable
from urllib.parse import urlencode

from PySide6.QtCore import QByteArray, QCoreApplication, QEvent, QObject, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkProxy, QNetworkReply, QNetworkRequest
from shiboken6 import isValid

JsonCallback = Callable[[dict[str, Any]], None]
BytesCallback = Callable[[bytes, dict[str, str]], None]
ErrorCallback = Callable[[int, str], None]

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})


class DaemonClient(QObject):
    """Pure-Qt async HTTP client enforcing loopback-only NoProxy Bearer auth."""

    auth_failed = Signal()
    connection_failed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._nam = QNetworkAccessManager(self)
        # Never route loopback requests carrying the bearer token through an OS proxy.
        self._nam.setProxy(QNetworkProxy(QNetworkProxy.ProxyType.NoProxy))
        self._host: str = ""
        self._port: int = 0
        self._token: str = ""
        self._active_by_tag: dict[str, QNetworkReply] = {}
        self._pending: set[QNetworkReply] = set()
        self._explicit_aborts: set[int] = set()

    @property
    def configured(self) -> bool:
        return bool(self._host and self._port > 0 and self._token)

    @property
    def base_url(self) -> str:
        host = f"[{self._host}]" if ":" in self._host else self._host
        return f"http://{host}:{self._port}"

    def configure(self, host: str, port: int, token: str) -> None:
        if host not in LOOPBACK_HOSTS:
            raise ValueError(f"refusing non-loopback daemon host: {host!r}")
        if not (1 <= int(port) <= 65535):
            raise ValueError(f"invalid daemon port: {port!r}")
        if not token:
            raise ValueError("empty daemon bearer token")
        self._host = host
        self._port = int(port)
        self._token = token

    def clear_credentials(self) -> None:
        self._host = ""
        self._port = 0
        self._token = ""

    def abort_reply(self, reply: QNetworkReply | None) -> None:
        if reply is None or not isValid(reply):
            return
        if reply in self._pending or reply.isRunning():
            self._explicit_aborts.add(id(reply))
            reply.setProperty("_mediadig_aborted", True)
            if reply.isRunning():
                reply.abort()

    def cancel_tag(self, tag: str) -> None:
        reply = self._active_by_tag.pop(tag, None)
        self.abort_reply(reply)

    def cancel_all(self) -> None:
        self._active_by_tag.clear()
        for reply in list(self._pending):
            self.abort_reply(reply)

    def close(self) -> None:
        self.cancel_all()
        # Let Qt's HTTP thread finish unwinding aborted QNetworkReplyHttpImpl objects
        # before QNetworkAccessManager can be destroyed.
        deadline = time.monotonic() + 0.25
        while time.monotonic() < deadline:
            QCoreApplication.processEvents()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            if not any(isValid(r) and r.isRunning() for r in list(self._pending)):
                break
            time.sleep(0.005)
        self._pending.clear()
        self._explicit_aborts.clear()
        QCoreApplication.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def _build_request(
        self,
        path_and_query: str,
        *,
        accept: str = "application/json",
        content_type: str | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout_ms: int = 10_000,
    ) -> QNetworkRequest:
        if not self.configured:
            raise RuntimeError("daemon client is not configured")
        url = QUrl(f"{self.base_url}{path_and_query}")
        req = QNetworkRequest(url)
        req.setRawHeader(b"Authorization", f"Bearer {self._token}".encode("ascii"))
        req.setRawHeader(b"Accept", accept.encode("ascii"))
        req.setRawHeader(b"User-Agent", b"mediadig-gui/1")
        if content_type is not None:
            req.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, content_type)
        if extra_headers:
            for k, v in extra_headers.items():
                req.setRawHeader(k.encode("ascii"), v.encode("ascii"))
        req.setTransferTimeout(timeout_ms)
        return req

    def open_sse_request(self, last_event_id: str | None = None) -> QNetworkReply:
        headers: dict[str, str] = {"Cache-Control": "no-cache"}
        if last_event_id:
            headers["Last-Event-ID"] = last_event_id
        req = self._build_request(
            "/v1/events",
            accept="text/event-stream",
            extra_headers=headers,
            timeout_ms=0,
        )
        return self._nam.get(req)

    def _send_json(
        self,
        method: str,
        path_and_query: str,
        *,
        body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        on_ok: JsonCallback | None = None,
        on_err: ErrorCallback | None = None,
        timeout_ms: int = 10_000,
        tag: str | None = None,
        emit_auth_signal: bool = True,
    ) -> QNetworkReply | None:
        if not self.configured:
            if on_err:
                on_err(0, "Daemon not connected")
            return None
        if tag is not None:
            self.cancel_tag(tag)
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = self._build_request(
            path_and_query,
            content_type="application/json; charset=utf-8" if payload is not None else None,
            extra_headers=extra_headers,
            timeout_ms=timeout_ms,
        )
        if method == "GET":
            reply = self._nam.get(req)
        elif method == "POST":
            reply = self._nam.post(req, QByteArray(payload or b""))
        elif method == "PUT":
            reply = self._nam.put(req, QByteArray(payload or b""))
        elif method == "DELETE":
            reply = self._nam.deleteResource(req)
        else:
            reply = self._nam.sendCustomRequest(req, method.encode("ascii"), QByteArray(payload or b""))

        self._pending.add(reply)
        if tag is not None:
            self._active_by_tag[tag] = reply

        def _done() -> None:
            if not isValid(self):
                return
            rid = id(reply)
            explicit_abort = rid in self._explicit_aborts
            self._explicit_aborts.discard(rid)
            if not isValid(reply):
                return
            self._pending.discard(reply)
            if tag is not None and self._active_by_tag.get(tag) is reply:
                self._active_by_tag.pop(tag, None)
            if explicit_abort:
                reply.deleteLater()
                return
            net_err = reply.error()
            status = int(reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute) or 0)
            raw = bytes(reply.readAll()) if reply.isOpen() else b""
            err_text = reply.errorString()
            reply.deleteLater()

            if net_err in (
                QNetworkReply.NetworkError.OperationCanceledError,
                QNetworkReply.NetworkError.TimeoutError,
            ):
                self.connection_failed.emit("Request timed out")
                if on_err:
                    on_err(0, "Request timed out")
                return

            if status == 401:
                if emit_auth_signal:
                    self.auth_failed.emit()
                if on_err:
                    on_err(401, "Unauthorized")
                return
            if status == 0 or (net_err != QNetworkReply.NetworkError.NoError and status < 400):
                self.connection_failed.emit(err_text)
                if on_err:
                    on_err(0, err_text)
                return
            try:
                parsed: Any = json.loads(raw.decode("utf-8")) if raw else {}
            except ValueError as exc:
                if on_err:
                    on_err(status, f"Invalid JSON response: {exc}")
                return
            if 200 <= status < 300:
                if on_ok:
                    on_ok(parsed if isinstance(parsed, dict) else {"data": parsed})
            else:
                err_obj = parsed.get("error", err_text) if isinstance(parsed, dict) else err_text
                if isinstance(err_obj, dict):
                    msg = str(err_obj.get("message") or err_obj.get("code") or err_text)
                else:
                    msg = str(err_obj)
                if on_err:
                    on_err(status, msg)

        reply.finished.connect(_done)
        return reply

    def fetch_binary(
        self,
        path_and_query: str,
        *,
        on_ok: BytesCallback,
        on_err: ErrorCallback | None = None,
        timeout_ms: int = 15_000,
        tag: str | None = None,
    ) -> QNetworkReply | None:
        if not self.configured:
            if on_err:
                on_err(0, "Daemon not connected")
            return None
        if tag is not None:
            self.cancel_tag(tag)
        req = self._build_request(path_and_query, accept="image/*,*/*", timeout_ms=timeout_ms)
        reply = self._nam.get(req)
        self._pending.add(reply)
        if tag is not None:
            self._active_by_tag[tag] = reply

        def _done() -> None:
            if not isValid(self):
                return
            rid = id(reply)
            explicit_abort = rid in self._explicit_aborts
            self._explicit_aborts.discard(rid)
            if not isValid(reply):
                return
            self._pending.discard(reply)
            if tag is not None and self._active_by_tag.get(tag) is reply:
                self._active_by_tag.pop(tag, None)
            if explicit_abort:
                reply.deleteLater()
                return
            net_err = reply.error()
            status = int(reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute) or 0)
            raw = bytes(reply.readAll()) if reply.isOpen() else b""
            headers = {
                bytes(k).decode("latin-1").lower(): bytes(v).decode("latin-1")
                for k, v in reply.rawHeaderPairs()
            }
            err_text = reply.errorString()
            reply.deleteLater()

            if net_err in (
                QNetworkReply.NetworkError.OperationCanceledError,
                QNetworkReply.NetworkError.TimeoutError,
            ):
                if on_err:
                    on_err(0, "Request timed out")
                return

            if status == 401:
                self.auth_failed.emit()
                if on_err:
                    on_err(401, "Unauthorized")
                return
            if 200 <= status < 300 and net_err == QNetworkReply.NetworkError.NoError:
                on_ok(raw, headers)
            elif on_err:
                on_err(status, err_text)

        reply.finished.connect(_done)
        return reply

    # --- Canonical /v1 endpoints (#11, #13, #16) ---------------------------------

    def health(
        self,
        nonce: str,
        on_ok: JsonCallback,
        on_err: ErrorCallback,
        timeout_ms: int = 1500,
    ) -> QNetworkReply | None:
        return self._send_json(
            "GET",
            "/v1/health",
            extra_headers={"X-Mediadig-Nonce": nonce},
            on_ok=on_ok,
            on_err=on_err,
            timeout_ms=timeout_ms,
            emit_auth_signal=False,
        )

    def status(self, on_ok: JsonCallback, on_err: ErrorCallback | None = None) -> QNetworkReply | None:
        return self._send_json("GET", "/v1/status", on_ok=on_ok, on_err=on_err)

    def get_config(self, on_ok: JsonCallback, on_err: ErrorCallback | None = None) -> QNetworkReply | None:
        return self._send_json("GET", "/v1/config", on_ok=on_ok, on_err=on_err)

    def patch_config(
        self, payload: dict[str, Any], on_ok: JsonCallback, on_err: ErrorCallback | None = None
    ) -> QNetworkReply | None:
        return self._send_json("PATCH", "/v1/config", body=payload, on_ok=on_ok, on_err=on_err)

    def get_sample_rates(self, on_ok: JsonCallback, on_err: ErrorCallback | None = None) -> QNetworkReply | None:
        return self._send_json("GET", "/v1/config/sample-rates", on_ok=on_ok, on_err=on_err)

    def preview_sample_rates(
        self, payload: dict[str, Any], on_ok: JsonCallback, on_err: ErrorCallback | None = None
    ) -> QNetworkReply | None:
        return self._send_json(
            "POST",
            "/v1/config/sample-rates/preview",
            body=payload,
            on_ok=on_ok,
            on_err=on_err,
            tag="sample_preview",
        )

    def put_sample_rates(
        self, payload: dict[str, Any], on_ok: JsonCallback, on_err: ErrorCallback | None = None
    ) -> QNetworkReply | None:
        return self._send_json("PUT", "/v1/config/sample-rates", body=payload, on_ok=on_ok, on_err=on_err)

    def get_roots(self, on_ok: JsonCallback, on_err: ErrorCallback | None = None) -> QNetworkReply | None:
        return self._send_json("GET", "/v1/roots", on_ok=on_ok, on_err=on_err)

    def add_root(self, path: str, on_ok: JsonCallback, on_err: ErrorCallback | None = None) -> QNetworkReply | None:
        return self._send_json("POST", "/v1/roots", body={"path": path}, on_ok=on_ok, on_err=on_err)

    def patch_root(
        self, root_id: int, payload: dict[str, Any], on_ok: JsonCallback, on_err: ErrorCallback | None = None
    ) -> QNetworkReply | None:
        return self._send_json("PATCH", f"/v1/roots/{root_id}", body=payload, on_ok=on_ok, on_err=on_err)

    def delete_root(
        self, root_id: int, on_ok: JsonCallback, on_err: ErrorCallback | None = None
    ) -> QNetworkReply | None:
        return self._send_json("DELETE", f"/v1/roots/{root_id}", on_ok=on_ok, on_err=on_err)

    def reindex_root(
        self,
        root_id: int,
        *,
        include_errors: bool = True,
        on_ok: JsonCallback | None = None,
        on_err: ErrorCallback | None = None,
    ) -> QNetworkReply | None:
        return self._send_json(
            "POST",
            f"/v1/roots/{root_id}/reindex",
            body={"include_errors": include_errors},
            on_ok=on_ok,
            on_err=on_err,
        )

    def search(
        self,
        q: str,
        *,
        n: int = 50,
        min_score: float = 0.0,
        kinds: list[str] | None = None,
        root_id: int | None = None,
        match: str | None = None,
        on_ok: JsonCallback,
        on_err: ErrorCallback | None = None,
    ) -> QNetworkReply | None:
        params: dict[str, Any] = {"q": q, "n": n, "min": min_score}
        if kinds:
            params["kinds"] = ",".join(kinds)
        if root_id is not None:
            params["root_id"] = root_id
        if match and match != "all":
            params["match"] = match
        return self._send_json(
            "GET",
            "/v1/search?" + urlencode(params),
            on_ok=on_ok,
            on_err=on_err,
            tag="search",
        )

    def search_similar(
        self,
        file_id: int,
        *,
        segment_id: int | None = None,
        n: int = 50,
        kinds: list[str] | None = None,
        root_id: int | None = None,
        on_ok: JsonCallback,
        on_err: ErrorCallback | None = None,
    ) -> QNetworkReply | None:
        body: dict[str, Any] = {"file_id": file_id, "n": n}
        if segment_id is not None:
            body["segment_id"] = segment_id
        if kinds:
            body["kinds"] = kinds
        if root_id is not None:
            body["root_id"] = root_id
        return self._send_json(
            "POST",
            "/v1/search/similar",
            body=body,
            on_ok=on_ok,
            on_err=on_err,
            tag="search",
        )

    def get_file(
        self, file_id: int, on_ok: JsonCallback, on_err: ErrorCallback | None = None
    ) -> QNetworkReply | None:
        return self._send_json("GET", f"/v1/files/{file_id}", on_ok=on_ok, on_err=on_err, tag="file_detail")

    def get_indexer_files(
        self,
        *,
        status: str | None = None,
        root_id: int | None = None,
        kind: str | None = None,
        q: str = "",
        limit: int = 200,
        offset: int = 0,
        on_ok: JsonCallback,
        on_err: ErrorCallback | None = None,
    ) -> QNetworkReply | None:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if status:
            params["status"] = status
        if root_id is not None:
            params["root_id"] = root_id
        if kind:
            params["kind"] = kind
        if q.strip():
            params["q"] = q.strip()
        return self._send_json(
            "GET",
            "/v1/indexer/files?" + urlencode(params),
            on_ok=on_ok,
            on_err=on_err,
            tag="indexer_files",
        )

    def indexer_scan(
        self,
        *,
        root_id: int | None = None,
        root_ids: list[int] | None = None,
        force: bool = False,
        on_ok: JsonCallback | None = None,
        on_err: ErrorCallback | None = None,
    ) -> QNetworkReply | None:
        body: dict[str, Any] = {"force_reindex": force}
        if root_ids is not None:
            body["root_ids"] = [int(r) for r in root_ids]
        elif root_id is not None:
            body["root_ids"] = [int(root_id)]
        return self._send_json("POST", "/v1/indexer/scan", body=body, on_ok=on_ok, on_err=on_err)

    def indexer_pause(
        self, on_ok: JsonCallback | None = None, on_err: ErrorCallback | None = None
    ) -> QNetworkReply | None:
        return self._send_json("POST", "/v1/indexer/pause", body={}, on_ok=on_ok, on_err=on_err)

    def indexer_resume(
        self, on_ok: JsonCallback | None = None, on_err: ErrorCallback | None = None
    ) -> QNetworkReply | None:
        return self._send_json("POST", "/v1/indexer/resume", body={}, on_ok=on_ok, on_err=on_err)

    def indexer_retry(
        self,
        *,
        file_ids: list[int] | None = None,
        all_errors: bool = False,
        on_ok: JsonCallback | None = None,
        on_err: ErrorCallback | None = None,
    ) -> QNetworkReply | None:
        body: dict[str, Any] = {}
        if file_ids is not None:
            body["file_ids"] = [int(fid) for fid in file_ids]
        if all_errors:
            body["all_errors"] = True
        return self._send_json("POST", "/v1/indexer/retry", body=body, on_ok=on_ok, on_err=on_err)

    def get_logs(
        self,
        *,
        source: str = "daemon",
        tail: int = 200,
        on_ok: JsonCallback,
        on_err: ErrorCallback | None = None,
    ) -> QNetworkReply | None:
        params = urlencode({"source": source, "tail": tail})
        return self._send_json("GET", f"/v1/daemon/logs?{params}", on_ok=on_ok, on_err=on_err, tag="logs")

    def shutdown_daemon(
        self, on_ok: JsonCallback | None = None, on_err: ErrorCallback | None = None
    ) -> QNetworkReply | None:
        return self._send_json("POST", "/v1/daemon/shutdown", body={}, on_ok=on_ok, on_err=on_err, timeout_ms=3000)

    def thumb_url(
        self, file_id: int, *, size: int = 320, t: float | None = None, page: int | None = None
    ) -> str:
        params: dict[str, Any] = {"size": max(96, min(512, int(size)))}
        if t is not None:
            params["t"] = f"{t:.2f}"
        if page is not None:
            params["page"] = int(page)
        return f"/v1/files/{file_id}/thumb?{urlencode(params)}"

    def frame_url(self, file_id: int, t: float) -> str:
        return f"/v1/files/{file_id}/frame?{urlencode({'t': f'{t:.2f}'})}"

    def page_url(self, file_id: int, page: int, width: int = 1024) -> str:
        w = max(128, min(2048, int(width)))
        return f"/v1/files/{file_id}/page?{urlencode({'page': int(page), 'width': w})}"

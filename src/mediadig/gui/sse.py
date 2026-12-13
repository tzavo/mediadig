"""Streaming Server-Sent Events client over QNetworkReply (Bearer header, Last-Event-ID)."""

from __future__ import annotations

import json
from typing import Any

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QNetworkReply, QNetworkRequest

from mediadig.gui.client import DaemonClient


class SseClient(QObject):
    """Line-buffered SSE subscriber for `GET /v1/events`."""

    connected = Signal()
    event_received = Signal(str, dict, str)  # (event_name, data_dict, event_id)
    auth_failed = Signal()
    disconnected = Signal(str)

    def __init__(self, client: DaemonClient, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._client = client
        self._reply: QNetworkReply | None = None
        self._buf = bytearray()
        self._event_name: str = "message"
        self._event_id: str = ""
        self._data_lines: list[str] = []
        self._last_event_id: str | None = None
        self._connected_emitted = False
        self._stopping = False

    @property
    def last_event_id(self) -> str | None:
        return self._last_event_id

    def start(self, reset_cursor: bool = False) -> None:
        self.stop()
        if reset_cursor:
            self._last_event_id = None
        if not self._client.configured:
            return
        self._stopping = False
        self._buf.clear()
        self._reset_frame()
        self._connected_emitted = False

        reply = self._client.open_sse_request(self._last_event_id)
        self._reply = reply
        reply.metaDataChanged.connect(self._on_metadata)
        reply.readyRead.connect(self._on_ready_read)
        reply.finished.connect(self._on_finished)

    def stop(self) -> None:
        self._stopping = True
        reply = self._reply
        self._reply = None
        if reply is not None:
            try:
                reply.readyRead.disconnect(self._on_ready_read)
                reply.finished.disconnect(self._on_finished)
                reply.metaDataChanged.disconnect(self._on_metadata)
            except RuntimeError:
                pass
            if reply.isRunning():
                reply.abort()
            reply.deleteLater()
        self._buf.clear()
        self._reset_frame()

    def _reset_frame(self) -> None:
        self._event_name = "message"
        self._event_id = ""
        self._data_lines.clear()

    def _on_metadata(self) -> None:
        reply = self._reply
        if reply is None or self._stopping:
            return
        status = int(reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute) or 0)
        if status == 200 and not self._connected_emitted:
            self._connected_emitted = True
            self.connected.emit()

    def _on_ready_read(self) -> None:
        reply = self._reply
        if reply is None or self._stopping:
            return
        if not self._connected_emitted:
            status = int(reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute) or 0)
            if status == 200:
                self._connected_emitted = True
                self.connected.emit()
        chunk = bytes(reply.readAll())
        if not chunk:
            return
        self._buf.extend(chunk)
        self._drain_lines()

    def _drain_lines(self) -> None:
        while True:
            nl = self._buf.find(b"\n")
            if nl < 0:
                break
            raw_line = bytes(self._buf[:nl])
            del self._buf[: nl + 1]
            if raw_line.endswith(b"\r"):
                raw_line = raw_line[:-1]
            self._process_line(raw_line.decode("utf-8", errors="replace"))

    def _process_line(self, line: str) -> None:
        if line == "":
            self._dispatch_frame()
            return
        if line.startswith(":"):
            return
        if ":" in line:
            field, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field, value = line, ""
        if field == "event":
            self._event_name = value or "message"
        elif field == "data":
            self._data_lines.append(value)
        elif field == "id":
            self._event_id = value

    def _dispatch_frame(self) -> None:
        if not self._data_lines:
            self._reset_frame()
            return
        raw_data = "\n".join(self._data_lines)
        event_name = self._event_name
        event_id = self._event_id
        if event_id:
            self._last_event_id = event_id
        self._reset_frame()
        try:
            payload: Any = json.loads(raw_data)
        except ValueError:
            payload = {"raw": raw_data}
        if not isinstance(payload, dict):
            payload = {"data": payload}
        self.event_received.emit(event_name, payload, event_id)

    def _on_finished(self) -> None:
        reply = self._reply
        self._reply = None
        if reply is None:
            return
        status = int(reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute) or 0)
        err_text = reply.errorString()
        leftover = bytes(reply.readAll()) if reply.isOpen() else b""
        reply.deleteLater()
        if leftover and not self._stopping:
            self._buf.extend(leftover)
            self._drain_lines()
        if self._stopping:
            return
        if status == 401:
            self.auth_failed.emit()
            return
        self.disconnected.emit(err_text or f"SSE closed (HTTP {status})")

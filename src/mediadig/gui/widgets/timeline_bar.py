"""Interactive video timeline scrubber displaying matched and indexed timestamp markers."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from mediadig.gui.theme import current_tokens


class TimelineBar(QWidget):
    """Sibling scrub bar below the video viewport with clickable matched-timestamp ticks."""

    seek_requested = Signal(float)  # seconds

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._duration_s: float = 0.0
        self._position_s: float = 0.0
        self._matched_t: float | None = None
        self._markers: list[float] = []
        self._dragging = False
        self.setFixedHeight(26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_duration(self, duration_s: float) -> None:
        self._duration_s = max(0.0, float(duration_s))
        self.update()

    def set_position(self, position_s: float) -> None:
        if not self._dragging:
            self._position_s = max(0.0, float(position_s))
            self.update()

    def set_markers(self, markers: list[float], matched_t: float | None = None) -> None:
        self._markers = sorted({round(float(m), 2) for m in markers if m >= 0})
        self._matched_t = matched_t
        if self._duration_s <= 0 and self._markers:
            self._duration_s = max(self._markers[-1] + 2.0, (matched_t or 0.0) + 2.0)
        self.update()

    def _track_rect(self) -> QRectF:
        margin = 8.0
        h = 6.0
        y = (self.height() - h) / 2.0
        return QRectF(margin, y, max(10.0, self.width() - margin * 2), h)

    def _x_for_time(self, t: float, track: QRectF) -> float:
        if self._duration_s <= 0:
            return track.left()
        frac = max(0.0, min(1.0, t / self._duration_s))
        return track.left() + frac * track.width()

    def _time_for_x(self, x: float) -> float:
        track = self._track_rect()
        if self._duration_s <= 0 or track.width() <= 0:
            return 0.0
        frac = max(0.0, min(1.0, (x - track.left()) / track.width()))
        return frac * self._duration_s

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            t = self._time_for_x(event.position().x())
            self._position_s = t
            self.update()
            self.seek_requested.emit(t)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            t = self._time_for_x(event.position().x())
            self._position_s = t
            self.update()
            self.seek_requested.emit(t)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        tokens = current_tokens()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        track = self._track_rect()

        bg_path = QPainterPath()
        bg_path.addRoundedRect(track, 3.0, 3.0)
        painter.fillPath(bg_path, QColor(tokens.surface_alt))
        painter.setPen(QPen(QColor(tokens.border), 1.0))
        painter.drawPath(bg_path)

        # Played fill
        pos_x = self._x_for_time(self._position_s, track)
        fill_rect = QRectF(track.left(), track.top(), max(0.0, pos_x - track.left()), track.height())
        if fill_rect.width() > 0:
            fill_path = QPainterPath()
            fill_path.addRoundedRect(fill_rect, 3.0, 3.0)
            painter.fillPath(fill_path, QColor(tokens.accent))

        # Indexed segment ticks
        painter.setPen(QPen(QColor(tokens.text_muted), 1.5))
        for m in self._markers:
            mx = self._x_for_time(m, track)
            painter.drawLine(QPointF(mx, track.top() - 3.0), QPointF(mx, track.bottom() + 3.0))

        # Highlighted matched timestamp tick
        if self._matched_t is not None:
            mx = self._x_for_time(self._matched_t, track)
            painter.setPen(QPen(QColor(tokens.ok), 2.5))
            painter.drawLine(QPointF(mx, track.top() - 5.0), QPointF(mx, track.bottom() + 5.0))

        # Playhead knob
        painter.setPen(QPen(QColor("#ffffff"), 1.5))
        painter.setBrush(QColor(tokens.accent))
        painter.drawEllipse(QPointF(pos_x, track.center().y()), 5.5, 5.5)
        painter.end()

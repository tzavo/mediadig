"""HiDPI-aware QStyledItemDelegate rendering media grid cards and compact list rows."""

from __future__ import annotations

import os

from PySide6.QtCore import QModelIndex, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem

from mediadig.gui.state import format_timestamp
from mediadig.gui.theme import ThemeTokens, current_tokens, load_icon
from mediadig.gui.thumb_cache import ThumbnailCache
from mediadig.gui.widgets.result_model import ROLE_ITEM, SearchResultItem

CARD_WIDTHS = {"S": 172, "M": 228, "L": 296}
ROW_THUMB_WIDTHS = {"S": 72, "M": 96, "L": 128}
KIND_ICON_MAP = {
    "image": "image",
    "video": "video",
    "gif": "gif",
    "pdf": "pdf",
    "docx": "document",
    "txt": "document",
}
MATCH_LABELS = {
    "both": "Both",
    "words": "Text",
    "meaning": "Meaning",
}


class ResultCardDelegate(QStyledItemDelegate):
    """Paints virtualized search result cards (grid mode) or compact rows (list mode)."""

    def __init__(self, thumb_cache: ThumbnailCache, parent=None) -> None:
        super().__init__(parent)
        self._thumbs = thumb_cache
        self._mode: str = "grid"  # "grid" | "list"
        self._card_size: str = "M"
        self._hover_gif_row: int = -1
        self._hover_gif_pixmap: QPixmap | None = None

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        self._mode = "list" if mode == "list" else "grid"

    def set_card_size(self, size: str) -> None:
        if size in CARD_WIDTHS:
            self._card_size = size

    def set_hover_gif_frame(self, row: int, pixmap: QPixmap | None) -> None:
        self._hover_gif_row = row
        self._hover_gif_pixmap = pixmap

    def thumb_target_px(self) -> int:
        widths = ROW_THUMB_WIDTHS if self._mode == "list" else CARD_WIDTHS
        return widths[self._card_size]

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        width = self.thumb_target_px()
        text_height = option.fontMetrics.height() * 3 + 4
        if self._mode == "list":
            return QSize(width + 160, max(text_height, round(width * 0.67)) + 16)
        return QSize(width, round((width - 16) * 0.64) + text_height + 24)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        item = index.data(ROLE_ITEM)
        if not isinstance(item, SearchResultItem):
            return
        tokens = current_tokens()
        dpr = max(1.0, float(painter.device().devicePixelRatioF()))
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setClipRect(option.rect, Qt.ClipOperation.IntersectClip)
        outer = option.rect.adjusted(2, 2, -2, -2)
        if selected or hovered:
            painter.setBrush(QColor(tokens.selection_bg if selected else tokens.surface_hover))
            painter.setPen(QPen(QColor(tokens.accent), 1.5) if selected else Qt.PenStyle.NoPen)
            painter.drawRoundedRect(outer, 6, 6)

        content = outer.adjusted(6, 6, -6, -6)
        text_height = option.fontMetrics.height() * 3 + 4
        if self._mode == "list":
            width = self.thumb_target_px()
            height = min(content.height(), round(width * 0.67))
            thumb = QRect(content.x(), content.y() + (content.height() - height) // 2, width, height)
            text = content.adjusted(width + 12, (content.height() - text_height) // 2, -4, 0)
        else:
            thumb = content.adjusted(0, 0, 0, -text_height - 8)
            text = content.adjusted(0, thumb.height() + 8, 0, 0)
        self._draw_thumb_box(painter, thumb, self._get_pixmap(index, item, dpr), item, tokens)
        self._draw_caption(painter, text, option, item, tokens, selected or hovered)
        painter.restore()

    def _get_pixmap(self, index: QModelIndex, item: SearchResultItem, dpr: float) -> QPixmap | None:
        if index.row() == self._hover_gif_row and self._hover_gif_pixmap is not None and not self._hover_gif_pixmap.isNull():
            return self._hover_gif_pixmap
        if item.file_id <= 0:
            return None
        size = self.thumb_target_px()
        ver = item.thumb_version
        key = self._thumbs.make_key(item.file_id, size, t=item.t, page=item.page, dpr=dpr, version=ver)
        pm = self._thumbs.get(key)
        if pm is None:
            _, pm = self._thumbs.request(
                item.file_id, size=size, t=item.t, page=item.page, dpr=dpr, version=ver
            )
        return pm

    def _draw_caption(
        self,
        painter: QPainter,
        rect: QRect,
        option: QStyleOptionViewItem,
        item: SearchResultItem,
        tokens: ThemeTokens,
        active: bool,
    ) -> None:
        fm = option.fontMetrics
        line = QRect(rect.x(), rect.y(), rect.width(), fm.height())
        align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextSingleLine
        title_font = QFont(option.font)
        title_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor(tokens.text))
        title = QFontMetrics(title_font).elidedText(item.name, Qt.TextElideMode.ElideMiddle, line.width())
        painter.drawText(line, align, title)

        line.translate(0, fm.height() + 2)
        painter.setFont(option.font)
        painter.setPen(QColor(tokens.text_muted))
        snippet = item.snippet.strip()
        if snippet and snippet not in (item.name, item.path):
            caption = fm.elidedText(snippet, Qt.TextElideMode.ElideRight, line.width())
        else:
            caption = fm.elidedText(os.path.dirname(item.path), Qt.TextElideMode.ElideLeft, line.width())
        painter.drawText(line, align, caption)

        line.translate(0, fm.height() + 2)
        kind = item.kind.title() if item.kind in ("image", "video") else item.kind.upper()
        location = ""
        if item.t is not None:
            location = format_timestamp(item.t)
        elif item.page is not None:
            location = f"p. {item.page}"
        match = MATCH_LABELS.get(item.match, item.match)
        if active or self._mode == "list":
            match += f" {item.score:.2f}"
        details = f"{location or kind}  ·  {match}"
        if location and fm.horizontalAdvance(f"{kind} {details}") <= line.width():
            details = f"{kind} {details}"
        painter.drawText(line, align, fm.elidedText(details, Qt.TextElideMode.ElideRight, line.width()))

    def _draw_thumb_box(
        self, painter: QPainter, rect: QRect, pm: QPixmap | None, item: SearchResultItem, tokens: ThemeTokens
    ) -> None:
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(rect), 6.0, 6.0)
        painter.save()
        painter.setClipPath(clip, Qt.ClipOperation.IntersectClip)
        painter.fillRect(rect, QColor(tokens.surface_alt))
        if pm is not None and not pm.isNull():
            logical = pm.deviceIndependentSize().toSize()
            if logical.width() > 0 and logical.height() > 0:
                scaled = logical.scaled(rect.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding)
                dx = rect.left() + (rect.width() - scaled.width()) // 2
                dy = rect.top() + (rect.height() - scaled.height()) // 2
                painter.drawPixmap(QRect(dx, dy, scaled.width(), scaled.height()), pm)
        else:
            icon_name = KIND_ICON_MAP.get(item.kind, "document")
            ic = load_icon(icon_name, tokens.text_muted, 28)
            ic_pm = ic.pixmap(28, 28)
            cx = rect.center().x() - 14
            cy = rect.center().y() - 14
            painter.drawPixmap(cx, cy, ic_pm)
        painter.restore()

"""Qt item model for mediadig search results with native file drag-out MIME support."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QAbstractListModel, QMimeData, QModelIndex, Qt, QUrl

ROLE_ITEM = int(Qt.ItemDataRole.UserRole) + 1


@dataclass(frozen=True)
class SearchResultItem:
    file_id: int
    segment_id: int | None
    root_id: int | None
    path: str
    name: str
    kind: str
    score: float
    match: str  # "both" | "words" | "meaning"
    snippet: str
    t: float | None
    page: int | None
    thumb: str | None = None
    effective_sample_rate: float | None = None
    thumb_url: str | None = None

    @property
    def thumb_version(self) -> str:
        parts: list[str] = []
        if self.thumb:
            parts.append(self.thumb)
        if self.thumb_url:
            parts.append(self.thumb_url)
        if self.segment_id is not None:
            parts.append(f"s{self.segment_id}")
        return "|".join(parts)

    @classmethod
    def from_api(cls, row: dict[str, Any]) -> SearchResultItem:
        path = str(row.get("path") or "")
        name = str(row.get("name") or os.path.basename(path))
        t_raw = row.get("t")
        page_raw = row.get("page")
        fid = row.get("file_id")
        sid = row.get("segment_id")
        rid = row.get("root_id")
        sr = row.get("effective_sample_rate")
        return cls(
            file_id=int(fid) if fid is not None else 0,
            segment_id=int(sid) if sid is not None else None,
            root_id=int(rid) if rid is not None else None,
            path=path,
            name=name,
            kind=str(row.get("kind") or "image"),
            score=float(row.get("score") or 0.0),
            match=str(row.get("match") or "words"),
            snippet=str(row.get("snippet") or ""),
            t=float(t_raw) if isinstance(t_raw, (int, float)) else None,
            page=int(page_raw) if isinstance(page_raw, int) else None,
            thumb=str(row["thumb"]) if row.get("thumb") else None,
            effective_sample_rate=float(sr) if isinstance(sr, (int, float)) else None,
            thumb_url=str(row["thumb_url"]) if row.get("thumb_url") else None,
        )


class SearchResultModel(QAbstractListModel):
    """Virtualized list/grid model supporting drag-out (`text/uri-list`) and client re-sort."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._items: list[SearchResultItem] = []
        self._original: list[SearchResultItem] = []
        self._sort_mode: str = "relevance"

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._items)

    def data(self, index: QModelIndex, role: int = int(Qt.ItemDataRole.DisplayRole)) -> Any:
        if not index.isValid() or not (0 <= index.row() < len(self._items)):
            return None
        item = self._items[index.row()]
        if role == ROLE_ITEM:
            return item
        if role == int(Qt.ItemDataRole.DisplayRole):
            return item.name
        if role == int(Qt.ItemDataRole.ToolTipRole):
            return item.path
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        base = super().flags(index)
        if index.isValid():
            return base | Qt.ItemFlag.ItemIsDragEnabled
        return base

    def mimeTypes(self) -> list[str]:
        return ["text/uri-list", "text/plain"]

    def mimeData(self, indexes: list[QModelIndex]) -> QMimeData:
        mime = QMimeData()
        urls: list[QUrl] = []
        paths: list[str] = []
        seen: set[str] = set()
        for idx in indexes:
            if idx.isValid() and 0 <= idx.row() < len(self._items):
                p = self._items[idx.row()].path
                if p and p not in seen:
                    seen.add(p)
                    urls.append(QUrl.fromLocalFile(p))
                    paths.append(p)
        if urls:
            mime.setUrls(urls)
            mime.setText("\n".join(paths))
        return mime

    def item_at(self, row: int) -> SearchResultItem | None:
        if 0 <= row < len(self._items):
            return self._items[row]
        return None

    def set_results(self, rows: list[dict[str, Any]]) -> None:
        self.beginResetModel()
        self._original = [SearchResultItem.from_api(r) for r in rows]
        self._items = self._apply_sort(self._original, self._sort_mode)
        self.endResetModel()

    def clear(self) -> None:
        self.beginResetModel()
        self._original = []
        self._items = []
        self.endResetModel()

    def set_sort_mode(self, mode: str) -> None:
        if mode == self._sort_mode:
            return
        self._sort_mode = mode
        self.beginResetModel()
        self._items = self._apply_sort(self._original, self._sort_mode)
        self.endResetModel()

    def notify_file_thumb(self, file_id: int) -> None:
        for row, item in enumerate(self._items):
            if item.file_id == file_id:
                idx = self.index(row, 0)
                self.dataChanged.emit(idx, idx, [int(Qt.ItemDataRole.DecorationRole)])

    @staticmethod
    def _apply_sort(items: list[SearchResultItem], mode: str) -> list[SearchResultItem]:
        if mode == "name":
            return sorted(items, key=lambda x: x.name.casefold())
        if mode == "kind":
            return sorted(items, key=lambda x: (x.kind, -x.score, x.name.casefold()))
        return list(items)

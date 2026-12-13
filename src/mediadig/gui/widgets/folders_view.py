"""Folders and Sampling workspace: drag-and-drop directory manager paired with SampleRateEditor."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mediadig.gui import platform_ops
from mediadig.gui.client import DaemonClient
from mediadig.gui.state import SamplingDraftModel, StatusStore, format_active_embed
from mediadig.gui.theme import load_icon
from mediadig.gui.widgets.sampling_editor import SampleRateEditor


def _find_overlap(candidate: str, existing: list[str]) -> str | None:
    cand = os.path.normcase(os.path.abspath(candidate))
    for ex in existing:
        ex_n = os.path.normcase(os.path.abspath(ex))
        if cand == ex_n:
            return None
        c_pref = cand if cand.endswith(os.sep) else cand + os.sep
        e_pref = ex_n if ex_n.endswith(os.sep) else ex_n + os.sep
        if cand.startswith(e_pref) or ex_n.startswith(c_pref):
            return ex
    return None


class FoldersView(QWidget):
    """Workspace combining indexed directories management and the hierarchical sample-rate editor."""

    def __init__(
        self,
        client: DaemonClient,
        status_store: StatusStore,
        draft: SamplingDraftModel,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._client = client
        self._store = status_store
        self._draft = draft
        self._roots: list[dict[str, Any]] = []
        self._last_roots_sig: tuple[tuple[int | None, str, bool], ...] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 10)
        root.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left panel: Indexed Directories
        left = QFrame()
        left.setObjectName("FoldersPanel")
        l_lay = QVBoxLayout(left)
        l_lay.setContentsMargins(12, 12, 12, 12)
        l_lay.setSpacing(8)

        hdr = QHBoxLayout()
        title = QLabel("Indexed Folders")
        title.setProperty("sectionTitle", True)
        self._add_btn = QPushButton("Add Folder...")
        self._add_btn.setProperty("primary", True)
        self._add_btn.setIcon(load_icon("plus", "#ffffff", 14))
        self._add_btn.clicked.connect(self._browse_add_folder)
        hdr.addWidget(title, 1)
        hdr.addWidget(self._add_btn)
        l_lay.addLayout(hdr)

        hint = QLabel("Drag folders here from your file manager or click Add Folder.")
        hint.setProperty("muted", True)
        l_lay.addWidget(hint)

        self._table = QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(["Folder", "Indexed", "Sampling", "Status"])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self._table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.verticalHeader().setVisible(False)
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._show_context_menu)
        self._table.itemSelectionChanged.connect(self._on_root_selected)
        l_lay.addWidget(self._table, 1)

        btn_row = QHBoxLayout()
        self._rescan_btn = QPushButton("Rescan")
        self._rescan_btn.setIcon(load_icon("refresh", size=14))
        self._rescan_btn.clicked.connect(self._rescan_selected)
        self._reindex_btn = QPushButton("Force Reindex")
        self._reindex_btn.clicked.connect(self._reindex_selected)
        self._remove_btn = QPushButton("Remove")
        self._remove_btn.setProperty("danger", True)
        self._remove_btn.setIcon(load_icon("trash", size=14))
        self._remove_btn.clicked.connect(self._remove_selected)
        btn_row.addWidget(self._rescan_btn)
        btn_row.addWidget(self._reindex_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self._remove_btn)
        l_lay.addLayout(btn_row)

        # Right panel: Hierarchical Sample-Rate Editor
        self._editor = SampleRateEditor(self._client, self._draft, self)

        splitter.addWidget(left)
        splitter.addWidget(self._editor)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 6)
        splitter.setSizes([470, 730])
        root.addWidget(splitter, 1)

        self._store.status_updated.connect(self._on_status_updated)
        self._draft.draft_changed.connect(self._refresh_sampling_column)
        self._update_row_buttons()

    @property
    def folders_table(self) -> QTableWidget:
        return self._table

    @property
    def sample_editor(self) -> SampleRateEditor:
        return self._editor

    def refresh_from_daemon(self) -> None:
        if not self._client.configured:
            return
        self._client.get_sample_rates(on_ok=self._draft.load_from_api, on_err=lambda _s, _m: None)
        self._client.status(on_ok=self._store.set_snapshot, on_err=lambda _s, _m: None)

    @staticmethod
    def _roots_signature(roots: list[dict[str, Any]]) -> tuple[tuple[int | None, str, bool], ...]:
        sig: list[tuple[int | None, str, bool]] = []
        for r in roots:
            raw_id = r.get("id", r.get("root_id"))
            try:
                rid = int(raw_id) if raw_id is not None else None
            except (TypeError, ValueError):
                rid = None
            sig.append((rid, str(r.get("path") or ""), bool(r.get("enabled", True))))
        return tuple(sig)

    def _on_status_updated(self, snapshot: dict[str, Any]) -> None:
        roots = snapshot.get("roots") or []
        compute = (snapshot.get("daemon") or {}).get("compute") or {}
        hw = format_active_embed(compute) if compute else ""
        self._roots = list(roots)

        sel_key = self._selected_root_key()
        self._table.blockSignals(True)
        self._table.setRowCount(len(roots))
        sel_row = -1
        for i, r in enumerate(roots):
            rid = r.get("id", r.get("root_id"))
            rkey = str(rid) if rid is not None else str(r.get("path") or "")
            path = str(r.get("path") or "")
            if rkey == sel_key:
                sel_row = i
            exists = bool(r.get("exists", True))
            disc = int(r.get("discovered", 0))
            ind = int(r.get("indexed", 0))
            errs = int(r.get("errors", 0))
            skips = int(r.get("skipped", 0))
            status_raw = str(r.get("status") or ("watching" if exists else "missing"))
            status_str = "Missing" if not exists else status_raw.capitalize()
            status_tip = f"{status_str} ({hw})" if hw and status_raw.lower() == "indexing" else (
                "Directory offline; existing index entries preserved" if not exists else status_str
            )

            name = os.path.basename(path.rstrip("/\\")) or path
            f_item = QTableWidgetItem(name)
            f_item.setToolTip(path)
            f_item.setData(Qt.ItemDataRole.UserRole, r)
            self._table.setItem(i, 0, f_item)

            count_txt = f"{ind:,} / {disc:,}"
            c_item = QTableWidgetItem(count_txt)
            if errs or skips:
                c_item.setToolTip(f"{errs} errors, {skips} skipped")
            self._table.setItem(i, 1, c_item)
            self._table.setItem(i, 2, QTableWidgetItem(self._draft.root_summary(rkey)))
            st_item = QTableWidgetItem(status_str)
            st_item.setToolTip(status_tip)
            self._table.setItem(i, 3, st_item)
            self._table.setRowHeight(i, 36)
        if sel_row >= 0:
            self._table.selectRow(sel_row)
        self._table.blockSignals(False)
        sig = self._roots_signature(self._roots)
        if sig != self._last_roots_sig:
            if self._last_roots_sig is not None:
                valid_keys = {
                    str(r.get("id", r.get("root_id")))
                    if r.get("id", r.get("root_id")) is not None
                    else str(r.get("path") or "")
                    for r in self._roots
                }
                self._draft.prune_missing_roots(valid_keys)
            self._last_roots_sig = sig
            self._editor.set_roots(self._roots)
        self._update_row_buttons()

    def _refresh_sampling_column(self) -> None:
        for i, r in enumerate(self._roots):
            if i < self._table.rowCount():
                rid = r.get("id", r.get("root_id"))
                rkey = str(rid) if rid is not None else str(r.get("path") or "")
                self._table.setItem(i, 2, QTableWidgetItem(self._draft.root_summary(rkey)))

    def _selected_root(self) -> dict[str, Any] | None:
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            return None
        row = rows[0].row()
        if 0 <= row < len(self._roots):
            return self._roots[row]
        return None

    def _selected_root_key(self) -> str | None:
        r = self._selected_root()
        if not r:
            return None
        rid = r.get("id", r.get("root_id"))
        return str(rid) if rid is not None else (str(r.get("path")) if r.get("path") else None)

    def _on_root_selected(self) -> None:
        self._update_row_buttons()
        rkey = self._selected_root_key()
        if rkey is not None:
            self._editor.select_scope(rkey)

    def _update_row_buttons(self) -> None:
        has_sel = self._selected_root() is not None
        self._rescan_btn.setEnabled(has_sel)
        self._reindex_btn.setEnabled(has_sel)
        self._remove_btn.setEnabled(has_sel)

    def _browse_add_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Add Folder to Index", str(Path.home()))
        if chosen:
            self.add_folder_path(chosen)

    def add_folder_path(self, folder: str) -> None:
        existing_paths = [str(r.get("path") or "") for r in self._roots]
        norm_cand = os.path.normcase(os.path.abspath(folder))
        if any(os.path.normcase(os.path.abspath(p)) == norm_cand for p in existing_paths):
            return
        overlap = _find_overlap(folder, existing_paths)
        if overlap is not None:
            ans = QMessageBox.question(
                self,
                "Nested Folder Detected",
                f"'{folder}' overlaps with existing folder '{overlap}'.\n"
                "Nested folders are supported; the most specific folder's sample-rate rules apply.\n\nAdd anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        if not self._client.configured:
            return
        self._client.add_root(
            folder,
            on_ok=lambda _d: self.refresh_from_daemon(),
            on_err=lambda st, msg: QMessageBox.warning(self, "Add Folder Failed", f"HTTP {st}: {msg}"),
        )

    def _rescan_selected(self) -> None:
        r = self._selected_root()
        if r is None:
            return
        rid = r.get("id", r.get("root_id"))
        self._client.indexer_scan(root_id=rid, force=False)

    def _reindex_selected(self) -> None:
        r = self._selected_root()
        if r is None:
            return
        rid = r.get("id", r.get("root_id"))
        if isinstance(rid, int):
            self._client.reindex_root(rid, include_errors=True)

    def _remove_selected(self) -> None:
        r = self._selected_root()
        if r is None:
            return
        rid = r.get("id", r.get("root_id"))
        path = str(r.get("path") or "")
        ans = QMessageBox.question(
            self,
            "Remove Indexed Folder",
            f"Remove '{path}' from mediadig's index?\n\nYour files on disk will NOT be deleted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes and isinstance(rid, int):
            self._client.delete_root(rid, on_ok=lambda _d: self.refresh_from_daemon())

    def _show_context_menu(self, pos) -> None:
        idx = self._table.indexAt(pos)
        if not idx.isValid():
            return
        self._table.selectRow(idx.row())
        r = self._selected_root()
        if r is None:
            return
        path = str(r.get("path") or "")
        rid = r.get("id", r.get("root_id"))
        rkey = str(rid) if rid is not None else path
        menu = QMenu(self)
        menu.addAction("Configure Sampling", lambda: self._editor.select_scope(rkey))
        menu.addAction("Rescan Folder", self._rescan_selected)
        menu.addAction("Force Reindex Folder", self._reindex_selected)
        menu.addAction("Reveal in File Manager", lambda: platform_ops.reveal_in_file_manager(path))
        menu.addSeparator()
        menu.addAction("Remove from Index", self._remove_selected)
        menu.exec(self._table.viewport().mapToGlobal(pos))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and os.path.isdir(url.toLocalFile()):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        added = False
        for url in event.mimeData().urls():
            if url.isLocalFile():
                p = url.toLocalFile()
                if os.path.isdir(p):
                    self.add_folder_path(p)
                    added = True
        if added:
            event.acceptProposedAction()

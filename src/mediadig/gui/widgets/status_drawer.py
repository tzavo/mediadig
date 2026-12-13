"""Index activity, file retries and logs."""

from __future__ import annotations

import os
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mediadig.gui import platform_ops
from mediadig.gui.client import DaemonClient
from mediadig.gui.state import StatusStore, extract_active_run, format_duration


class IndexerDrawer(QFrame):
    """Expandable activity panel below the current workspace."""

    close_requested = Signal()

    def __init__(
        self,
        client: DaemonClient,
        status_store: StatusStore,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("StatusDrawer")
        self._client = client
        self._store = status_store
        self._issue_rows: list[dict[str, Any]] = []
        self._log_paths: dict[str, str] = {}

        self._log_poll = QTimer(self)
        self._log_poll.setInterval(2000)
        self._log_poll.timeout.connect(self._fetch_logs)

        self._issue_search_debounce = QTimer(self)
        self._issue_search_debounce.setSingleShot(True)
        self._issue_search_debounce.setInterval(200)
        self._issue_search_debounce.timeout.connect(self.refresh_issues)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        close_btn = QPushButton("Hide")
        close_btn.clicked.connect(self.close_requested.emit)
        self._tabs = QTabWidget()
        self._tabs.setCornerWidget(close_btn)
        self._tabs.currentChanged.connect(self._on_tab_changed)
        root.addWidget(self._tabs, 1)

        # --- Tab 1: Live Activity & Per-Directory Progress ---
        act_tab = QWidget()
        act_lay = QVBoxLayout(act_tab)
        act_lay.setContentsMargins(8, 8, 8, 8)
        act_lay.setSpacing(8)

        ctrl_row = QHBoxLayout()
        self._run_summary_lbl = QLabel("Idle")
        self._pause_btn = QPushButton("Pause")
        self._pause_btn.clicked.connect(lambda: self._client.indexer_pause())
        self._resume_btn = QPushButton("Resume")
        self._resume_btn.clicked.connect(lambda: self._client.indexer_resume())
        self._scan_btn = QPushButton("Scan now")
        self._scan_btn.clicked.connect(lambda: self._client.indexer_scan(force=False))
        self._rebuild_btn = QPushButton("Rebuild index")
        self._rebuild_btn.setProperty("danger", True)
        self._rebuild_btn.clicked.connect(self._confirm_full_rebuild)
        ctrl_row.addWidget(self._run_summary_lbl, 1)
        ctrl_row.addWidget(self._pause_btn)
        ctrl_row.addWidget(self._resume_btn)
        ctrl_row.addWidget(self._scan_btn)
        ctrl_row.addWidget(self._rebuild_btn)
        act_lay.addLayout(ctrl_row)

        self._dir_table = QTableWidget(0, 7)
        self._dir_table.setHorizontalHeaderLabels(
            ["Folder", "Indexed / Total", "Pending", "Errors", "Skipped", "Status", "Action"]
        )
        self._dir_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 7):
            self._dir_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self._dir_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._dir_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._dir_table.verticalHeader().setVisible(False)
        act_lay.addWidget(self._dir_table, 1)
        self._tabs.addTab(act_tab, "Activity")

        # --- Tab 2: Failed & Skipped Files ---
        iss_tab = QWidget()
        iss_lay = QVBoxLayout(iss_tab)
        iss_lay.setContentsMargins(8, 8, 8, 8)
        iss_lay.setSpacing(6)

        flt_row = QHBoxLayout()
        self._status_filter = QComboBox()
        self._status_filter.addItem("All issues", "error,skipped")
        self._status_filter.addItem("Failed", "error")
        self._status_filter.addItem("Skipped", "skipped")
        self._status_filter.currentIndexChanged.connect(lambda _: self.refresh_issues())

        self._issue_root_filter = QComboBox()
        self._issue_root_filter.addItem("All folders", None)
        self._issue_root_filter.currentIndexChanged.connect(lambda _: self.refresh_issues())

        self._issue_search = QLineEdit()
        self._issue_search.setPlaceholderText("Filter by path or reason...")
        self._issue_search.textChanged.connect(lambda _: self._issue_search_debounce.start())

        self._retry_sel_btn = QPushButton("Retry selected")
        self._retry_sel_btn.clicked.connect(self._retry_selected)
        self._retry_all_btn = QPushButton("Retry all failed")
        self._retry_all_btn.setProperty("primary", True)
        self._retry_all_btn.clicked.connect(self._retry_all_errors)

        flt_row.addWidget(self._status_filter)
        flt_row.addWidget(self._issue_root_filter)
        flt_row.addWidget(self._issue_search, 1)
        flt_row.addWidget(self._retry_sel_btn)
        flt_row.addWidget(self._retry_all_btn)
        iss_lay.addLayout(flt_row)

        self._issues_table = QTableWidget(0, 5)
        self._issues_table.setHorizontalHeaderLabels(["Status", "File", "Kind", "Reason", "Folder"])
        self._issues_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._issues_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self._issues_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._issues_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self._issues_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        self._issues_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._issues_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._issues_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._issues_table.verticalHeader().setVisible(False)
        self._issues_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._issues_table.customContextMenuRequested.connect(self._show_issue_context_menu)
        iss_lay.addWidget(self._issues_table, 1)
        self._tabs.addTab(iss_tab, "Issues")

        # --- Tab 3: Logs ---
        log_tab = QWidget()
        log_lay = QVBoxLayout(log_tab)
        log_lay.setContentsMargins(8, 8, 8, 8)
        log_lay.setSpacing(6)

        log_hdr = QHBoxLayout()
        self._log_source = QComboBox()
        self._log_source.addItems(["daemon", "indexer", "index_embed", "query_embed"])
        self._log_source.currentIndexChanged.connect(lambda _: self._fetch_logs())
        refresh_log_btn = QPushButton("Refresh")
        refresh_log_btn.clicked.connect(self._fetch_logs)
        copy_log_btn = QPushButton("Copy Log")
        copy_log_btn.clicked.connect(lambda: platform_ops.copy_text(self._log_view.toPlainText()))
        open_log_btn = QPushButton("Open Log File")
        open_log_btn.clicked.connect(self._open_active_log_file)
        log_hdr.addWidget(QLabel("Source:"))
        log_hdr.addWidget(self._log_source)
        log_hdr.addStretch(1)
        log_hdr.addWidget(refresh_log_btn)
        log_hdr.addWidget(copy_log_btn)
        log_hdr.addWidget(open_log_btn)
        log_lay.addLayout(log_hdr)

        self._log_view = QPlainTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setMaximumBlockCount(2000)
        self._log_view.setStyleSheet("font-family: monospace; font-size: 11px;")
        log_lay.addWidget(self._log_view, 1)
        self._tabs.addTab(log_tab, "Logs")

        self._store.status_updated.connect(self._on_status_updated)
        self._store.log_appended.connect(self._on_log_appended)
        self._store.file_failed.connect(lambda _d: self.refresh_issues() if self.isVisible() else None)

    @property
    def issues_table(self) -> QTableWidget:
        return self._issues_table

    @property
    def log_view(self) -> QPlainTextEdit:
        return self._log_view

    def open_issues_tab(self, status_filter: str = "error,skipped") -> None:
        idx = self._status_filter.findData(status_filter)
        if idx >= 0:
            self._status_filter.setCurrentIndex(idx)
        self._tabs.setCurrentIndex(1)
        self.refresh_issues()

    def setVisible(self, visible: bool) -> None:
        super().setVisible(visible)
        if visible:
            self._on_tab_changed(self._tabs.currentIndex())
        else:
            self._log_poll.stop()

    def _on_tab_changed(self, idx: int) -> None:
        if not self.isVisible():
            self._log_poll.stop()
            return
        if idx == 1:
            self._log_poll.stop()
            self.refresh_issues()
        elif idx == 2:
            self._fetch_logs()
            self._log_poll.start()
        else:
            self._log_poll.stop()

    def _on_status_updated(self, snapshot: dict[str, Any]) -> None:
        daemon = snapshot.get("daemon") or {}
        self._log_paths = {str(k): str(v) for k, v in (daemon.get("log_paths") or {}).items()}

        idx = snapshot.get("indexer") or {}
        totals = idx.get("totals") or {}
        active = extract_active_run(idx)
        state = str(idx.get("state") or "idle")
        paused = bool(idx.get("paused", False)) or state == "paused"

        self._pause_btn.setVisible(not paused)
        self._resume_btn.setVisible(paused)

        summary = (
            f"State: {state} · Discovered: {totals.get('discovered', 0):,} · "
            f"Indexed: {totals.get('indexed', 0):,} · Pending: {totals.get('pending', 0):,} · "
            f"Deferred: {totals.get('deferred', 0):,} · Segments: {totals.get('segments', 0):,}"
        )
        if isinstance(active, dict) and active.get("path"):
            eta = self._store.computed_eta_s()
            eta_s = f" · ETA {format_duration(eta)}" if eta is not None else ""
            summary += f" | Active ({active.get('stage', '')}): {os.path.basename(str(active['path']))}{eta_s}"
        self._run_summary_lbl.setText(
            f"{totals.get('pending', 0):,} pending  ·  {totals.get('deferred', 0):,} deferred"
            f"  ·  {totals.get('segments', 0):,} segments"
        )
        self._run_summary_lbl.setToolTip(summary)

        roots = snapshot.get("roots") or []
        self._sync_root_filter(roots)
        self._dir_table.setRowCount(len(roots))
        for row, r in enumerate(roots):
            rid = r.get("id", r.get("root_id"))
            path = str(r.get("path") or "")
            disc = int(r.get("discovered", 0))
            ind = int(r.get("indexed", 0))
            pend = int(r.get("pending", 0))
            errs = int(r.get("errors", 0))
            skips = int(r.get("skipped", 0))
            exists = bool(r.get("exists", True))
            st = str(r.get("status") or ("watching" if exists else "missing"))

            f_item = QTableWidgetItem(path)
            f_item.setToolTip(path)
            self._dir_table.setItem(row, 0, f_item)
            self._dir_table.setItem(row, 1, QTableWidgetItem(f"{ind:,} / {disc:,}"))
            self._dir_table.setItem(row, 2, QTableWidgetItem(str(pend)))
            self._dir_table.setItem(row, 3, QTableWidgetItem(str(errs)))
            self._dir_table.setItem(row, 4, QTableWidgetItem(str(skips)))
            self._dir_table.setItem(row, 5, QTableWidgetItem(st))

            btn = QPushButton("Rescan")
            btn.clicked.connect(lambda _chk=False, root_id=rid: self._client.indexer_scan(root_id=root_id))
            self._dir_table.setCellWidget(row, 6, btn)

        issues_count = int(totals.get("errors", 0)) + int(totals.get("skipped", 0))
        self._tabs.setTabText(1, f"Issues ({issues_count})" if issues_count else "Issues")

    def _sync_root_filter(self, roots: list[dict[str, Any]]) -> None:
        prev = self._issue_root_filter.currentData()
        self._issue_root_filter.blockSignals(True)
        self._issue_root_filter.clear()
        self._issue_root_filter.addItem("All folders", None)
        for r in roots:
            rid = r.get("id", r.get("root_id"))
            path = str(r.get("path") or "")
            self._issue_root_filter.addItem(os.path.basename(path.rstrip("/\\")) or path, rid)
        if prev is not None:
            idx = self._issue_root_filter.findData(prev)
            if idx >= 0:
                self._issue_root_filter.setCurrentIndex(idx)
        self._issue_root_filter.blockSignals(False)

    def refresh_issues(self) -> None:
        if not self._client.configured:
            return
        status = str(self._status_filter.currentData() or "error,skipped")
        root_id = self._issue_root_filter.currentData()
        q = self._issue_search.text().strip()
        self._client.get_indexer_files(
            status=status,
            root_id=root_id,
            q=q,
            limit=200,
            on_ok=self._on_issues_loaded,
            on_err=lambda _s, _m: None,
        )

    def _on_issues_loaded(self, data: dict[str, Any]) -> None:
        rows = data.get("files") or data.get("items") or []
        self._issue_rows = list(rows)
        self._issues_table.setRowCount(len(rows))
        for i, f in enumerate(rows):
            path = str(f.get("path") or "")
            st = str(f.get("status") or "")
            kind = str(f.get("kind") or "")
            reason = str(f.get("error") or "")
            folder = os.path.dirname(path)
            st_item = QTableWidgetItem(st.upper())
            st_item.setData(Qt.ItemDataRole.UserRole, f.get("id", f.get("file_id")))
            self._issues_table.setItem(i, 0, st_item)
            name_item = QTableWidgetItem(os.path.basename(path))
            name_item.setToolTip(path)
            self._issues_table.setItem(i, 1, name_item)
            self._issues_table.setItem(i, 2, QTableWidgetItem(kind))
            reason_item = QTableWidgetItem(reason)
            reason_item.setToolTip(reason)
            self._issues_table.setItem(i, 3, reason_item)
            self._issues_table.setItem(i, 4, QTableWidgetItem(folder))

    def _selected_issue_ids(self) -> list[int]:
        ids: list[int] = []
        for idx in self._issues_table.selectionModel().selectedRows():
            item = self._issues_table.item(idx.row(), 0)
            if item is not None:
                val = item.data(Qt.ItemDataRole.UserRole)
                if isinstance(val, int):
                    ids.append(val)
        return ids

    def _retry_selected(self) -> None:
        ids = self._selected_issue_ids()
        if not ids:
            return
        self._client.indexer_retry(file_ids=ids, on_ok=lambda _d: self.refresh_issues())

    def _retry_all_errors(self) -> None:
        self._client.indexer_retry(all_errors=True, on_ok=lambda _d: self.refresh_issues())

    def _show_issue_context_menu(self, pos) -> None:
        idx = self._issues_table.indexAt(pos)
        if not idx.isValid() or idx.row() >= len(self._issue_rows):
            return
        row = self._issue_rows[idx.row()]
        fid = row.get("id", row.get("file_id"))
        path = str(row.get("path") or "")
        err = str(row.get("error") or "")
        menu = QMenu(self)
        if isinstance(fid, int):
            menu.addAction("Retry This File", lambda: self._client.indexer_retry(file_ids=[fid], on_ok=lambda _d: self.refresh_issues()))
        menu.addAction("Reveal in File Manager", lambda: platform_ops.reveal_in_file_manager(path))
        menu.addAction("Open File", lambda: platform_ops.open_file(path))
        menu.addAction("Copy Error Message", lambda: platform_ops.copy_text(err))
        menu.exec(self._issues_table.viewport().mapToGlobal(pos))

    def _confirm_full_rebuild(self) -> None:
        ans = QMessageBox.question(
            self,
            "Rebuild Full Index",
            "Force re-indexing of all indexed folders? Your files on disk are not modified.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self._client.indexer_scan(force=True)

    def _fetch_logs(self) -> None:
        if not self._client.configured:
            return
        src = self._log_source.currentText()
        self._client.get_logs(source=src, tail=200, on_ok=self._on_logs_loaded, on_err=lambda _s, _m: None)

    def _on_logs_loaded(self, data: dict[str, Any]) -> None:
        lines = [str(x) for x in (data.get("lines") or [])]
        self._store.set_log_lines(lines)
        self._log_view.setPlainText("\n".join(lines))
        sb = self._log_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_log_appended(self, line: str) -> None:
        if self._log_source.currentText() == "daemon":
            self._log_view.appendPlainText(line)

    def _open_active_log_file(self) -> None:
        src = self._log_source.currentText()
        path = self._log_paths.get(src)
        if path:
            platform_ops.open_file(path)

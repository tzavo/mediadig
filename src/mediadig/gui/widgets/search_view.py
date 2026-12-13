"""Search and browse workspace: debounced live query, filters, virtualized grid/list, and preview."""

from __future__ import annotations

import os
from typing import Any

from PySide6.QtCore import QEvent, QModelIndex, QPoint, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QMovie, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mediadig.gui import platform_ops
from mediadig.gui.client import DaemonClient
from mediadig.gui.state import AppSettings, StatusStore, format_timestamp
from mediadig.gui.theme import current_tokens, load_icon
from mediadig.gui.thumb_cache import ThumbnailCache
from mediadig.gui.widgets.preview_pane import PreviewInspector
from mediadig.gui.widgets.result_delegate import CARD_WIDTHS, ResultCardDelegate
from mediadig.gui.widgets.result_model import ROLE_ITEM, SearchResultItem, SearchResultModel

KIND_CHIPS: tuple[tuple[str, str, list[str]], ...] = (
    ("All", "all", []),
    ("Images", "image", ["image"]),
    ("Videos", "video", ["video"]),
    ("GIFs", "gif", ["gif"]),
    ("PDFs", "pdf", ["pdf"]),
    ("Docs", "docs", ["docx", "txt"]),
)
MAX_HOVER_GIF_BYTES = 10 * 1024 * 1024
DEFAULT_LIMIT = 50


class SearchView(QWidget):
    """Primary mediadig workspace combining search, filters, virtualized results, and side preview."""

    open_settings_requested = Signal()

    def __init__(
        self,
        client: DaemonClient,
        status_store: StatusStore,
        thumb_cache: ThumbnailCache,
        settings: AppSettings,
        *,
        enable_multimedia: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._client = client
        self._status_store = status_store
        self._thumbs = thumb_cache
        self._settings = settings
        self._query_seq = 0
        self._active_kinds: set[str] = set()
        self._similar_target: SearchResultItem | None = None
        self._hover_movie: QMovie | None = None
        self._hover_row: int = -1

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(150)
        self._debounce.timeout.connect(self.run_search)

        self._model = SearchResultModel(self)
        self._delegate = ResultCardDelegate(self._thumbs, self)
        self._thumbs.ready.connect(self._on_thumb_ready)
        self._status_store.status_updated.connect(self._sync_roots_dropdown)
        self._status_store.index_reloaded.connect(self._on_index_reloaded)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 12)
        root.setSpacing(12)
        self._intro = QWidget()
        intro = QVBoxLayout(self._intro)
        intro.setContentsMargins(0, 0, 0, 12)
        intro.setSpacing(0)
        intro.addStretch()
        self._illustration = QLabel()
        intro.addWidget(self._illustration, 0, Qt.AlignmentFlag.AlignHCenter)
        title = QLabel("Search your library")
        title.setObjectName("LibraryTitle")
        intro.addWidget(title, 0, Qt.AlignmentFlag.AlignHCenter)
        root.addWidget(self._intro, 5)

        self._header = QWidget()
        self._header.setObjectName("SearchHeader")
        header = QVBoxLayout(self._header)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)
        header_row = QHBoxLayout()
        header_row.addWidget(self._header)
        root.addLayout(header_row)
        search_row = QHBoxLayout()
        search_row.setSpacing(12)
        self._search_input = QLineEdit()
        self._search_input.setObjectName("SearchInput")
        self._search_input.setPlaceholderText("Describe a scene, search inside files, or enter a filename")
        self._search_input.setAccessibleName("Search your library")
        self._search_input.setToolTip("Focus search (Ctrl+K)")
        self._search_action = self._search_input.addAction(
            load_icon("search"), QLineEdit.ActionPosition.LeadingPosition
        )
        self._search_action.triggered.connect(self.focus_search)
        self._search_input.setClearButtonEnabled(True)
        self._search_input.textChanged.connect(self._on_query_edited)
        self._search_input.returnPressed.connect(self.run_search)
        search_row.addWidget(self._search_input, 1)

        self._view_controls = QWidget()
        controls = QHBoxLayout(self._view_controls)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(4)
        self._sort_combo = QComboBox()
        self._sort_combo.addItem("Relevance", "relevance")
        self._sort_combo.addItem("Name", "name")
        self._sort_combo.addItem("Type", "kind")
        self._sort_combo.setAccessibleName("Sort results by")
        self._sort_combo.setToolTip("Sort results by")
        self._sort_combo.currentIndexChanged.connect(self._on_sort_changed)
        controls.addWidget(self._sort_combo)
        controls.addSpacing(6)
        self._grid_btn = QToolButton()
        self._grid_btn.setProperty("flatIcon", True)
        self._grid_btn.setCheckable(True)
        self._grid_btn.setToolTip("Grid view")
        self._grid_btn.clicked.connect(lambda: self.set_view_mode("grid"))

        self._list_btn = QToolButton()
        self._list_btn.setProperty("flatIcon", True)
        self._list_btn.setCheckable(True)
        self._list_btn.setToolTip("Compact list view")
        self._list_btn.clicked.connect(lambda: self.set_view_mode("list"))

        self._size_combo = QComboBox()
        for key, label in zip(CARD_WIDTHS, ("Small", "Medium", "Large")):
            self._size_combo.addItem(label, key)
        size = self._settings.card_size
        self._size_combo.setCurrentIndex(self._size_combo.findData(size if size in CARD_WIDTHS else "M"))
        self._size_combo.setAccessibleName("Thumbnail size")
        self._size_combo.setToolTip("Thumbnail size")
        self._size_combo.currentIndexChanged.connect(lambda: self.set_card_size(self._size_combo.currentData()))

        self._preview_btn = QToolButton()
        self._preview_btn.setProperty("flatIcon", True)
        self._preview_btn.setCheckable(True)
        self._preview_btn.setChecked(True)
        self._preview_btn.setToolTip("Show preview (Space)")
        self._preview_btn.toggled.connect(self._on_preview_toggled)

        for btn in (self._grid_btn, self._list_btn, self._preview_btn):
            btn.setFixedSize(32, 32)
            btn.setIconSize(QSize(18, 18))
            btn.setAccessibleName(btn.toolTip())
        controls.addWidget(self._grid_btn)
        controls.addWidget(self._list_btn)
        controls.addWidget(self._size_combo)
        controls.addSpacing(6)
        controls.addWidget(self._preview_btn)
        search_row.addWidget(self._view_controls)
        header.addLayout(search_row)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(4)
        self._kind_buttons: dict[str, QPushButton] = {}
        for label, key, _kinds in KIND_CHIPS:
            btn = QPushButton(label)
            btn.setProperty("chip", True)
            btn.setCheckable(True)
            btn.setChecked(key == "all")
            btn.clicked.connect(lambda checked, k=key: self._on_kind_chip(k, checked))
            self._kind_buttons[key] = btn
            filter_row.addWidget(btn)

        filter_row.addStretch(1)
        self._summary_lbl = QLabel()
        self._summary_lbl.setProperty("muted", True)
        filter_row.addWidget(self._summary_lbl)
        filter_row.addSpacing(8)
        self._root_combo = QComboBox()
        self._root_combo.setAccessibleName("Search folder")
        self._root_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._root_combo.setMinimumContentsLength(9)
        self._sync_roots_dropdown(self._status_store.snapshot)
        self._root_combo.currentIndexChanged.connect(lambda _: self.run_search())
        filter_row.addWidget(self._root_combo)

        self._filters_btn = QPushButton("Filters")
        self._filters_btn.setCheckable(True)
        self._filters_btn.setObjectName("FiltersButton")
        filter_row.addWidget(self._filters_btn)
        header.addLayout(filter_row)

        options = QFrame()
        options.setObjectName("SearchOptions")
        options.hide()
        self._filters_btn.toggled.connect(options.setVisible)
        fields = QHBoxLayout(options)
        fields.setContentsMargins(12, 8, 12, 8)
        fields.setSpacing(8)
        self._match_combo = QComboBox()
        self._match_combo.addItem("Any match", "all")
        self._match_combo.addItem("Text and meaning", "both")
        self._match_combo.addItem("Text only", "words")
        self._match_combo.addItem("Meaning only", "meaning")
        self._limit_spin = QSpinBox()
        self._limit_spin.setRange(10, 200)
        self._limit_spin.setValue(DEFAULT_LIMIT)
        self._min_spin = QDoubleSpinBox()
        self._min_spin.setRange(0.0, 10.0)
        self._min_spin.setSingleStep(0.5)
        self._min_spin.setDecimals(1)
        for label, field in (
            ("Match", self._match_combo),
            ("Max results", self._limit_spin),
            ("Minimum score", self._min_spin),
        ):
            field.setAccessibleName(label)
            fields.addWidget(QLabel(label))
            fields.addWidget(field)
            fields.addStretch()
        self._match_combo.currentIndexChanged.connect(self._on_options_changed)
        self._limit_spin.valueChanged.connect(self._on_options_changed)
        self._min_spin.valueChanged.connect(self._on_options_changed)
        reset = QPushButton("Reset")
        reset.clicked.connect(self._reset_options)
        fields.addWidget(reset)
        header.addWidget(options)

        content = QWidget()
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(10)
        root.addWidget(content, 4)

        # Active "Similar to" chip banner
        self._similar_banner = QFrame()
        self._similar_banner.setObjectName("BannerInfo")
        sim_lay = QHBoxLayout(self._similar_banner)
        sim_lay.setContentsMargins(10, 5, 8, 5)
        self._similar_lbl = QLabel("")
        self._similar_lbl.setTextFormat(Qt.TextFormat.PlainText)
        self._similar_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        sim_clear = QPushButton("Clear")
        sim_clear.clicked.connect(self.clear_similar_mode)
        sim_lay.addWidget(self._similar_lbl, 1)
        sim_lay.addWidget(sim_clear)
        self._similar_banner.hide()
        body.addWidget(self._similar_banner)

        # Text-only degraded semantic banner
        self._semantic_banner = QFrame()
        self._semantic_banner.setObjectName("BannerWarn")
        sem_lay = QHBoxLayout(self._semantic_banner)
        sem_lay.setContentsMargins(10, 5, 8, 5)
        self._semantic_lbl = QLabel("Meaning search is unavailable. Showing text matches only.")
        self._semantic_lbl.setWordWrap(True)
        sem_btn = QPushButton("Settings")
        sem_btn.clicked.connect(self.open_settings_requested.emit)
        sem_lay.addWidget(self._semantic_lbl, 1)
        sem_lay.addWidget(sem_btn)
        self._semantic_banner.hide()
        body.addWidget(self._semantic_banner)

        self._message = QWidget()
        message = QVBoxLayout(self._message)
        message.addStretch(2)
        self._message_title = QLabel()
        self._message_title.setProperty("sectionTitle", True)
        self._message_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        message.addWidget(self._message_title)
        self._message_detail = QLabel()
        self._message_detail.setTextFormat(Qt.TextFormat.PlainText)
        self._message_detail.setProperty("muted", True)
        self._message_detail.setWordWrap(True)
        self._message_detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        message.addWidget(self._message_detail)
        message.addStretch(3)
        body.addWidget(self._message, 1)

        # Main splitter: virtualized QListView + PreviewInspector
        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.setChildrenCollapsible(False)
        self._splitter.setObjectName("SearchSplit")
        self._splitter.setHandleWidth(10)
        self._list_view = QListView()
        self._list_view.setObjectName("ResultsView")
        self._list_view.setModel(self._model)
        self._list_view.setItemDelegate(self._delegate)
        self._list_view.setUniformItemSizes(True)
        self._list_view.setResizeMode(QListView.ResizeMode.Adjust)
        self._list_view.setMovement(QListView.Movement.Static)
        self._list_view.setSelectionMode(QListView.SelectionMode.SingleSelection)
        self._list_view.setDragEnabled(True)
        self._list_view.setMouseTracking(True)
        self._list_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list_view.customContextMenuRequested.connect(self._show_context_menu)
        self._list_view.doubleClicked.connect(self._on_item_activated)
        self._list_view.activated.connect(self._on_item_activated)
        self._list_view.entered.connect(self._on_item_hovered)
        self._list_view.viewport().installEventFilter(self)
        self._list_view.selectionModel().currentChanged.connect(self._on_selection_changed)
        self._list_view.verticalScrollBar().valueChanged.connect(self._prefetch_viewport_thumbs)

        self._preview = PreviewInspector(
            self._client, self._settings, enable_multimedia=enable_multimedia, parent=self
        )
        self._preview.setMinimumWidth(320)
        self._preview.find_similar_requested.connect(self.start_similar_search)

        self._splitter.addWidget(self._list_view)
        self._splitter.addWidget(self._preview)
        self._splitter.setStretchFactor(0, 3)
        self._splitter.setStretchFactor(1, 2)
        self._splitter.setSizes([770, 430])
        body.addWidget(self._splitter, 1)

        self.set_view_mode(self._settings.view_mode)
        self.set_card_size(self._size_combo.currentData())
        self._install_shortcuts()
        self.refresh_icons()
        self._show_message()

    def refresh_icons(self) -> None:
        tokens = current_tokens()
        self._illustration.setPixmap(load_icon("library", tokens.accent, 104).pixmap(104, 104))
        self._search_action.setIcon(load_icon("search", tokens.text_muted, 20))
        self._filters_btn.setIcon(load_icon("filters", size=16))
        self._grid_btn.setIcon(load_icon("grid"))
        self._list_btn.setIcon(load_icon("list"))
        self._preview_btn.setIcon(load_icon("panel_right"))
        self._preview.refresh_icons()

    def _show_message(self, title: str = "", detail: str = "") -> None:
        if self._model.rowCount():
            if self._list_view.hasFocus():
                self._search_input.setFocus()
            self._model.clear()
            self._preview.clear_preview()
        self._intro.setVisible(not title)
        self._header.setMaximumWidth(self.maximumWidth() if title else 720)
        self._view_controls.hide()
        self._summary_lbl.hide()
        self._splitter.hide()
        self._message_title.setText(title)
        self._message_detail.setText(detail)
        self._message.setVisible(bool(title))

    def _on_options_changed(self) -> None:
        count = sum((
            self._match_combo.currentIndex() != 0,
            self._limit_spin.value() != DEFAULT_LIMIT,
            self._min_spin.value() != 0,
        ))
        self._filters_btn.setText(f"Filters ({count})" if count else "Filters")
        self._debounce.start()

    def _reset_options(self) -> None:
        self._match_combo.setCurrentIndex(0)
        self._limit_spin.setValue(DEFAULT_LIMIT)
        self._min_spin.setValue(0)

    @property
    def search_input(self) -> QLineEdit:
        return self._search_input

    @property
    def result_model(self) -> SearchResultModel:
        return self._model

    @property
    def results_view(self) -> QListView:
        return self._list_view

    @property
    def preview_pane(self) -> PreviewInspector:
        return self._preview

    @property
    def semantic_banner(self) -> QFrame:
        return self._semantic_banner

    def _install_shortcuts(self) -> None:
        for key, action in (
            ("Space", self._toggle_preview_shortcut),
            ("Shift+Return", self.reveal_selected),
            ("Ctrl+C", self.copy_selected_file),
        ):
            shortcut = QShortcut(QKeySequence(key), self._list_view, action)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        QShortcut(QKeySequence("Ctrl+Shift+O"), self, self.reveal_selected)
        QShortcut(QKeySequence("Ctrl+Shift+C"), self, self._preview.copy_current_frame)
        QShortcut(QKeySequence("Ctrl+Alt+C"), self, self.copy_selected_path)
        escape = QShortcut(QKeySequence("Escape"), self._search_input, self._on_escape_search)
        escape.setContext(Qt.ShortcutContext.WidgetShortcut)
        down = QShortcut(QKeySequence("Down"), self._search_input, self._focus_results)
        down.setContext(Qt.ShortcutContext.WidgetShortcut)

    def _focus_results(self) -> None:
        if self._model.rowCount():
            self._list_view.setFocus()

    def focus_search(self) -> None:
        self._search_input.setFocus()
        self._search_input.selectAll()

    def _on_escape_search(self) -> None:
        if self._similar_target is not None:
            self.clear_similar_mode()
        elif self._search_input.text():
            self._search_input.clear()

    def _toggle_preview_shortcut(self) -> None:
        self._preview_btn.setChecked(not self._preview_btn.isChecked())

    def _on_preview_toggled(self, visible: bool) -> None:
        self._preview.setVisible(visible)

    def set_view_mode(self, mode: str) -> None:
        norm = "list" if mode == "list" else "grid"
        self._settings.view_mode = norm
        self._delegate.set_mode(norm)
        self._grid_btn.setChecked(norm == "grid")
        self._list_btn.setChecked(norm == "list")
        if norm == "grid":
            self._list_view.setViewMode(QListView.ViewMode.IconMode)
            self._list_view.setWrapping(True)
            self._list_view.setSpacing(4)
        else:
            self._list_view.setViewMode(QListView.ViewMode.ListMode)
            self._list_view.setWrapping(False)
            self._list_view.setSpacing(2)
        self._list_view.scheduleDelayedItemsLayout()

    def set_card_size(self, size: str) -> None:
        if size not in CARD_WIDTHS:
            return
        self._settings.card_size = size
        self._delegate.set_card_size(size)
        self._list_view.scheduleDelayedItemsLayout()

    def _on_kind_chip(self, key: str, checked: bool) -> None:
        if key == "all":
            self._active_kinds.clear()
            for k, b in self._kind_buttons.items():
                b.setChecked(k == "all")
        else:
            kind_map = {k: ks for _lbl, k, ks in KIND_CHIPS}
            if checked:
                self._active_kinds.update(kind_map[key])
            else:
                self._active_kinds.difference_update(kind_map[key])
            self._kind_buttons["all"].setChecked(not self._active_kinds)
            if not self._active_kinds:
                for k, b in self._kind_buttons.items():
                    b.setChecked(k == "all")
        self.run_search()

    def _on_sort_changed(self) -> None:
        selected = self.selected_item()
        self._model.set_sort_mode(self._sort_combo.currentData())
        if selected is not None:
            for row in range(self._model.rowCount()):
                if self._model.item_at(row) is selected:
                    self._list_view.setCurrentIndex(self._model.index(row, 0))
                    break

    def _on_query_edited(self, text: str) -> None:
        if self._similar_target is not None:
            self._set_similar_target(None)
        if text.strip():
            self._query_seq += 1
            self._debounce.start()
        else:
            self.run_search()

    def _on_index_reloaded(self) -> None:
        self._thumbs.invalidate_index()
        self._list_view.viewport().update()
        if self._search_input.text().strip() or self._similar_target is not None:
            self.run_search()
        elif self._model.rowCount() > 0:
            QTimer.singleShot(0, self._prefetch_viewport_thumbs)

    def _sync_roots_dropdown(self, snapshot: dict[str, Any]) -> None:
        roots = snapshot.get("roots") or []
        if self._root_combo.count() == len(roots) + 1 and all(
            self._root_combo.itemData(i) == r.get("id", r.get("root_id"))
            and self._root_combo.itemData(i, Qt.ItemDataRole.ToolTipRole) == r.get("path")
            for i, r in enumerate(roots, 1)
        ):
            return
        prev = self._root_combo.currentData()
        with QSignalBlocker(self._root_combo):
            self._root_combo.clear()
            self._root_combo.addItem("All folders", None)
            for i, r in enumerate(roots, 1):
                path = str(r.get("path") or "")
                label = os.path.basename(path.rstrip("/\\")) or path
                self._root_combo.addItem(label, r.get("id", r.get("root_id")))
                self._root_combo.setItemData(i, path, Qt.ItemDataRole.ToolTipRole)
            if prev is not None:
                self._root_combo.setCurrentIndex(max(0, self._root_combo.findData(prev)))
        if prev is not None and self._root_combo.currentData() is None:
            self.run_search()

    def _set_similar_target(self, item: SearchResultItem | None) -> None:
        self._similar_target = item
        self._similar_banner.setVisible(item is not None)
        self._match_combo.setEnabled(item is None)
        self._min_spin.setEnabled(item is None)

    def start_similar_search(self, item: SearchResultItem) -> None:
        if item.file_id <= 0:
            return
        self._set_similar_target(item)
        suffix = f" @ {format_timestamp(item.t)}" if item.t is not None else ""
        self._similar_lbl.setText(f"Similar to {item.name}{suffix}")
        self._similar_lbl.setToolTip(self._similar_lbl.text())
        self.run_search()

    def clear_similar_mode(self) -> None:
        self._set_similar_target(None)
        self.run_search()

    def run_search(self) -> None:
        self._debounce.stop()
        self._query_seq += 1
        seq = self._query_seq
        self._stop_hover_gif()

        q = self._search_input.text().strip()
        if not q and self._similar_target is None:
            self._client.cancel_tag("search")
            self._semantic_banner.hide()
            self._show_message()
            return
        if not self._client.configured:
            self._show_message("Waiting for a connection…")
            return

        kinds = sorted(self._active_kinds) if self._active_kinds else None
        root_id = self._root_combo.currentData()
        match_mode = str(self._match_combo.currentData() or "all")
        n = int(self._limit_spin.value())
        min_score = float(self._min_spin.value())
        if self._model.rowCount():
            self._summary_lbl.setText("Searching…")
        else:
            self._show_message("Searching…")

        if self._similar_target is not None:
            self._client.search_similar(
                self._similar_target.file_id,
                segment_id=self._similar_target.segment_id,
                n=n,
                kinds=kinds,
                root_id=root_id,
                on_ok=lambda data, s=seq: self._on_search_result(s, data),
                on_err=lambda st, msg, s=seq: self._on_search_error(s, st, msg),
            )
            return

        self._client.search(
            q,
            n=n,
            min_score=min_score,
            kinds=kinds,
            root_id=root_id,
            match=match_mode,
            on_ok=lambda data, s=seq: self._on_search_result(s, data),
            on_err=lambda st, msg, s=seq: self._on_search_error(s, st, msg),
        )

    def _on_search_result(self, seq: int, data: dict[str, Any]) -> None:
        if seq != self._query_seq:
            return
        results = data.get("results") or []
        semantic = bool(data.get("semantic", True))
        self._semantic_banner.setVisible(not semantic and self._similar_target is None)
        parsed_kinds = data.get("parsed_kinds") or []
        if not results:
            self._show_message("No matches", "Try different words or change your filters.")
            return
        self._message.hide()
        self._view_controls.show()
        self._splitter.show()
        self._model.set_results(results)
        count = len(results)
        extra = f" · {', '.join(parsed_kinds)}" if parsed_kinds else ""
        self._summary_lbl.setText(f"{count:,} result{'s' if count != 1 else ''}{extra}")
        self._summary_lbl.show()
        self._list_view.setCurrentIndex(self._model.index(0, 0))
        QTimer.singleShot(0, self._prefetch_viewport_thumbs)

    def _on_search_error(self, seq: int, status: int, message: str) -> None:
        if seq != self._query_seq:
            return
        self._semantic_banner.hide()
        self._show_message("Search failed", f"{message} (HTTP {status})" if status else message)

    def _prefetch_viewport_thumbs(self) -> None:
        count = self._model.rowCount()
        if count == 0:
            return
        vp = self._list_view.viewport().rect()
        top_idx = self._list_view.indexAt(vp.topLeft())
        bot_idx = self._list_view.indexAt(vp.bottomRight())
        start = max(0, top_idx.row() if top_idx.isValid() else 0)
        end = min(count - 1, (bot_idx.row() if bot_idx.isValid() else min(count - 1, 24)) + 8)
        dpr = max(1.0, float(self.devicePixelRatioF()))
        size = self._delegate.thumb_target_px()
        keep: set[str] = set()
        for row in range(start, end + 1):
            item = self._model.item_at(row)
            if item and item.file_id > 0:
                key, _ = self._thumbs.request(
                    item.file_id,
                    size=size,
                    t=item.t,
                    page=item.page,
                    dpr=dpr,
                    version=item.thumb_version,
                )
                keep.add(key)
        self._thumbs.cancel_except(keep)

    def _on_thumb_ready(self, key: str, _pm) -> None:
        try:
            fid = int(key.split(":", 1)[0])
        except ValueError:
            return
        self._model.notify_file_thumb(fid)

    def selected_item(self) -> SearchResultItem | None:
        idx = self._list_view.currentIndex()
        if idx.isValid():
            return self._model.item_at(idx.row())
        return None

    def _on_selection_changed(self, current: QModelIndex, _prev: QModelIndex) -> None:
        item = current.data(ROLE_ITEM) if current.isValid() else None
        if isinstance(item, SearchResultItem):
            self._preview.show_item(item)

    def _on_item_activated(self, index: QModelIndex) -> None:
        item = index.data(ROLE_ITEM) if index.isValid() else None
        if isinstance(item, SearchResultItem):
            platform_ops.open_file(
                item.path,
                kind=item.kind,
                t=item.t,
                player=self._settings.video_player,
                lead_in_s=self._settings.video_lead_in_s,
            )

    def _on_item_hovered(self, index: QModelIndex) -> None:
        row = index.row()
        if row == self._hover_row:
            return
        self._stop_hover_gif()
        item = index.data(ROLE_ITEM)
        if not isinstance(item, SearchResultItem) or item.kind != "gif":
            return
        try:
            if not os.path.isfile(item.path) or os.path.getsize(item.path) >= MAX_HOVER_GIF_BYTES:
                return
        except OSError:
            return
        movie = QMovie(item.path)
        if not movie.isValid():
            return
        self._hover_row = row
        self._hover_movie = movie
        movie.frameChanged.connect(lambda _n, r=row, m=movie: self._on_hover_gif_frame(r, m))
        movie.start()

    def _on_hover_gif_frame(self, row: int, movie: QMovie) -> None:
        if row != self._hover_row:
            return
        pm = movie.currentPixmap()
        if not pm.isNull():
            self._delegate.set_hover_gif_frame(row, pm)
            idx = self._model.index(row, 0)
            self._list_view.update(idx)

    def _stop_hover_gif(self) -> None:
        prev = self._hover_row
        self._hover_row = -1
        if self._hover_movie is not None:
            self._hover_movie.stop()
            self._hover_movie.deleteLater()
            self._hover_movie = None
        self._delegate.set_hover_gif_frame(-1, None)
        if prev >= 0 and prev < self._model.rowCount():
            self._list_view.update(self._model.index(prev, 0))

    def eventFilter(self, obj, event) -> bool:
        if obj is self._list_view.viewport() and event.type() == QEvent.Type.Leave:
            self._stop_hover_gif()
        return super().eventFilter(obj, event)

    def reveal_selected(self) -> None:
        item = self.selected_item()
        if item is not None:
            platform_ops.reveal_in_file_manager(item.path)

    def copy_selected_file(self) -> None:
        item = self.selected_item()
        if item is not None:
            platform_ops.copy_file_uri(item.path)

    def copy_selected_path(self) -> None:
        item = self.selected_item()
        if item is not None:
            platform_ops.copy_text(item.path)

    def _show_context_menu(self, pos: QPoint) -> None:
        idx = self._list_view.indexAt(pos)
        if not idx.isValid():
            return
        self._list_view.setCurrentIndex(idx)
        item = self._model.item_at(idx.row())
        if item is None:
            return
        menu = QMenu(self)
        menu.addAction("Open", lambda: self._on_item_activated(idx))
        menu.addAction("Reveal in File Manager", self.reveal_selected)
        menu.addSeparator()
        menu.addAction("Find Similar", lambda: self.start_similar_search(item))
        menu.addSeparator()
        menu.addAction("Copy File", self.copy_selected_file)
        menu.addAction("Copy Frame / Image", self._preview.copy_current_frame)
        menu.addAction("Copy Path", self.copy_selected_path)
        menu.exec(self._list_view.viewport().mapToGlobal(pos))

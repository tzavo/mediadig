"""4-level hierarchical sample-rate editor with provenance pills, bulk video helper, and dry-run preview."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mediadig.gui.client import DaemonClient
from mediadig.gui.state import (
    MAX_STEP_S,
    MIN_STEP_S,
    SamplingDraftModel,
)
from mediadig.gui.theme import load_icon

SOURCE_LABELS: dict[str, tuple[str, str]] = {
    "global_default": ("Global Default", "muted"),
    "global_ext": ("Global .ext", "accent"),
    "root_default": ("Folder Default", "meaning"),
    "root_ext": ("Folder + .ext", "ok"),
}


@dataclass
class _ExtRowWidgets:
    row: int
    ext: str
    file_type_item: QTableWidgetItem
    eff_item: QTableWidgetItem
    pill: QLabel
    chk: QCheckBox
    spin: QDoubleSpinBox
    rst: QPushButton


class SampleRateEditor(QFrame):
    """Interactive 4-level sample-rate editor (`Global Default < Global .ext < Folder Default < Folder + .ext`)."""

    applied = Signal()

    def __init__(
        self,
        client: DaemonClient,
        draft: SamplingDraftModel,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SamplingPanel")
        self._client = client
        self._draft = draft
        self._roots: list[dict[str, Any]] = []
        self._current_scope: str | None = None  # None = Global, str = root_key (canonical path or id)
        self._building_ui = False
        self._rows_built = False
        self._built_scope: str | None = None
        self._built_extensions: tuple[str, ...] = ()
        self._row_widgets: dict[str, _ExtRowWidgets] = {}

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(250)
        self._preview_timer.timeout.connect(self._request_preview)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Header + scope selector
        hdr = QHBoxLayout()
        title = QLabel("Frame Sampling Rules")
        title.setProperty("sectionTitle", True)
        hdr.addWidget(title)
        hdr.addStretch(1)
        hdr.addWidget(QLabel("Scope:"))
        self._scope_combo = QComboBox()
        self._scope_combo.setMinimumWidth(220)
        self._scope_combo.addItem("Global Defaults", None)
        self._scope_combo.currentIndexChanged.connect(self._on_scope_changed)
        hdr.addWidget(self._scope_combo)
        root.addLayout(hdr)

        sub = QLabel(
            "Precedence: Global Default < Global .ext < Folder Default < Folder + .ext  ·  Bounds: 0.25s to 60.0s  ·  Max clip duration: 10 min"
        )
        sub.setProperty("muted", True)
        sub.setWordWrap(True)
        root.addWidget(sub)

        # Scope default rate box
        def_frame = QFrame()
        def_frame.setObjectName("CardPanel")
        def_lay = QHBoxLayout(def_frame)
        def_lay.setContentsMargins(10, 8, 10, 8)
        def_lay.setSpacing(10)

        self._def_title = QLabel("Global Default Rate:")
        self._def_override_chk = QCheckBox("Override for this folder")
        self._def_override_chk.toggled.connect(self._on_folder_default_toggled)
        self._def_override_chk.hide()

        self._def_spin = QDoubleSpinBox()
        self._def_spin.setKeyboardTracking(False)
        self._def_spin.setRange(MIN_STEP_S, MAX_STEP_S)
        self._def_spin.setSingleStep(0.25)
        self._def_spin.setDecimals(2)
        self._def_spin.setSuffix(" s")
        self._def_spin.valueChanged.connect(self._on_default_spin_changed)

        self._def_fps_lbl = QLabel("0.50 fps")
        self._def_fps_lbl.setProperty("muted", True)

        self._def_source_pill = QLabel("Global Default")
        self._def_source_pill.setProperty("pill", "muted")

        self._def_reset_btn = QPushButton("Reset")
        self._def_reset_btn.setIcon(load_icon("reset", size=14))
        self._def_reset_btn.clicked.connect(self._reset_scope_default)
        self._def_reset_btn.hide()

        def_lay.addWidget(self._def_title)
        def_lay.addWidget(self._def_override_chk)
        def_lay.addWidget(self._def_spin)
        def_lay.addWidget(self._def_fps_lbl)
        def_lay.addWidget(self._def_source_pill)
        def_lay.addStretch(1)
        def_lay.addWidget(self._def_reset_btn)
        root.addWidget(def_frame)

        # Dense sampling caution banner (< 0.5s)
        self._dense_warn = QFrame()
        self._dense_warn.setObjectName("BannerWarn")
        dw_lay = QHBoxLayout(self._dense_warn)
        dw_lay.setContentsMargins(10, 5, 10, 5)
        dw_lay.addWidget(
            QLabel("Dense sampling below 0.50s extracts more frames per clip, increasing indexing time and index RAM.")
        )
        self._dense_warn.hide()
        root.addWidget(self._dense_warn)

        # Bulk video helper row
        bulk_row = QHBoxLayout()
        bulk_row.setSpacing(8)
        bulk_lbl = QLabel("All video types:")
        bulk_lbl.setToolTip("Apply one rate to .mp4, .mkv, .webm, .mov, and .m4v")
        bulk_lbl.setProperty("muted", True)
        self._bulk_spin = QDoubleSpinBox()
        self._bulk_spin.setKeyboardTracking(False)
        self._bulk_spin.setRange(MIN_STEP_S, MAX_STEP_S)
        self._bulk_spin.setSingleStep(0.25)
        self._bulk_spin.setDecimals(2)
        self._bulk_spin.setValue(2.0)
        self._bulk_spin.setSuffix(" s")
        self._bulk_apply_btn = QPushButton("Apply to All Videos")
        self._bulk_apply_btn.clicked.connect(self._apply_bulk_videos)
        self._bulk_reset_btn = QPushButton("Reset Videos")
        self._bulk_reset_btn.clicked.connect(self._reset_bulk_videos)
        bulk_row.addWidget(bulk_lbl)
        bulk_row.addWidget(self._bulk_spin)
        bulk_row.addWidget(self._bulk_apply_btn)
        bulk_row.addWidget(self._bulk_reset_btn)
        bulk_row.addStretch(1)
        root.addLayout(bulk_row)

        # Per-extension resolution table
        self._table = QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(["File Type", "Effective Rate", "Source", "Override Here"])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(44)
        root.addWidget(self._table, 1)

        # Sticky Dry-Run Impact Preview & Apply bar
        self._apply_bar = QFrame()
        self._apply_bar.setObjectName("BannerInfo")
        ab_lay = QHBoxLayout(self._apply_bar)
        ab_lay.setContentsMargins(10, 8, 10, 8)
        ab_lay.setSpacing(8)
        self._preview_lbl = QLabel("No unsaved sample-rate changes.")
        self._preview_lbl.setWordWrap(True)
        self._discard_btn = QPushButton("Discard")
        self._discard_btn.clicked.connect(self._discard_changes)
        self._apply_btn = QPushButton("Apply and Queue Re-index")
        self._apply_btn.setProperty("primary", True)
        self._apply_btn.clicked.connect(self._apply_changes)
        ab_lay.addWidget(self._preview_lbl, 1)
        ab_lay.addWidget(self._discard_btn)
        ab_lay.addWidget(self._apply_btn)
        self._apply_bar.hide()
        root.addWidget(self._apply_bar)

        self._draft.draft_changed.connect(self._on_draft_changed)
        self._rebuild_view()

    @property
    def table(self) -> QTableWidget:
        return self._table

    @property
    def preview_label(self) -> QLabel:
        return self._preview_lbl

    @property
    def apply_bar(self) -> QFrame:
        return self._apply_bar

    def set_roots(self, roots: list[dict[str, Any]]) -> None:
        self._roots = list(roots)
        prev = self._current_scope
        self._scope_combo.blockSignals(True)
        self._scope_combo.clear()
        self._scope_combo.addItem("Global Defaults", None)
        for r in self._roots:
            rid = r.get("id", r.get("root_id"))
            key = str(rid) if rid is not None else str(r.get("path") or "")
            path = str(r.get("path") or key)
            self._scope_combo.addItem(f"Folder: {path}", key)
        idx = self._scope_combo.findData(prev)
        self._scope_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._current_scope = self._scope_combo.currentData()
        self._scope_combo.blockSignals(False)
        self._rebuild_view()

    def select_scope(self, root_key: str | None) -> None:
        idx = self._scope_combo.findData(root_key)
        if idx >= 0:
            self._scope_combo.setCurrentIndex(idx)

    def _on_scope_changed(self) -> None:
        self._current_scope = self._scope_combo.currentData()
        self._rebuild_view()

    def _on_draft_changed(self) -> None:
        self._rebuild_view()
        dirty = self._draft.is_dirty()
        self._apply_bar.setVisible(dirty)
        if dirty:
            self._preview_lbl.setText("Calculating re-index impact...")
            self._preview_timer.start()
        else:
            self._preview_timer.stop()

    def _on_folder_default_toggled(self, checked: bool) -> None:
        if self._building_ui or self._current_scope is None:
            return
        if checked:
            self._draft.set_scope_default(self._current_scope, self._def_spin.value())
        else:
            self._draft.set_scope_default(self._current_scope, None)

    def _on_default_spin_changed(self, value: float) -> None:
        if self._building_ui:
            return
        if self._current_scope is None:
            self._draft.set_global_default(value)
        elif self._def_override_chk.isChecked():
            self._draft.set_scope_default(self._current_scope, value)

    def _reset_scope_default(self) -> None:
        if self._current_scope is not None:
            self._draft.set_scope_default(self._current_scope, None)

    def _apply_bulk_videos(self) -> None:
        self._draft.set_all_video_extensions(self._current_scope, self._bulk_spin.value())

    def _reset_bulk_videos(self) -> None:
        self._draft.set_all_video_extensions(self._current_scope, None)

    def _rebuild_table_rows(self, exts: tuple[str, ...]) -> None:
        for old_r in range(self._table.rowCount()):
            for old_c in (2, 3):
                old_w = self._table.cellWidget(old_r, old_c)
                if old_w is not None:
                    self._table.removeCellWidget(old_r, old_c)
                    old_w.hide()
                    old_w.deleteLater()
        self._table.clearContents()
        self._row_widgets.clear()
        self._table.setRowCount(len(exts))
        for row, ext in enumerate(exts):
            kind_tag = "GIF" if ext == ".gif" else "Video"
            ft_item = QTableWidgetItem(f"{ext} ({kind_tag})")
            self._table.setItem(row, 0, ft_item)

            eff_item = QTableWidgetItem("")
            font = eff_item.font()
            font.setBold(True)
            eff_item.setFont(font)
            self._table.setItem(row, 1, eff_item)

            pill_wrap = QWidget()
            pw_lay = QHBoxLayout(pill_wrap)
            pw_lay.setContentsMargins(6, 4, 6, 4)
            pill = QLabel("")
            pill.setProperty("pill", "muted")
            pw_lay.addWidget(pill)
            pw_lay.addStretch(1)
            self._table.setCellWidget(row, 2, pill_wrap)

            cell = QWidget()
            c_lay = QHBoxLayout(cell)
            c_lay.setContentsMargins(6, 4, 6, 4)
            c_lay.setSpacing(6)
            chk = QCheckBox("Set")
            spin = QDoubleSpinBox()
            spin.setKeyboardTracking(False)
            spin.setRange(MIN_STEP_S, MAX_STEP_S)
            spin.setSingleStep(0.25)
            spin.setDecimals(2)
            spin.setSuffix(" s")
            spin.setFixedWidth(84)
            rst = QPushButton("Reset")

            chk.toggled.connect(
                lambda state, e=ext, sp=spin: self._on_ext_toggled(e, state, sp.value())
            )
            spin.valueChanged.connect(
                lambda val, e=ext, cb=chk: self._on_ext_spin(e, val, cb.isChecked())
            )
            rst.clicked.connect(
                lambda _chk=False, e=ext: self._draft.set_ext_override(self._current_scope, e, None)
            )

            c_lay.addWidget(chk)
            c_lay.addWidget(spin)
            c_lay.addWidget(rst)
            c_lay.addStretch(1)
            self._table.setCellWidget(row, 3, cell)
            self._table.setRowHeight(row, 44)
            self._row_widgets[ext] = _ExtRowWidgets(
                row=row,
                ext=ext,
                file_type_item=ft_item,
                eff_item=eff_item,
                pill=pill,
                chk=chk,
                spin=spin,
                rst=rst,
            )
        self._rows_built = True
        self._built_scope = self._current_scope
        self._built_extensions = exts

    def _rebuild_view(self) -> None:
        self._building_ui = True
        try:
            scope = self._current_scope
            if scope is None:
                self._def_title.setText("Global Default Rate:")
                self._def_override_chk.hide()
                self._def_reset_btn.hide()
                val = self._draft.global_default()
                self._def_spin.setEnabled(True)
                if abs(self._def_spin.value() - val) > 1e-6:
                    self._def_spin.setValue(val)
                self._def_fps_lbl.setText(f"({1.0 / val:.2f} fps)")
                self._set_pill(self._def_source_pill, "Global Default", "muted")
            else:
                self._def_title.setText("Folder Default:")
                self._def_override_chk.show()
                ov = self._draft.get_scope_default_override(scope)
                is_ov = ov is not None
                if self._def_override_chk.isChecked() != is_ov:
                    self._def_override_chk.setChecked(is_ov)
                self._def_reset_btn.setVisible(is_ov)
                eff = ov if ov is not None else self._draft.global_default()
                self._def_spin.setEnabled(is_ov)
                if abs(self._def_spin.value() - eff) > 1e-6:
                    self._def_spin.setValue(eff)
                self._def_fps_lbl.setText(f"({1.0 / eff:.2f} fps)")
                if is_ov:
                    self._set_pill(self._def_source_pill, "Overridden", "meaning")
                else:
                    self._set_pill(
                        self._def_source_pill, f"Inherited from Global ({self._draft.global_default():.2g}s)", "muted"
                    )

            exts = self._draft.extensions
            if (
                not self._rows_built
                or self._built_scope != scope
                or self._built_extensions != exts
            ):
                self._rebuild_table_rows(exts)

            any_dense = self._draft.global_default() < 0.5
            for ext in exts:
                rw = self._row_widgets[ext]
                eff_rate = self._draft.resolve(scope, ext)
                if eff_rate.step_s < 0.5:
                    any_dense = True

                rw.eff_item.setText(f"{eff_rate.step_s:.2f} s/frame ({1.0 / eff_rate.step_s:.2f} fps)")

                src_text, src_style = SOURCE_LABELS.get(eff_rate.source, (eff_rate.source, "muted"))
                if eff_rate.source in ("global_ext", "root_ext"):
                    src_text = f"{'Folder' if eff_rate.source == 'root_ext' else 'Global'} {ext}"
                self._set_pill(rw.pill, src_text, src_style)

                ov_val = self._draft.get_ext_override(scope, ext)
                has_ov = ov_val is not None
                if rw.chk.isChecked() != has_ov:
                    rw.chk.setChecked(has_ov)
                target_val = ov_val if has_ov else eff_rate.step_s
                if abs(rw.spin.value() - target_val) > 1e-6:
                    rw.spin.setValue(target_val)
                rw.spin.setEnabled(has_ov)
                rw.rst.setVisible(has_ov)

            self._dense_warn.setVisible(any_dense)
        finally:
            self._building_ui = False

    def _on_ext_toggled(self, ext: str, checked: bool, spin_val: float) -> None:
        if self._building_ui:
            return
        self._draft.set_ext_override(self._current_scope, ext, spin_val if checked else None)

    def _on_ext_spin(self, ext: str, value: float, checked: bool) -> None:
        if self._building_ui or not checked:
            return
        self._draft.set_ext_override(self._current_scope, ext, value)

    def _request_preview(self) -> None:
        if not self._draft.is_dirty():
            return
        if not self._client.configured:
            self._preview_lbl.setText("Daemon offline: preview unavailable until reconnected.")
            return
        self._client.preview_sample_rates(
            self._draft.to_api_payload(),
            on_ok=self._on_preview_result,
            on_err=lambda st, msg: self._preview_lbl.setText(f"Preview error (HTTP {st}): {msg}"),
        )

    def _on_preview_result(self, data: dict[str, Any]) -> None:
        affected = int(data.get("affected_files", 0))
        untouched = int(data.get("untouched_files", 0))
        by_ext = data.get("affected_by_ext") or data.get("by_ext") or {}
        parts = [f"{cnt} {ext}" for ext, cnt in sorted(by_ext.items()) if cnt]
        detail = f" ({', '.join(parts)})" if parts else ""
        warn = " Large video batch: re-indexing may take several minutes." if affected > 500 else ""
        self._preview_lbl.setText(
            f"{affected:,} file{'s' if affected != 1 else ''}{detail} will be queued for re-indexing · "
            f"{untouched:,} unrelated files untouched.{warn}"
        )

    def _discard_changes(self) -> None:
        self._draft.discard()

    def _apply_changes(self) -> None:
        if not self._client.configured:
            return
        self._apply_btn.setEnabled(False)

        def _ok(resp: dict[str, Any]) -> None:
            self._apply_btn.setEnabled(True)
            if "sample_rates" in resp:
                self._draft.load_from_api(resp, force=True)
            else:
                self._draft.mark_saved()
            self.applied.emit()

        def _err(st: int, msg: str) -> None:
            self._apply_btn.setEnabled(True)
            self._preview_lbl.setText(f"Failed to apply (HTTP {st}): {msg}")

        self._client.put_sample_rates(self._draft.to_api_payload(), on_ok=_ok, on_err=_err)

    @staticmethod
    def _set_pill(lbl: QLabel, text: str, variant: str) -> None:
        if lbl.text() == text and lbl.property("pill") == variant:
            return
        lbl.setText(text)
        lbl.setProperty("pill", variant)
        lbl.style().unpolish(lbl)
        lbl.style().polish(lbl)

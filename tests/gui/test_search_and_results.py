"""Tests for debounced search, kind/semantic filters, virtualized Grid/List painting, drag-out MIME, and Find Similar."""

from __future__ import annotations

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import QStyleOptionViewItem

from mediadig.gui.client import DaemonClient
from mediadig.gui.state import AppSettings, StatusStore
from mediadig.gui.thumb_cache import ThumbnailCache
from mediadig.gui.widgets.result_delegate import ResultCardDelegate
from mediadig.gui.widgets.search_view import SearchView


def test_debounced_search_filters_semantic_banner_and_find_similar(
    qtbot, mock_daemon, isolated_settings: AppSettings
) -> None:
    client = DaemonClient()
    client.configure("127.0.0.1", mock_daemon.port, mock_daemon.token)
    store = StatusStore()
    store.set_snapshot(mock_daemon.status_payload)
    thumbs = ThumbnailCache(client)

    view = SearchView(client, store, thumbs, isolated_settings, enable_multimedia=False)
    qtbot.addWidget(view)
    view.resize(1100, 700)
    view.show()

    try:
        # Live debounced search populates results and requests matched-frame thumbnails.
        view.search_input.setText("cat")
        qtbot.waitUntil(lambda: view.result_model.rowCount() == 3, timeout=4000)
        assert view.semantic_banner.isVisible() is False

        # Drag-out MIME contains local file URLs.
        mime = view.result_model.mimeData([view.result_model.index(0, 0)])
        assert mime.hasUrls()
        assert mime.urls()[0].toLocalFile() == "/home/user/Videos/cat_jump.mp4"

        # Toggle Videos chip -> filters to video only.
        view._kind_buttons["video"].click()
        qtbot.waitUntil(lambda: view.result_model.rowCount() == 1, timeout=4000)
        assert view.result_model.item_at(0).kind == "video"

        # Clear back to All and simulate query embedder offline -> text-only banner becomes visible.
        mock_daemon.semantic_available = False
        view._kind_buttons["all"].click()
        qtbot.waitUntil(lambda: view.result_model.rowCount() == 3 and view.semantic_banner.isVisible(), timeout=4000)

        # Find Similar triggers POST /v1/search/similar and reverses mock results.
        first = view.result_model.item_at(0)
        assert first is not None
        view.start_similar_search(first)
        qtbot.waitUntil(
            lambda: any(m == "POST" and p == "/v1/search/similar" for m, p, _b in mock_daemon.requests)
            and view.result_model.item_at(0).file_id == 103,
            timeout=4000,
        )
    finally:
        thumbs.shutdown()
        client.close()


def test_search_preview_follows_results_and_respects_keyboard_focus(
    qtbot, mock_daemon, isolated_settings: AppSettings
) -> None:
    client = DaemonClient()
    client.configure("127.0.0.1", mock_daemon.port, mock_daemon.token)
    store = StatusStore()
    store.set_snapshot(mock_daemon.status_payload)
    thumbs = ThumbnailCache(client)
    view = SearchView(client, store, thumbs, isolated_settings, enable_multimedia=False)
    qtbot.addWidget(view)
    view.show()
    view.activateWindow()
    view.focus_search()
    try:
        qtbot.waitUntil(view.search_input.hasFocus)
        assert not view.preview_pane.isVisible()
        qtbot.keyClicks(view.search_input, "cat jumps")
        qtbot.waitUntil(view.preview_pane.isVisible)
        assert view.search_input.text() == "cat jumps"
        qtbot.keyClick(view.search_input, Qt.Key.Key_Down)
        assert view.results_view.hasFocus()
        qtbot.keyClick(view.results_view, Qt.Key.Key_Space)
        assert not view.preview_pane.isVisible()

        view._kind_buttons["gif"].click()
        qtbot.waitUntil(lambda: view.result_model.rowCount() == 0)
        assert not view.results_view.isVisible()
        view._kind_buttons["all"].click()
        qtbot.waitUntil(view.results_view.isVisible)
        assert not view.preview_pane.isVisible()
        view._preview_btn.click()
        assert view.preview_pane.isVisible()
        view.focus_search()
        qtbot.keyClick(view.search_input, Qt.Key.Key_Escape)
        assert not view.preview_pane.isVisible()
        assert not view.search_input.text()
    finally:
        thumbs.shutdown()
        client.close()


def test_delegate_paints_cleanly_at_1x_and_2x_dpr_and_thumb_lru_evicts(
    qtbot, mock_daemon
) -> None:
    client = DaemonClient()
    client.configure("127.0.0.1", mock_daemon.port, mock_daemon.token)
    # Small 1 MiB budget to exercise LRU eviction deterministically.
    cache = ThumbnailCache(client, max_bytes=1024 * 1024)
    for i in range(10):
        pm = QPixmap(300, 300)  # 360 KB each
        pm.fill(Qt.GlobalColor.darkBlue)
        cache.put(f"k{i}", pm)
    assert cache.used_bytes <= 1024 * 1024
    assert cache.get("k0") is None
    assert cache.get("k9") is not None

    from mediadig.gui.widgets.result_model import SearchResultModel

    model = SearchResultModel()
    model.set_results(mock_daemon.search_results)
    delegate = ResultCardDelegate(cache)
    try:
        for mode in ("grid", "list"):
            delegate.set_mode(mode)
            for dpr in (1.0, 2.0):
                img = QImage(int(500 * dpr), int(300 * dpr), QImage.Format.Format_ARGB32_Premultiplied)
                img.setDevicePixelRatio(dpr)
                img.fill(0)
                p = QPainter(img)
                opt = QStyleOptionViewItem()
                opt.rect = QRect(0, 0, 240 if mode == "grid" else 480, 240 if mode == "grid" else 76)
                delegate.paint(p, opt, model.index(0, 0))
                p.end()
                assert not img.isNull()
    finally:
        cache.shutdown()
        client.close()


def test_thumbnail_cache_refreshes_on_content_version_change_and_index_reloaded(
    qtbot, mock_daemon, isolated_settings: AppSettings
) -> None:
    from conftest import make_test_png

    client = DaemonClient()
    client.configure("127.0.0.1", mock_daemon.port, mock_daemon.token)
    store = StatusStore()
    store.set_snapshot(mock_daemon.status_payload)
    thumbs = ThumbnailCache(client)

    # Seed file 102 with a distinctive RED thumbnail and content version "hash_v1".
    mock_daemon.png_by_file[102] = make_test_png((210, 30, 30), size=(160, 120))
    mock_daemon.search_results[1]["thumb"] = "hash_v1"

    view = SearchView(client, store, thumbs, isolated_settings, enable_multimedia=False)
    qtbot.addWidget(view)
    view.resize(1100, 700)
    view.show()

    def _cached_pixel_for_102() -> tuple[int, int, int] | None:
        item = next((view.result_model.item_at(r) for r in range(view.result_model.rowCount()) if view.result_model.item_at(r).file_id == 102), None)
        if item is None:
            return None
        dpr = max(1.0, float(view.devicePixelRatioF()))
        key = thumbs.make_key(
            102,
            view._delegate.thumb_target_px(),
            t=item.t,
            page=item.page,
            dpr=dpr,
            version=item.thumb_version,
        )
        pm = thumbs.get(key)
        if pm is None or pm.isNull():
            return None
        c = pm.toImage().pixelColor(2, 2)
        return (c.red(), c.green(), c.blue())

    try:
        view.search_input.setText("cat")
        qtbot.waitUntil(
            lambda: (rgb := _cached_pixel_for_102()) is not None and rgb[0] > 180 and rgb[2] < 60,
            timeout=4000,
        )

        # 1. Content version token changes (same file_id=102, updated thumb hash -> BLUE image).
        key_v1 = thumbs.make_key(102, 228, version="hash_v1|s502")
        key_v2 = thumbs.make_key(102, 228, version="hash_v2|s502")
        assert key_v1 != key_v2

        mock_daemon.png_by_file[102] = make_test_png((30, 50, 220), size=(160, 120))
        mock_daemon.search_results[1]["thumb"] = "hash_v2"
        view.run_search()
        qtbot.waitUntil(
            lambda: (rgb := _cached_pixel_for_102()) is not None and rgb[2] > 180 and rgb[0] < 60,
            timeout=4000,
        )

        # 2. index.reloaded SSE with unchanged file_id and unchanged thumb hash -> epoch bumps and refetches GREEN.
        prev_epoch = thumbs.index_epoch
        mock_daemon.png_by_file[102] = make_test_png((25, 200, 45), size=(160, 120))
        store.apply_sse("index.reloaded", {"totals": mock_daemon.status_payload["indexer"]["totals"]})
        assert thumbs.index_epoch == prev_epoch + 1
        qtbot.waitUntil(
            lambda: (rgb := _cached_pixel_for_102()) is not None and rgb[1] > 170 and rgb[2] < 70,
            timeout=4000,
        )
    finally:
        thumbs.shutdown()
        client.close()

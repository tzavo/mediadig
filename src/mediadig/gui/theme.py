"""Light/dark Qt6 Fusion theme, QPalette tokens, QSS, and HiDPI tinted SVG icons."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

ICONS_DIR = Path(__file__).resolve().parent / "assets" / "icons"


@dataclass(frozen=True)
class ThemeTokens:
    name: str  # "dark" | "light"
    bg: str
    surface: str
    surface_alt: str
    surface_hover: str
    border: str
    border_strong: str
    text: str
    text_muted: str
    accent: str
    accent_hover: str
    accent_subtle: str
    ok: str
    ok_bg: str
    warn: str
    warn_bg: str
    error: str
    error_bg: str
    meaning: str
    meaning_bg: str
    words: str
    words_bg: str
    badge_dark_bg: str
    selection_bg: str


DARK_TOKENS = ThemeTokens(
    name="dark",
    bg="#14171d",
    surface="#1b1f27",
    surface_alt="#222733",
    surface_hover="#2a3040",
    border="#2c3240",
    border_strong="#3c4456",
    text="#e6e9f0",
    text_muted="#95a0b3",
    accent="#4f8ff7",
    accent_hover="#6aa1fb",
    accent_subtle="#1e314d",
    ok="#34c77b",
    ok_bg="#183529",
    warn="#f0a93b",
    warn_bg="#3a2c17",
    error="#ef5b5b",
    error_bg="#3c1d21",
    meaning="#a485f7",
    meaning_bg="#2b2247",
    words="#3db8d9",
    words_bg="#17333e",
    badge_dark_bg="rgba(16, 19, 25, 212)",
    selection_bg="#263b5e",
)

LIGHT_TOKENS = ThemeTokens(
    name="light",
    bg="#f4f6f9",
    surface="#ffffff",
    surface_alt="#eceff4",
    surface_hover="#e2e7f0",
    border="#d7dde8",
    border_strong="#bcc5d6",
    text="#191d24",
    text_muted="#5a6475",
    accent="#2563eb",
    accent_hover="#1d4ed8",
    accent_subtle="#dbeafe",
    ok="#15803d",
    ok_bg="#dcfce7",
    warn="#b45309",
    warn_bg="#fef3c7",
    error="#b91c1c",
    error_bg="#fee2e2",
    meaning="#6d28d9",
    meaning_bg="#ede9fe",
    words="#0e7490",
    words_bg="#cffafe",
    badge_dark_bg="rgba(20, 24, 32, 200)",
    selection_bg="#dbeafe",
)

_active_tokens: ThemeTokens = DARK_TOKENS


def current_tokens() -> ThemeTokens:
    return _active_tokens


def resolve_theme_name(mode: str) -> str:
    norm = (mode or "system").lower()
    if norm in ("dark", "light"):
        return norm
    try:
        scheme = QGuiApplication.styleHints().colorScheme()
        if scheme == Qt.ColorScheme.Light:
            return "light"
        if scheme == Qt.ColorScheme.Dark:
            return "dark"
    except Exception:
        pass
    return "dark"


def build_palette(t: ThemeTokens) -> QPalette:
    p = QPalette()
    p.setColor(QPalette.ColorRole.Window, QColor(t.bg))
    p.setColor(QPalette.ColorRole.WindowText, QColor(t.text))
    p.setColor(QPalette.ColorRole.Base, QColor(t.surface))
    p.setColor(QPalette.ColorRole.AlternateBase, QColor(t.surface_alt))
    p.setColor(QPalette.ColorRole.ToolTipBase, QColor(t.surface_alt))
    p.setColor(QPalette.ColorRole.ToolTipText, QColor(t.text))
    p.setColor(QPalette.ColorRole.Text, QColor(t.text))
    p.setColor(QPalette.ColorRole.PlaceholderText, QColor(t.text_muted))
    p.setColor(QPalette.ColorRole.Button, QColor(t.surface_alt))
    p.setColor(QPalette.ColorRole.ButtonText, QColor(t.text))
    p.setColor(QPalette.ColorRole.BrightText, QColor("#ffffff"))
    p.setColor(QPalette.ColorRole.Highlight, QColor(t.accent))
    p.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    p.setColor(QPalette.ColorRole.Link, QColor(t.accent))
    p.setColor(QPalette.ColorRole.Mid, QColor(t.border))
    p.setColor(QPalette.ColorRole.Dark, QColor(t.border_strong))
    disabled_text = QColor(t.text_muted)
    disabled_text.setAlpha(140)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, disabled_text)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, disabled_text)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, disabled_text)
    return p


def build_stylesheet(t: ThemeTokens) -> str:
    return f"""
    QMainWindow, QDialog {{
        background-color: {t.bg};
        color: {t.text};
    }}
    QWidget#ActivityRail {{
        background-color: {t.surface};
        border-right: 1px solid {t.border};
    }}
    QToolButton[rail="true"] {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 8px 6px;
        color: {t.text_muted};
        font-size: 12px;
        font-weight: 500;
    }}
    QToolButton[rail="true"]:hover {{
        background-color: {t.surface_hover};
        color: {t.text};
    }}
    QToolButton[rail="true"]:checked {{
        background-color: {t.accent_subtle};
        color: {t.text};
        font-weight: 600;
    }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 6px;
        padding: 5px 8px;
        color: {t.text};
        selection-background-color: {t.accent};
        selection-color: #ffffff;
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 1px solid {t.accent};
    }}
    QLabel#LibraryTitle {{
        font-size: 26px;
        font-weight: 600;
    }}
    QLineEdit#SearchInput {{
        padding: 11px 14px;
        font-size: 16px;
        border: 1px solid {t.border_strong};
        border-radius: 10px;
    }}
    QLineEdit#SearchInput:focus {{
        border-color: {t.accent};
    }}
    QWidget#SearchHeader QComboBox, QPushButton#FiltersButton {{
        background-color: transparent;
        border: 1px solid transparent;
        color: {t.text_muted};
        font-size: 13px;
        padding: 5px 8px;
        border-radius: 6px;
        min-height: 20px;
    }}
    QWidget#SearchHeader QComboBox:hover, QPushButton#FiltersButton:hover {{
        background-color: {t.surface_hover};
        color: {t.text};
    }}
    QPushButton#FiltersButton:checked {{
        background-color: {t.accent_subtle};
        color: {t.text};
    }}
    QWidget#SearchHeader QComboBox::drop-down {{
        border: none;
        width: 18px;
    }}
    QWidget#SearchHeader QComboBox::down-arrow,
    QFrame#SearchOptions QAbstractSpinBox::down-arrow {{
        image: url("{(ICONS_DIR / 'chevron_down.svg').as_posix()}");
        width: 14px;
        height: 14px;
    }}
    QFrame#SearchOptions QAbstractSpinBox::up-arrow {{
        image: url("{(ICONS_DIR / 'chevron_up.svg').as_posix()}");
        width: 14px;
        height: 14px;
    }}
    QFrame#SearchOptions {{
        background-color: {t.surface};
        border-radius: 8px;
    }}
    QFrame#SearchOptions QLabel {{
        font-size: 13px;
        color: {t.text_muted};
    }}
    QWidget#SearchHeader QFrame#SearchOptions QComboBox,
    QFrame#SearchOptions QSpinBox, QFrame#SearchOptions QDoubleSpinBox {{
        background-color: {t.bg};
        color: {t.text};
        border: 1px solid {t.border};
        min-height: 20px;
        font-size: 13px;
    }}
    QFrame#SearchOptions QAbstractSpinBox::up-button,
    QFrame#SearchOptions QAbstractSpinBox::down-button {{
        background-color: {t.surface_alt};
        border: none;
        width: 20px;
    }}
    QFrame#SearchOptions QAbstractSpinBox::up-button:hover,
    QFrame#SearchOptions QAbstractSpinBox::down-button:hover {{
        background-color: {t.surface_hover};
    }}
    QFrame#StatusDrawer QPushButton {{
        padding: 3px 8px;
        font-size: 13px;
    }}
    QFrame#PreviewPane QLabel[muted="true"] {{
        font-size: 13px;
    }}
    QPushButton {{
        background-color: {t.surface_alt};
        border: 1px solid {t.border};
        border-radius: 6px;
        padding: 5px 12px;
        color: {t.text};
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: {t.surface_hover};
        border-color: {t.border_strong};
    }}
    QPushButton:disabled {{
        color: {t.text_muted};
        border-color: {t.border};
    }}
    QPushButton[primary="true"] {{
        background-color: {t.accent};
        border-color: {t.accent};
        color: #ffffff;
        font-weight: 600;
    }}
    QPushButton[primary="true"]:hover {{
        background-color: {t.accent_hover};
    }}
    QPushButton[danger="true"] {{
        background-color: {t.error_bg};
        border-color: {t.error};
        color: {t.error};
    }}
    QPushButton[chip="true"] {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 5px 10px;
        min-height: 20px;
        color: {t.text_muted};
        font-size: 13px;
    }}
    QPushButton[chip="true"]:hover {{
        background-color: {t.surface_hover};
        color: {t.text};
    }}
    QPushButton[chip="true"]:checked {{
        background-color: {t.accent_subtle};
        color: {t.text};
    }}
    QToolButton[flatIcon="true"] {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 5px;
        padding: 4px;
        color: {t.text};
    }}
    QToolButton[flatIcon="true"]:hover {{
        background-color: {t.surface_hover};
    }}
    QToolButton[flatIcon="true"]:checked {{
        background-color: {t.accent_subtle};
    }}
    QToolButton:focus, QPushButton:focus, QWidget#SearchHeader QComboBox:focus,
    QWidget#SearchHeader QFrame#SearchOptions QComboBox:focus,
    QFrame#SearchOptions QSpinBox:focus, QFrame#SearchOptions QDoubleSpinBox:focus {{
        border-color: {t.accent};
    }}
    QFrame#CardPanel, QFrame#PreviewPane, QFrame#SamplingPanel, QFrame#FoldersPanel, QFrame#StatusDrawer {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 8px;
    }}
    QFrame#PreviewPane QPushButton {{
        padding: 4px 6px;
    }}
    QPlainTextEdit#ExtractedText {{
        padding: 2px;
        border: none;
        background-color: transparent;
    }}
    QScrollArea#PreviewScroll, QScrollArea#PreviewScroll > QWidget {{
        border: none;
        background-color: transparent;
    }}
    QFrame#StatusBarStrip {{
        background-color: {t.surface};
        border-top: 1px solid {t.border};
    }}
    QFrame#StatusBarStrip QLabel, QFrame#StatusBarStrip QToolButton {{
        font-size: 13px;
    }}
    QFrame#StatusBarStrip QToolButton {{
        padding: 3px 5px;
        color: {t.text_muted};
    }}
    QFrame#StatusBarStrip QToolButton:hover, QFrame#StatusBarStrip QToolButton#StatusActivity {{
        color: {t.text};
    }}
    QFrame#StatusBarStrip QToolButton#StatusFailed, QFrame#StatusBarStrip QToolButton#StatusRestart {{
        color: {t.error};
    }}
    QFrame#StatusDot {{
        border-radius: 4px;
        background-color: {t.text_muted};
    }}
    QFrame#StatusDot[tone="ok"] {{ background-color: {t.ok}; }}
    QFrame#StatusDot[tone="warn"] {{ background-color: {t.warn}; }}
    QFrame#StatusDot[tone="error"] {{ background-color: {t.error}; }}
    QProgressBar#StatusProgress {{
        height: 6px;
        border: none;
        border-radius: 3px;
        background-color: {t.border};
    }}
    QFrame#BannerWarn {{
        background-color: {t.warn_bg};
        border: 1px solid {t.warn};
        border-radius: 6px;
    }}
    QFrame#BannerInfo {{
        background-color: {t.accent_subtle};
        border: 1px solid {t.accent};
        border-radius: 6px;
    }}
    QFrame#BannerError {{
        background-color: {t.error_bg};
        border: 1px solid {t.error};
        border-radius: 6px;
    }}
    QLabel[muted="true"] {{
        color: {t.text_muted};
    }}
    QLabel[sectionTitle="true"] {{
        font-size: 15px;
        font-weight: 600;
        color: {t.text};
    }}
    QLabel[pill="ok"] {{
        background-color: {t.ok_bg};
        color: {t.ok};
        border: 1px solid {t.ok};
        border-radius: 10px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel[pill="warn"] {{
        background-color: {t.warn_bg};
        color: {t.warn};
        border: 1px solid {t.warn};
        border-radius: 10px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel[pill="error"] {{
        background-color: {t.error_bg};
        color: {t.error};
        border: 1px solid {t.error};
        border-radius: 10px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel[pill="accent"] {{
        background-color: {t.accent_subtle};
        color: {t.accent};
        border: 1px solid {t.accent};
        border-radius: 10px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel[pill="meaning"] {{
        background-color: {t.meaning_bg};
        color: {t.meaning};
        border: 1px solid {t.meaning};
        border-radius: 10px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel[pill="muted"] {{
        background-color: {t.surface_alt};
        color: {t.text_muted};
        border: 1px solid {t.border};
        border-radius: 10px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 500;
    }}
    QProgressBar {{
        background-color: {t.surface_alt};
        border: 1px solid {t.border};
        border-radius: 4px;
        text-align: center;
        height: 10px;
    }}
    QProgressBar::chunk {{
        background-color: {t.accent};
        border-radius: 3px;
    }}
    QTableWidget, QTableView, QListView, QTreeView {{
        background-color: {t.surface};
        alternate-background-color: {t.surface_alt};
        border: 1px solid {t.border};
        border-radius: 6px;
        gridline-color: {t.border};
        outline: none;
    }}
    QListView#ResultsView {{
        background-color: {t.bg};
        border: none;
    }}
    QHeaderView::section {{
        background-color: {t.surface_alt};
        color: {t.text_muted};
        border: none;
        border-bottom: 1px solid {t.border};
        border-right: 1px solid {t.border};
        padding: 6px 8px;
        font-weight: 600;
        font-size: 12px;
    }}
    QTabWidget::pane {{
        border: 1px solid {t.border};
        border-radius: 6px;
        background-color: {t.surface};
    }}
    QTabBar::tab {{
        background-color: {t.surface_alt};
        color: {t.text_muted};
        padding: 6px 14px;
        border: 1px solid {t.border};
        border-bottom: none;
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
        margin-right: 2px;
    }}
    QTabBar::tab:selected {{
        background-color: {t.surface};
        color: {t.text};
        font-weight: 600;
    }}
    QSplitter::handle {{
        background-color: {t.border};
    }}
    QSplitter::handle:horizontal {{
        width: 2px;
    }}
    QSplitter#SearchSplit::handle:horizontal {{
        width: 10px;
        background-color: transparent;
    }}
    QSplitter#SearchSplit::handle:horizontal:hover {{
        background-color: {t.border};
    }}
    QSplitter::handle:vertical {{
        height: 2px;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 10px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {t.border_strong};
        border-radius: 4px;
        min-height: 24px;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """


def apply_theme(app: QApplication, mode: str = "system") -> ThemeTokens:
    global _active_tokens
    resolved = resolve_theme_name(mode)
    tokens = DARK_TOKENS if resolved == "dark" else LIGHT_TOKENS
    _active_tokens = tokens
    app.setStyle("Fusion")
    app.setPalette(build_palette(tokens))
    app.setStyleSheet(build_stylesheet(tokens))
    load_icon.cache_clear()
    return tokens


def _render_svg_pixmap(svg_bytes: bytes, logical_size: int, dpr: float) -> QPixmap:
    px = max(1, int(round(logical_size * dpr)))
    pm = QPixmap(QSize(px, px))
    pm.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(svg_bytes))
    painter = QPainter(pm)
    try:
        renderer.render(painter)
    finally:
        painter.end()
    pm.setDevicePixelRatio(dpr)
    return pm


@lru_cache(maxsize=256)
def load_icon(name: str, color: str | None = None, size: int = 18) -> QIcon:
    svg_path = ICONS_DIR / f"{name}.svg"
    if not svg_path.exists():
        return QIcon()
    hex_color = color or _active_tokens.text
    raw = svg_path.read_text(encoding="utf-8").replace("currentColor", hex_color).encode("utf-8")
    icon = QIcon()
    for dpr in (1.0, 2.0):
        icon.addPixmap(_render_svg_pixmap(raw, size, dpr))
    return icon

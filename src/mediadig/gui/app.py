"""PySide6 desktop GUI application bootstrap (`mediadig gui` and `mediadig-gui`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from mediadig.gui.main_window import MainWindow
from mediadig.gui.state import AppSettings
from mediadig.gui.theme import apply_theme


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="mediadig-gui", description="mediadig desktop client")
    ap.add_argument("--data-dir", metavar="D", help="isolated data directory profile")
    ap.add_argument("--no-autostart", action="store_true", help="do not auto-launch daemon if offline")
    ap.add_argument("--minimized", action="store_true", help="start minimized to system tray when available")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Fractional HiDPI scales (1.25x, 1.5x) stay crisp instead of rounding up to 2x.
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication.instance()
    if app is None:
        app = QApplication(["mediadig"])
    assert isinstance(app, QApplication)
    app.setApplicationName("mediadig")
    app.setOrganizationName("mediadig")

    settings = AppSettings()
    apply_theme(app, settings.theme)

    data_dir = Path(args.data_dir) if args.data_dir else None
    window = MainWindow(
        data_dir=data_dir,
        autostart=not args.no_autostart,
        settings=settings,
    )
    window.start()
    if args.minimized and window.tray.is_visible:
        window.hide()
    else:
        window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

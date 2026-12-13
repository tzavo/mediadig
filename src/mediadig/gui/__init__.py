"""PySide6 desktop GUI package (lazy-imported so CLI stays Qt-free)."""

from __future__ import annotations

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    from mediadig.gui.app import main as _main

    return _main(argv)

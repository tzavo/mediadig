"""Cross-OS file reveal, timestamp-aware external open, and clipboard helpers."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QMimeData, QProcess, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication, QImage


def compute_seek_start(t: float | None, lead_in_s: float = 5.0) -> float:
    if t is None:
        return 0.0
    return max(0.0, float(t) - max(0.0, float(lead_in_s)))


def build_reveal_command(path: str | Path, platform: str | None = None) -> tuple[str, list[str]] | None:
    """Return (program, args) to highlight `path` in the OS file manager, or None to open parent."""
    plat = platform or sys.platform
    p_str = str(path)
    if plat == "win32":
        norm = p_str.replace("/", "\\")
        return ("explorer.exe", [f"/select,{norm}"])
    if plat == "darwin":
        return ("open", ["-R", p_str])
    # Linux/BSD: prefer freedesktop FileManager1 over gdbus when present so the exact file is selected.
    if shutil.which("gdbus"):
        uri = QUrl.fromLocalFile(os.path.abspath(p_str)).toString()
        escaped = uri.replace("\\", "\\\\").replace("'", "\\'")
        return (
            "gdbus",
            [
                "call",
                "--session",
                "--dest",
                "org.freedesktop.FileManager1",
                "--object-path",
                "/org/freedesktop/FileManager1",
                "--method",
                "org.freedesktop.FileManager1.ShowItems",
                f"['{escaped}']",
                "",
            ],
        )
    return None


def reveal_in_file_manager(path: str | Path) -> bool:
    cmd = build_reveal_command(path)
    if cmd is not None:
        prog, args = cmd
        ok = QProcess.startDetached(prog, args)
        if isinstance(ok, tuple):
            ok = ok[0]
        if ok:
            return True
    parent = Path(path).parent
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(parent)))


def build_video_open_command(
    path: str | Path,
    t: float | None,
    player: str = "auto",
    lead_in_s: float = 5.0,
    which_fn=shutil.which,
) -> tuple[str, list[str]] | None:
    """Return (program, args) for timestamp-aware external video players (`mpv` or `vlc`), else None."""
    if t is None:
        return None
    start = compute_seek_start(t, lead_in_s)
    pref = (player or "auto").strip().lower()
    if pref in ("system", "default", ""):
        return None
    if pref == "auto":
        for cand in ("mpv", "vlc"):
            resolved = which_fn(cand)
            if resolved:
                pref = cand
                break
        else:
            return None
    if pref == "mpv":
        resolved = which_fn("mpv") or "mpv"
        return (resolved, [f"--start={start:.1f}", "--", str(path)])
    if pref == "vlc":
        resolved = which_fn("vlc") or "vlc"
        return (resolved, [f"--start-time={start:.1f}", str(path)])
    return None


def open_file(
    path: str | Path,
    *,
    kind: str = "",
    t: float | None = None,
    player: str = "auto",
    lead_in_s: float = 5.0,
) -> bool:
    if kind == "video" and t is not None:
        cmd = build_video_open_command(path, t, player=player, lead_in_s=lead_in_s)
        if cmd is not None:
            ok = QProcess.startDetached(cmd[0], cmd[1])
            if isinstance(ok, tuple):
                ok = ok[0]
            if ok:
                return True
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def copy_file_uri(path: str | Path) -> None:
    cb = QGuiApplication.clipboard()
    if cb is None:
        return
    p_str = str(path)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(p_str)])
    mime.setText(p_str)
    cb.setMimeData(mime)


def copy_text(text: str) -> None:
    cb = QGuiApplication.clipboard()
    if cb is not None:
        cb.setText(text)


def copy_image(image: QImage) -> bool:
    if image.isNull():
        return False
    cb = QGuiApplication.clipboard()
    if cb is None:
        return False
    cb.setImage(image)
    return True

"""Tests for OS background service templates (systemd, launchd, Windows Task Scheduler)."""

from __future__ import annotations

import plistlib
import xml.etree.ElementTree as ET
from pathlib import Path

from mediadig import service


def test_systemd_unit_generation(tmp_path: Path) -> None:
    unit = service.render_systemd_unit("/usr/bin/python3", data_dir=tmp_path / "my data")
    assert "[Unit]" in unit
    assert "[Service]" in unit
    assert "Type=simple" in unit
    assert "Restart=on-failure" in unit
    assert "-m mediadig daemon --mode standalone" in unit
    assert "serve" not in unit
    assert "--data-dir" in unit


def test_launchd_plist_generation(tmp_path: Path) -> None:
    raw = service.render_launchd_plist("/opt/python/bin/python3", tmp_path / "logs", data_dir=tmp_path / "data")
    parsed = plistlib.loads(raw)
    assert parsed["Label"] == service.LAUNCHD_LABEL
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert parsed["ProgramArguments"][:5] == ["/opt/python/bin/python3", "-m", "mediadig", "daemon", "--mode"]


def test_windows_task_xml_generation_and_pythonw(tmp_path: Path) -> None:
    py_exe = tmp_path / "python.exe"
    pyw_exe = tmp_path / "pythonw.exe"
    py_exe.write_bytes(b"")
    pyw_exe.write_bytes(b"")

    xml_str = service.render_windows_task_xml(str(py_exe), data_dir=tmp_path / "data")
    root = ET.fromstring(xml_str)
    ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    cmd = root.find(".//t:Exec/t:Command", ns)
    args = root.find(".//t:Exec/t:Arguments", ns)
    assert cmd is not None and cmd.text == str(pyw_exe)
    assert args is not None and "-m mediadig daemon --mode standalone" in (args.text or "")


def test_install_and_uninstall_dry_run_all_platforms() -> None:
    for plat in ("linux", "darwin", "win32"):
        ins = service.install_service(dry_run=True, platform_name=plat)
        assert ins["platform"] == plat
        assert ins["installed"] is False
        assert ins["content"]
        rem = service.uninstall_service(dry_run=True, platform_name=plat)
        assert rem["platform"] == plat
        assert rem["removed"] is False

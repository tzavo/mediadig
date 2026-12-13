"""OS background service templates and install/uninstall helpers (systemd, launchd, Windows Task Scheduler)."""

from __future__ import annotations

import plistlib
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from mediadig import config

SERVICE_NAME = "mediadig"
LAUNCHD_LABEL = "io.mediadig.daemon"
WIN_TASK_NAME = "MediadigDaemon"


def _daemon_argv(python_exe: str, data_dir: Path | None = None) -> list[str]:
    argv = [python_exe, "-m", "mediadig", "daemon", "--mode", "standalone"]
    if data_dir is not None:
        argv += ["--data-dir", str(config.canonical_path(data_dir))]
    return argv


def render_systemd_unit(python_exe: str | None = None, data_dir: Path | None = None) -> str:
    """Generate a Linux systemd --user service unit for mediadig daemon."""
    py = python_exe or sys.executable
    exec_start = " ".join(shlex.quote(arg) for arg in _daemon_argv(py, data_dir))
    return (
        "[Unit]\n"
        "Description=Mediadig Local Media Indexing and Search Daemon\n"
        "After=default.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={exec_start}\n"
        "Restart=on-failure\n"
        "RestartSec=5\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def render_launchd_plist(
    python_exe: str | None = None,
    log_dir: Path | None = None,
    data_dir: Path | None = None,
) -> bytes:
    """Generate a macOS LaunchAgent XML plist for mediadig daemon."""
    py = python_exe or sys.executable
    logs = log_dir or config.resolve_paths(data_dir=data_dir).logs_dir
    plist_obj: dict[str, Any] = {
        "Label": LAUNCHD_LABEL,
        "ProgramArguments": _daemon_argv(py, data_dir),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "StandardOutPath": str(logs / "daemon-stdout.log"),
        "StandardErrorPath": str(logs / "daemon-stderr.log"),
    }
    return plistlib.dumps(plist_obj, fmt=plistlib.FMT_XML)


def _prefer_pythonw(python_exe: str) -> str:
    p = Path(python_exe)
    if p.name.lower() == "python.exe":
        cand = p.with_name("pythonw.exe")
        if cand.is_file():
            return str(cand)
    return python_exe


def render_windows_task_xml(python_exe: str | None = None, data_dir: Path | None = None) -> str:
    """Generate a Windows Task Scheduler XML definition for user logon startup."""
    py = _prefer_pythonw(python_exe or sys.executable)
    args = _daemon_argv(py, data_dir)[1:]
    arg_str = " ".join(f'"{a}"' if " " in a else a for a in args)
    return (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        '<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">\n'
        "  <Triggers>\n"
        "    <LogonTrigger>\n"
        "      <Enabled>true</Enabled>\n"
        "    </LogonTrigger>\n"
        "  </Triggers>\n"
        "  <Settings>\n"
        "    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n"
        "    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\n"
        "    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\n"
        "    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\n"
        "    <RestartOnFailure>\n"
        "      <Interval>PT1M</Interval>\n"
        "      <Count>3</Count>\n"
        "    </RestartOnFailure>\n"
        "  </Settings>\n"
        "  <Actions Context=\"Author\">\n"
        "    <Exec>\n"
        f"      <Command>{xml_escape(py)}</Command>\n"
        f"      <Arguments>{xml_escape(arg_str)}</Arguments>\n"
        "    </Exec>\n"
        "  </Actions>\n"
        "</Task>\n"
    )


def service_target_path(platform_name: str | None = None) -> Path:
    plat = platform_name or sys.platform
    if plat.startswith("linux"):
        return Path.home() / ".config" / "systemd" / "user" / f"{SERVICE_NAME}.service"
    if plat == "darwin":
        return Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
    if plat == "win32":
        return config.resolve_paths().data_dir / f"{WIN_TASK_NAME}.xml"
    raise RuntimeError(f"unsupported OS for background service install: {plat}")


def install_service(
    data_dir: Path | None = None,
    *,
    dry_run: bool = False,
    platform_name: str | None = None,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Install (or dry-run render) the OS background service definition for mediadig daemon."""
    plat = platform_name or sys.platform
    target = service_target_path(plat)

    if plat.startswith("linux"):
        content = render_systemd_unit(python_exe, data_dir)
        if dry_run:
            return {"platform": plat, "path": str(target), "content": content, "installed": False}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
        subprocess.run(["systemctl", "--user", "enable", "--now", f"{SERVICE_NAME}.service"], check=False)
        return {"platform": plat, "path": str(target), "installed": True}

    if plat == "darwin":
        paths = config.resolve_paths(data_dir=data_dir)
        raw = render_launchd_plist(python_exe, paths.logs_dir, data_dir)
        if dry_run:
            return {"platform": plat, "path": str(target), "content": raw.decode("utf-8"), "installed": False}
        paths.logs_dir.mkdir(parents=True, exist_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        subprocess.run(["launchctl", "unload", str(target)], check=False)
        subprocess.run(["launchctl", "load", "-w", str(target)], check=False)
        return {"platform": plat, "path": str(target), "installed": True}

    if plat == "win32":
        xml_text = render_windows_task_xml(python_exe, data_dir)
        if dry_run:
            return {"platform": plat, "task": WIN_TASK_NAME, "content": xml_text, "installed": False}
        with tempfile.NamedTemporaryFile("w", encoding="utf-16", suffix=".xml", delete=False) as tf:
            tf.write(xml_text)
            xml_path = Path(tf.name)
        try:
            r = subprocess.run(
                ["schtasks", "/Create", "/TN", WIN_TASK_NAME, "/XML", str(xml_path), "/F"],
                capture_output=True,
                text=True,
                check=False,
            )
            if r.returncode != 0:
                raise RuntimeError(r.stderr.strip() or f"schtasks failed ({r.returncode})")
        finally:
            xml_path.unlink(missing_ok=True)
        return {"platform": plat, "task": WIN_TASK_NAME, "installed": True}

    raise RuntimeError(f"unsupported OS for background service install: {plat}")


def uninstall_service(
    *,
    dry_run: bool = False,
    platform_name: str | None = None,
) -> dict[str, Any]:
    """Remove the OS background service definition for mediadig daemon."""
    plat = platform_name or sys.platform
    target = service_target_path(plat)

    if plat.startswith("linux"):
        if not dry_run:
            subprocess.run(["systemctl", "--user", "disable", "--now", f"{SERVICE_NAME}.service"], check=False)
            target.unlink(missing_ok=True)
            subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
        return {"platform": plat, "path": str(target), "removed": not dry_run}

    if plat == "darwin":
        if not dry_run:
            subprocess.run(["launchctl", "unload", "-w", str(target)], check=False)
            target.unlink(missing_ok=True)
        return {"platform": plat, "path": str(target), "removed": not dry_run}

    if plat == "win32":
        if not dry_run:
            subprocess.run(["schtasks", "/Delete", "/TN", WIN_TASK_NAME, "/F"], check=False)
        return {"platform": plat, "task": WIN_TASK_NAME, "removed": not dry_run}

    raise RuntimeError(f"unsupported OS for background service uninstall: {plat}")

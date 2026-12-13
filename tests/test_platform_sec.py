"""Tests for platform_sec and platform_proc cross-OS security and process helpers."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from mediadig import platform_proc, platform_sec


def test_atomic_write_and_read_verified_secret(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    secret_path = run_dir / "daemon.json"
    payload = b'{"port": 12345, "token": "abc"}\n'

    platform_sec.atomic_write_secret(secret_path, payload)
    assert platform_sec.read_verified_secret(secret_path) == payload

    if os.name != "nt":
        assert (run_dir.stat().st_mode & 0o777) == 0o700
        assert (secret_path.stat().st_mode & 0o777) == 0o600

    # Overwriting leaves no temp siblings behind.
    payload2 = b'{"port": 54321, "token": "xyz"}\n'
    platform_sec.atomic_write_secret(secret_path, payload2)
    assert platform_sec.read_verified_secret(secret_path) == payload2
    assert list(run_dir.iterdir()) == [secret_path]


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode and O_NOFOLLOW checks")
def test_posix_ensure_private_dir_tightens_loose_dir_and_rejects_symlink(tmp_path: Path) -> None:
    loose = tmp_path / "loose"
    loose.mkdir(mode=0o755)
    os.chmod(loose, 0o755)
    platform_sec.ensure_private_dir(loose)
    assert (loose.stat().st_mode & 0o777) == 0o700

    target = tmp_path / "real"
    target.mkdir(mode=0o700)
    link = tmp_path / "link_dir"
    link.symlink_to(target)
    with pytest.raises(PermissionError):
        platform_sec.ensure_private_dir(link)


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode and O_NOFOLLOW checks")
def test_posix_read_verified_secret_rejects_symlink_loose_perms_and_oversize(tmp_path: Path) -> None:
    real = tmp_path / "real.json"
    platform_sec.atomic_write_secret(real, b"secret")

    # Symlink rejected via O_NOFOLLOW.
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(PermissionError):
        platform_sec.read_verified_secret(link)

    # Loose permissions rejected.
    for mode in (0o644, 0o640, 0o604, 0o660):
        os.chmod(real, mode)
        with pytest.raises(PermissionError):
            platform_sec.read_verified_secret(real)

    os.chmod(real, 0o600)
    assert platform_sec.read_verified_secret(real) == b"secret"

    # Oversize rejected.
    with pytest.raises(ValueError):
        platform_sec.read_verified_secret(real, max_bytes=3)

    # Directory rejected.
    with pytest.raises(PermissionError):
        platform_sec.read_verified_secret(tmp_path)


def test_windows_sddl_and_dacl_validation_rules() -> None:
    sid = "S-1-5-21-123456789-987654321-111111111-1001"
    sddl = platform_sec._build_windows_sddl(sid)
    assert sddl == f"D:P(A;;FA;;;{sid})(A;;FA;;;SY)"
    assert "OW" not in sddl

    with pytest.raises(ValueError):
        platform_sec._build_windows_sddl("OW")

    # Valid owner + protected DACL with user + SYSTEM.
    platform_sec._validate_dacl_sids(sid, [sid, "S-1-5-18"], sid, dacl_protected=True)

    # Elevated Windows admin token default owner (BUILTIN\Administrators) allowed when in allowed_owners,
    # while DACL trustees remain strictly limited to {user_sid, SYSTEM}.
    admin_sid = "S-1-5-32-544"
    platform_sec._validate_dacl_sids(
        admin_sid, [sid, "S-1-5-18"], sid, dacl_protected=True, allowed_owners={sid, admin_sid}
    )
    with pytest.raises(PermissionError):
        platform_sec._validate_dacl_sids(
            admin_sid, [sid, admin_sid], sid, dacl_protected=True, allowed_owners={sid, admin_sid}
        )

    # Foreign owner rejected.
    with pytest.raises(PermissionError):
        platform_sec._validate_dacl_sids("S-1-5-21-other", [sid], sid, dacl_protected=True)

    # Unprotected DACL rejected.
    with pytest.raises(PermissionError):
        platform_sec._validate_dacl_sids(sid, [sid], sid, dacl_protected=False)

    # World / Users trustees rejected.
    for bad in ("S-1-1-0", "S-1-5-32-545", "S-1-5-11"):
        with pytest.raises(PermissionError):
            platform_sec._validate_dacl_sids(sid, [sid, bad], sid, dacl_protected=True)


def test_platform_proc_helpers_and_long_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    # Current PID alive; invalid/dead PIDs not alive.
    assert platform_proc.is_pid_alive(os.getpid()) is True
    assert platform_proc.is_pid_alive(0) is False
    assert platform_proc.is_pid_alive(-5) is False
    assert platform_proc.is_pid_alive(True) is False  # type: ignore[arg-type]

    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait(timeout=5)
    assert platform_proc.is_pid_alive(p.pid) is False

    # Detach and child kwargs on POSIX vs simulated Windows.
    if os.name != "nt":
        assert platform_proc.detach_popen_kwargs() == {"start_new_session": True}
        assert platform_proc.child_popen_kwargs() == {}
        monkeypatch.setattr(platform_proc, "_IS_WINDOWS", True)
        dk = platform_proc.detach_popen_kwargs()
        ck = platform_proc.child_popen_kwargs()
        assert "creationflags" in dk and "start_new_session" not in dk
        # Must NOT include DETACHED_PROCESS (0x8) alongside CREATE_NO_WINDOW (0x08000000).
        assert (dk["creationflags"] & 0x00000008) == 0
        assert (dk["creationflags"] & 0x08000000) != 0
        assert (dk["creationflags"] & 0x00000200) != 0
        assert (ck["creationflags"] & 0x08000000) != 0
        monkeypatch.setattr(platform_proc, "_IS_WINDOWS", False)

    # Extended-length path formatting and stripping.
    long_local = "C:\\" + ("a\\" * 140) + "file.png"
    prefixed = platform_proc._format_win_long_path(long_local)
    assert prefixed.startswith("\\\\?\\C:\\")
    assert platform_proc.strip_win_long_path(prefixed) == long_local

    long_unc = "\\\\server\\share\\" + ("b\\" * 140) + "clip.mp4"
    prefixed_unc = platform_proc._format_win_long_path(long_unc)
    assert prefixed_unc.startswith("\\\\?\\UNC\\server\\share\\")
    assert platform_proc.strip_win_long_path(prefixed_unc) == long_unc

    assert platform_proc.strip_win_long_path("/home/user/pic.png") == "/home/user/pic.png"

    # ChildJobGroup context manager works safely.
    with platform_proc.ChildJobGroup() as job:
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        job.assign(child)
        child.wait(timeout=5)

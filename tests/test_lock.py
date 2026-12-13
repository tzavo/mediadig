"""Tests for cross-platform non-blocking FileLock contention and crash recovery."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mediadig.lock import FileLock, LockBusyError


def test_file_lock_basic_lifecycle_and_metadata(tmp_path: Path) -> None:
    lock_path = tmp_path / "state" / "daemon.lock"
    lock = FileLock(lock_path)
    assert not lock.locked
    assert lock.acquire({"role": "daemon"}) is True
    assert lock.locked
    # Re-acquiring on the same instance is idempotent.
    assert lock.acquire() is True

    meta = json.loads(lock_path.read_text(encoding="utf-8"))
    assert meta["pid"] == os.getpid()
    assert meta["role"] == "daemon"
    assert isinstance(meta["started_at"], int)

    lock.release()
    assert not lock.locked
    # Lock file remains on disk (never unlinked while held/released).
    assert lock_path.is_file()


def test_file_lock_cross_process_contention_and_sigkill_recovery(tmp_path: Path) -> None:
    lock_path = tmp_path / "index.lock"
    holder_code = (
        "import os, sys, time; from pathlib import Path; "
        "from mediadig.lock import FileLock; "
        "lk = FileLock(Path(sys.argv[1])); "
        "assert lk.acquire({'owner': 'child'}); "
        "print(f'LOCKED {os.getpid()}', flush=True); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(lock_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    child_pid = proc.pid
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        assert line.startswith("LOCKED ")
        child_pid = int(line.split()[1])

        # Second process must not acquire and must NOT truncate lock file contents.
        contender = FileLock(lock_path)
        assert contender.acquire({"owner": "parent"}) is False
        with pytest.raises(LockBusyError):
            with contender:
                pass
        meta = json.loads(lock_path.read_text(encoding="utf-8"))
        assert meta["owner"] == "child"
        assert meta["pid"] == child_pid

        # Hard-kill holder (including venv trampoline child on Windows); OS must release lock.
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if child_pid != proc.pid:
                subprocess.run(
                    ["taskkill", "/F", "/PID", str(child_pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
        else:
            proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=5)

        deadline = time.monotonic() + 3.0
        acquired = False
        while time.monotonic() < deadline:
            if contender.acquire({"owner": "recovered"}):
                acquired = True
                break
            time.sleep(0.05)
        assert acquired
        try:
            meta2 = json.loads(lock_path.read_text(encoding="utf-8"))
            assert meta2["owner"] == "recovered"
            assert meta2["pid"] == os.getpid()
        finally:
            contender.release()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_windows_lock_uses_high_sentinel_offset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes
    from types import SimpleNamespace

    from mediadig import lock as lock_mod

    class FakeOverlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", ctypes.c_uint32),
            ("OffsetHigh", ctypes.c_uint32),
            ("hEvent", ctypes.c_void_p),
        ]

    lock_calls: list[tuple[int, int, int, int, int, int]] = []
    unlock_calls: list[tuple[int, int, int, int, int]] = []
    busy = False
    last_err = 0

    class FakeKernel32:
        def LockFileEx(self, handle, flags, reserved, nbytes_low, nbytes_high, ov_ptr):
            nonlocal last_err
            ov = ov_ptr._obj
            lock_calls.append((handle, flags, nbytes_low, nbytes_high, ov.Offset, ov.OffsetHigh))
            if busy:
                last_err = lock_mod._ERROR_LOCK_VIOLATION
                return 0
            return 1

        def UnlockFileEx(self, handle, reserved, nbytes_low, nbytes_high, ov_ptr):
            ov = ov_ptr._obj
            unlock_calls.append((handle, nbytes_low, nbytes_high, ov.Offset, ov.OffsetHigh))
            return 1

    fake_ctypes = SimpleNamespace(
        byref=ctypes.byref,
        get_last_error=lambda: last_err,
        WinError=lambda code: OSError(f"WinError {code}"),
    )
    fake_msvcrt = SimpleNamespace(get_osfhandle=lambda fd: fd + 1000)

    monkeypatch.setattr(lock_mod, "_IS_WINDOWS", True)
    monkeypatch.setattr(lock_mod, "_OVERLAPPED", FakeOverlapped, raising=False)
    monkeypatch.setattr(lock_mod, "_kernel32", FakeKernel32(), raising=False)
    monkeypatch.setattr(lock_mod, "ctypes", fake_ctypes, raising=False)
    monkeypatch.setattr(lock_mod, "msvcrt", fake_msvcrt, raising=False)

    lock_path = tmp_path / "daemon.lock"
    lk = FileLock(lock_path)
    assert lk.acquire({"role": "daemon"}) is True
    assert len(lock_calls) == 1
    _handle, flags, nlow, nhigh, offset, offset_high = lock_calls[0]
    assert flags == (lock_mod._LOCKFILE_EXCLUSIVE_LOCK | lock_mod._LOCKFILE_FAIL_IMMEDIATELY)
    assert (nlow, nhigh) == (1, 0)
    assert offset == lock_mod._WIN_LOCK_OFFSET
    assert offset > 0
    assert offset_high == 0

    # Metadata at offset 0 remains readable while the high sentinel byte is locked.
    meta = json.loads(lock_path.read_text(encoding="utf-8"))
    assert meta["role"] == "daemon"
    assert offset > len(lock_path.read_bytes())

    # Contender hitting ERROR_LOCK_VIOLATION returns False without truncating metadata.
    busy = True
    contender = FileLock(lock_path)
    assert contender.acquire({"role": "other"}) is False
    assert json.loads(lock_path.read_text(encoding="utf-8"))["role"] == "daemon"

    lk.release()
    assert len(unlock_calls) == 1
    _uhandle, unlow, unhigh, uoffset, uoffset_high = unlock_calls[0]
    assert (unlow, unhigh) == (1, 0)
    assert uoffset == offset
    assert uoffset_high == 0

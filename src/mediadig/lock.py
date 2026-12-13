"""Cross-platform non-blocking advisory single-instance file lock."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, BinaryIO

_IS_WINDOWS = os.name == "nt"
_WIN_LOCK_OFFSET = 0x7FFF_0000
_WIN_LOCK_LENGTH = 1
_LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
_LOCKFILE_EXCLUSIVE_LOCK = 0x00000002
_ERROR_LOCK_VIOLATION = 33
_ERROR_IO_PENDING = 997

if _IS_WINDOWS:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    _kernel32.LockFileEx.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_OVERLAPPED),
    ]
    _kernel32.LockFileEx.restype = wintypes.BOOL
    _kernel32.UnlockFileEx.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, ctypes.POINTER(_OVERLAPPED),
    ]
    _kernel32.UnlockFileEx.restype = wintypes.BOOL
else:
    import errno
    import fcntl


class LockBusyError(OSError):
    """Raised when an exclusive single-instance lock is already held."""


class FileLock:
    """Kernel-released non-blocking exclusive lock opened in 'a+b' mode (never truncated before lock)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._fp: BinaryIO | None = None

    @property
    def locked(self) -> bool:
        return self._fp is not None

    def acquire(self, metadata: dict[str, Any] | None = None) -> bool:
        if self._fp is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fp = open(self.path, "a+b")
        committed = False
        try:
            fd = fp.fileno()
            if _IS_WINDOWS:
                handle = msvcrt.get_osfhandle(fd)
                ov = _OVERLAPPED()
                ov.Offset = _WIN_LOCK_OFFSET
                ov.OffsetHigh = 0
                ok = _kernel32.LockFileEx(
                    handle,
                    _LOCKFILE_EXCLUSIVE_LOCK | _LOCKFILE_FAIL_IMMEDIATELY,
                    0,
                    _WIN_LOCK_LENGTH,
                    0,
                    ctypes.byref(ov),
                )
                if not ok:
                    err = ctypes.get_last_error()
                    if err in (_ERROR_LOCK_VIOLATION, _ERROR_IO_PENDING):
                        return False
                    raise ctypes.WinError(err)
            else:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
                except OSError as e:
                    if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                        return False
                    raise

            info = {"pid": os.getpid(), "started_at": int(time.time())}
            if metadata:
                info.update(metadata)
            raw = (json.dumps(info, sort_keys=True) + "\n").encode("utf-8")
            fp.seek(0)
            fp.truncate(0)
            fp.write(raw)
            fp.flush()
            try:
                os.fsync(fd)
            except OSError:
                pass
            self._fp = fp
            committed = True
            return True
        finally:
            if not committed:
                fp.close()

    def release(self) -> None:
        fp = self._fp
        if fp is None:
            return
        self._fp = None
        try:
            fd = fp.fileno()
            if _IS_WINDOWS:
                handle = msvcrt.get_osfhandle(fd)
                ov = _OVERLAPPED()
                ov.Offset = _WIN_LOCK_OFFSET
                ov.OffsetHigh = 0
                _kernel32.UnlockFileEx(handle, 0, _WIN_LOCK_LENGTH, 0, ctypes.byref(ov))
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            fp.close()

    def __enter__(self) -> FileLock:
        if not self.acquire():
            raise LockBusyError(f"lock already held: {self.path}")
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

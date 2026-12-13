"""Cross-platform process detachment, liveness probing, Win32 Job Objects, and Windows long paths."""

from __future__ import annotations

import errno
import os
import subprocess
from pathlib import Path
from typing import Any

_IS_WINDOWS = os.name == "nt"
_WIN_LONG_PATH_THRESHOLD = 248


def detach_popen_kwargs() -> dict[str, Any]:
    """Return Popen kwargs to spawn a detached background daemon without a console window."""
    if _IS_WINDOWS:
        flags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
        return {"creationflags": flags}
    return {"start_new_session": True}


def child_popen_kwargs() -> dict[str, Any]:
    """Return Popen kwargs for short-lived child tools (ffmpeg, llama-server, indexer)."""
    if _IS_WINDOWS:
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def _format_win_long_path(path_str: str) -> str:
    """Apply Windows extended-length prefix for paths near or over MAX_PATH."""
    if path_str.startswith("\\\\?\\") or path_str.startswith("\\\\.\\"):
        return path_str
    # Normalize slashes on Windows paths even if exercised on POSIX in tests.
    norm = path_str.replace("/", "\\") if _IS_WINDOWS else path_str
    if _IS_WINDOWS:
        norm = os.path.abspath(norm)
    if len(norm) < _WIN_LONG_PATH_THRESHOLD:
        return norm
    if norm.startswith("\\\\"):
        return "\\\\?\\UNC\\" + norm[2:]
    return "\\\\?\\" + norm


def win_long_path(path: Path | str) -> str:
    """Return an OS-usable path string, adding the Windows extended-length prefix when needed."""
    s = str(path)
    if not _IS_WINDOWS:
        return s
    return _format_win_long_path(s)


def strip_win_long_path(path: str) -> str:
    """Remove any Windows extended-length prefix before storing or displaying a path."""
    if path.startswith("\\\\?\\UNC\\"):
        return "\\\\" + path[8:]
    if path.startswith("\\\\?\\"):
        return path[4:]
    return path


def _posix_is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as e:
        if e.errno == errno.ESRCH:
            return False
        if e.errno == errno.EPERM:
            return True
        return False
    # Treat unreaped Linux zombies as dead.
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
        rparen = stat_text.rfind(")")
        if rparen != -1:
            fields = stat_text[rparen + 2 :].split()
            if fields and fields[0] == "Z":
                return False
    except OSError:
        pass
    return True


if _IS_WINDOWS:
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _STILL_ACTIVE = 259
    _ERROR_ACCESS_DENIED = 5
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

    def _win_is_pid_alive(pid: int) -> bool:
        handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
        try:
            code = wintypes.DWORD(0)
            if not _kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == _STILL_ACTIVE
        finally:
            _kernel32.CloseHandle(handle)


def is_pid_alive(pid: int) -> bool:
    """Return True if a process with `pid` is currently running."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if _IS_WINDOWS:
        return _win_is_pid_alive(pid)
    return _posix_is_pid_alive(pid)


class ChildJobGroup:
    """Binds spawned children to parent lifetime (Win32 JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE; POSIX no-op)."""

    def __init__(self) -> None:
        self._handle: int | None = None
        if _IS_WINDOWS:
            h = _kernel32.CreateJobObjectW(None, None)
            if h:
                info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                if _kernel32.SetInformationJobObject(
                    h,
                    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    ctypes.byref(info),
                    ctypes.sizeof(info),
                ):
                    self._handle = h
                else:
                    _kernel32.CloseHandle(h)

    def assign(self, proc: subprocess.Popen[Any]) -> None:
        if not _IS_WINDOWS or self._handle is None:
            return
        proc_handle = getattr(proc, "_handle", None)
        if proc_handle:
            _kernel32.AssignProcessToJobObject(self._handle, int(proc_handle))

    def close(self) -> None:
        if _IS_WINDOWS and self._handle is not None:
            _kernel32.CloseHandle(self._handle)
            self._handle = None

    def __enter__(self) -> ChildJobGroup:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

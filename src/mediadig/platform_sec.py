"""Cross-platform private directory and atomic secret file I/O (POSIX 0600, Windows explicit-SID DACL)."""

from __future__ import annotations

import errno
import os
import secrets
import stat
import time
from pathlib import Path

_IS_WINDOWS = os.name == "nt"
_SYSTEM_SID = "S-1-5-18"
_WIN_REPLACE_RETRIES = 5
_WIN_REPLACE_DELAY_S = 0.015


def _build_windows_sddl(user_sid: str) -> str:
    """Protected DACL granting full access solely to the explicit user SID and Local System."""
    if not user_sid or not user_sid.startswith("S-1-"):
        raise ValueError(f"invalid Windows SID: {user_sid!r}")
    return f"D:P(A;;FA;;;{user_sid})(A;;FA;;;SY)"


def _validate_dacl_sids(
    owner_sid: str,
    allow_sids: list[str],
    user_sid: str,
    dacl_protected: bool,
    *,
    allowed_owners: set[str] | None = None,
) -> None:
    """Validate owner SID, DACL protection flag, and allowed trustee SIDs."""
    owners = allowed_owners if allowed_owners is not None else {user_sid}
    if owner_sid not in owners:
        raise PermissionError(f"secret path owned by {owner_sid}, expected {sorted(owners)}")
    if not dacl_protected:
        raise PermissionError("secret path DACL is not protected against inheritance")
    allowed = {user_sid, _SYSTEM_SID}
    if not allow_sids or any(sid not in allowed for sid in allow_sids):
        raise PermissionError(f"insecure secret path DACL trustees: {allow_sids}")


# --- POSIX implementation ------------------------------------------------------

def _posix_ensure_private_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.path.islink(path.parent):
        raise PermissionError(f"refusing symlink parent directory: {path.parent}")
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        dfd = os.open(path, flags)
    except OSError as e:
        raise PermissionError(f"refusing unsafe private directory {path}: {e}") from e
    try:
        st = os.fstat(dfd)
        if not stat.S_ISDIR(st.st_mode):
            raise PermissionError(f"not a directory: {path}")
        if st.st_uid != os.geteuid():
            raise PermissionError(f"directory {path} not owned by current user")
        if (st.st_mode & 0o077) != 0:
            os.fchmod(dfd, 0o700)
            st = os.fstat(dfd)
            if (st.st_mode & 0o077) != 0:
                raise PermissionError(f"failed to tighten permissions on {path}")
    finally:
        os.close(dfd)


def _posix_atomic_write_secret(path: Path, payload: bytes) -> None:
    _posix_ensure_private_dir(path.parent)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp, flags, 0o600)
    closed = False
    try:
        os.fchmod(fd, 0o600)
        view = memoryview(payload)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write to secret file")
            written += n
        os.fsync(fd)
        os.close(fd)
        closed = True
        os.replace(tmp, path)
    except BaseException:
        if not closed:
            os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:
        dfd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def _posix_read_verified_secret(path: Path, max_bytes: int) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise PermissionError(f"refusing symlink secret file: {path}") from e
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"secret path is not a regular file: {path}")
        if st.st_uid != os.geteuid():
            raise PermissionError(f"secret file not owned by current user: {path}")
        if (st.st_mode & 0o077) != 0:
            raise PermissionError(
                f"insecure secret file permissions {oct(st.st_mode & 0o777)} on {path}"
            )
        if st.st_size > max_bytes:
            raise ValueError(f"secret file {path} exceeds {max_bytes} bytes")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, max_bytes - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"secret file {path} exceeds {max_bytes} bytes")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


# --- Windows Win32 ctypes implementation ---------------------------------------

if _IS_WINDOWS:
    import ctypes
    from ctypes import wintypes

    _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _SDDL_REVISION_1 = 1
    _TOKEN_QUERY = 0x0008
    _TOKEN_USER = 1
    _TOKEN_OWNER = 4
    _SE_FILE_OBJECT = 1
    _OWNER_SECURITY_INFORMATION = 0x00000001
    _DACL_SECURITY_INFORMATION = 0x00000004
    _PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
    _SE_DACL_PROTECTED = 0x1000
    _ACL_SIZE_INFORMATION_CLASS = 2
    _ACCESS_ALLOWED_ACE_TYPE = 0

    _GENERIC_READ = 0x80000000
    _GENERIC_WRITE = 0x40000000
    _READ_CONTROL = 0x00020000
    _WRITE_DAC = 0x00040000
    _FILE_SHARE_READ = 0x00000001
    _FILE_SHARE_WRITE = 0x00000002
    _FILE_SHARE_DELETE = 0x00000004
    _CREATE_NEW = 1
    _OPEN_EXISTING = 3
    _FILE_ATTRIBUTE_NORMAL = 0x00000080
    _FILE_ATTRIBUTE_DIRECTORY = 0x00000010
    _FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400
    _FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    _FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
    _INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF
    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    _ERROR_ALREADY_EXISTS = 183
    _ERROR_ACCESS_DENIED = 5
    _ERROR_SHARING_VIOLATION = 32
    _MOVEFILE_REPLACE_EXISTING = 0x00000001
    _MOVEFILE_WRITE_THROUGH = 0x00000008

    class _SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", wintypes.LPVOID),
            ("bInheritHandle", wintypes.BOOL),
        ]

    class _SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Sid", wintypes.LPVOID), ("Attributes", wintypes.DWORD)]

    class _TOKEN_USER_STRUCT(ctypes.Structure):
        _fields_ = [("User", _SID_AND_ATTRIBUTES)]

    class _TOKEN_OWNER_STRUCT(ctypes.Structure):
        _fields_ = [("Owner", wintypes.LPVOID)]

    class _ACL_SIZE_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("AceCount", wintypes.DWORD),
            ("AclBytesInUse", wintypes.DWORD),
            ("AclBytesFree", wintypes.DWORD),
        ]

    class _ACE_HEADER(ctypes.Structure):
        _fields_ = [
            ("AceType", wintypes.BYTE),
            ("AceFlags", wintypes.BYTE),
            ("AceSize", wintypes.WORD),
        ]

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    class _BY_HANDLE_FILE_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", wintypes.DWORD),
            ("ftCreationTime", _FILETIME),
            ("ftLastAccessTime", _FILETIME),
            ("ftLastWriteTime", _FILETIME),
            ("dwVolumeSerialNumber", wintypes.DWORD),
            ("nFileSizeHigh", wintypes.DWORD),
            ("nFileSizeLow", wintypes.DWORD),
            ("nNumberOfLinks", wintypes.DWORD),
            ("nFileIndexHigh", wintypes.DWORD),
            ("nFileIndexLow", wintypes.DWORD),
        ]

    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    _kernel32.LocalFree.restype = wintypes.HLOCAL
    _kernel32.GetFileAttributesW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetFileAttributesW.restype = wintypes.DWORD
    _kernel32.CreateDirectoryW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(_SECURITY_ATTRIBUTES)]
    _kernel32.CreateDirectoryW.restype = wintypes.BOOL
    _kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        ctypes.POINTER(_SECURITY_ATTRIBUTES), wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    _kernel32.CreateFileW.restype = wintypes.HANDLE
    _kernel32.GetFileInformationByHandle.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_BY_HANDLE_FILE_INFORMATION),
    ]
    _kernel32.GetFileInformationByHandle.restype = wintypes.BOOL
    _kernel32.WriteFile.argtypes = [
        wintypes.HANDLE, wintypes.LPCVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
    ]
    _kernel32.WriteFile.restype = wintypes.BOOL
    _kernel32.ReadFile.argtypes = [
        wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
    ]
    _kernel32.ReadFile.restype = wintypes.BOOL
    _kernel32.FlushFileBuffers.argtypes = [wintypes.HANDLE]
    _kernel32.FlushFileBuffers.restype = wintypes.BOOL
    _kernel32.MoveFileExW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
    _kernel32.MoveFileExW.restype = wintypes.BOOL

    _advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    _advapi32.OpenProcessToken.restype = wintypes.BOOL
    _advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    ]
    _advapi32.GetTokenInformation.restype = wintypes.BOOL
    _advapi32.ConvertSidToStringSidW.argtypes = [wintypes.LPVOID, ctypes.POINTER(wintypes.LPWSTR)]
    _advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.LPVOID), ctypes.POINTER(wintypes.ULONG),
    ]
    _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL
    _advapi32.GetSecurityDescriptorDacl.argtypes = [
        wintypes.LPVOID, ctypes.POINTER(wintypes.BOOL), ctypes.POINTER(wintypes.LPVOID), ctypes.POINTER(wintypes.BOOL),
    ]
    _advapi32.GetSecurityDescriptorDacl.restype = wintypes.BOOL
    _advapi32.GetSecurityDescriptorControl.argtypes = [
        wintypes.LPVOID, ctypes.POINTER(wintypes.WORD), ctypes.POINTER(wintypes.DWORD),
    ]
    _advapi32.GetSecurityDescriptorControl.restype = wintypes.BOOL
    _advapi32.GetSecurityInfo.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
        ctypes.POINTER(wintypes.LPVOID), ctypes.POINTER(wintypes.LPVOID),
        ctypes.POINTER(wintypes.LPVOID), ctypes.POINTER(wintypes.LPVOID),
        ctypes.POINTER(wintypes.LPVOID),
    ]
    _advapi32.GetSecurityInfo.restype = wintypes.DWORD
    _advapi32.SetSecurityInfo.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
        wintypes.LPVOID, wintypes.LPVOID, wintypes.LPVOID, wintypes.LPVOID,
    ]
    _advapi32.SetSecurityInfo.restype = wintypes.DWORD
    _advapi32.GetAclInformation.argtypes = [wintypes.LPVOID, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD]
    _advapi32.GetAclInformation.restype = wintypes.BOOL
    _advapi32.GetAce.argtypes = [wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.LPVOID)]
    _advapi32.GetAce.restype = wintypes.BOOL

    def _sid_to_str(sid_ptr: int) -> str:
        s_ptr = wintypes.LPWSTR()
        if not _advapi32.ConvertSidToStringSidW(sid_ptr, ctypes.byref(s_ptr)):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return str(s_ptr.value)
        finally:
            _kernel32.LocalFree(s_ptr)

    def _current_token_sids() -> tuple[str, str]:
        """Return (user_sid, default_owner_sid) from the current process token."""
        token = wintypes.HANDLE()
        if not _advapi32.OpenProcessToken(_kernel32.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token)):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            needed = wintypes.DWORD(0)
            _advapi32.GetTokenInformation(token, _TOKEN_USER, None, 0, ctypes.byref(needed))
            buf = ctypes.create_string_buffer(needed.value)
            if not _advapi32.GetTokenInformation(token, _TOKEN_USER, buf, needed, ctypes.byref(needed)):
                raise ctypes.WinError(ctypes.get_last_error())
            tu = ctypes.cast(buf, ctypes.POINTER(_TOKEN_USER_STRUCT)).contents
            user_sid = _sid_to_str(tu.User.Sid)

            owner_sid = user_sid
            needed_o = wintypes.DWORD(0)
            _advapi32.GetTokenInformation(token, _TOKEN_OWNER, None, 0, ctypes.byref(needed_o))
            if needed_o.value > 0:
                buf_o = ctypes.create_string_buffer(needed_o.value)
                if _advapi32.GetTokenInformation(token, _TOKEN_OWNER, buf_o, needed_o, ctypes.byref(needed_o)):
                    to = ctypes.cast(buf_o, ctypes.POINTER(_TOKEN_OWNER_STRUCT)).contents
                    if to.Owner:
                        owner_sid = _sid_to_str(to.Owner)
            return user_sid, owner_sid
        finally:
            _kernel32.CloseHandle(token)

    def _current_user_sid() -> str:
        return _current_token_sids()[0]

    def _build_strict_sd(user_sid: str) -> wintypes.LPVOID:
        sddl = _build_windows_sddl(user_sid)
        p_sd = wintypes.LPVOID()
        if not _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl, _SDDL_REVISION_1, ctypes.byref(p_sd), None
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return p_sd

    def _assert_not_reparse(path: Path) -> None:
        attrs = _kernel32.GetFileAttributesW(str(path))
        if attrs != _INVALID_FILE_ATTRIBUTES and (attrs & _FILE_ATTRIBUTE_REPARSE_POINT):
            raise PermissionError(f"refusing reparse point: {path}")

    def _inspect_handle_security(handle: int) -> tuple[str, list[str], bool]:
        p_owner = wintypes.LPVOID()
        p_dacl = wintypes.LPVOID()
        p_sd = wintypes.LPVOID()
        rc = _advapi32.GetSecurityInfo(
            handle,
            _SE_FILE_OBJECT,
            _OWNER_SECURITY_INFORMATION | _DACL_SECURITY_INFORMATION,
            ctypes.byref(p_owner),
            None,
            ctypes.byref(p_dacl),
            None,
            ctypes.byref(p_sd),
        )
        if rc != 0:
            raise ctypes.WinError(rc)
        try:
            owner_sid = _sid_to_str(p_owner.value)
            ctrl = wintypes.WORD(0)
            rev = wintypes.DWORD(0)
            if not _advapi32.GetSecurityDescriptorControl(p_sd, ctypes.byref(ctrl), ctypes.byref(rev)):
                raise ctypes.WinError(ctypes.get_last_error())
            dacl_protected = bool(ctrl.value & _SE_DACL_PROTECTED)
            allow_sids: list[str] = []
            if p_dacl.value:
                info = _ACL_SIZE_INFORMATION()
                if not _advapi32.GetAclInformation(
                    p_dacl, ctypes.byref(info), ctypes.sizeof(info), _ACL_SIZE_INFORMATION_CLASS
                ):
                    raise ctypes.WinError(ctypes.get_last_error())
                for i in range(info.AceCount):
                    ace_ptr = wintypes.LPVOID()
                    if not _advapi32.GetAce(p_dacl, i, ctypes.byref(ace_ptr)):
                        raise ctypes.WinError(ctypes.get_last_error())
                    hdr = ctypes.cast(ace_ptr, ctypes.POINTER(_ACE_HEADER)).contents
                    if hdr.AceType == _ACCESS_ALLOWED_ACE_TYPE:
                        # ACCESS_ALLOWED_ACE: ACE_HEADER (4 bytes) + ACCESS_MASK (4 bytes) + SID
                        allow_sids.append(_sid_to_str(ace_ptr.value + 8))
            return owner_sid, allow_sids, dacl_protected
        finally:
            _kernel32.LocalFree(p_sd)

    def _win_ensure_private_dir(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _assert_not_reparse(path.parent)
        _assert_not_reparse(path)
        user_sid, token_owner_sid = _current_token_sids()
        allowed_owners = {user_sid, token_owner_sid}
        p_sd = _build_strict_sd(user_sid)
        try:
            sa = _SECURITY_ATTRIBUTES(ctypes.sizeof(_SECURITY_ATTRIBUTES), p_sd, False)
            created = _kernel32.CreateDirectoryW(str(path), ctypes.byref(sa))
            if not created:
                err = ctypes.get_last_error()
                if err != _ERROR_ALREADY_EXISTS:
                    raise ctypes.WinError(err)
            handle = _kernel32.CreateFileW(
                str(path),
                _READ_CONTROL | _WRITE_DAC,
                _FILE_SHARE_READ | _FILE_SHARE_WRITE | _FILE_SHARE_DELETE,
                None,
                _OPEN_EXISTING,
                _FILE_FLAG_BACKUP_SEMANTICS | _FILE_FLAG_OPEN_REPARSE_POINT,
                None,
            )
            if handle == _INVALID_HANDLE_VALUE:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                fi = _BY_HANDLE_FILE_INFORMATION()
                if not _kernel32.GetFileInformationByHandle(handle, ctypes.byref(fi)):
                    raise ctypes.WinError(ctypes.get_last_error())
                if fi.dwFileAttributes & _FILE_ATTRIBUTE_REPARSE_POINT:
                    raise PermissionError(f"refusing reparse point directory: {path}")
                if not (fi.dwFileAttributes & _FILE_ATTRIBUTE_DIRECTORY):
                    raise PermissionError(f"not a directory: {path}")
                owner_sid, allow_sids, dacl_protected = _inspect_handle_security(handle)
                if owner_sid not in allowed_owners:
                    raise PermissionError(
                        f"directory {path} owned by {owner_sid}, expected {sorted(allowed_owners)}"
                    )
                try:
                    _validate_dacl_sids(
                        owner_sid, allow_sids, user_sid, dacl_protected, allowed_owners=allowed_owners
                    )
                except PermissionError:
                    dacl_present = wintypes.BOOL(False)
                    dacl_defaulted = wintypes.BOOL(False)
                    p_strict_dacl = wintypes.LPVOID()
                    if not _advapi32.GetSecurityDescriptorDacl(
                        p_sd, ctypes.byref(dacl_present), ctypes.byref(p_strict_dacl), ctypes.byref(dacl_defaulted)
                    ):
                        raise ctypes.WinError(ctypes.get_last_error())
                    rc = _advapi32.SetSecurityInfo(
                        handle,
                        _SE_FILE_OBJECT,
                        _DACL_SECURITY_INFORMATION | _PROTECTED_DACL_SECURITY_INFORMATION,
                        None,
                        None,
                        p_strict_dacl,
                        None,
                    )
                    if rc != 0:
                        raise ctypes.WinError(rc)
                    owner_sid, allow_sids, dacl_protected = _inspect_handle_security(handle)
                    _validate_dacl_sids(
                        owner_sid, allow_sids, user_sid, dacl_protected, allowed_owners=allowed_owners
                    )
            finally:
                _kernel32.CloseHandle(handle)
        finally:
            _kernel32.LocalFree(p_sd)

    def _win_atomic_write_secret(path: Path, payload: bytes) -> None:
        _win_ensure_private_dir(path.parent)
        user_sid = _current_user_sid()
        p_sd = _build_strict_sd(user_sid)
        tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        try:
            sa = _SECURITY_ATTRIBUTES(ctypes.sizeof(_SECURITY_ATTRIBUTES), p_sd, False)
            handle = _kernel32.CreateFileW(
                str(tmp),
                _GENERIC_WRITE,
                0,
                ctypes.byref(sa),
                _CREATE_NEW,
                _FILE_ATTRIBUTE_NORMAL | _FILE_FLAG_OPEN_REPARSE_POINT,
                None,
            )
            if handle == _INVALID_HANDLE_VALUE:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                buf = ctypes.create_string_buffer(payload, len(payload)) if payload else None
                offset = 0
                while offset < len(payload):
                    written = wintypes.DWORD(0)
                    chunk = payload[offset:]
                    if not _kernel32.WriteFile(handle, chunk, len(chunk), ctypes.byref(written), None):
                        raise ctypes.WinError(ctypes.get_last_error())
                    if written.value == 0:
                        raise OSError("short write to secret file")
                    offset += written.value
                del buf
                if not _kernel32.FlushFileBuffers(handle):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                _kernel32.CloseHandle(handle)

            last_err = 0
            for attempt in range(_WIN_REPLACE_RETRIES):
                if _kernel32.MoveFileExW(
                    str(tmp), str(path), _MOVEFILE_REPLACE_EXISTING | _MOVEFILE_WRITE_THROUGH
                ):
                    return
                last_err = ctypes.get_last_error()
                if last_err in (_ERROR_SHARING_VIOLATION, _ERROR_ACCESS_DENIED) and attempt + 1 < _WIN_REPLACE_RETRIES:
                    time.sleep(_WIN_REPLACE_DELAY_S)
                    continue
                raise ctypes.WinError(last_err)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        finally:
            _kernel32.LocalFree(p_sd)

    def _win_read_verified_secret(path: Path, max_bytes: int) -> bytes:
        user_sid, token_owner_sid = _current_token_sids()
        allowed_owners = {user_sid, token_owner_sid}
        handle = _kernel32.CreateFileW(
            str(path),
            _GENERIC_READ | _READ_CONTROL,
            _FILE_SHARE_READ | _FILE_SHARE_DELETE,
            None,
            _OPEN_EXISTING,
            _FILE_FLAG_OPEN_REPARSE_POINT,
            None,
        )
        if handle == _INVALID_HANDLE_VALUE:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            fi = _BY_HANDLE_FILE_INFORMATION()
            if not _kernel32.GetFileInformationByHandle(handle, ctypes.byref(fi)):
                raise ctypes.WinError(ctypes.get_last_error())
            if fi.dwFileAttributes & _FILE_ATTRIBUTE_REPARSE_POINT:
                raise PermissionError(f"refusing reparse point secret file: {path}")
            if fi.dwFileAttributes & _FILE_ATTRIBUTE_DIRECTORY:
                raise PermissionError(f"secret path is a directory: {path}")
            file_size = (fi.nFileSizeHigh << 32) | fi.nFileSizeLow
            if file_size > max_bytes:
                raise ValueError(f"secret file {path} exceeds {max_bytes} bytes")
            owner_sid, allow_sids, dacl_protected = _inspect_handle_security(handle)
            _validate_dacl_sids(
                owner_sid, allow_sids, user_sid, dacl_protected, allowed_owners=allowed_owners
            )
            buf = ctypes.create_string_buffer(max_bytes + 1)
            chunks: list[bytes] = []
            total = 0
            while True:
                read_n = wintypes.DWORD(0)
                to_read = max_bytes - total + 1
                if not _kernel32.ReadFile(handle, buf, to_read, ctypes.byref(read_n), None):
                    raise ctypes.WinError(ctypes.get_last_error())
                if read_n.value == 0:
                    break
                total += read_n.value
                if total > max_bytes:
                    raise ValueError(f"secret file {path} exceeds {max_bytes} bytes")
                chunks.append(buf.raw[: read_n.value])
            return b"".join(chunks)
        finally:
            _kernel32.CloseHandle(handle)


def ensure_private_dir(path: Path) -> None:
    """Create and verify a user-private directory (POSIX 0700 or Windows explicit-SID DACL)."""
    if _IS_WINDOWS:
        _win_ensure_private_dir(path)
    else:
        _posix_ensure_private_dir(path)


def atomic_write_secret(path: Path, payload: bytes) -> None:
    """Atomically write secret bytes with zero world-readable window."""
    if _IS_WINDOWS:
        _win_atomic_write_secret(path, payload)
    else:
        _posix_atomic_write_secret(path, payload)


def read_verified_secret(path: Path, max_bytes: int = 16384) -> bytes:
    """Open, verify ownership/permissions/non-symlink on the open descriptor, and read secret bytes."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    if _IS_WINDOWS:
        return _win_read_verified_secret(path, max_bytes)
    return _posix_read_verified_secret(path, max_bytes)

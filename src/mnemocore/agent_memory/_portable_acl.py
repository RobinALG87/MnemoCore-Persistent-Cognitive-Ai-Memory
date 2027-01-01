"""OS-specific owner-only file permission helpers for portable bundles."""

from __future__ import annotations

import os
from pathlib import Path

from .errors import ValidationError


def _current_windows_user_sid(error_cls: type[Exception] = ValidationError) -> str:
    """Resolve the current process token user SID via Win32 advapi32."""
    import ctypes
    from ctypes import wintypes

    token_query = 0x0008
    token_user_info_class = 1

    class _SidAndAttributes(ctypes.Structure):
        _fields_ = [
            ("Sid", ctypes.c_void_p),
            ("Attributes", wintypes.DWORD),
        ]

    class _TokenUser(ctypes.Structure):
        _fields_ = [("User", _SidAndAttributes)]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]
    except (AttributeError, OSError) as error:
        raise error_cls(
            f"failed to resolve current user SID for Windows ACL restriction: {error}"
        ) from error

    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.ConvertSidToStringSidW.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL

    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(
        kernel32.GetCurrentProcess(), token_query, ctypes.byref(token)
    ):
        err = ctypes.get_last_error()  # type: ignore[attr-defined]
        raise error_cls(
            f"failed to open Windows process token for ACL restriction (error {err})"
        )
    try:
        needed = wintypes.DWORD(0)
        advapi32.GetTokenInformation(
            token, token_user_info_class, None, 0, ctypes.byref(needed)
        )
        if needed.value == 0:
            err = ctypes.get_last_error()  # type: ignore[attr-defined]
            raise error_cls(
                f"failed to query Windows token user size for ACL restriction (error {err})"
            )
        buf = ctypes.create_string_buffer(needed.value)
        if not advapi32.GetTokenInformation(
            token, token_user_info_class, buf, needed.value, ctypes.byref(needed)
        ):
            err = ctypes.get_last_error()  # type: ignore[attr-defined]
            raise error_cls(
                f"failed to read Windows token user for ACL restriction (error {err})"
            )
        token_user = _TokenUser.from_buffer(buf)
        sid_ptr = ctypes.c_void_p()
        if not advapi32.ConvertSidToStringSidW(
            token_user.User.Sid, ctypes.byref(sid_ptr)
        ):
            err = ctypes.get_last_error()  # type: ignore[attr-defined]
            raise error_cls(
                f"failed to format Windows user SID for ACL restriction (error {err})"
            )
        try:
            if not sid_ptr.value:
                raise error_cls(
                    "failed to resolve valid Windows user SID for ACL restriction"
                )
            sid = ctypes.wstring_at(sid_ptr.value)
        finally:
            if sid_ptr.value:
                kernel32.LocalFree(sid_ptr)
        if not sid or not sid.startswith("S-"):
            raise error_cls(
                "failed to resolve valid Windows user SID for ACL restriction"
            )
        return sid
    finally:
        kernel32.CloseHandle(token)


def _set_windows_bundle_acl(path: Path, sid: str) -> None:
    """Replace the entire DACL, including pre-existing explicit grants."""
    import ctypes
    from ctypes import wintypes as wt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    security = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]
    ptr = ctypes.c_void_p
    kernel.CreateFileW.argtypes = [
        wt.LPCWSTR,
        wt.DWORD,
        wt.DWORD,
        ptr,
        wt.DWORD,
        wt.DWORD,
        wt.HANDLE,
    ]
    kernel.CreateFileW.restype = wt.HANDLE
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    kernel.LocalFree.argtypes = [ptr]
    kernel.LocalFree.restype = ptr
    convert = security.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = [wt.LPCWSTR, wt.DWORD, ctypes.POINTER(ptr), ptr]
    convert.restype = wt.BOOL
    get_acl = security.GetSecurityDescriptorDacl
    get_acl.argtypes = [
        ptr,
        ctypes.POINTER(wt.BOOL),
        ctypes.POINTER(ptr),
        ctypes.POINTER(wt.BOOL),
    ]
    get_acl.restype = wt.BOOL
    security.SetSecurityInfo.argtypes = [
        wt.HANDLE,
        wt.DWORD,
        wt.DWORD,
        ptr,
        ptr,
        ptr,
        ptr,
    ]
    security.SetSecurityInfo.restype = wt.DWORD
    security.GetSecurityInfo.argtypes = [
        wt.HANDLE,
        wt.DWORD,
        wt.DWORD,
        ptr,
        ptr,
        ctypes.POINTER(ptr),
        ptr,
        ctypes.POINTER(ptr),
    ]
    security.GetSecurityInfo.restype = wt.DWORD
    get_control = security.GetSecurityDescriptorControl
    get_control.argtypes = [ptr, ctypes.POINTER(wt.WORD), ctypes.POINTER(wt.DWORD)]
    get_control.restype = wt.BOOL
    get_info = security.GetAclInformation
    get_info.argtypes = [ptr, ptr, wt.DWORD, wt.DWORD]
    get_info.restype = wt.BOOL

    def entries(value: ctypes.c_void_p) -> bytes:
        # ACL_SIZE_INFORMATION gives bytes in use, excluding allocator padding.
        info = (wt.DWORD * 3)()
        if not value.value or not get_info(value, info, ctypes.sizeof(info), 2):
            raise OSError("cannot read bundle ACL")
        # Skip the fixed ACL header (revision, allocated size, count, padding).
        if info[0] != 1 or info[1] <= 8:
            raise OSError("expected a single bundle permission")
        return ctypes.string_at(value.value + 8, info[1] - 8)

    descriptor = ptr()
    if not convert(f"D:P(A;;FA;;;{sid})", 1, ctypes.byref(descriptor), None):
        raise ctypes.WinError()  # type: ignore[attr-defined]
    try:
        present, defaulted, acl = wt.BOOL(), wt.BOOL(), ptr()
        if not get_acl(
            descriptor,
            ctypes.byref(present),
            ctypes.byref(acl),
            ctypes.byref(defaulted),
        ):
            raise ctypes.WinError()  # type: ignore[attr-defined]
        if not present.value or not acl.value:
            raise OSError("missing bundle DACL")
        # READ_CONTROL | WRITE_DAC, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT. Do not follow
        # a link substituted between the symlink check and opening the file.
        handle = kernel.CreateFileW(str(path), 0x60000, 0, None, 3, 0x00200000, None)
        if handle == wt.HANDLE(-1).value:
            raise ctypes.WinError()  # type: ignore[attr-defined]
        try:
            # SE_FILE_OBJECT, DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION
            result = security.SetSecurityInfo(
                handle, 1, 0x80000004, None, None, acl, None
            )
            if result:
                raise ctypes.WinError(result)  # type: ignore[attr-defined]
            # Some filesystems report success without applying permissions.
            actual, saved = ptr(), ptr()
            result = security.GetSecurityInfo(
                handle,
                1,
                4,
                None,
                None,
                ctypes.byref(actual),
                None,
                ctypes.byref(saved),
            )
            if result:
                raise ctypes.WinError(result)  # type: ignore[attr-defined]
            try:
                control, revision = wt.WORD(), wt.DWORD()
                if not get_control(
                    saved, ctypes.byref(control), ctypes.byref(revision)
                ):
                    raise ctypes.WinError()  # type: ignore[attr-defined]
                if not control.value & 0x1000 or entries(actual) != entries(acl):
                    raise OSError("bundle ACL was not applied")
            finally:
                kernel.LocalFree(saved)
        finally:
            kernel.CloseHandle(handle)
    finally:
        kernel.LocalFree(descriptor)


def restrict_bundle_file_permissions(
    path: Path,
    *,
    error_cls: type[Exception] = ValidationError,
) -> None:
    """Restrict an exported bundle file to the current user only."""
    if path.is_symlink():
        raise error_cls(f"bundle path must not be a symlink: {path}")
    if os.name == "nt":
        try:
            _set_windows_bundle_acl(path, _current_windows_user_sid(error_cls))
        except (AttributeError, OSError) as error:
            raise error_cls(
                f"failed to restrict bundle file ACLs on Windows for {path}: {error}"
            ) from error
        return
    try:
        if path.exists():
            os.chmod(path, 0o600)
    except OSError:
        pass

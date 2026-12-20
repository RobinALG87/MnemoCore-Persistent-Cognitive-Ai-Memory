"""OS-specific owner-only file permission helpers for portable bundles."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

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


def restrict_bundle_file_permissions(
    path: Path,
    *,
    error_cls: type[Exception] = ValidationError,
    sid_resolver: Any = None,
    run_fn: Any = None,
    os_mod: Any = None,
) -> None:
    """Restrict an exported bundle file to the current user only."""
    active_os = os if os_mod is None else os_mod
    active_run = subprocess.run if run_fn is None else run_fn
    if path.is_symlink():
        raise error_cls(f"bundle path must not be a symlink: {path}")
    if active_os.name == "nt":
        sid = (
            sid_resolver()
            if sid_resolver is not None
            else _current_windows_user_sid(error_cls=error_cls)
        )
        system_root = active_os.environ.get("SystemRoot", r"C:\Windows")
        icacls_exe = Path(system_root) / "System32" / "icacls.exe"
        try:
            result = active_run(
                [
                    str(icacls_exe),
                    str(path),
                    "/L",
                    "/inheritance:r",
                    "/grant:r",
                    f"*{sid}:F",
                ],
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
                timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise error_cls(
                f"failed to restrict bundle file ACLs on Windows for {path}: {error}"
            ) from error
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise error_cls(
                f"failed to restrict bundle file ACLs on Windows for {path}: "
                f"{detail or 'icacls exited with code ' + str(result.returncode)}"
            )
        return
    try:
        if path.exists():
            active_os.chmod(path, 0o600)
    except OSError:
        pass

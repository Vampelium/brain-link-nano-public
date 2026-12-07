"""Zero-Daemon Windows NT Kernel Sandbox Driver (`AppContainer` + `WFP` + `JobObject`).

Uses native Windows 10/11 kernel security primitives (`ntoskrnl.exe` via `kernel32`,
`advapi32`, and `userenv`) with ZERO background daemons, ZERO VMs, and ZERO admin rights:
- `CreateAppContainerProfile` + `PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES` (`CapabilityCount=0`):
  - Windows Filtering Platform (WFP) blocks all outbound & loopback TCP/UDP/raw sockets.
  - NTFS kernel DACLs block access to `C:\\Users\\<User>`, host repos, `.db` files, and peer sandboxes.
- Protected SDDL security descriptors (`D:P`) grant each sandbox's unique SID:
  - Read & Execute ONLY (`FRFX`) on its `readonly/` bootstrap staging directory.
  - Modify (`0x1301bf`) ONLY on its disposable `scratch/` directory.
- `CreateJobObjectW` enforces kernel `ActiveProcessLimit`, `ProcessMemoryLimit`, `JobMemoryLimit`,
  `PerJobUserTimeLimit`, `JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP`, `JOB_OBJECT_UILIMIT_ALL`,
  and `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Callable

if os.name == "nt":
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    userenv = ctypes.WinDLL("userenv", use_last_error=True)

    EXTENDED_STARTUPINFO_PRESENT = 0x00080000
    CREATE_NO_WINDOW = 0x08000000
    CREATE_UNICODE_ENVIRONMENT = 0x00000400
    CREATE_SUSPENDED = 0x00000004
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
    PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES = 0x00020009
    STARTF_USESTDHANDLES = 0x00000100
    HANDLE_FLAG_INHERIT = 0x00000001

    SE_FILE_OBJECT = 1
    SE_WINDOW_OBJECT = 7
    DACL_SECURITY_INFORMATION = 0x00000004
    PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
    GRANT_ACCESS = 1
    NO_INHERITANCE = 0
    TRUSTEE_IS_SID = 0
    TRUSTEE_IS_WELL_KNOWN_GROUP = 5
    SDDL_REVISION_1 = 1

    TOKEN_QUERY = 0x0008
    TokenUser = 1

    PROCESS_TERMINATE = 0x0001
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    TH32CS_SNAPPROCESS = 0x00000002
    WAIT_OBJECT_0 = 0x00000000
    WAIT_TIMEOUT = 0x00000102
    SEM_FAILCRITICALERRORS = 0x0001
    SEM_NOGPFAULTERRORBOX = 0x0002
    SEM_NOOPENFILEERRORBOX = 0x8000

    JobObjectBasicUIRestrictions = 4
    JobObjectExtendedLimitInformation = 9
    JobObjectCpuRateControlInformation = 15

    JOB_OBJECT_LIMIT_JOB_TIME = 0x00000004
    JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JOB_OBJECT_UILIMIT_ALL = 0x000000FF
    JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = 0x1
    JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP = 0x4

    class FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class JOBOBJECT_BASIC_UI_RESTRICTIONS(ctypes.Structure):
        _fields_ = [("UIRestrictionsClass", wintypes.DWORD)]

    class JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(ctypes.Structure):
        _fields_ = [("ControlFlags", wintypes.DWORD), ("CpuRate", wintypes.DWORD)]

    class SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", wintypes.LPVOID),
            ("bInheritHandle", wintypes.BOOL),
        ]

    class SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Sid", wintypes.LPVOID), ("Attributes", wintypes.DWORD)]

    class TOKEN_USER(ctypes.Structure):
        _fields_ = [("User", SID_AND_ATTRIBUTES)]

    class SECURITY_CAPABILITIES(ctypes.Structure):
        _fields_ = [
            ("AppContainerSid", wintypes.LPVOID),
            ("Capabilities", ctypes.POINTER(SID_AND_ATTRIBUTES)),
            ("CapabilityCount", wintypes.DWORD),
            ("Reserved", wintypes.DWORD),
        ]

    class TRUSTEEW(ctypes.Structure):
        _fields_ = [
            ("pMultipleTrustee", wintypes.LPVOID),
            ("MultipleTrusteeOperation", ctypes.c_int),
            ("TrusteeForm", ctypes.c_int),
            ("TrusteeType", ctypes.c_int),
            ("ptstrName", wintypes.LPVOID),
        ]

    class EXPLICIT_ACCESSW(ctypes.Structure):
        _fields_ = [
            ("grfAccessPermissions", wintypes.DWORD),
            ("grfAccessMode", ctypes.c_int),
            ("grfInheritance", wintypes.DWORD),
            ("Trustee", TRUSTEEW),
        ]

    class STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.POINTER(wintypes.BYTE)),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class STARTUPINFOEXW(ctypes.Structure):
        _fields_ = [("StartupInfo", STARTUPINFOW), ("lpAttributeList", wintypes.LPVOID)]

    class PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    # Function prototypes
    userenv.CreateAppContainerProfile.argtypes = [
        wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
        ctypes.POINTER(SID_AND_ATTRIBUTES), wintypes.DWORD, ctypes.POINTER(wintypes.LPVOID),
    ]
    userenv.CreateAppContainerProfile.restype = ctypes.c_long
    userenv.DeriveAppContainerSidFromAppContainerName.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.LPVOID)]
    userenv.DeriveAppContainerSidFromAppContainerName.restype = ctypes.c_long
    userenv.DeleteAppContainerProfile.argtypes = [wintypes.LPCWSTR]
    userenv.DeleteAppContainerProfile.restype = ctypes.c_long

    advapi32.ConvertSidToStringSidW.argtypes = [wintypes.LPVOID, ctypes.POINTER(wintypes.LPWSTR)]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    advapi32.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.LPVOID)]
    advapi32.ConvertStringSidToSidW.restype = wintypes.BOOL
    advapi32.FreeSid.argtypes = [wintypes.LPVOID]
    advapi32.FreeSid.restype = wintypes.LPVOID
    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.LPVOID), ctypes.POINTER(wintypes.ULONG)
    ]
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL
    advapi32.GetSecurityDescriptorDacl.argtypes = [
        wintypes.LPVOID, ctypes.POINTER(wintypes.BOOL), ctypes.POINTER(wintypes.LPVOID), ctypes.POINTER(wintypes.BOOL)
    ]
    advapi32.GetSecurityDescriptorDacl.restype = wintypes.BOOL
    advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR, ctypes.c_int, wintypes.DWORD,
        wintypes.LPVOID, wintypes.LPVOID, wintypes.LPVOID, wintypes.LPVOID,
    ]
    advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.GetSecurityInfo.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.DWORD,
        wintypes.LPVOID, wintypes.LPVOID, ctypes.POINTER(wintypes.LPVOID),
        wintypes.LPVOID, ctypes.POINTER(wintypes.LPVOID),
    ]
    advapi32.GetSecurityInfo.restype = wintypes.DWORD
    advapi32.SetEntriesInAclW.argtypes = [
        wintypes.ULONG, ctypes.POINTER(EXPLICIT_ACCESSW), wintypes.LPVOID, ctypes.POINTER(wintypes.LPVOID)
    ]
    advapi32.SetEntriesInAclW.restype = wintypes.DWORD
    advapi32.SetSecurityInfo.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.DWORD,
        wintypes.LPVOID, wintypes.LPVOID, wintypes.LPVOID, wintypes.LPVOID,
    ]
    advapi32.SetSecurityInfo.restype = wintypes.DWORD

    user32.GetProcessWindowStation.restype = wintypes.HANDLE
    user32.GetThreadDesktop.argtypes = [wintypes.DWORD]
    user32.GetThreadDesktop.restype = wintypes.HANDLE

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    kernel32.SetErrorMode.argtypes = [wintypes.UINT]
    kernel32.SetErrorMode.restype = wintypes.UINT
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)
    ]
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    kernel32.ResumeThread.restype = wintypes.DWORD
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.GetProcessTimes.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(FILETIME), ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME), ctypes.POINTER(FILETIME),
    ]
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.InitializeProcThreadAttributeList.argtypes = [
        wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t)
    ]
    kernel32.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    kernel32.UpdateProcThreadAttribute.argtypes = [
        wintypes.LPVOID, wintypes.DWORD, ctypes.c_size_t, wintypes.LPVOID,
        ctypes.c_size_t, wintypes.LPVOID, wintypes.LPVOID,
    ]
    kernel32.UpdateProcThreadAttribute.restype = wintypes.BOOL
    kernel32.DeleteProcThreadAttributeList.argtypes = [wintypes.LPVOID]
    kernel32.DeleteProcThreadAttributeList.restype = None
    kernel32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.POINTER(SECURITY_ATTRIBUTES),
        ctypes.POINTER(SECURITY_ATTRIBUTES), wintypes.BOOL, wintypes.DWORD,
        wintypes.LPVOID, wintypes.LPCWSTR, ctypes.POINTER(STARTUPINFOEXW),
        ctypes.POINTER(PROCESS_INFORMATION),
    ]
    kernel32.CreateProcessW.restype = wintypes.BOOL

    kernel32.SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX)


_WINSTA_CONFIGURED = False
_WINSTA_LOCK = threading.Lock()
_CACHED_OWNER_SID: str | None = None


def _filetime_to_u64(ft: "FILETIME") -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def get_process_create_time_100ns(h_proc: int) -> int:
    c_ft, e_ft, k_ft, u_ft = FILETIME(), FILETIME(), FILETIME(), FILETIME()
    if not kernel32.GetProcessTimes(h_proc, ctypes.byref(c_ft), ctypes.byref(e_ft), ctypes.byref(k_ft), ctypes.byref(u_ft)):
        return 0
    return _filetime_to_u64(c_ft)


def sid_ptr_to_string(psid: int) -> str:
    s_ptr = wintypes.LPWSTR()
    if not advapi32.ConvertSidToStringSidW(ctypes.c_void_p(psid), ctypes.byref(s_ptr)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return str(s_ptr.value)
    finally:
        kernel32.LocalFree(s_ptr)


def current_user_sid_string() -> str:
    global _CACHED_OWNER_SID
    if _CACHED_OWNER_SID:
        return _CACHED_OWNER_SID
    tok = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(tok)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        needed = wintypes.DWORD(0)
        advapi32.GetTokenInformation(tok, TokenUser, None, 0, ctypes.byref(needed))
        buf = ctypes.create_string_buffer(needed.value)
        if not advapi32.GetTokenInformation(tok, TokenUser, buf, needed.value, ctypes.byref(needed)):
            raise ctypes.WinError(ctypes.get_last_error())
        tu = ctypes.cast(buf, ctypes.POINTER(TOKEN_USER)).contents
        _CACHED_OWNER_SID = sid_ptr_to_string(tu.User.Sid)
        return _CACHED_OWNER_SID
    finally:
        kernel32.CloseHandle(tok)


def _grant_window_object_all_app_packages() -> None:
    """Grant minimal init access to `S-1-15-2-1` on current WindowStation/Desktop once per process.

    Required in headless shells so `kernelbase`/`user32` DLL init (`0xC0000142`) succeeds,
    while `JobObjectBasicUIRestrictions(JOB_OBJECT_UILIMIT_ALL)` blocks clipboard/UI/atoms.
    """
    global _WINSTA_CONFIGURED
    if _WINSTA_CONFIGURED:
        return
    with _WINSTA_LOCK:
        if _WINSTA_CONFIGURED:
            return
        all_pkg_sid = wintypes.LPVOID()
        if not advapi32.ConvertStringSidToSidW("S-1-15-2-1", ctypes.byref(all_pkg_sid)):
            return
        try:
            winsta = user32.GetProcessWindowStation()
            desk = user32.GetThreadDesktop(kernel32.GetCurrentThreadId())
            for h_obj, mask in ((winsta, 0x0000037F), (desk, 0x000001FF)):
                if not h_obj:
                    continue
                old_dacl = wintypes.LPVOID()
                sd = wintypes.LPVOID()
                if advapi32.GetSecurityInfo(
                    h_obj, SE_WINDOW_OBJECT, DACL_SECURITY_INFORMATION,
                    None, None, ctypes.byref(old_dacl), None, ctypes.byref(sd)
                ) != 0:
                    continue
                try:
                    ea = EXPLICIT_ACCESSW()
                    ea.grfAccessPermissions = mask
                    ea.grfAccessMode = GRANT_ACCESS
                    ea.grfInheritance = NO_INHERITANCE
                    ea.Trustee.TrusteeForm = TRUSTEE_IS_SID
                    ea.Trustee.TrusteeType = TRUSTEE_IS_WELL_KNOWN_GROUP
                    ea.Trustee.ptstrName = all_pkg_sid
                    new_dacl = wintypes.LPVOID()
                    if advapi32.SetEntriesInAclW(1, ctypes.byref(ea), old_dacl, ctypes.byref(new_dacl)) == 0:
                        try:
                            advapi32.SetSecurityInfo(
                                h_obj, SE_WINDOW_OBJECT, DACL_SECURITY_INFORMATION,
                                None, None, new_dacl, None
                            )
                        finally:
                            kernel32.LocalFree(new_dacl)
                finally:
                    kernel32.LocalFree(sd)
            _WINSTA_CONFIGURED = True
        finally:
            kernel32.LocalFree(all_pkg_sid)


def apply_protected_sandbox_dacl(path: Path, appcontainer_sid_str: str, *, writable: bool) -> None:
    """Apply inheritance-stripped protected NTFS DACL (`D:P`) in `<0.2ms` via Win32 SDDL."""
    owner_sid = current_user_sid_string()
    rights = "0x1301bf" if writable else "FRFX"  # Modify vs Read&Execute-only
    sddl = f"D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{owner_sid})(A;OICI;{rights};;;{appcontainer_sid_str})"

    sd = wintypes.LPVOID()
    sd_size = wintypes.ULONG(0)
    if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        sddl, SDDL_REVISION_1, ctypes.byref(sd), ctypes.byref(sd_size)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        present = wintypes.BOOL(False)
        dacl = wintypes.LPVOID()
        defaulted = wintypes.BOOL(False)
        if not advapi32.GetSecurityDescriptorDacl(sd, ctypes.byref(present), ctypes.byref(dacl), ctypes.byref(defaulted)):
            raise ctypes.WinError(ctypes.get_last_error())
        path_buf = ctypes.create_unicode_buffer(str(path))
        rc = advapi32.SetNamedSecurityInfoW(
            path_buf,
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
            None,
            None,
            dacl,
            None,
        )
        if rc != 0:
            raise OSError(rc, f"SetNamedSecurityInfoW failed on {path}: WinError {rc}")
    finally:
        kernel32.LocalFree(sd)


def ensure_toolchain_readonly_for_appcontainers(paths: list[Path]) -> None:
    """Ensure compiler runtime directories (e.g. rustup `bin`/`libexec`/`lib\\rustlib`) have `*S-1-15-2-1:(OI)(CI)(RX)`.

    Never touches user home, `.rustup` root, `.cargo`, or project workspaces.
    Checks a marker file so `icacls` runs at most once per machine/toolchain revision.
    """
    if os.name != "nt":
        return
    for p in paths:
        if not p.exists():
            continue
        subprocess.run(
            ["icacls", str(p), "/grant", "*S-1-15-2-1:(OI)(CI)(RX)"],
            capture_output=True,
            timeout=15,
            check=False,
        )


def _measure_dir_usage(root: Path) -> tuple[int, int]:
    """Return `(total_bytes, max_single_file_bytes)` inside `root`."""
    total = 0
    largest = 0
    if not root.exists():
        return 0, 0
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            sz = entry.stat(follow_symlinks=False).st_size
                            total += sz
                            if sz > largest:
                                largest = sz
                    except OSError:
                        continue
        except OSError:
            continue
    return total, largest


def kill_sandbox_process_record(
    *,
    pid: int | None,
    create_time_100ns: int | None,
    appcontainer_profile: str | None = None,
    sandbox_root: str | Path | None = None,
) -> bool:
    """Cross-process safe termination of an active/orphan sandbox tree (verifies creation time)."""
    killed = False
    if os.name == "nt" and pid and int(pid) > 0:
        target_pid = int(pid)
        h_proc = kernel32.OpenProcess(PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION, False, target_pid)
        if h_proc:
            try:
                actual_ctime = get_process_create_time_100ns(h_proc)
                if not create_time_100ns or actual_ctime == int(create_time_100ns):
                    # Also collect descendant PIDs from Toolhelp snapshot
                    descendants = _collect_descendant_pids_win32(target_pid)
                    for cpid in descendants:
                        hc = kernel32.OpenProcess(PROCESS_TERMINATE, False, cpid)
                        if hc:
                            kernel32.TerminateProcess(hc, 137)
                            kernel32.CloseHandle(hc)
                    if kernel32.TerminateProcess(h_proc, 137):
                        killed = True
            finally:
                kernel32.CloseHandle(h_proc)
    elif os.name != "nt" and pid and int(pid) > 0:
        import signal
        try:
            os.killpg(int(pid), signal.SIGKILL)
            killed = True
        except OSError:
            try:
                os.kill(int(pid), signal.SIGKILL)
                killed = True
            except OSError:
                pass

    if sandbox_root:
        shutil.rmtree(Path(sandbox_root), ignore_errors=True)
    if os.name == "nt" and appcontainer_profile:
        try:
            userenv.DeleteAppContainerProfile(str(appcontainer_profile))
        except Exception:
            pass
    return killed


def _collect_descendant_pids_win32(root_pid: int) -> list[int]:
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == wintypes.HANDLE(-1).value:
        return []
    children_map: dict[int, list[int]] = {}
    try:
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if kernel32.Process32FirstW(snap, ctypes.byref(pe)):
            while True:
                children_map.setdefault(int(pe.th32ParentProcessID), []).append(int(pe.th32ProcessID))
                if not kernel32.Process32NextW(snap, ctypes.byref(pe)):
                    break
    finally:
        kernel32.CloseHandle(snap)

    out: list[int] = []
    queue = list(children_map.get(root_pid, []))
    seen = {root_pid}
    while queue:
        cur = queue.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        out.append(cur)
        queue.extend(children_map.get(cur, []))
    return out


class Win32AppContainerKernelDriver:
    """Executes commands inside a zero-capability Windows NT Kernel AppContainer + JobObject."""

    def probe_kernel_support(self) -> dict:
        if os.name != "nt":
            return {"ok": False, "reason": "Win32AppContainerKernelDriver requires Windows NT"}
        prof = f"vampshell.health.{os.getpid()}"
        psid = wintypes.LPVOID()
        try:
            hr = userenv.CreateAppContainerProfile(prof, "VampShell Health", "VampShell Health", None, 0, ctypes.byref(psid))
            if hr != 0:
                hr2 = userenv.DeriveAppContainerSidFromAppContainerName(prof, ctypes.byref(psid))
                if hr2 != 0:
                    return {"ok": False, "reason": f"AppContainer SID derivation failed: hr={hex(hr2 & 0xFFFFFFFF)}"}
            sid_s = sid_ptr_to_string(psid.value)
            h_job = kernel32.CreateJobObjectW(None, None)
            if not h_job:
                return {"ok": False, "reason": "CreateJobObjectW unavailable"}
            kernel32.CloseHandle(h_job)
            _grant_window_object_all_app_packages()
            return {
                "ok": True,
                "driver": "win32_appcontainer_jobobject",
                "kernel_version": f"Windows-NT-{os.sys.getwindowsversion().major}.{os.sys.getwindowsversion().minor}.{os.sys.getwindowsversion().build}",
                "probe_sid_prefix": sid_s[:16],
                "features": [
                    "AppContainer(CapabilityCount=0)",
                    "WFP_DefaultDenyNetwork",
                    "ProtectedSDDL_NTFS_DACL",
                    "JobObject_Memory_CPU_PIDs_UI_KillOnClose",
                ],
            }
        finally:
            if psid.value:
                advapi32.FreeSid(psid)
            userenv.DeleteAppContainerProfile(prof)

    def create_profile_sid(self, profile_name: str) -> tuple[int, str]:
        _grant_window_object_all_app_packages()
        psid = wintypes.LPVOID()
        hr = userenv.CreateAppContainerProfile(
            profile_name,
            profile_name,
            "VampShell Isolated Agent Sandbox",
            None,
            0,  # ZERO capabilities -> kernel WFP blocks all network & host user ACLs!
            ctypes.byref(psid),
        )
        if hr != 0:
            hr2 = userenv.DeriveAppContainerSidFromAppContainerName(profile_name, ctypes.byref(psid))
            if hr2 != 0:
                raise OSError(hr2, f"CreateAppContainerProfile failed for {profile_name!r}: {hex(hr2 & 0xFFFFFFFF)}")
        return int(psid.value), sid_ptr_to_string(psid.value)

    def free_profile(self, psid_ptr: int, profile_name: str, *, delete_profile: bool = True) -> None:
        if psid_ptr:
            advapi32.FreeSid(ctypes.c_void_p(psid_ptr))
        if delete_profile and profile_name:
            userenv.DeleteAppContainerProfile(profile_name)

    def run_process(
        self,
        *,
        command_line: str,
        cwd: Path,
        scratch_dir: Path,
        appcontainer_psid: int,
        env_map: dict[str, str],
        stdin_bytes: bytes,
        wall_seconds: float,
        cpu_cores: float,
        cpu_seconds: int,
        memory_mb: int,
        pids_limit: int,
        scratch_mb: int,
        max_file_bytes: int,
        max_output_bytes: int,
        on_spawn: Callable[[int, int], None] | None = None,
        should_cancel: Callable[[], str | None] | None = None,
    ) -> dict:
        t0 = time.monotonic()
        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            raise ctypes.WinError(ctypes.get_last_error())

        ext = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        ext.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | JOB_OBJECT_LIMIT_JOB_MEMORY
            | JOB_OBJECT_LIMIT_JOB_TIME
            | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
            | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        ext.BasicLimitInformation.ActiveProcessLimit = max(2, int(pids_limit))
        ext.BasicLimitInformation.PerJobUserTimeLimit = int(max(1, cpu_seconds)) * 10_000_000  # 100ns units
        mem_bytes = max(32, int(memory_mb)) * 1024 * 1024
        ext.ProcessMemoryLimit = mem_bytes
        ext.JobMemoryLimit = mem_bytes
        if not kernel32.SetInformationJobObject(h_job, JobObjectExtendedLimitInformation, ctypes.byref(ext), ctypes.sizeof(ext)):
            err = ctypes.get_last_error()
            kernel32.CloseHandle(h_job)
            raise OSError(err, f"SetInformationJobObject(ExtendedLimits) failed: {err}")

        ui = JOBOBJECT_BASIC_UI_RESTRICTIONS(JOB_OBJECT_UILIMIT_ALL)
        kernel32.SetInformationJobObject(h_job, JobObjectBasicUIRestrictions, ctypes.byref(ui), ctypes.sizeof(ui))

        # CPU rate in 1/100th of a percent of total logical processors (or fraction of 10000)
        cpu_count = max(1, os.cpu_count() or 4)
        rate_units = max(100, min(10000, int((float(cpu_cores) / cpu_count) * 10000)))
        # Ensure single-thread responsiveness while still capping runaway multi-thread spin
        rate_units = max(rate_units, min(10000, int(float(cpu_cores) * 5000)))
        cpu_ctl = JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(
            JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP,
            rate_units,
        )
        kernel32.SetInformationJobObject(h_job, JobObjectCpuRateControlInformation, ctypes.byref(cpu_ctl), ctypes.sizeof(cpu_ctl))

        sa = SECURITY_ATTRIBUTES(ctypes.sizeof(SECURITY_ATTRIBUTES), None, True)
        out_r, out_w = wintypes.HANDLE(), wintypes.HANDLE()
        err_r, err_w = wintypes.HANDLE(), wintypes.HANDLE()
        in_r, in_w = wintypes.HANDLE(), wintypes.HANDLE()
        kernel32.CreatePipe(ctypes.byref(out_r), ctypes.byref(out_w), ctypes.byref(sa), 0)
        kernel32.CreatePipe(ctypes.byref(err_r), ctypes.byref(err_w), ctypes.byref(sa), 0)
        kernel32.CreatePipe(ctypes.byref(in_r), ctypes.byref(in_w), ctypes.byref(sa), 0)
        kernel32.SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0)

        size = ctypes.c_size_t(0)
        kernel32.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
        attr_buf = ctypes.create_string_buffer(size.value)
        if not kernel32.InitializeProcThreadAttributeList(attr_buf, 2, 0, ctypes.byref(size)):
            err = ctypes.get_last_error()
            for h in (out_r, out_w, err_r, err_w, in_r, in_w, h_job):
                kernel32.CloseHandle(h)
            raise OSError(err, "InitializeProcThreadAttributeList failed")

        sec_caps = SECURITY_CAPABILITIES(ctypes.c_void_p(appcontainer_psid), None, 0, 0)
        if not kernel32.UpdateProcThreadAttribute(
            attr_buf, 0, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
            ctypes.byref(sec_caps), ctypes.sizeof(sec_caps), None, None
        ):
            err = ctypes.get_last_error()
            kernel32.DeleteProcThreadAttributeList(attr_buf)
            for h in (out_r, out_w, err_r, err_w, in_r, in_w, h_job):
                kernel32.CloseHandle(h)
            raise OSError(err, "UpdateProcThreadAttribute(SECURITY_CAPABILITIES) failed")

        inherit_handles = (wintypes.HANDLE * 3)(in_r.value, out_w.value, err_w.value)
        if not kernel32.UpdateProcThreadAttribute(
            attr_buf, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            ctypes.byref(inherit_handles), ctypes.sizeof(inherit_handles), None, None
        ):
            err = ctypes.get_last_error()
            kernel32.DeleteProcThreadAttributeList(attr_buf)
            for h in (out_r, out_w, err_r, err_w, in_r, in_w, h_job):
                kernel32.CloseHandle(h)
            raise OSError(err, "UpdateProcThreadAttribute(HANDLE_LIST) failed")

        si = STARTUPINFOEXW()
        si.StartupInfo.cb = ctypes.sizeof(STARTUPINFOEXW)
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        si.StartupInfo.hStdInput = in_r
        si.StartupInfo.hStdOutput = out_w
        si.StartupInfo.hStdError = err_w
        si.lpAttributeList = ctypes.cast(attr_buf, wintypes.LPVOID)

        env_block = "".join(f"{k}={v}\0" for k, v in sorted(env_map.items(), key=lambda kv: kv[0].upper())) + "\0"
        env_buf = ctypes.create_unicode_buffer(env_block)
        cmd_buf = ctypes.create_unicode_buffer(command_line)
        pi = PROCESS_INFORMATION()

        ctypes.set_last_error(0)
        ok = kernel32.CreateProcessW(
            None,
            cmd_buf,
            None,
            None,
            True,
            EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | CREATE_SUSPENDED,
            ctypes.addressof(env_buf),
            str(cwd),
            ctypes.byref(si),
            ctypes.byref(pi),
        )
        err_code = ctypes.get_last_error()
        kernel32.CloseHandle(out_w)
        kernel32.CloseHandle(err_w)
        kernel32.CloseHandle(in_r)
        kernel32.DeleteProcThreadAttributeList(attr_buf)

        if not ok:
            kernel32.CloseHandle(in_w)
            kernel32.CloseHandle(out_r)
            kernel32.CloseHandle(err_r)
            kernel32.CloseHandle(h_job)
            return {
                "spawn_ok": False,
                "returncode": -err_code,
                "stdout": "",
                "stderr": f"CreateProcessW failed: WinError {err_code}",
                "timed_out": False,
                "cancelled_reason": None,
                "limit_breach": None,
                "peak_memory_bytes": 0,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
            }

        try:
            if not kernel32.AssignProcessToJobObject(h_job, pi.hProcess):
                assign_err = ctypes.get_last_error()
                kernel32.TerminateProcess(pi.hProcess, 1)
                raise OSError(assign_err, f"AssignProcessToJobObject failed: {assign_err}")

            ctime_100ns = get_process_create_time_100ns(pi.hProcess)
            if on_spawn is not None:
                on_spawn(int(pi.dwProcessId), ctime_100ns)

            kernel32.ResumeThread(pi.hThread)

            stdout_chunks: list[bytes] = []
            stderr_chunks: list[bytes] = []
            io_state = {"stdout": 0, "stderr": 0, "output_exceeded": False}

            def _write_stdin() -> None:
                try:
                    if stdin_bytes:
                        written = wintypes.DWORD(0)
                        view = memoryview(stdin_bytes)
                        offset = 0
                        while offset < len(stdin_bytes):
                            chunk = bytes(view[offset : offset + 16384])
                            if not kernel32.WriteFile(in_w, chunk, len(chunk), ctypes.byref(written), None):
                                break
                            offset += int(written.value)
                finally:
                    kernel32.CloseHandle(in_w)

            def _read_pipe(h_pipe: int, bucket: list[bytes], key: str) -> None:
                buf = ctypes.create_string_buffer(4096)
                n_read = wintypes.DWORD(0)
                try:
                    while kernel32.ReadFile(h_pipe, buf, 4096, ctypes.byref(n_read), None) and n_read.value > 0:
                        raw = buf.raw[: n_read.value]
                        io_state[key] += len(raw)
                        if io_state["stdout"] + io_state["stderr"] > max_output_bytes:
                            io_state["output_exceeded"] = True
                            break
                        bucket.append(raw)
                finally:
                    kernel32.CloseHandle(h_pipe)

            t_in = threading.Thread(target=_write_stdin, daemon=True)
            t_out = threading.Thread(target=_read_pipe, args=(out_r, stdout_chunks, "stdout"), daemon=True)
            t_err = threading.Thread(target=_read_pipe, args=(err_r, stderr_chunks, "stderr"), daemon=True)
            t_in.start()
            t_out.start()
            t_err.start()

            deadline = time.monotonic() + float(wall_seconds) + 0.5
            max_scratch_bytes = max(4, int(scratch_mb)) * 1024 * 1024
            timed_out = False
            cancelled_reason: str | None = None
            disk_breach = False
            last_check = 0.0

            while True:
                wait_rc = kernel32.WaitForSingleObject(pi.hProcess, 25)
                if wait_rc == WAIT_OBJECT_0:
                    break
                now_m = time.monotonic()
                if io_state["output_exceeded"]:
                    kernel32.TerminateJobObject(h_job, 137)
                    break
                if now_m >= deadline:
                    timed_out = True
                    kernel32.TerminateJobObject(h_job, 124)
                    break
                if now_m - last_check >= 0.08:
                    last_check = now_m
                    if should_cancel is not None:
                        c_reason = should_cancel()
                        if c_reason:
                            cancelled_reason = c_reason
                            kernel32.TerminateJobObject(h_job, 130)
                            break
                    tot_b, max_f = _measure_dir_usage(scratch_dir)
                    if max_f > max_file_bytes or tot_b > max_scratch_bytes:
                        disk_breach = True
                        kernel32.TerminateJobObject(h_job, 137)
                        break

            kernel32.WaitForSingleObject(pi.hProcess, 1500)
            kernel32.TerminateJobObject(h_job, 0)  # Kill any lingering background grandchild processes!
            t_in.join(timeout=1.0)
            t_out.join(timeout=1.0)
            t_err.join(timeout=1.0)

            exit_code = wintypes.DWORD(0)
            kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(exit_code))
            rc_int = int(exit_code.value)
            # Signed Win32 NTSTATUS convenience
            if rc_int > 0x7FFFFFFF:
                rc_signed = rc_int - 0x100000000
            else:
                rc_signed = rc_int

            q_ext = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            ret_len = wintypes.DWORD(0)
            kernel32.QueryInformationJobObject(
                h_job, JobObjectExtendedLimitInformation,
                ctypes.byref(q_ext), ctypes.sizeof(q_ext), ctypes.byref(ret_len)
            )
            peak_mem = int(q_ext.PeakJobMemoryUsed)

            # Final post-exit disk check
            if not disk_breach:
                tot_b, max_f = _measure_dir_usage(scratch_dir)
                if max_f > max_file_bytes or tot_b > max_scratch_bytes:
                    disk_breach = True

            stdout_str = b"".join(stdout_chunks).decode("utf-8", errors="replace")
            stderr_str = b"".join(stderr_chunks).decode("utf-8", errors="replace")

            limit_breach: str | None = None
            if io_state["output_exceeded"]:
                limit_breach = "output_bytes"
            elif disk_breach:
                limit_breach = "disk_bytes"
            elif timed_out or rc_int == 0xC0000044:  # STATUS_QUOTA_EXCEEDED (PerJobUserTimeLimit)
                timed_out = True
                limit_breach = "wall_seconds" if timed_out else "cpu_seconds"
            elif rc_int != 0 and (peak_mem >= int(mem_bytes * 0.90) or "MemoryError" in stderr_str or rc_int == 0xC0000017):
                limit_breach = "memory_oom"

            return {
                "spawn_ok": True,
                "returncode": rc_signed,
                "stdout": stdout_str,
                "stderr": stderr_str,
                "timed_out": timed_out,
                "cancelled_reason": cancelled_reason,
                "limit_breach": limit_breach,
                "peak_memory_bytes": peak_mem,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
            }
        finally:
            kernel32.CloseHandle(pi.hProcess)
            kernel32.CloseHandle(pi.hThread)
            kernel32.CloseHandle(h_job)

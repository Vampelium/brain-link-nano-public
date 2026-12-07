"""VampShell Gateway, Toolchain Pinning, Guest Quota Bootstrap & Sandbox Lifecycle.

Provides:
1. Ephemeral zero-daemon kernel sandboxes for Guardian & CPE (`run_ephemeral_worker`).
2. OpenShell-style named sandbox management (`create_sandbox`, `exec_in_sandbox`,
   `get_sandbox`, `list_sandboxes`, `update_network_policy`, `destroy_sandbox`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable

from backend.vampshell.ocsf import (
    CLASS_NETWORK_ACTIVITY,
    CLASS_PROCESS_ACTIVITY,
    CLASS_SECURITY_FINDING,
    OCSFEventLogger,
)
from backend.vampshell.policy import (
    EndpointRule,
    NetworkPolicyRule,
    VampShellPolicy,
    prove_policy_safety,
)
from backend.vampshell.win32_kernel import (
    Win32AppContainerKernelDriver,
    apply_protected_sandbox_dacl,
    ensure_toolchain_readonly_for_appcontainers,
    kill_sandbox_process_record,
)

VAMPSHELL_DIR = Path(__file__).resolve().parent
WORKER_SCRIPT_PATH = VAMPSHELL_DIR / "worker_entry.py"

# Read-only `sitecustomize.py` injected into locked `readonly/` dir before child Python starts.
# Uses CPython's un-removable `sys.addaudithook` (PEP 578) + virtual `/scratch` path mapping
# and file-size / open-FD quota enforcement on Windows & POSIX.
GUEST_SITECUSTOMIZE_SOURCE = r'''"""Read-only VampShell child quota & `/scratch` virtual-root shim."""
import builtins
import errno
import io
import os
import pathlib
import sys

if os.environ.get("VAMPSHELL_ENFORCE_QUOTAS") == "1":
    _SCRATCH = os.environ.get("VAMPSHELL_SCRATCH_ROOT", "")
    _MAX_FILE = int(os.environ.get("VAMPSHELL_MAX_FILE_BYTES", "8388608"))
    _MAX_OPEN = int(os.environ.get("VAMPSHELL_MAX_OPEN_FILES", "256"))
    _orig_open = builtins.open
    _orig_exists = os.path.exists
    _live_streams = set()

    def _remap_scratch(p):
        if isinstance(p, os.PathLike):
            s = os.fspath(p)
        else:
            s = p
        if isinstance(s, str) and _SCRATCH and (s == "/scratch" or s.startswith("/scratch/")):
            rel = s[len("/scratch"):].lstrip("/")
            return os.path.join(_SCRATCH, rel) if rel else _SCRATCH
        return p

    class _QuotaFileWrapper:
        def __init__(self, inner, writable):
            self._inner = inner
            self._writable = writable
            self._written = 0
            _live_streams.add(id(self))

        def write(self, data):
            if self._writable:
                n = len(data) if isinstance(data, (bytes, bytearray, memoryview)) else len(str(data).encode("utf-8"))
                if self._written + n > _MAX_FILE:
                    raise OSError(errno.EFBIG, "File too large (VampShell max_file_bytes quota exceeded)")
                self._written += n
            return self._inner.write(data)

        def close(self):
            _live_streams.discard(id(self))
            return self._inner.close()

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            _live_streams.discard(id(self))
            return self._inner.__exit__(exc_type, exc, tb)

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __iter__(self):
            return iter(self._inner)

    def _guarded_open(file, mode="r", *args, **kwargs):
        # Prune closed streams
        if len(_live_streams) >= max(4, _MAX_OPEN - 4):
            raise OSError(errno.EMFILE, "Too many open files (VampShell max_open_files quota exceeded)")
        mapped = _remap_scratch(file)
        raw = _orig_open(mapped, mode, *args, **kwargs)
        writable = any(ch in str(mode) for ch in ("w", "a", "+", "x"))
        return _QuotaFileWrapper(raw, writable)

    def _guarded_exists(path):
        return _orig_exists(_remap_scratch(path))

    def _audit_hook(event, args):
        if event == "open" and len(_live_streams) >= max(4, _MAX_OPEN - 4):
            raise OSError(errno.EMFILE, "Too many open files (VampShell audit hook)")

    builtins.open = _guarded_open
    io.open = _guarded_open
    os.path.exists = _guarded_exists
    sys.addaudithook(_audit_hook)
'''


@dataclass(frozen=True)
class VampShellRuntimeInfo:
    driver: str
    kernel_version: str
    runtime_digest: str
    toolchains: dict[str, str]
    toolchain_paths: dict[str, str]
    toolchain_sha256: dict[str, str]
    safe_path_env: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SandboxHandle:
    name: str
    sandbox_root: str
    scratch_dir: str
    readonly_dir: str
    appcontainer_profile: str
    appcontainer_sid: str
    policy: dict
    created_at_utc: str
    status: str = "ready"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SandboxExecutionResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    cancelled_reason: str | None
    limit_breach: str | None
    peak_memory_bytes: int
    elapsed_ms: float
    driver: str

    def to_dict(self) -> dict:
        return asdict(self)


_RUNTIME_CACHE_LOCK = threading.Lock()
_CACHED_RUNTIME_INFO: VampShellRuntimeInfo | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _default_sandbox_storage_root() -> Path:
    """Use a non-user-profile directory on Windows (`C:\\ProgramData\\vampshell`) so AppContainer never traverses `C:\\Users`."""
    env_override = os.environ.get("VAMPSHELL_HOME")
    if env_override:
        return Path(env_override).resolve()
    if os.name == "nt":
        prog_data = Path(os.environ.get("ProgramData", r"C:\ProgramData"))
        candidate = prog_data / "vampshell"
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate.resolve()
        except OSError:
            pass
    return (Path(__file__).resolve().parents[2] / "data" / "vampshell").resolve()


def discover_host_toolchains(*, force: bool = False) -> VampShellRuntimeInfo:
    """Discover, verify, and SHA-256 pin native Python, Rust, and Node toolchains."""
    global _CACHED_RUNTIME_INFO
    if not force and _CACHED_RUNTIME_INFO is not None:
        return _CACHED_RUNTIME_INFO

    with _RUNTIME_CACHE_LOCK:
        if not force and _CACHED_RUNTIME_INFO is not None:
            return _CACHED_RUNTIME_INFO

        # 1. Base Python executable (outside workspace `.venv` so AppContainer can execute it cleanly!)
        if os.name == "nt":
            py_bin = (Path(sys.base_prefix) / "python.exe").resolve()
        else:
            py_cand = Path(sys.base_prefix) / "bin" / "python3"
            py_bin = py_cand.resolve() if py_cand.exists() else Path(sys.executable).resolve()

        # 2. Rust compiler (`rustc --print sysroot` to resolve real compiler binary, bypassing `rustup` user proxy!)
        rustc_bin: Path | None = None
        rust_extra_dirs: list[Path] = []
        rustc_which = shutil.which("rustc")
        if rustc_which:
            try:
                sysroot_out = subprocess.check_output(["rustc", "--print", "sysroot"], text=True, timeout=5).strip()
                sysroot = Path(sysroot_out).resolve()
                real_rustc = sysroot / "bin" / ("rustc.exe" if os.name == "nt" else "rustc")
                if real_rustc.exists():
                    rustc_bin = real_rustc
                    rust_extra_dirs.append(sysroot / "bin")
                    if (sysroot / "libexec").exists():
                        rust_extra_dirs.append(sysroot / "libexec")
                    if (sysroot / "lib" / "rustlib").exists():
                        rust_extra_dirs.append(sysroot / "lib" / "rustlib")
                    gnu_bin = sysroot / "lib" / "rustlib" / "x86_64-pc-windows-gnu" / "bin"
                    if gnu_bin.exists():
                        rust_extra_dirs.append(gnu_bin)
                        if (gnu_bin / "self-contained").exists():
                            rust_extra_dirs.append(gnu_bin / "self-contained")
                else:
                    rustc_bin = Path(rustc_which).resolve()
            except Exception:
                rustc_bin = Path(rustc_which).resolve()

        if os.name == "nt" and rust_extra_dirs:
            # Ensure AppContainers have Read & Execute (`RX`) ONLY on compiler runtime subdirs
            ensure_toolchain_readonly_for_appcontainers(rust_extra_dirs[:3])

        # 3. Node.js runtime
        node_which = shutil.which("node")
        node_bin = Path(node_which).resolve() if node_which else None

        toolchains_ver: dict[str, str] = {}
        toolchain_paths: dict[str, str] = {}
        toolchain_hashes: dict[str, str] = {}

        for lang, bin_path in (("python", py_bin), ("rust", rustc_bin), ("javascript", node_bin)):
            if bin_path and bin_path.exists():
                toolchain_paths[lang] = str(bin_path)
                toolchain_hashes[lang] = _sha256_file(bin_path)
                try:
                    ver = subprocess.check_output([str(bin_path), "--version"], text=True, stderr=subprocess.STDOUT, timeout=5).strip().splitlines()[0]
                except Exception:
                    ver = "available"
                toolchains_ver[lang] = ver

        path_parts: list[str] = []
        if py_bin.exists():
            path_parts.append(str(py_bin.parent))
        for d in rust_extra_dirs:
            if d.exists() and str(d) not in path_parts:
                path_parts.append(str(d))
        if node_bin and node_bin.exists():
            path_parts.append(str(node_bin.parent))
        if os.name == "nt":
            sys_root = os.environ.get("SystemRoot", r"C:\Windows")
            path_parts.extend([rf"{sys_root}\System32", sys_root])
            driver_name = "win32_appcontainer_jobobject"
            v = sys.getwindowsversion()
            k_ver = f"Windows-NT-{v.major}.{v.minor}.{v.build}"
        else:
            path_parts.extend(["/usr/local/bin", "/usr/bin", "/bin"])
            driver_name = "posix_landlock_rlimit"
            k_ver = os.uname().release if hasattr(os, "uname") else "posix"

        sep = ";" if os.name == "nt" else ":"
        safe_path = sep.join(path_parts)

        digest_material = {
            "worker_entry_sha256": _sha256_file(WORKER_SCRIPT_PATH),
            "win32_driver_sha256": _sha256_file(VAMPSHELL_DIR / "win32_kernel.py"),
            "toolchains": toolchain_hashes,
            "driver": driver_name,
        }
        rt_digest = "sha256:" + hashlib.sha256(
            json.dumps(digest_material, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        _CACHED_RUNTIME_INFO = VampShellRuntimeInfo(
            driver=driver_name,
            kernel_version=k_ver,
            runtime_digest=rt_digest,
            toolchains=toolchains_ver,
            toolchain_paths=toolchain_paths,
            toolchain_sha256=toolchain_hashes,
            safe_path_env=safe_path,
        )
        return _CACHED_RUNTIME_INFO


def compute_vampshell_runtime_digest() -> str:
    return discover_host_toolchains().runtime_digest


class VampShellGateway:
    """Control & Enforcement Plane for VampShell Sandboxes (OpenShell-compatible)."""

    def __init__(self, home_dir: str | Path | None = None) -> None:
        self.home_dir = Path(home_dir).resolve() if home_dir else _default_sandbox_storage_root()
        exec_base = _default_sandbox_storage_root() if os.name == "nt" else self.home_dir
        ns = hashlib.sha256(str(self.home_dir).encode("utf-8")).hexdigest()[:10]
        self.sandboxes_dir = (exec_base / "sandboxes" / ns) if home_dir else (exec_base / "sandboxes")
        self.ephemeral_dir = (exec_base / "ephemeral" / ns) if home_dir else (exec_base / "ephemeral")
        self.registry_path = self.home_dir / "sandboxes_registry.json"
        self.lock_path = self.home_dir / "vampshell.lock"
        self.ocsf = OCSFEventLogger(self.home_dir / "ocsf_events.jsonl")
        self.win32_driver = Win32AppContainerKernelDriver() if os.name == "nt" else None

        self.home_dir.mkdir(parents=True, exist_ok=True)
        self.sandboxes_dir.mkdir(parents=True, exist_ok=True)
        self.ephemeral_dir.mkdir(parents=True, exist_ok=True)

    def status(self) -> dict:
        rt = discover_host_toolchains()
        probe = self.win32_driver.probe_kernel_support() if self.win32_driver else {"ok": True, "driver": "posix_landlock_rlimit"}
        ocsf_ok, ocsf_count = self.ocsf.verify_chain()
        return {
            "product": "VampShell",
            "daemon_required": False,
            "idle_ram_mb": 0,
            "home_dir": str(self.home_dir),
            "kernel_probe": probe,
            "runtime": rt.to_dict(),
            "ocsf_chain_valid": ocsf_ok,
            "ocsf_events_count": ocsf_count,
            "active_named_sandboxes": len(self.list_sandboxes()),
        }

    def _prepare_isolated_dirs(self, base_dir: Path, appcontainer_sid: str) -> tuple[Path, Path, Path]:
        scratch = base_dir / "scratch"
        work = scratch / "work"
        readonly = base_dir / "readonly"
        work.mkdir(parents=True, exist_ok=True)
        (scratch / "bin").mkdir(parents=True, exist_ok=True)
        (scratch / "tmp").mkdir(parents=True, exist_ok=True)
        readonly.mkdir(parents=True, exist_ok=True)

        # Stage worker_entry.py and sitecustomize.py BEFORE locking readonly/ to Read&Execute-only!
        shutil.copy2(WORKER_SCRIPT_PATH, readonly / "worker_entry.py")
        (readonly / "sitecustomize.py").write_text(GUEST_SITECUSTOMIZE_SOURCE, encoding="utf-8")

        if os.name == "nt" and appcontainer_sid:
            apply_protected_sandbox_dacl(scratch, appcontainer_sid, writable=True)
            apply_protected_sandbox_dacl(readonly, appcontainer_sid, writable=False)
        else:
            os.chmod(readonly / "worker_entry.py", 0o555)
            os.chmod(readonly / "sitecustomize.py", 0o555)
            os.chmod(readonly, 0o555)
        return scratch, work, readonly

    def _build_guest_env(self, rt: VampShellRuntimeInfo, scratch: Path, readonly: Path, max_file_bytes: int, max_open_files: int) -> dict[str, str]:
        env = {
            "PATH": rt.safe_path_env,
            "VAMPSHELL_SAFE_PATH": rt.safe_path_env,
            "VAMPSHELL_SCRATCH_ROOT": str(scratch),
            "VAMPSHELL_READONLY_DIR": str(readonly),
            "VAMPSHELL_PYTHON_BIN": rt.toolchain_paths.get("python", sys.executable),
            "VAMPSHELL_RUSTC_BIN": rt.toolchain_paths.get("rust", "rustc"),
            "VAMPSHELL_NODE_BIN": rt.toolchain_paths.get("javascript", "node"),
            "VAMPSHELL_MAX_FILE_BYTES": str(max_file_bytes),
            "VAMPSHELL_MAX_OPEN_FILES": str(max_open_files),
            "HOME": str(scratch),
            "TMPDIR": str(scratch / "tmp"),
            "TEMP": str(scratch / "tmp"),
            "TMP": str(scratch / "tmp"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        if os.name == "nt":
            sys_root = os.environ.get("SystemRoot", r"C:\Windows")
            env.update({
                "SystemDrive": os.environ.get("SystemDrive", "C:"),
                "SystemRoot": sys_root,
                "WINDIR": sys_root,
                "ComSpec": os.environ.get("ComSpec", rf"{sys_root}\System32\cmd.exe"),
                "PATHEXT": ".COM;.EXE;.BAT;.CMD",
                "USERPROFILE": str(scratch),
                "LOCALAPPDATA": str(scratch / "tmp"),
                "APPDATA": str(scratch / "tmp"),
                "ProgramData": os.environ.get("ProgramData", r"C:\ProgramData"),
                "ALLUSERSPROFILE": os.environ.get("ALLUSERSPROFILE", r"C:\ProgramData"),
            })
        else:
            env["LANG"] = "C.UTF-8"
        return env

    def run_ephemeral_worker(
        self,
        *,
        sandbox_tag: str,
        run_id: str,
        job_id: str,
        stdin_bytes: bytes,
        wall_seconds: float,
        cpu_cores: float,
        cpu_seconds: int,
        memory_mb: int,
        pids_limit: int,
        scratch_mb: int,
        max_file_bytes: int,
        max_open_files: int,
        max_output_bytes: int,
        on_spawn: Callable[[dict], None] | None = None,
        should_cancel: Callable[[], str | None] | None = None,
    ) -> SandboxExecutionResult:
        """Spawn a single-use disposable kernel sandbox running `worker_entry.py`."""
        rt = discover_host_toolchains()
        # Fast direct AppContainer+JobObject spawn for Node.js (avoids MSI Program Files child-ACL issue & saves 1 process hop!)
        try:
            req_peek = json.loads(stdin_bytes.decode("utf-8-sig"))
        except Exception:
            req_peek = {}
        if (
            os.name == "nt"
            and str(req_peek.get("language", "")).lower() == "javascript"
            and req_peek.get("mode") in ("run_cases", "evaluate_io")
        ):
            return self._run_ephemeral_js_direct(
                rt=rt,
                req=req_peek,
                sandbox_tag=sandbox_tag,
                run_id=run_id,
                job_id=job_id,
                wall_seconds=wall_seconds,
                cpu_cores=cpu_cores,
                cpu_seconds=cpu_seconds,
                memory_mb=memory_mb,
                pids_limit=pids_limit,
                scratch_mb=scratch_mb,
                max_file_bytes=max_file_bytes,
                max_open_files=max_open_files,
                max_output_bytes=max_output_bytes,
                on_spawn=on_spawn,
                should_cancel=should_cancel,
            )

        py_bin = rt.toolchain_paths.get("python")
        if not py_bin or not Path(py_bin).exists():
            return SandboxExecutionResult(
                ok=False, returncode=-1, stdout="", stderr="Python runtime missing",
                timed_out=False, cancelled_reason=None, limit_breach=None,
                peak_memory_bytes=0, elapsed_ms=0.0, driver=rt.driver,
            )

        tok = secrets.token_hex(4)
        safe_tag = "".join(c for c in sandbox_tag if c.isalnum() or c in ("-", "_"))[:28] or "job"
        prof_name = f"vampshell.ephem.{safe_tag}.{tok}".lower()
        box_dir = self.ephemeral_dir / f"{safe_tag}-{tok}"
        box_dir.mkdir(parents=True, exist_ok=True)

        psid_ptr = 0
        sid_str = ""
        try:
            if self.win32_driver is not None:
                psid_ptr, sid_str = self.win32_driver.create_profile_sid(prof_name)

            scratch, work, readonly = self._prepare_isolated_dirs(box_dir, sid_str)
            env_map = self._build_guest_env(rt, scratch, readonly, max_file_bytes, max_open_files)
            worker_py = readonly / "worker_entry.py"

            def _notify_spawn(pid: int, ctime_100ns: int) -> None:
                if on_spawn is not None:
                    on_spawn({
                        "pid": pid,
                        "create_time_100ns": ctime_100ns,
                        "appcontainer_profile": prof_name,
                        "sandbox_root": str(box_dir),
                    })

            if self.win32_driver is not None:
                cmd_str = f'"{py_bin}" -s -B "{worker_py}"'
                raw = self.win32_driver.run_process(
                    command_line=cmd_str,
                    cwd=work,
                    scratch_dir=scratch,
                    appcontainer_psid=psid_ptr,
                    env_map=env_map,
                    stdin_bytes=stdin_bytes,
                    wall_seconds=wall_seconds,
                    cpu_cores=cpu_cores,
                    cpu_seconds=cpu_seconds,
                    memory_mb=memory_mb,
                    pids_limit=pids_limit,
                    scratch_mb=scratch_mb,
                    max_file_bytes=max_file_bytes,
                    max_output_bytes=max_output_bytes,
                    on_spawn=_notify_spawn,
                    should_cancel=should_cancel,
                )
            else:
                raw = self._run_posix_process(
                    cmd=[py_bin, "-s", "-B", str(worker_py)],
                    cwd=work,
                    env_map=env_map,
                    stdin_bytes=stdin_bytes,
                    wall_seconds=wall_seconds,
                    cpu_seconds=cpu_seconds,
                    memory_mb=memory_mb,
                    max_file_bytes=max_file_bytes,
                    max_open_files=max_open_files,
                    max_output_bytes=max_output_bytes,
                    on_spawn=_notify_spawn,
                    should_cancel=should_cancel,
                )

            disp = "Allowed" if (raw["spawn_ok"] and raw["returncode"] == 0 and not raw["limit_breach"]) else "Blocked"
            self.ocsf.emit(
                class_uid=CLASS_PROCESS_ACTIVITY if not raw["limit_breach"] else CLASS_SECURITY_FINDING,
                activity_name="ephemeral_sandbox_exec",
                disposition=disp,
                severity="Informational" if disp == "Allowed" else "Medium",
                sandbox_name=prof_name,
                run_id=run_id,
                job_id=job_id,
                policy_name="guardian-ephemeral-v1",
                message=f"rc={raw['returncode']} elapsed={raw['elapsed_ms']}ms breach={raw['limit_breach']}",
                metadata_extra={"peak_memory_bytes": raw["peak_memory_bytes"], "driver": rt.driver},
            )

            return SandboxExecutionResult(
                ok=bool(raw["spawn_ok"] and raw["returncode"] == 0 and not raw["timed_out"] and not raw["limit_breach"] and not raw["cancelled_reason"]),
                returncode=int(raw["returncode"]),
                stdout=raw["stdout"],
                stderr=raw["stderr"],
                timed_out=bool(raw["timed_out"]),
                cancelled_reason=raw["cancelled_reason"],
                limit_breach=raw["limit_breach"],
                peak_memory_bytes=int(raw["peak_memory_bytes"]),
                elapsed_ms=float(raw["elapsed_ms"]),
                driver=rt.driver,
            )
        finally:
            if os.name != "nt":
                try:
                    os.chmod(box_dir / "readonly", 0o700)
                except Exception:
                    pass
            shutil.rmtree(box_dir, ignore_errors=True)
            if self.win32_driver is not None:
                self.win32_driver.free_profile(psid_ptr, prof_name, delete_profile=True)

    def _run_ephemeral_js_direct(
        self,
        *,
        rt: VampShellRuntimeInfo,
        req: dict,
        sandbox_tag: str,
        run_id: str,
        job_id: str,
        wall_seconds: float,
        cpu_cores: float,
        cpu_seconds: int,
        memory_mb: int,
        pids_limit: int,
        scratch_mb: int,
        max_file_bytes: int,
        max_open_files: int,
        max_output_bytes: int,
        on_spawn: Callable[[dict], None] | None = None,
        should_cancel: Callable[[], str | None] | None = None,
    ) -> SandboxExecutionResult:
        """Spawn Node.js directly inside the AppContainer + JobObject from the host supervisor."""
        from backend.vampshell.worker_entry import JS_RUNNER_SCRIPT

        node_bin = rt.toolchain_paths.get("javascript")
        if not node_bin or not Path(node_bin).exists() or self.win32_driver is None:
            return SandboxExecutionResult(
                ok=False, returncode=-1, stdout="", stderr="Node.js runtime missing",
                timed_out=False, cancelled_reason=None, limit_breach=None,
                peak_memory_bytes=0, elapsed_ms=0.0, driver=rt.driver,
            )

        tok = secrets.token_hex(4)
        safe_tag = "".join(c for c in sandbox_tag if c.isalnum() or c in ("-", "_"))[:28] or "js"
        prof_name = f"vampshell.ephem.{safe_tag}.{tok}".lower()
        box_dir = self.ephemeral_dir / f"{safe_tag}-{tok}"
        box_dir.mkdir(parents=True, exist_ok=True)
        psid_ptr = 0
        try:
            psid_ptr, sid_str = self.win32_driver.create_profile_sid(prof_name)
            scratch = box_dir / "scratch"
            work = scratch / "work"
            readonly = box_dir / "readonly"
            work.mkdir(parents=True, exist_ok=True)
            (scratch / "tmp").mkdir(parents=True, exist_ok=True)
            readonly.mkdir(parents=True, exist_ok=True)

            # Stage candidate files into scratch/work safely
            files = req.get("files", {}) or {}
            for rel, content in list(files.items())[:16]:
                norm = Path(str(rel))
                if norm.is_absolute() or ".." in norm.parts:
                    raise ValueError(f"invalid relative path {rel!r}")
                dest = (work / norm).resolve()
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(str(content).encode("utf-8")[:65536])

            entry_rel = str(req.get("entry_file", "solution.js"))
            spec_json = work / "_js_spec.json"
            spec_json.write_text(
                json.dumps({
                    "module_rel": entry_rel,
                    "entrypoint": str(req.get("entrypoint", "")),
                    "cases": list(req.get("cases", []))[:64],
                }),
                encoding="utf-8",
            )
            inline_js = (
                "const fs=require('fs'),vm=require('vm');"
                "function enc(v){"
                "if(v===null||v===undefined)return{__type__:'none',value:null};"
                "if(typeof v==='boolean')return{__type__:'bool',value:v};"
                "if(typeof v==='number'){if(Number.isNaN(v))return{__type__:'nan',value:'NaN'};"
                "if(!Number.isFinite(v))return{__type__:'inf',value:v>0?'+Inf':'-Inf'};"
                "return{__type__:Number.isInteger(v)?'int':'float',value:v};}"
                "if(typeof v==='string')return{__type__:'str',value:v.slice(0,8192)};"
                "if(Array.isArray(v))return{__type__:'list',value:v.slice(0,256).map(enc)};"
                "if(typeof v==='object')return{__type__:'dict',value:Object.entries(v).slice(0,256).map(([k,x])=>[enc(k),enc(x)])};"
                "return{__type__:'repr',value:String(v).slice(0,4096)};}"
                "const p=JSON.parse(fs.readFileSync('_js_spec.json','utf8'));"
                "try{fs.unlinkSync('_js_spec.json');}catch(_){}"
                "const m={exports:{}};"
                "try{const src=fs.readFileSync(p.module_rel,'utf8');"
                "vm.runInNewContext(src,{module:m,exports:m.exports},{filename:p.module_rel,timeout:3000});"
                "}catch(e){process.stdout.write(JSON.stringify({load_ok:false,error_type:e&&e.name||'Error',error:String(e&&e.message||e).slice(0,1024),results:[]}));process.exit(0);}"
                "const fn=typeof m.exports==='function'?m.exports:m.exports[p.entrypoint];"
                "if(typeof fn!=='function'){process.stdout.write(JSON.stringify({load_ok:false,error_type:'TypeError',error:'entrypoint '+p.entrypoint+' is not a function',results:[]}));process.exit(0);}"
                "const r=[];for(const c of p.cases){try{const o=fn(...(c.args||[]));r.push({case_id:c.case_id||'',ok:true,typed_output:enc(o),error_type:null,error:null});}"
                "catch(e){r.push({case_id:c.case_id||'',ok:false,typed_output:null,error_type:e&&e.name||'Error',error:String(e&&e.message||e).slice(0,512)});}}"
                "process.stdout.write(JSON.stringify({load_ok:true,results:r}));"
            )

            apply_protected_sandbox_dacl(scratch, sid_str, writable=True)
            apply_protected_sandbox_dacl(readonly, sid_str, writable=False)

            env_map = self._build_guest_env(rt, scratch, readonly, max_file_bytes, max_open_files)

            def _notify_spawn(pid: int, ctime_100ns: int) -> None:
                if on_spawn is not None:
                    on_spawn({
                        "pid": pid,
                        "create_time_100ns": ctime_100ns,
                        "appcontainer_profile": prof_name,
                        "sandbox_root": str(box_dir),
                    })

            cmd_str = subprocess.list2cmdline([node_bin, "-e", inline_js])
            raw = self.win32_driver.run_process(
                command_line=cmd_str,
                cwd=work,
                scratch_dir=scratch,
                appcontainer_psid=psid_ptr,
                env_map=env_map,
                stdin_bytes=b"",
                wall_seconds=wall_seconds,
                cpu_cores=cpu_cores,
                cpu_seconds=cpu_seconds,
                memory_mb=max(memory_mb, 512),
                pids_limit=pids_limit,
                scratch_mb=scratch_mb,
                max_file_bytes=max_file_bytes,
                max_output_bytes=max_output_bytes,
                on_spawn=_notify_spawn,
                should_cancel=should_cancel,
            )

            # Wrap output into identical worker JSON envelope expected by GuardianSupervisor
            if raw["timed_out"]:
                envelope_out = json.dumps({"status": "timed_out", "elapsed_ms": raw["elapsed_ms"]})
            elif raw["limit_breach"] == "output_bytes":
                envelope_out = json.dumps({"status": "output_limit_exceeded", "elapsed_ms": raw["elapsed_ms"]})
            elif raw["returncode"] != 0:
                envelope_out = json.dumps({
                    "status": "runtime_error",
                    "returncode": raw["returncode"],
                    "stdout": raw["stdout"][:4096],
                    "stderr": raw["stderr"][:4096],
                    "elapsed_ms": raw["elapsed_ms"],
                })
            else:
                try:
                    parsed_runner = json.loads(raw["stdout"])
                    envelope_out = json.dumps({
                        "status": "ok",
                        "runner": parsed_runner,
                        "returncode": 0,
                        "stdout": raw["stdout"][:4096],
                        "stderr": raw["stderr"][:4096],
                        "elapsed_ms": raw["elapsed_ms"],
                    })
                except Exception:
                    envelope_out = json.dumps({"status": "runner_parse_error", "stdout": raw["stdout"][:1024]})

            self.ocsf.emit(
                class_uid=CLASS_PROCESS_ACTIVITY if not raw["limit_breach"] else CLASS_SECURITY_FINDING,
                activity_name="ephemeral_js_sandbox_exec",
                disposition="Allowed" if raw["returncode"] == 0 else "Blocked",
                sandbox_name=prof_name,
                run_id=run_id,
                job_id=job_id,
                policy_name="guardian-ephemeral-v1",
                message=f"js rc={raw['returncode']} elapsed={raw['elapsed_ms']}ms",
            )
            return SandboxExecutionResult(
                ok=bool(raw["spawn_ok"] and raw["returncode"] == 0 and not raw["timed_out"] and not raw["limit_breach"] and not raw["cancelled_reason"]),
                returncode=0 if raw["returncode"] == 0 else int(raw["returncode"]),
                stdout=envelope_out,
                stderr=raw["stderr"],
                timed_out=bool(raw["timed_out"]),
                cancelled_reason=raw["cancelled_reason"],
                limit_breach=raw["limit_breach"],
                peak_memory_bytes=int(raw["peak_memory_bytes"]),
                elapsed_ms=float(raw["elapsed_ms"]),
                driver=rt.driver,
            )
        finally:
            shutil.rmtree(box_dir, ignore_errors=True)
            if psid_ptr:
                self.win32_driver.free_profile(psid_ptr, prof_name, delete_profile=True)

    # ------------------------------------------------------------------
    # Named OpenShell-compatible Sandbox Lifecycle (`vampshell sandbox ...`)
    # ------------------------------------------------------------------
    def _load_registry_unlocked(self) -> dict[str, dict]:
        if not self.registry_path.exists():
            return {}
        try:
            return json.loads(self.registry_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_registry_unlocked(self, reg: dict[str, dict]) -> None:
        from backend.guardian.audit import atomic_write_json
        atomic_write_json(self.registry_path, reg)

    def create_sandbox(self, name: str, *, policy: VampShellPolicy | None = None) -> SandboxHandle:
        from backend.guardian.audit import file_lock, utc_iso
        clean_name = "".join(c for c in name.strip().lower() if c.isalnum() or c in ("-", "_"))[:32]
        if not clean_name:
            raise ValueError("sandbox name must contain alphanumeric characters")
        pol = policy or VampShellPolicy(name=f"{clean_name}-policy")
        lint = prove_policy_safety(pol)
        if not lint.valid:
            raise PermissionError(f"policy failed formal safety verification: {'; '.join(lint.errors)}")

        prof_name = f"vampshell.sbx.{clean_name}"
        box_dir = self.sandboxes_dir / clean_name
        psid_ptr = 0
        sid_str = ""
        if self.win32_driver is not None:
            psid_ptr, sid_str = self.win32_driver.create_profile_sid(prof_name)
            self.win32_driver.free_profile(psid_ptr, prof_name, delete_profile=False)

        scratch, _work, readonly = self._prepare_isolated_dirs(box_dir, sid_str)
        handle = SandboxHandle(
            name=clean_name,
            sandbox_root=str(box_dir),
            scratch_dir=str(scratch),
            readonly_dir=str(readonly),
            appcontainer_profile=prof_name,
            appcontainer_sid=sid_str,
            policy=pol.to_dict(),
            created_at_utc=utc_iso(),
            status="ready",
        )
        with file_lock(self.lock_path):
            reg = self._load_registry_unlocked()
            reg[clean_name] = handle.to_dict()
            self._save_registry_unlocked(reg)

        self.ocsf.emit(
            class_uid=CLASS_PROCESS_ACTIVITY,
            activity_name="sandbox_create",
            disposition="Allowed",
            sandbox_name=clean_name,
            policy_name=pol.name,
            message=f"Created zero-daemon sandbox {clean_name!r}",
        )
        return handle

    def get_sandbox(self, name: str) -> SandboxHandle:
        from backend.guardian.audit import file_lock
        with file_lock(self.lock_path):
            reg = self._load_registry_unlocked()
        if name not in reg:
            raise KeyError(f"sandbox {name!r} not found")
        return SandboxHandle(**reg[name])

    def list_sandboxes(self) -> list[SandboxHandle]:
        from backend.guardian.audit import file_lock
        with file_lock(self.lock_path):
            reg = self._load_registry_unlocked()
        return [SandboxHandle(**v) for v in reg.values()]

    def update_network_policy(
        self,
        sandbox_name: str,
        *,
        rule_name: str,
        binary_path: str,
        endpoint_spec: str,
    ) -> VampShellPolicy:
        """Dynamic OpenShell-compatible `policy update` (`host:port:access:protocol:enforcement`)."""
        from backend.guardian.audit import file_lock
        parts = endpoint_spec.split(":")
        if len(parts) < 2:
            raise ValueError("endpoint must follow 'host:port[:access[:protocol[:enforcement]]]'")
        host = parts[0].strip().lower()
        port = int(parts[1])
        access = parts[2].strip().lower() if len(parts) > 2 else "read-only"
        proto = parts[3].strip().lower() if len(parts) > 3 else "https"
        enf = parts[4].strip().lower() if len(parts) > 4 else "enforce"

        with file_lock(self.lock_path):
            reg = self._load_registry_unlocked()
            if sandbox_name not in reg:
                raise KeyError(f"sandbox {sandbox_name!r} not found")
            pol = VampShellPolicy.from_dict(reg[sandbox_name]["policy"])
            pol.network_policies[rule_name] = NetworkPolicyRule(
                rule_id=rule_name,
                name=rule_name,
                endpoints=(EndpointRule(host=host, port=port, protocol=proto),),
                binaries=(binary_path,),
                access=access,
                enforcement=enf,
            )
            lint = prove_policy_safety(pol)
            if not lint.valid:
                self.ocsf.emit(
                    class_uid=CLASS_NETWORK_ACTIVITY,
                    activity_name="policy_update_rejected",
                    disposition="Blocked",
                    severity="High",
                    sandbox_name=sandbox_name,
                    policy_name=pol.name,
                    message="; ".join(lint.errors),
                )
                raise PermissionError(f"dynamic policy update rejected by safety prover: {'; '.join(lint.errors)}")
            reg[sandbox_name]["policy"] = pol.to_dict()
            self._save_registry_unlocked(reg)

        self.ocsf.emit(
            class_uid=CLASS_NETWORK_ACTIVITY,
            activity_name="policy_update_applied",
            disposition="Allowed",
            sandbox_name=sandbox_name,
            policy_name=pol.name,
            message=f"Updated rule {rule_name!r} -> {host}:{port} ({access})",
        )
        return pol

    def exec_in_sandbox(self, sandbox_name: str, command: list[str], *, stdin_text: str = "") -> SandboxExecutionResult:
        handle = self.get_sandbox(sandbox_name)
        pol = VampShellPolicy.from_dict(handle.policy)
        pr = pol.process
        rt = discover_host_toolchains()

        # Resolve well-known tool shorthands (`python`, `node`, `rustc`) to pinned host paths
        resolved_cmd = list(command)
        if resolved_cmd:
            head = Path(resolved_cmd[0]).stem.lower()
            if head in ("python", "python3") and "python" in rt.toolchain_paths:
                resolved_cmd[0] = rt.toolchain_paths["python"]
            elif head == "node" and "javascript" in rt.toolchain_paths:
                resolved_cmd[0] = rt.toolchain_paths["javascript"]
            elif head == "rustc" and "rust" in rt.toolchain_paths:
                resolved_cmd[0] = rt.toolchain_paths["rust"]

        scratch = Path(handle.scratch_dir)
        work = scratch / "work"
        readonly = Path(handle.readonly_dir)
        work.mkdir(parents=True, exist_ok=True)
        env_map = self._build_guest_env(rt, scratch, readonly, pr.max_file_bytes, pr.max_open_files)
        env_map["PYTHONPATH"] = str(readonly)
        env_map["VAMPSHELL_ENFORCE_QUOTAS"] = "1"

        if self.win32_driver is not None:
            psid_ptr, _ = self.win32_driver.create_profile_sid(handle.appcontainer_profile)
            try:
                cmd_line = subprocess.list2cmdline(resolved_cmd)
                raw = self.win32_driver.run_process(
                    command_line=cmd_line,
                    cwd=work,
                    scratch_dir=scratch,
                    appcontainer_psid=psid_ptr,
                    env_map=env_map,
                    stdin_bytes=stdin_text.encode("utf-8"),
                    wall_seconds=pr.wall_seconds,
                    cpu_cores=pr.cpu_cores,
                    cpu_seconds=pr.cpu_seconds,
                    memory_mb=pr.memory_mb,
                    pids_limit=pr.pids_limit,
                    scratch_mb=pr.scratch_mb,
                    max_file_bytes=pr.max_file_bytes,
                    max_output_bytes=pr.max_output_bytes,
                )
            finally:
                self.win32_driver.free_profile(psid_ptr, handle.appcontainer_profile, delete_profile=False)
        else:
            raw = self._run_posix_process(
                cmd=resolved_cmd,
                cwd=work,
                env_map=env_map,
                stdin_bytes=stdin_text.encode("utf-8"),
                wall_seconds=pr.wall_seconds,
                cpu_seconds=pr.cpu_seconds,
                memory_mb=pr.memory_mb,
                max_file_bytes=pr.max_file_bytes,
                max_open_files=pr.max_open_files,
                max_output_bytes=pr.max_output_bytes,
            )

        disp = "Allowed" if (raw["spawn_ok"] and raw["returncode"] == 0 and not raw["limit_breach"]) else "Blocked"
        self.ocsf.emit(
            class_uid=CLASS_PROCESS_ACTIVITY if not raw["limit_breach"] else CLASS_SECURITY_FINDING,
            activity_name="sandbox_exec",
            disposition=disp,
            severity="Informational" if disp == "Allowed" else "Medium",
            sandbox_name=sandbox_name,
            policy_name=pol.name,
            message=f"exec {resolved_cmd[0] if resolved_cmd else ''} -> rc={raw['returncode']}",
        )
        return SandboxExecutionResult(
            ok=bool(raw["spawn_ok"] and raw["returncode"] == 0 and not raw["timed_out"] and not raw["limit_breach"]),
            returncode=int(raw["returncode"]),
            stdout=raw["stdout"],
            stderr=raw["stderr"],
            timed_out=bool(raw["timed_out"]),
            cancelled_reason=raw["cancelled_reason"],
            limit_breach=raw["limit_breach"],
            peak_memory_bytes=int(raw["peak_memory_bytes"]),
            elapsed_ms=float(raw["elapsed_ms"]),
            driver=rt.driver,
        )

    def destroy_sandbox(self, name: str) -> dict:
        from backend.guardian.audit import file_lock
        with file_lock(self.lock_path):
            reg = self._load_registry_unlocked()
            rec = reg.pop(name, None)
            self._save_registry_unlocked(reg)
        if not rec:
            raise KeyError(f"sandbox {name!r} not found")
        kill_sandbox_process_record(
            pid=None,
            create_time_100ns=None,
            appcontainer_profile=rec.get("appcontainer_profile"),
            sandbox_root=rec.get("sandbox_root"),
        )
        self.ocsf.emit(
            class_uid=CLASS_PROCESS_ACTIVITY,
            activity_name="sandbox_destroy",
            disposition="Allowed",
            sandbox_name=name,
            message=f"Destroyed sandbox {name!r}",
        )
        return {"ok": True, "destroyed": name}

    def _run_posix_process(
        self,
        *,
        cmd: list[str],
        cwd: Path,
        env_map: dict[str, str],
        stdin_bytes: bytes,
        wall_seconds: float,
        cpu_seconds: int,
        memory_mb: int,
        max_file_bytes: int,
        max_open_files: int,
        max_output_bytes: int,
        on_spawn: Callable[[int, int], None] | None = None,
        should_cancel: Callable[[], str | None] | None = None,
    ) -> dict:
        import resource
        import signal

        t0 = time.monotonic()

        def _preexec() -> None:
            os.setsid()
            mem_b = max(32, int(memory_mb)) * 1024 * 1024
            for rtype, val in (
                (resource.RLIMIT_AS, (mem_b, mem_b)),
                (resource.RLIMIT_CPU, (max(1, int(cpu_seconds)), max(1, int(cpu_seconds)))),
                (resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes)),
                (resource.RLIMIT_NOFILE, (max_open_files, max_open_files)),
            ):
                try:
                    resource.setrlimit(rtype, val)
                except Exception:
                    pass

        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env_map,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=_preexec,
        )
        if on_spawn is not None:
            on_spawn(proc.pid, 0)
        try:
            if proc.stdin:
                proc.stdin.write(stdin_bytes)
                proc.stdin.close()
            deadline = time.monotonic() + float(wall_seconds)
            timed_out = False
            cancelled_reason = None
            while proc.poll() is None:
                if time.monotonic() >= deadline:
                    timed_out = True
                    os.killpg(proc.pid, signal.SIGKILL)
                    break
                if should_cancel:
                    cr = should_cancel()
                    if cr:
                        cancelled_reason = cr
                        os.killpg(proc.pid, signal.SIGKILL)
                        break
                time.sleep(0.02)
            out_b = proc.stdout.read(max_output_bytes + 1) if proc.stdout else b""
            err_b = proc.stderr.read(max_output_bytes + 1) if proc.stderr else b""
            exceeded = len(out_b) + len(err_b) > max_output_bytes
            return {
                "spawn_ok": True,
                "returncode": proc.returncode or 0,
                "stdout": out_b[:max_output_bytes].decode("utf-8", errors="replace"),
                "stderr": err_b[:max_output_bytes].decode("utf-8", errors="replace"),
                "timed_out": timed_out,
                "cancelled_reason": cancelled_reason,
                "limit_breach": "output_bytes" if exceeded else ("wall_seconds" if timed_out else None),
                "peak_memory_bytes": 0,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
            }
        finally:
            for s in (proc.stdin, proc.stdout, proc.stderr):
                if s:
                    s.close()

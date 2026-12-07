"""External Guardian state store, OS-identity control auth, audit log, and quarantine.

All Guardian files live outside room scratch directories and outside VM guests.
Emergency-stop latches persist across process restarts via fsynced atomic state updates.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import getpass
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import subprocess
import threading
import time

if os.name == "nt":
    import msvcrt
else:
    import fcntl

_INPROC_LOCKS: dict[str, threading.RLock] = {}
_INPROC_GUARD = threading.Lock()
_THREAD_HELD = threading.local()


def _get_inproc_lock(lock_path: Path) -> threading.RLock:
    key = str(lock_path.resolve()).lower()
    with _INPROC_GUARD:
        lk = _INPROC_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _INPROC_LOCKS[key] = lk
        return lk


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def current_os_identity() -> str:
    """Return canonical host OS user identity for local control authorization."""
    domain = os.environ.get("USERDOMAIN", "")
    try:
        user = getpass.getuser()
    except Exception:
        user = os.environ.get("USERNAME") or os.environ.get("USER") or "unknown"
    return f"{domain}\\{user}" if domain else str(user)


def restrict_path_to_current_user(path: Path) -> bool:
    """Restrict Guardian control directory/token permissions to the current OS user."""
    try:
        if os.name == "nt":
            user = current_os_identity()
            subprocess.run(
                ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:(OI)(CI)F" if path.is_dir() else f"{user}:F"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        else:
            os.chmod(path, 0o700 if path.is_dir() else 0o600)
        return True
    except Exception:
        return False


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp")
    encoded = json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
    try:
        os.write(fd, encoded)
        os.fsync(fd)
    finally:
        os.close(fd)
    # Retry os.replace briefly on Windows NTFS if a concurrent reader holds a transient share handle.
    for attempt in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 39:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.01)


@contextmanager
def file_lock(lock_path: Path, timeout_s: float = 10.0):
    """Reentrant cross-thread and cross-process exclusive lock for Guardian state & audit updates."""
    key = str(lock_path.resolve()).lower()
    held: set[str] = getattr(_THREAD_HELD, "paths", None)  # type: ignore[assignment]
    if held is None:
        held = set()
        _THREAD_HELD.paths = held
    if key in held:
        # Same thread already holds both the in-process RLock and OS file lock for this path!
        yield
        return

    inproc = _get_inproc_lock(lock_path)
    with inproc:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
        if os.path.getsize(lock_path) == 0:
            os.write(fd, b"0")
        deadline = time.monotonic() + max(0.5, timeout_s)
        acquired = False
        try:
            while True:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    if os.name == "nt":
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    held.add(key)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out acquiring Guardian lock: {lock_path}")
                    time.sleep(0.02)
            yield
        finally:
            held.discard(key)
            if acquired:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    if os.name == "nt":
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)


class GuardianAuditLog:
    """Append-only SHA-256 hash-chained audit log for Guardian admissions and operator actions."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _tail_state(self) -> tuple[int, str]:
        if not self.log_path.exists():
            return 0, "0" * 64
        lines = [ln for ln in self.log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        if not lines:
            return 0, "0" * 64
        last = json.loads(lines[-1])
        return int(last.get("seq", len(lines))), str(last.get("entry_hash", "0" * 64))

    def record(
        self,
        event_type: str,
        *,
        policy_revision: str,
        run_id: str | None = None,
        job_id: str | None = None,
        operator: str | None = None,
        detail: dict | None = None,
    ) -> dict:
        seq_prev, prev_hash = self._tail_state()
        entry_core = {
            "seq": seq_prev + 1,
            "timestamp_utc": utc_iso(),
            "monotonic_s": round(time.monotonic(), 6),
            "event_type": str(event_type),
            "operator": str(operator or current_os_identity()),
            "policy_revision": str(policy_revision),
            "run_id": str(run_id) if run_id else None,
            "job_id": str(job_id) if job_id else None,
            "detail": detail or {},
            "prev_hash": prev_hash,
        }
        digest = hashlib.sha256(
            json.dumps(entry_core, sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()
        entry = {**entry_core, "entry_hash": digest}
        line = (json.dumps(entry, allow_nan=False) + "\n").encode("utf-8")
        fd = os.open(str(self.log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o600)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
        return entry

    def recent(self, limit: int = 50, run_id: str | None = None) -> list[dict]:
        if not self.log_path.exists():
            return []
        out: list[dict] = []
        for ln in self.log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            if run_id is not None and rec.get("run_id") not in (run_id, None):
                continue
            out.append(rec)
        return out[-max(1, int(limit)) :]

    def verify_chain(self) -> tuple[bool, int]:
        if not self.log_path.exists():
            return True, 0
        prev = "0" * 64
        count = 0
        for ln in self.log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            entry_hash = rec.pop("entry_hash", "")
            if rec.get("prev_hash") != prev:
                return False, count
            expected = hashlib.sha256(
                json.dumps(rec, sort_keys=True, allow_nan=False).encode("utf-8")
            ).hexdigest()
            if not hmac.compare_digest(entry_hash, expected):
                return False, count
            prev = entry_hash
            count += 1
        return True, count


class QuarantineStore:
    """Stores interrupted or policy-breaching job metadata outside room workspaces."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def quarantine_job(
        self,
        job_id: str,
        *,
        run_id: str | None,
        reason: str,
        metadata: dict | None = None,
    ) -> dict:
        safe_id = "".join(ch for ch in str(job_id) if ch.isalnum() or ch in ("-", "_"))[:80] or secrets.token_hex(6)
        record = {
            "quarantine_id": f"quar-{safe_id}-{int(time.time() * 1000)}",
            "job_id": str(job_id),
            "run_id": str(run_id) if run_id else None,
            "reason": str(reason),
            "quarantined_at_utc": utc_iso(),
            "metadata": metadata or {},
        }
        dest = self.root / f"{record['quarantine_id']}.json"
        atomic_write_json(dest, record)
        return record

    def list_records(self, limit: int = 50) -> list[dict]:
        files = sorted(self.root.glob("quar-*.json"), key=lambda p: p.stat().st_mtime)
        out = []
        for p in files[-max(1, int(limit)) :]:
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        return out

    def count(self) -> int:
        return sum(1 for _ in self.root.glob("quar-*.json"))


class GuardianControlAuth:
    """OS-identity and owner-only token verification for local Guardian control transport."""

    def __init__(self, guardian_dir: Path) -> None:
        self.guardian_dir = Path(guardian_dir)
        self.token_path = self.guardian_dir / "guardian.token"

    def ensure_initialized(self, owner_identity: str | None = None) -> str:
        self.guardian_dir.mkdir(parents=True, exist_ok=True)
        restrict_path_to_current_user(self.guardian_dir)
        if not self.token_path.exists():
            tok = secrets.token_hex(32)
            payload = {
                "owner_identity": owner_identity or current_os_identity(),
                "token": tok,
                "created_at_utc": utc_iso(),
            }
            atomic_write_json(self.token_path, payload)
            restrict_path_to_current_user(self.token_path)
            return tok
        data = json.loads(self.token_path.read_text(encoding="utf-8"))
        return str(data["token"])

    def read_local_token(self) -> str:
        if not self.token_path.exists():
            return self.ensure_initialized()
        data = json.loads(self.token_path.read_text(encoding="utf-8"))
        return str(data["token"])

    def authorize(self, token: str | None = None, caller_identity: str | None = None) -> None:
        if not self.token_path.exists():
            raise PermissionError("Guardian control token missing; service uninitialized")
        data = json.loads(self.token_path.read_text(encoding="utf-8"))
        expected_owner = str(data.get("owner_identity", ""))
        actual_caller = str(caller_identity or current_os_identity())
        if expected_owner and actual_caller.lower() != expected_owner.lower():
            raise PermissionError(
                f"OS identity mismatch for Guardian control: caller={actual_caller!r} owner={expected_owner!r}"
            )
        provided_token = token if token is not None else self.read_local_token()
        if not hmac.compare_digest(str(provided_token), str(data.get("token", ""))):
            raise PermissionError("invalid Guardian control token")

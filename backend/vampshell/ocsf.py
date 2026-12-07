"""OCSF v1.8.0 Security Telemetry & Hash-Chained Audit Stream for VampShell.

Emits Open Cybersecurity Schema Framework (OCSF) v1.8.0 compliant JSONL events
(`Process Activity [1007]`, `File System Activity [1001]`, `Network Activity [4001]`,
`Security Finding [2001]`) chained with SHA-256 integrity hashes.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

OCSF_SCHEMA_VERSION = "1.8.0"

CLASS_FILE_ACTIVITY = 1001
CLASS_PROCESS_ACTIVITY = 1007
CLASS_SECURITY_FINDING = 2001
CLASS_NETWORK_ACTIVITY = 4001

DISPOSITION_IDS: dict[str, int] = {
    "Allowed": 1,
    "Blocked": 2,
    "Quarantined": 3,
    "Logged": 17,
}

SEVERITY_IDS: dict[str, int] = {
    "Informational": 1,
    "Low": 2,
    "Medium": 3,
    "High": 4,
    "Critical": 5,
}


class OCSFEventLogger:
    """Append-only SHA-256 hash-chained OCSF v1.8.0 JSONL telemetry stream."""

    def __init__(self, log_path: Path) -> None:
        from backend.guardian.audit import restrict_path_to_current_user

        self.log_path = Path(log_path).resolve()
        self.lock_path = self.log_path.with_suffix(".ocsf.lock")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        restrict_path_to_current_user(self.log_path.parent)

    def emit(
        self,
        *,
        class_uid: int,
        activity_name: str,
        disposition: str = "Allowed",
        severity: str = "Informational",
        sandbox_name: str = "",
        run_id: str | None = None,
        job_id: str | None = None,
        policy_name: str = "",
        message: str = "",
        metadata_extra: dict[str, Any] | None = None,
    ) -> dict:
        from backend.guardian.audit import current_os_identity, file_lock
        now = datetime.now(timezone.utc)
        class_names = {
            CLASS_FILE_ACTIVITY: ("System Activity", 1, "File System Activity"),
            CLASS_PROCESS_ACTIVITY: ("System Activity", 1, "Process Activity"),
            CLASS_SECURITY_FINDING: ("Findings", 2, "Security Finding"),
            CLASS_NETWORK_ACTIVITY: ("Network Activity", 4, "Network Activity"),
        }
        cat_name, cat_uid, cls_name = class_names.get(class_uid, ("System Activity", 1, "Process Activity"))
        disp_id = DISPOSITION_IDS.get(disposition, 17)
        sev_id = SEVERITY_IDS.get(severity, 1)

        with file_lock(self.lock_path):
            prev_hash = "0" * 64
            seq = 1
            if self.log_path.exists():
                lines = [ln for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if lines:
                    last = json.loads(lines[-1])
                    prev_hash = str(last.get("chain_hash", prev_hash))
                    seq = int(last.get("seq", len(lines))) + 1

            event: dict[str, Any] = {
                "seq": seq,
                "time": int(now.timestamp() * 1000),
                "time_dt": now.isoformat(timespec="milliseconds"),
                "class_uid": class_uid,
                "class_name": cls_name,
                "category_uid": cat_uid,
                "category_name": cat_name,
                "activity_name": activity_name,
                "severity_id": sev_id,
                "severity": severity,
                "disposition_id": disp_id,
                "disposition": disposition,
                "message": message,
                "actor": {
                    "user": {"name": current_os_identity()},
                    "session": {"uid": sandbox_name or (run_id or "host")},
                },
                "metadata": {
                    "version": OCSF_SCHEMA_VERSION,
                    "product": {"name": "VampShell", "vendor_name": "brain.link"},
                    "policy_name": policy_name,
                    "sandbox_name": sandbox_name,
                    "run_id": run_id,
                    "job_id": job_id,
                },
                "unmapped": metadata_extra or {},
                "prev_hash": prev_hash,
            }
            canonical = json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            event["chain_hash"] = hashlib.sha256(canonical).hexdigest()

            fd = os.open(
                str(self.log_path),
                os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0),
                0o600,
            )
            try:
                os.write(fd, (json.dumps(event, allow_nan=False) + "\n").encode("utf-8"))
            finally:
                os.close(fd)
            return event

    def query(
        self,
        *,
        sandbox_name: str | None = None,
        denials_only: bool = False,
        since_seconds: float | None = None,
        limit: int = 100,
    ) -> list[dict]:
        if not self.log_path.exists():
            return []
        cutoff_ms = (datetime.now(timezone.utc).timestamp() - since_seconds) * 1000.0 if since_seconds else None
        out: list[dict] = []
        for ln in self.log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                ev = json.loads(ln)
            except Exception:
                continue
            if sandbox_name and ev.get("metadata", {}).get("sandbox_name") != sandbox_name:
                continue
            if denials_only and ev.get("disposition") not in ("Blocked", "Quarantined"):
                continue
            if cutoff_ms is not None and float(ev.get("time", 0)) < cutoff_ms:
                continue
            out.append(ev)
        return out[-max(1, int(limit)) :]

    def verify_chain(self) -> tuple[bool, int]:
        if not self.log_path.exists():
            return True, 0
        prev_hash = "0" * 64
        count = 0
        for idx, ln in enumerate(self.log_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if rec.get("seq") != idx or rec.get("prev_hash") != prev_hash:
                return False, count
            stored = rec.pop("chain_hash", None)
            expected = hashlib.sha256(
                json.dumps(rec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()
            if stored != expected:
                return False, count
            prev_hash = stored
            count += 1
        return True, count

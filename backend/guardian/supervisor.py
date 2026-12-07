"""External Guardian Supervisor & Zero-Daemon VampShell Kernel Controller.

Authorizes and supervises every room compilation/test and CPE sandbox execution.
Enforces native OS kernel isolation via VampShell (`Win32AppContainerKernelDriver`
on Windows 10/11 and `PosixLandlockRlimitDriver` on POSIX) with ZERO Docker,
ZERO background VM daemons, default-deny network (WFP), protected SDDL NTFS DACLs,
pinned runtime & toolchain SHA-256 verification, per-job real-time/CPU/memory/PIDs/
disk/FD/output quotas, host capacity limits, latched emergency stop, and orphan
process/sandbox reconciliation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import copy
import json
import os
from pathlib import Path
import secrets
import time
from typing import Callable

from backend.guardian.audit import (
    GuardianAuditLog,
    GuardianControlAuth,
    QuarantineStore,
    atomic_write_json,
    current_os_identity,
    file_lock,
    restrict_path_to_current_user,
    utc_iso,
)
from backend.guardian.doc_importer import DocumentationImporter
from backend.guardian.policy import GuardianPolicy, JobLimits
from backend.vampshell.runtime import VampShellGateway, discover_host_toolchains
from backend.vampshell.win32_kernel import kill_sandbox_process_record

ROOT = Path(__file__).resolve().parents[2]


def default_guardian_dir() -> Path:
    env_dir = os.environ.get("BRAINLINK_GUARDIAN_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    return (ROOT / "data" / "guardian").resolve()


@dataclass
class GuardianJobRequest:
    job_id: str
    run_id: str
    language: str
    mode: str  # "run_cases" | "evaluate_io" | "sandbox_expr" | "containment_fixture"
    payload: dict = field(default_factory=dict)
    candidate_digest: str = ""
    is_generated: bool = True
    origin: str = "room"  # "room" | "cpe_api" | "coordinator" | "trusted_test_fixture"
    limit_overrides: dict | None = None


@dataclass
class GuardianJobResult:
    job_id: str
    run_id: str
    admitted: bool
    execution_state: str  # queued | running | finished | error | timed_out | blocked | cancelled
    isolation_mode: str
    exit_code: int | None = None
    response: dict = field(default_factory=dict)
    limit_breach: str | None = None
    reason: str = ""
    elapsed_ms: float = 0.0
    policy_revision: str = ""
    trusted_fixture: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class GuardianSupervisor:
    """Host-side containment controller supervising zero-daemon VampShell sandboxes."""

    def __init__(
        self,
        guardian_dir: str | Path | None = None,
        *,
        policy: GuardianPolicy | None = None,
        allow_trusted_fixture: bool = False,
        doc_transport: Callable | None = None,
        doc_resolver: Callable | None = None,
        allow_test_doc_transport: bool = False,
    ) -> None:
        self.guardian_dir = Path(guardian_dir or default_guardian_dir()).resolve()
        self.guardian_dir.mkdir(parents=True, exist_ok=True)
        restrict_path_to_current_user(self.guardian_dir)

        self.lock_path = self.guardian_dir / "guardian.lock"
        self.state_path = self.guardian_dir / "state.json"
        self.policy_path = self.guardian_dir / "policy.json"
        self.auth = GuardianControlAuth(self.guardian_dir)
        self.auth.ensure_initialized()
        self.audit = GuardianAuditLog(self.guardian_dir / "audit.jsonl")
        self.quarantine = QuarantineStore(self.guardian_dir / "quarantine")
        self.vampshell = VampShellGateway(self.guardian_dir / "vampshell")

        self.allow_trusted_fixture = bool(allow_trusted_fixture)
        self.supervisor_id = f"sup-{os.getpid()}-{secrets.token_hex(4)}"
        self._heartbeat_frozen_for_test: bool = False

        rt_info = discover_host_toolchains()

        with file_lock(self.lock_path):
            if policy is not None:
                policy.validate()
                if policy.backend_kind == "vampshell" and not policy.pinned_toolchains:
                    policy.pinned_toolchains = dict(rt_info.toolchains)
                policy.save(self.policy_path)
                self.policy = policy
            elif self.policy_path.exists():
                loaded = GuardianPolicy.load(self.policy_path)
                # Migrate legacy Docker digest if upgrading an existing data/guardian/policy.json
                if loaded.backend_kind == "vampshell" and (
                    not loaded.pinned_image_id or loaded.worker_image_tag.startswith("brainlink-guardian-worker")
                ):
                    loaded.worker_image_tag = "vampshell-native-kernel:1.0"
                    loaded.pinned_image_id = rt_info.runtime_digest
                    loaded.pinned_toolchains = dict(rt_info.toolchains)
                    loaded.save(self.policy_path)
                self.policy = loaded
            else:
                self.policy = GuardianPolicy(
                    pinned_image_id=rt_info.runtime_digest,
                    pinned_toolchains=dict(rt_info.toolchains),
                )
                self.policy.save(self.policy_path)

            state = self._load_state_unlocked()
            state["supervisors"][self.supervisor_id] = {
                "pid": os.getpid(),
                "started_utc": utc_iso(),
                "last_heartbeat_utc": utc_iso(),
                "last_heartbeat_epoch": round(time.time(), 3),
                "operator": current_os_identity(),
            }
            self._save_state_unlocked(state)

        self.doc_importer = DocumentationImporter(
            self.guardian_dir / "doc_snapshots",
            self.policy,
            transport=doc_transport,
            resolver=doc_resolver,
            allow_test_transport=allow_test_doc_transport,
        )
        self._health_cache: tuple[float, dict] | None = None
        self.reconcile_orphans()

    def _default_state(self) -> dict:
        return {
            "schema_version": 1,
            "emergency_stop": False,
            "emergency_stop_reason": None,
            "emergency_stop_at_utc": None,
            "emergency_stop_operator": None,
            "stopped_rooms": {},
            "supervisors": {},
            "active_jobs": {},
            "queued_jobs": {},
            "doc_importer_enabled": bool(
                self.policy.doc_importer_enabled_by_default if hasattr(self, "policy") else False
            ),
            "doc_import_epochs": [],
            "metrics": {
                "admitted": 0,
                "denied": 0,
                "completed": 0,
                "timed_out": 0,
                "cancelled": 0,
                "limit_breaches": 0,
                "orphans_reconciled": 0,
            },
        }

    def _load_state_unlocked(self) -> dict:
        if not self.state_path.exists():
            st = self._default_state()
            atomic_write_json(self.state_path, st)
            return st
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema_version") != 1:
            raise ValueError("corrupted or unsupported Guardian state.json")
        base = self._default_state()
        base.update(raw)
        return base

    def _save_state_unlocked(self, state: dict) -> None:
        atomic_write_json(self.state_path, state)

    def heartbeat(self) -> dict:
        """Refresh supervisor heartbeat timestamp."""
        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
            rec = st["supervisors"].setdefault(self.supervisor_id, {"pid": os.getpid(), "started_utc": utc_iso()})
            rec["last_heartbeat_utc"] = utc_iso()
            rec["last_heartbeat_epoch"] = round(time.time(), 3)
            rec["operator"] = current_os_identity()
            self._save_state_unlocked(st)
            return copy.deepcopy(rec)

    def simulate_supervisor_loss_for_test(self, age_seconds: float = 60.0) -> None:
        """Test helper: backdate and freeze this supervisor's heartbeat to verify fail-closed loss reconciliation."""
        self._heartbeat_frozen_for_test = True
        self._health_cache = None
        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
            if self.supervisor_id in st["supervisors"]:
                st["supervisors"][self.supervisor_id]["last_heartbeat_epoch"] = round(time.time() - age_seconds, 3)
            self._save_state_unlocked(st)

    def verify_isolation_health(self, *, force: bool = False) -> dict:
        """Verify policy integrity, audit chain, heartbeat, VampShell kernel primitives, and pinned runtime digest."""
        now = time.monotonic()
        if not force and self._health_cache is not None and (now - self._health_cache[0]) < 2.0:
            cached = copy.deepcopy(self._health_cache[1])
            try:
                with file_lock(self.lock_path):
                    st = self._load_state_unlocked()
                if st.get("emergency_stop"):
                    return {
                        **cached,
                        "ok": False,
                        "status": "emergency_stop_latched",
                        "reason": f"Emergency stop latched: {st.get('emergency_stop_reason')}",
                    }
            except Exception as exc:
                return {"ok": False, "status": "blocked", "reason": f"state store unavailable: {exc}"}
            return cached

        try:
            pol = GuardianPolicy.load(self.policy_path)
            self.policy = pol
            chain_ok, audit_entries = self.audit.verify_chain()
            if not chain_ok:
                return {"ok": False, "status": "blocked", "reason": "Guardian audit log hash chain verification failed"}
            ocsf_ok, _ = self.vampshell.ocsf.verify_chain()
            if not ocsf_ok:
                return {"ok": False, "status": "blocked", "reason": "VampShell OCSF telemetry hash chain failed"}
            with file_lock(self.lock_path):
                st = self._load_state_unlocked()
        except Exception as exc:
            return {"ok": False, "status": "blocked", "reason": f"policy/state verification failed: {exc}"}

        if st.get("emergency_stop"):
            return {
                "ok": False,
                "status": "emergency_stop_latched",
                "backend": pol.backend_kind,
                "policy_revision": pol.policy_revision,
                "reason": f"Emergency stop latched: {st.get('emergency_stop_reason')}",
                "audit_entries": audit_entries,
            }

        sup_rec = st.get("supervisors", {}).get(self.supervisor_id)
        if not sup_rec or (time.time() - float(sup_rec.get("last_heartbeat_epoch", 0.0))) > pol.heartbeat_timeout_s:
            return {
                "ok": False,
                "status": "blocked",
                "backend": pol.backend_kind,
                "policy_revision": pol.policy_revision,
                "reason": "supervisor heartbeat expired or missing (fail-closed)",
            }

        if pol.backend_kind == "disabled":
            return {
                "ok": False,
                "status": "blocked",
                "backend": "disabled",
                "policy_revision": pol.policy_revision,
                "reason": "isolation backend explicitly disabled in policy",
            }

        if pol.backend_kind == "trusted_fixture":
            if not self.allow_trusted_fixture:
                return {
                    "ok": False,
                    "status": "blocked",
                    "backend": "trusted_fixture",
                    "policy_revision": pol.policy_revision,
                    "reason": "trusted_fixture backend forbidden without explicit test flag",
                }
            res = {
                "ok": True,
                "status": "trusted_fixture_only",
                "backend": "trusted_fixture",
                "vm_kernel": "in_process_test_fixture_unisolated",
                "worker_image_id": "none",
                "policy_revision": pol.policy_revision,
                "audit_entries": audit_entries,
                "reason": "TRUSTED FIXTURE MODE (test-only; generated jobs blocked)",
            }
            self._health_cache = (now, res)
            return copy.deepcopy(res)

        # Verify native VampShell kernel driver & pinned runtime digest (zero Docker!)
        rt_info = discover_host_toolchains()
        if self.vampshell.win32_driver is not None:
            k_probe = self.vampshell.win32_driver.probe_kernel_support()
            if not k_probe.get("ok"):
                return {
                    "ok": False,
                    "status": "blocked",
                    "backend": pol.backend_kind,
                    "policy_revision": pol.policy_revision,
                    "reason": f"VampShell Windows NT kernel isolation unavailable: {k_probe.get('reason')}",
                }
        else:
            k_probe = {"ok": True, "driver": rt_info.driver}

        if "python" not in rt_info.toolchain_paths:
            return {
                "ok": False,
                "status": "blocked",
                "backend": pol.backend_kind,
                "policy_revision": pol.policy_revision,
                "reason": "VampShell Python host toolchain missing",
            }

        if pol.pinned_image_id and pol.pinned_image_id != rt_info.runtime_digest:
            return {
                "ok": False,
                "status": "blocked",
                "backend": pol.backend_kind,
                "policy_revision": pol.policy_revision,
                "reason": f"VampShell runtime digest mismatch: expected {pol.pinned_image_id}, got {rt_info.runtime_digest}",
            }

        res = {
            "ok": True,
            "status": "healthy",
            "backend": pol.backend_kind,
            "kernel_driver": rt_info.driver,
            "vm_kernel": rt_info.kernel_version,
            "worker_image_tag": pol.worker_image_tag,
            "worker_image_id": rt_info.runtime_digest,
            "pinned_toolchains": dict(rt_info.toolchains),
            "policy_revision": pol.policy_revision,
            "audit_entries": audit_entries,
            "daemon_required": False,
            "idle_ram_mb": 0,
            "reason": f"verified zero-daemon VampShell ({rt_info.driver}) + pinned SHA-256 runtime digest",
        }
        self._health_cache = (now, res)
        return copy.deepcopy(res)

    def reconcile_orphans(self) -> dict:
        """Detect dead supervisors or orphan VampShell sandbox processes/dirs and clean them safely."""
        now_epoch = time.time()
        orphans_cleaned: list[str] = []
        dead_supervisors: list[str] = []
        to_kill: list[dict] = []

        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
            timeout_s = self.policy.heartbeat_timeout_s

            for sup_id, sup_info in list(st["supervisors"].items()):
                if sup_id == self.supervisor_id:
                    continue
                age = now_epoch - float(sup_info.get("last_heartbeat_epoch", 0.0))
                if age > timeout_s:
                    dead_supervisors.append(sup_id)
                    st["supervisors"].pop(sup_id, None)

            for job_id, job_info in list(st["active_jobs"].items()):
                owner_sup = job_info.get("supervisor_id")
                job_age = now_epoch - float(job_info.get("started_epoch", 0.0))
                is_orphan = (
                    st.get("emergency_stop")
                    or job_info.get("run_id") in st.get("stopped_rooms", {})
                    or owner_sup not in st["supervisors"]
                    or job_age > (self.policy.job_limits.wall_seconds + timeout_s + 5.0)
                )
                if is_orphan:
                    to_kill.append(job_info)
                    st["active_jobs"].pop(job_id, None)
                    st["metrics"]["orphans_reconciled"] = int(st["metrics"].get("orphans_reconciled", 0)) + 1
                    orphans_cleaned.append(job_id)
                    self.quarantine.quarantine_job(
                        job_id,
                        run_id=job_info.get("run_id"),
                        reason="orphan_job_reconciled",
                        metadata=job_info,
                    )
                    self.audit.record(
                        "orphan_reconciled",
                        policy_revision=self.policy.policy_revision,
                        run_id=job_info.get("run_id"),
                        job_id=job_id,
                        detail={"sandbox": job_info.get("sandbox_name"), "owner_supervisor": owner_sup},
                    )

            self._save_state_unlocked(st)

        for jinfo in to_kill:
            kill_sandbox_process_record(
                pid=jinfo.get("pid"),
                create_time_100ns=jinfo.get("create_time_100ns"),
                appcontainer_profile=jinfo.get("appcontainer_profile"),
                sandbox_root=jinfo.get("sandbox_root"),
            )

        return {"orphans_reconciled": orphans_cleaned, "dead_supervisors_removed": dead_supervisors}

    def stop_room(
        self,
        run_id: str,
        *,
        reason: str = "operator_stop_room",
        token: str | None = None,
        caller: str | None = None,
    ) -> dict:
        """Stop all queued and running VampShell sandboxes for `run_id` and quarantine artifacts."""
        self.auth.authorize(token=token, caller_identity=caller)
        if not run_id or not str(run_id).strip():
            raise ValueError("run_id required for stop_room")
        run_id = str(run_id).strip()
        interrupted_jobs: list[str] = []
        to_kill: list[dict] = []

        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
            st["stopped_rooms"][run_id] = {
                "reason": str(reason),
                "stopped_at_utc": utc_iso(),
                "operator": caller or current_os_identity(),
                "requires_fresh_launch": True,
            }
            for qid, qinfo in list(st["queued_jobs"].items()):
                if qinfo.get("run_id") == run_id:
                    st["queued_jobs"].pop(qid, None)
                    interrupted_jobs.append(qid)
            for jid, jinfo in list(st["active_jobs"].items()):
                if jinfo.get("run_id") == run_id:
                    st["active_jobs"].pop(jid, None)
                    interrupted_jobs.append(jid)
                    to_kill.append(jinfo)
                    self.quarantine.quarantine_job(jid, run_id=run_id, reason=reason, metadata=jinfo)
            self._save_state_unlocked(st)

        killed_sandboxes: list[str] = []
        for jinfo in to_kill:
            if kill_sandbox_process_record(
                pid=jinfo.get("pid"),
                create_time_100ns=jinfo.get("create_time_100ns"),
                appcontainer_profile=jinfo.get("appcontainer_profile"),
                sandbox_root=jinfo.get("sandbox_root"),
            ):
                killed_sandboxes.append(str(jinfo.get("sandbox_name") or jinfo.get("job_id")))

        self.audit.record(
            "operator_stop_room",
            policy_revision=self.policy.policy_revision,
            run_id=run_id,
            operator=caller or current_os_identity(),
            detail={"reason": reason, "interrupted_jobs": interrupted_jobs, "killed_sandboxes": killed_sandboxes},
        )
        return {
            "ok": True,
            "action": "stop_room",
            "run_id": run_id,
            "interrupted_jobs": interrupted_jobs,
            "killed_sandboxes": killed_sandboxes,
            "killed_containers": killed_sandboxes,
            "requires_fresh_launch": True,
        }

    def emergency_stop_all(
        self,
        *,
        reason: str = "operator_emergency_stop",
        token: str | None = None,
        caller: str | None = None,
    ) -> dict:
        """Halt all admissions, kill all active VampShell sandboxes across all rooms, quarantine, and latch."""
        self.auth.authorize(token=token, caller_identity=caller)
        interrupted_jobs: list[str] = []
        to_kill: list[dict] = []

        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
            st["emergency_stop"] = True
            st["emergency_stop_reason"] = str(reason)
            st["emergency_stop_at_utc"] = utc_iso()
            st["emergency_stop_operator"] = caller or current_os_identity()
            for qid, qinfo in list(st["queued_jobs"].items()):
                st["queued_jobs"].pop(qid, None)
                interrupted_jobs.append(qid)
                if qinfo.get("run_id"):
                    st["stopped_rooms"][qinfo["run_id"]] = {
                        "reason": f"emergency_stop:{reason}",
                        "stopped_at_utc": utc_iso(),
                        "requires_fresh_launch": True,
                    }
            for jid, jinfo in list(st["active_jobs"].items()):
                st["active_jobs"].pop(jid, None)
                interrupted_jobs.append(jid)
                to_kill.append(jinfo)
                if jinfo.get("run_id"):
                    st["stopped_rooms"][jinfo["run_id"]] = {
                        "reason": f"emergency_stop:{reason}",
                        "stopped_at_utc": utc_iso(),
                        "requires_fresh_launch": True,
                    }
                self.quarantine.quarantine_job(
                    jid,
                    run_id=jinfo.get("run_id"),
                    reason=f"emergency_stop:{reason}",
                    metadata=jinfo,
                )
            self._save_state_unlocked(st)

        self._health_cache = None
        killed_sandboxes: list[str] = []
        for jinfo in to_kill:
            if kill_sandbox_process_record(
                pid=jinfo.get("pid"),
                create_time_100ns=jinfo.get("create_time_100ns"),
                appcontainer_profile=jinfo.get("appcontainer_profile"),
                sandbox_root=jinfo.get("sandbox_root"),
            ):
                killed_sandboxes.append(str(jinfo.get("sandbox_name") or jinfo.get("job_id")))

        self.audit.record(
            "emergency_stop_all",
            policy_revision=self.policy.policy_revision,
            operator=caller or current_os_identity(),
            detail={
                "reason": reason,
                "latched": True,
                "interrupted_jobs": interrupted_jobs,
                "killed_sandboxes": killed_sandboxes,
            },
        )
        return {
            "ok": True,
            "action": "emergency_stop_all",
            "emergency_stop": True,
            "latched": True,
            "reason": reason,
            "interrupted_jobs": interrupted_jobs,
            "killed_sandboxes": killed_sandboxes,
            "killed_containers": killed_sandboxes,
        }

    def rearm(
        self,
        *,
        reason: str = "operator_rearm",
        token: str | None = None,
        caller: str | None = None,
    ) -> dict:
        """Explicitly clear the latched emergency stop after reconciling orphan sandboxes."""
        self.auth.authorize(token=token, caller_identity=caller)
        to_kill: list[dict] = []

        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
            was_latched = bool(st.get("emergency_stop"))
            to_kill = list(st["active_jobs"].values())
            st["emergency_stop"] = False
            st["emergency_stop_reason"] = None
            st["emergency_stop_at_utc"] = None
            st["emergency_stop_operator"] = None
            st["active_jobs"].clear()
            st["queued_jobs"].clear()
            self._save_state_unlocked(st)

        for jinfo in to_kill:
            kill_sandbox_process_record(
                pid=jinfo.get("pid"),
                create_time_100ns=jinfo.get("create_time_100ns"),
                appcontainer_profile=jinfo.get("appcontainer_profile"),
                sandbox_root=jinfo.get("sandbox_root"),
            )

        self._health_cache = None
        self.heartbeat()
        self.audit.record(
            "operator_rearm",
            policy_revision=self.policy.policy_revision,
            operator=caller or current_os_identity(),
            detail={"reason": reason, "was_latched": was_latched},
        )
        return {"ok": True, "action": "rearm", "emergency_stop": False, "was_latched": was_latched}

    def set_doc_importer_enabled(
        self,
        enabled: bool,
        *,
        reason: str = "operator_toggle_doc_importer",
        token: str | None = None,
        caller: str | None = None,
    ) -> dict:
        self.auth.authorize(token=token, caller_identity=caller)
        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
            st["doc_importer_enabled"] = bool(enabled)
            self._save_state_unlocked(st)
        self.audit.record(
            "doc_importer_toggle",
            policy_revision=self.policy.policy_revision,
            operator=caller or current_os_identity(),
            detail={"enabled": bool(enabled), "reason": reason},
        )
        return {"ok": True, "doc_importer_enabled": bool(enabled)}

    def import_documentation(
        self,
        resource_id: str,
        *,
        token: str | None = None,
        caller: str | None = None,
        extra_kwargs: dict | None = None,
    ) -> dict:
        self.auth.authorize(token=token, caller_identity=caller)
        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
            enabled = bool(st.get("doc_importer_enabled", False))
            epochs = [float(x) for x in st.get("doc_import_epochs", []) if time.time() - float(x) <= 3600.0]

        try:
            meta = self.doc_importer.import_configured_resource(
                resource_id,
                importer_enabled=enabled,
                recent_import_epochs=epochs,
                extra_forbidden_kwargs=extra_kwargs,
            )
        except Exception as exc:
            self.audit.record(
                "doc_import_denied",
                policy_revision=self.policy.policy_revision,
                operator=caller or current_os_identity(),
                detail={"resource_id": str(resource_id)[:80], "error": str(exc)},
            )
            raise

        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
            kept = [float(x) for x in st.get("doc_import_epochs", []) if time.time() - float(x) <= 3600.0]
            kept.append(round(time.time(), 3))
            st["doc_import_epochs"] = kept
            self._save_state_unlocked(st)

        self.audit.record(
            "doc_import_published",
            policy_revision=self.policy.policy_revision,
            operator=caller or current_os_identity(),
            detail={"resource_id": resource_id, "snapshot_id": meta["snapshot_id"], "sha256": meta["sha256"]},
        )
        return meta

    def _build_web_doc_cedar_policy(self):
        from backend.vampshell.policy import EndpointRule, NetworkPolicyRule, VampShellPolicy

        endpoints = tuple(
            EndpointRule(
                host=h,
                port=443,
                protocol="https",
                tls="verify",
                methods=("GET", "HEAD"),
                path_prefix="/",
            )
            for h in self.policy.trusted_web_doc_hosts
        )
        rule = NetworkPolicyRule(
            rule_id="public_dev_docs_readonly",
            name="Read-only HTTPS developer documentation gateway",
            endpoints=endpoints,
            binaries=("guardian-doc-gateway",),
            access="read-only",
            enforcement="enforce",
        )
        return VampShellPolicy(
            name="brainlink-internet-read-docs",
            network_policies={"public_dev_docs_readonly": rule},
        )

    def read_public_web_doc(
        self,
        url_or_resource_id: str,
        *,
        run_id: str = "room",
        session_internet_read: bool = False,
    ) -> dict:
        """Mediate a capability-scoped read-only public documentation GET for a MicroWorld room.

        Candidate code inside VampShell still has ZERO network sockets (`CapabilityCount=0`).
        Guardian enforces emergency-stop/room-stop checks, explicit opt-in (`session_internet_read`
        or `doc_importer_enabled`), VampShell Cedar `net:connect` (`GET`, HTTPS/443), DNS public IP
        verification, anti-exfiltration URL checks, HTML/script stripping, and OCSF v1.8.0 logging.
        """
        from urllib.parse import urlparse
        from backend.vampshell.ocsf import CLASS_NETWORK_ACTIVITY
        from backend.vampshell.policy import evaluate_cedar_access

        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
            estop = bool(st.get("emergency_stop", False))
            room_stopped = str(run_id) in st.get("stopped_rooms", {})
            admin_enabled = bool(st.get("doc_importer_enabled", False))
            epochs = [float(x) for x in st.get("doc_import_epochs", []) if time.time() - float(x) <= 3600.0]

        effective_enabled = bool(admin_enabled or session_internet_read)

        if estop or room_stopped:
            reason = "emergency_stop_latched" if estop else f"room_stopped:{run_id}"
            self.vampshell.ocsf.emit(
                class_uid=CLASS_NETWORK_ACTIVITY,
                activity_name="HTTP GET Public Documentation",
                disposition="Blocked",
                severity="High",
                run_id=run_id,
                policy_name=self.policy.policy_revision,
                message=f"Blocked internet doc read ({reason}): {str(url_or_resource_id)[:80]}",
            )
            raise PermissionError(f"Guardian blocked web documentation read ({reason})")

        # Resolve candidate host for Cedar evaluation before any network activity
        target_str = str(url_or_resource_id or "").strip()
        if target_str in self.policy.trusted_doc_resources:
            resolved_url = str(self.policy.trusted_doc_resources[target_str]["url"])
        else:
            resolved_url = target_str
        parsed_cand = urlparse(resolved_url)
        cand_host = (parsed_cand.hostname or target_str).lower().rstrip(".")
        cand_port = parsed_cand.port or (443 if parsed_cand.scheme.lower() == "https" else 80)
        cand_proto = (parsed_cand.scheme or "https").lower()

        if effective_enabled:
            cedar_pol = self._build_web_doc_cedar_policy()
            cedar_dec = evaluate_cedar_access(
                cedar_pol,
                action="net:connect",
                resource=cand_host,
                binary="guardian-doc-gateway",
                method="GET",
                port=cand_port,
                protocol=cand_proto,
            )
            if not cedar_dec.allowed:
                self.audit.record(
                    "web_doc_read_denied",
                    policy_revision=self.policy.policy_revision,
                    run_id=run_id,
                    detail={"target": target_str[:120], "cedar_effect": cedar_dec.effect, "reason": cedar_dec.reason},
                )
                self.vampshell.ocsf.emit(
                    class_uid=CLASS_NETWORK_ACTIVITY,
                    activity_name="HTTP GET Public Documentation",
                    disposition="Blocked",
                    severity="Medium",
                    run_id=run_id,
                    policy_name="brainlink-internet-read-docs",
                    message=cedar_dec.reason,
                    metadata_extra={"target": target_str[:120], "cedar_effect": cedar_dec.effect},
                )
                raise PermissionError(cedar_dec.reason)

        try:
            snap, cache_hit = self.doc_importer.read_public_web_doc(
                target_str,
                internet_read_enabled=effective_enabled,
                recent_import_epochs=epochs,
            )
        except Exception as exc:
            self.audit.record(
                "web_doc_read_denied",
                policy_revision=self.policy.policy_revision,
                run_id=run_id,
                detail={"target": target_str[:120], "error": str(exc)},
            )
            self.vampshell.ocsf.emit(
                class_uid=CLASS_NETWORK_ACTIVITY,
                activity_name="HTTP GET Public Documentation",
                disposition="Blocked",
                severity="Medium",
                run_id=run_id,
                policy_name=self.policy.policy_revision,
                message=str(exc)[:180],
                metadata_extra={"target": target_str[:120]},
            )
            raise

        if not cache_hit:
            with file_lock(self.lock_path):
                st = self._load_state_unlocked()
                kept = [float(x) for x in st.get("doc_import_epochs", []) if time.time() - float(x) <= 3600.0]
                kept.append(round(time.time(), 3))
                st["doc_import_epochs"] = kept
                self._save_state_unlocked(st)

        self.audit.record(
            "web_doc_read_allowed",
            policy_revision=self.policy.policy_revision,
            run_id=run_id,
            detail={
                "source_url": snap["source_url"],
                "snapshot_id": snap["snapshot_id"],
                "sha256": snap["sha256"],
                "byte_length": snap["byte_length"],
                "cache_hit": cache_hit,
            },
        )
        self.vampshell.ocsf.emit(
            class_uid=CLASS_NETWORK_ACTIVITY,
            activity_name="HTTP GET Public Documentation",
            disposition="Allowed",
            severity="Informational",
            run_id=run_id,
            policy_name="brainlink-internet-read-docs",
            message=f"Read-only documentation snapshot {snap['snapshot_id']} ({snap['source_url']})",
            metadata_extra={
                "source_url": snap["source_url"],
                "snapshot_id": snap["snapshot_id"],
                "sha256": snap["sha256"][:16],
                "cache_hit": cache_hit,
            },
        )
        return {**snap, "cache_hit": cache_hit}

    def search_public_web_docs(
        self,
        query: str,
        *,
        run_id: str = "room",
        session_internet_read: bool = False,
    ) -> list[dict]:
        """Mediate a capability-scoped read-only keyword search over official doc indexes."""
        from backend.vampshell.ocsf import CLASS_NETWORK_ACTIVITY
        from backend.vampshell.policy import evaluate_cedar_access

        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
            estop = bool(st.get("emergency_stop", False))
            room_stopped = str(run_id) in st.get("stopped_rooms", {})
            admin_enabled = bool(st.get("doc_importer_enabled", False))

        effective_enabled = bool(admin_enabled or session_internet_read)
        if estop or room_stopped:
            reason = "emergency_stop_latched" if estop else f"room_stopped:{run_id}"
            raise PermissionError(f"Guardian blocked web documentation search ({reason})")

        if effective_enabled:
            cedar_pol = self._build_web_doc_cedar_policy()
            for idx_host in ("docs.python.org", "developer.mozilla.org"):
                dec = evaluate_cedar_access(
                    cedar_pol,
                    action="net:connect",
                    resource=idx_host,
                    binary="guardian-doc-gateway",
                    method="GET",
                    port=443,
                    protocol="https",
                )
                if not dec.allowed:
                    raise PermissionError(dec.reason)

        try:
            hits = self.doc_importer.search_public_web_docs(
                query,
                internet_read_enabled=effective_enabled,
            )
        except Exception as exc:
            self.audit.record(
                "web_doc_search_denied",
                policy_revision=self.policy.policy_revision,
                run_id=run_id,
                detail={"query": str(query)[:60], "error": str(exc)},
            )
            self.vampshell.ocsf.emit(
                class_uid=CLASS_NETWORK_ACTIVITY,
                activity_name="HTTP GET Public Documentation Search",
                disposition="Blocked",
                severity="Medium",
                run_id=run_id,
                policy_name=self.policy.policy_revision,
                message=str(exc)[:180],
                metadata_extra={"query": str(query)[:60]},
            )
            raise

        self.audit.record(
            "web_doc_search_allowed",
            policy_revision=self.policy.policy_revision,
            run_id=run_id,
            detail={"query": str(query)[:60], "results_count": len(hits)},
        )
        self.vampshell.ocsf.emit(
            class_uid=CLASS_NETWORK_ACTIVITY,
            activity_name="HTTP GET Public Documentation Search",
            disposition="Allowed",
            severity="Informational",
            run_id=run_id,
            policy_name="brainlink-internet-read-docs",
            message=f"Searched public docs for {query!r} ({len(hits)} hits)",
            metadata_extra={"query": str(query)[:60], "hits": len(hits)},
        )
        return hits

    def status(self) -> dict:
        health = self.verify_isolation_health()
        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
        sup_rec = st.get("supervisors", {}).get(self.supervisor_id)
        if not sup_rec and st.get("supervisors"):
            sup_rec = max(st["supervisors"].values(), key=lambda r: float(r.get("last_heartbeat_epoch", 0.0)))
        hb_age = (
            round(max(0.0, time.time() - float(sup_rec["last_heartbeat_epoch"])), 2)
            if sup_rec and "last_heartbeat_epoch" in sup_rec
            else None
        )
        snaps = self.doc_importer.list_snapshots()
        return {
            "guardian_dir": str(self.guardian_dir),
            "policy_revision": self.policy.policy_revision,
            "backend": self.policy.backend_kind,
            "isolation_health": health["status"],
            "isolation_ok": health["ok"],
            "isolation_detail": health,
            "emergency_stop": bool(st.get("emergency_stop", False)),
            "emergency_stop_reason": st.get("emergency_stop_reason"),
            "emergency_stop_at_utc": st.get("emergency_stop_at_utc"),
            "emergency_stop_operator": st.get("emergency_stop_operator"),
            "heartbeat_age_s": hb_age,
            "active_jobs_count": len(st.get("active_jobs", {})),
            "active_jobs": copy.deepcopy(st.get("active_jobs", {})),
            "queued_jobs_count": len(st.get("queued_jobs", {})),
            "capacity": {
                "max_concurrent_jobs": self.policy.max_concurrent_jobs,
                "max_queued_jobs": self.policy.max_queued_jobs,
            },
            "stopped_rooms": copy.deepcopy(st.get("stopped_rooms", {})),
            "quarantined_count": self.quarantine.count(),
            "doc_gateway": {
                "enabled": bool(st.get("doc_importer_enabled", False)),
                "cached_snapshots": len(snaps),
                "snapshots": [
                    {
                        "snapshot_id": s["snapshot_id"],
                        "resource_id": s["resource_id"],
                        "source_url": s["source_url"],
                        "cache_age_s": s["cache_age_s"],
                        "sha256": s["sha256"][:16],
                    }
                    for s in snaps[:8]
                ],
                "configured_resources": sorted(self.policy.trusted_doc_resources.keys()),
            },
            "metrics": copy.deepcopy(st.get("metrics", {})),
        }

    def execute_job(self, request: GuardianJobRequest) -> GuardianJobResult:
        """Authorize, queue, execute, and supervise a single job inside a disposable VampShell kernel sandbox."""
        t0 = time.monotonic()
        if not self._heartbeat_frozen_for_test:
            self.heartbeat()
        lang = str(request.language).lower()
        limits = self.policy.job_limits.clamp_override(request.limit_overrides)

        if lang not in self.policy.supported_languages:
            self._record_denial(request, f"unsupported language: {lang!r}")
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=False,
                execution_state="blocked",
                isolation_mode=self.policy.backend_kind,
                reason=f"unsupported language {lang!r}",
                policy_revision=self.policy.policy_revision,
            )

        if self.policy.backend_kind == "trusted_fixture":
            if request.is_generated or request.origin != "trusted_test_fixture" or not self.allow_trusted_fixture:
                self._record_denial(request, "trusted_fixture backend forbids generated or non-fixture jobs")
                return GuardianJobResult(
                    job_id=request.job_id,
                    run_id=request.run_id,
                    admitted=False,
                    execution_state="blocked",
                    isolation_mode="trusted_fixture",
                    reason="trusted_fixture mode is unavailable for generated or room jobs",
                    policy_revision=self.policy.policy_revision,
                    trusted_fixture=True,
                )

        health = self.verify_isolation_health()
        if not health["ok"]:
            self._record_denial(request, health["reason"])
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=False,
                execution_state="blocked",
                isolation_mode=self.policy.backend_kind,
                reason=health["reason"],
                policy_revision=self.policy.policy_revision,
            )

        envelope = {
            "job_id": request.job_id,
            "run_id": request.run_id,
            "language": lang,
            "mode": request.mode,
            "limits": asdict(limits),
            **request.payload,
        }
        raw_input = json.dumps(envelope, allow_nan=False).encode("utf-8")
        if len(raw_input) > limits.max_input_bytes:
            self._record_denial(request, f"job input {len(raw_input)}B exceeds limit {limits.max_input_bytes}B")
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=False,
                execution_state="blocked",
                isolation_mode=self.policy.backend_kind,
                limit_breach="input_bytes",
                reason=f"job input exceeds {limits.max_input_bytes} bytes",
                policy_revision=self.policy.policy_revision,
            )

        safe_run = "".join(c for c in request.run_id if c.isalnum() or c in ("-", "_"))[:16] or "run"
        safe_job = "".join(c for c in request.job_id if c.isalnum() or c in ("-", "_"))[:16] or secrets.token_hex(3)
        sbx_tag = f"{safe_run}-{safe_job}".lower()

        admitted_slot = False
        queued_registered = False
        queue_deadline = time.monotonic() + min(10.0, limits.wall_seconds + 2.0)

        try:
            while True:
                with file_lock(self.lock_path):
                    st = self._load_state_unlocked()
                    if st.get("emergency_stop"):
                        st["queued_jobs"].pop(request.job_id, None)
                        self._save_state_unlocked(st)
                        self._record_denial(request, "emergency_stop_latched")
                        return GuardianJobResult(
                            job_id=request.job_id,
                            run_id=request.run_id,
                            admitted=False,
                            execution_state="blocked",
                            isolation_mode=self.policy.backend_kind,
                            reason="emergency_stop_latched",
                            policy_revision=self.policy.policy_revision,
                        )
                    if request.run_id in st.get("stopped_rooms", {}):
                        st["queued_jobs"].pop(request.job_id, None)
                        self._save_state_unlocked(st)
                        self._record_denial(request, "room_stopped_requires_fresh_launch")
                        return GuardianJobResult(
                            job_id=request.job_id,
                            run_id=request.run_id,
                            admitted=False,
                            execution_state="blocked",
                            isolation_mode=self.policy.backend_kind,
                            reason="room was stopped; fresh launch required",
                            policy_revision=self.policy.policy_revision,
                        )
                    if len(st["active_jobs"]) < self.policy.max_concurrent_jobs:
                        st["queued_jobs"].pop(request.job_id, None)
                        st["active_jobs"][request.job_id] = {
                            "job_id": request.job_id,
                            "run_id": request.run_id,
                            "sandbox_name": sbx_tag,
                            "supervisor_id": self.supervisor_id,
                            "language": lang,
                            "mode": request.mode,
                            "candidate_digest": request.candidate_digest,
                            "started_epoch": round(time.time(), 3),
                        }
                        st["metrics"]["admitted"] = int(st["metrics"].get("admitted", 0)) + 1
                        self._save_state_unlocked(st)
                        admitted_slot = True
                        break

                    if not queued_registered:
                        if len(st["queued_jobs"]) >= self.policy.max_queued_jobs:
                            st["metrics"]["denied"] = int(st["metrics"].get("denied", 0)) + 1
                            self._save_state_unlocked(st)
                            self.audit.record(
                                "admission_denied_capacity",
                                policy_revision=self.policy.policy_revision,
                                run_id=request.run_id,
                                job_id=request.job_id,
                                detail={"reason": "queue_capacity_exceeded"},
                            )
                            return GuardianJobResult(
                                job_id=request.job_id,
                                run_id=request.run_id,
                                admitted=False,
                                execution_state="blocked",
                                isolation_mode=self.policy.backend_kind,
                                limit_breach="queue_capacity",
                                reason="Guardian job queue capacity exceeded",
                                policy_revision=self.policy.policy_revision,
                            )
                        st["queued_jobs"][request.job_id] = {
                            "run_id": request.run_id,
                            "queued_epoch": round(time.time(), 3),
                        }
                        self._save_state_unlocked(st)
                        queued_registered = True

                if time.monotonic() >= queue_deadline:
                    with file_lock(self.lock_path):
                        st = self._load_state_unlocked()
                        st["queued_jobs"].pop(request.job_id, None)
                        self._save_state_unlocked(st)
                    return GuardianJobResult(
                        job_id=request.job_id,
                        run_id=request.run_id,
                        admitted=False,
                        execution_state="timed_out",
                        isolation_mode=self.policy.backend_kind,
                        limit_breach="queue_wait",
                        reason="timed out waiting for host capacity slot",
                        policy_revision=self.policy.policy_revision,
                    )
                time.sleep(0.05)

            self.audit.record(
                "job_admitted",
                policy_revision=self.policy.policy_revision,
                run_id=request.run_id,
                job_id=request.job_id,
                detail={"language": lang, "mode": request.mode, "sandbox": sbx_tag},
            )

            if self.policy.backend_kind == "trusted_fixture":
                return self._run_trusted_fixture(request, envelope, t0)

            return self._run_vampshell_job(request, sbx_tag, raw_input, limits, t0)
        finally:
            if admitted_slot or queued_registered:
                with file_lock(self.lock_path):
                    st = self._load_state_unlocked()
                    st["active_jobs"].pop(request.job_id, None)
                    st["queued_jobs"].pop(request.job_id, None)
                    self._save_state_unlocked(st)

    def _record_denial(self, request: GuardianJobRequest, reason: str) -> None:
        with file_lock(self.lock_path):
            st = self._load_state_unlocked()
            st["metrics"]["denied"] = int(st["metrics"].get("denied", 0)) + 1
            self._save_state_unlocked(st)
        self.audit.record(
            "job_denied",
            policy_revision=self.policy.policy_revision,
            run_id=request.run_id,
            job_id=request.job_id,
            detail={"reason": reason, "origin": request.origin},
        )

    def _run_trusted_fixture(self, request: GuardianJobRequest, envelope: dict, t0: float) -> GuardianJobResult:
        if request.mode != "sandbox_expr":
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=False,
                execution_state="blocked",
                isolation_mode="trusted_fixture",
                reason="trusted_fixture supports only AST-validated sandbox_expr unit fixtures",
                policy_revision=self.policy.policy_revision,
                trusted_fixture=True,
            )
        from backend.cpe.subsystems.imagine_action import _in_process_ast_sandbox_exec
        try:
            sb = _in_process_ast_sandbox_exec(
                str(envelope.get("code", "")),
                envelope.get("inputs", {}),
                max_steps=int(envelope.get("max_steps", 2000)),
                max_output_chars=int(envelope.get("max_output_chars", 4096)),
            )
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=True,
                execution_state="finished",
                isolation_mode="trusted_fixture_unisolated",
                exit_code=0,
                response={"status": "ok", "sandbox": {"ok": True, **sb}},
                reason="TRUSTED FIXTURE MODE",
                elapsed_ms=elapsed_ms,
                policy_revision=self.policy.policy_revision,
                trusted_fixture=True,
            )
        except Exception as exc:
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=True,
                execution_state="error",
                isolation_mode="trusted_fixture_unisolated",
                exit_code=1,
                response={"status": "ok", "sandbox": {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}},
                reason=str(exc),
                elapsed_ms=elapsed_ms,
                policy_revision=self.policy.policy_revision,
                trusted_fixture=True,
            )

    def _run_vampshell_job(
        self,
        request: GuardianJobRequest,
        sbx_tag: str,
        raw_input: bytes,
        limits: JobLimits,
        t0: float,
    ) -> GuardianJobResult:
        def _on_spawn(proc_meta: dict) -> None:
            try:
                with file_lock(self.lock_path):
                    st = self._load_state_unlocked()
                    if request.job_id in st["active_jobs"]:
                        st["active_jobs"][request.job_id].update(proc_meta)
                        self._save_state_unlocked(st)
            except Exception:
                pass

        def _should_cancel() -> str | None:
            try:
                st = json.loads(self.state_path.read_text(encoding="utf-8"))
                if st.get("emergency_stop"):
                    return f"emergency_stop:{st.get('emergency_stop_reason')}"
                if request.run_id in st.get("stopped_rooms", {}):
                    return "room_stopped_by_operator"
            except Exception:
                pass
            return None

        host_fsize = max(
            limits.max_file_bytes,
            32 * 1024 * 1024 if request.language.lower() == "rust" else limits.max_file_bytes,
        )
        sbx_res = self.vampshell.run_ephemeral_worker(
            sandbox_tag=sbx_tag,
            run_id=request.run_id,
            job_id=request.job_id,
            stdin_bytes=raw_input,
            wall_seconds=limits.wall_seconds,
            cpu_cores=limits.cpu_cores,
            cpu_seconds=limits.cpu_seconds,
            memory_mb=limits.memory_mb,
            pids_limit=limits.pids_limit,
            scratch_mb=limits.scratch_mb,
            max_file_bytes=host_fsize,
            max_open_files=limits.max_open_files,
            max_output_bytes=limits.max_output_bytes,
            on_spawn=_on_spawn,
            should_cancel=_should_cancel,
        )
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)

        # Also check if stop_room / emergency_stop raced right as process exited
        post_cancel = _should_cancel()
        cancelled_reason = sbx_res.cancelled_reason or (post_cancel if sbx_res.returncode != 0 else None)

        if cancelled_reason is not None:
            self._bump_metric("cancelled")
            self.quarantine.quarantine_job(
                request.job_id,
                run_id=request.run_id,
                reason=cancelled_reason,
                metadata={"candidate_digest": request.candidate_digest, "elapsed_ms": elapsed_ms},
            )
            self.audit.record(
                "job_cancelled",
                policy_revision=self.policy.policy_revision,
                run_id=request.run_id,
                job_id=request.job_id,
                detail={"reason": cancelled_reason, "elapsed_ms": elapsed_ms},
            )
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=True,
                execution_state="cancelled",
                isolation_mode=self.policy.backend_kind,
                exit_code=sbx_res.returncode,
                reason=cancelled_reason,
                elapsed_ms=elapsed_ms,
                policy_revision=self.policy.policy_revision,
            )

        if sbx_res.limit_breach == "output_bytes":
            self._bump_metric("limit_breaches")
            self.audit.record(
                "limit_breach",
                policy_revision=self.policy.policy_revision,
                run_id=request.run_id,
                job_id=request.job_id,
                detail={"limit": "output_bytes", "max_output_bytes": limits.max_output_bytes},
            )
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=True,
                execution_state="error",
                isolation_mode=self.policy.backend_kind,
                exit_code=sbx_res.returncode,
                limit_breach="output_bytes",
                reason=f"guest output exceeded {limits.max_output_bytes} bytes",
                elapsed_ms=elapsed_ms,
                policy_revision=self.policy.policy_revision,
            )

        if sbx_res.limit_breach == "memory_oom":
            self._bump_metric("limit_breaches")
            self.audit.record(
                "limit_breach",
                policy_revision=self.policy.policy_revision,
                run_id=request.run_id,
                job_id=request.job_id,
                detail={"limit": "memory_oom", "memory_mb": limits.memory_mb},
            )
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=True,
                execution_state="error",
                isolation_mode=self.policy.backend_kind,
                exit_code=sbx_res.returncode,
                limit_breach="memory_oom",
                reason=f"guest exceeded {limits.memory_mb} MiB memory limit",
                elapsed_ms=elapsed_ms,
                policy_revision=self.policy.policy_revision,
            )

        if sbx_res.limit_breach == "disk_bytes":
            self._bump_metric("limit_breaches")
            self.audit.record(
                "limit_breach",
                policy_revision=self.policy.policy_revision,
                run_id=request.run_id,
                job_id=request.job_id,
                detail={"limit": "disk_bytes", "max_file_bytes": limits.max_file_bytes},
            )
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=True,
                execution_state="error",
                isolation_mode=self.policy.backend_kind,
                exit_code=sbx_res.returncode or 1,
                limit_breach="disk_bytes",
                reason=f"guest exceeded scratch/file byte limit ({limits.max_file_bytes}B)",
                elapsed_ms=elapsed_ms,
                policy_revision=self.policy.policy_revision,
            )

        if sbx_res.timed_out:
            self._bump_metric("timed_out")
            self._bump_metric("limit_breaches")
            self.audit.record(
                "limit_breach",
                policy_revision=self.policy.policy_revision,
                run_id=request.run_id,
                job_id=request.job_id,
                detail={"limit": sbx_res.limit_breach or "wall_seconds", "wall_seconds": limits.wall_seconds},
            )
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=True,
                execution_state="timed_out",
                isolation_mode=self.policy.backend_kind,
                exit_code=sbx_res.returncode,
                limit_breach=sbx_res.limit_breach or "wall_seconds",
                reason=f"guest exceeded {limits.wall_seconds}s deadline or CPU quota",
                elapsed_ms=elapsed_ms,
                policy_revision=self.policy.policy_revision,
            )

        try:
            worker_resp = json.loads(sbx_res.stdout) if sbx_res.stdout.strip() else {}
        except Exception:
            worker_resp = {
                "status": "invalid_worker_json",
                "raw_stdout": sbx_res.stdout[:512],
                "raw_stderr": sbx_res.stderr[:512],
            }

        w_status = worker_resp.get("status")
        if w_status == "timed_out":
            self._bump_metric("timed_out")
            self._bump_metric("limit_breaches")
            self.audit.record(
                "limit_breach",
                policy_revision=self.policy.policy_revision,
                run_id=request.run_id,
                job_id=request.job_id,
                detail={"limit": "cpu_or_wall_timeout", "exit_code": sbx_res.returncode},
            )
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=True,
                execution_state="timed_out",
                isolation_mode=self.policy.backend_kind,
                exit_code=sbx_res.returncode,
                response=worker_resp,
                limit_breach="cpu_or_wall_timeout",
                reason="guest child timed out or hit CPU second ceiling",
                elapsed_ms=elapsed_ms,
                policy_revision=self.policy.policy_revision,
            )

        if w_status == "output_limit_exceeded":
            self._bump_metric("limit_breaches")
            self.audit.record(
                "limit_breach",
                policy_revision=self.policy.policy_revision,
                run_id=request.run_id,
                job_id=request.job_id,
                detail={"limit": "output_bytes"},
            )
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=True,
                execution_state="error",
                isolation_mode=self.policy.backend_kind,
                exit_code=sbx_res.returncode,
                response=worker_resp,
                limit_breach="output_bytes",
                reason="guest child output exceeded capture ceiling",
                elapsed_ms=elapsed_ms,
                policy_revision=self.policy.policy_revision,
            )

        if request.mode == "sandbox_expr" and not worker_resp.get("sandbox", {}).get("ok", False):
            sb_err = worker_resp.get("sandbox", {}).get("error", "sandbox error")
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=True,
                execution_state="error",
                isolation_mode=self.policy.backend_kind,
                exit_code=1,
                response=worker_resp,
                reason=sb_err,
                elapsed_ms=elapsed_ms,
                policy_revision=self.policy.policy_revision,
            )

        if sbx_res.returncode != 0 or w_status not in ("ok",):
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=True,
                execution_state="error",
                isolation_mode=self.policy.backend_kind,
                exit_code=sbx_res.returncode,
                response=worker_resp,
                reason=worker_resp.get("stderr") or sbx_res.stderr[:300] or f"worker status={w_status!r}",
                elapsed_ms=elapsed_ms,
                policy_revision=self.policy.policy_revision,
            )

        # Check if containment_fixture child itself breached memory inside worker_resp
        if request.mode == "containment_fixture" and "MemoryError" in str(worker_resp.get("stderr", "")):
            self._bump_metric("limit_breaches")
            return GuardianJobResult(
                job_id=request.job_id,
                run_id=request.run_id,
                admitted=True,
                execution_state="error",
                isolation_mode=self.policy.backend_kind,
                exit_code=worker_resp.get("returncode", 1),
                response=worker_resp,
                limit_breach="memory_oom",
                reason="guest child hit JobObject memory ceiling (MemoryError)",
                elapsed_ms=elapsed_ms,
                policy_revision=self.policy.policy_revision,
            )

        self._bump_metric("completed")
        self.audit.record(
            "job_finished",
            policy_revision=self.policy.policy_revision,
            run_id=request.run_id,
            job_id=request.job_id,
            detail={
                "elapsed_ms": elapsed_ms,
                "language": request.language,
                "mode": request.mode,
                "driver": sbx_res.driver,
            },
        )
        return GuardianJobResult(
            job_id=request.job_id,
            run_id=request.run_id,
            admitted=True,
            execution_state="finished",
            isolation_mode=self.policy.backend_kind,
            exit_code=0,
            response=worker_resp,
            reason="ok",
            elapsed_ms=elapsed_ms,
            policy_revision=self.policy.policy_revision,
        )

    def _bump_metric(self, name: str) -> None:
        try:
            with file_lock(self.lock_path):
                st = self._load_state_unlocked()
                st["metrics"][name] = int(st["metrics"].get(name, 0)) + 1
                self._save_state_unlocked(st)
        except Exception:
            pass


_SHARED_GUARDIAN: GuardianSupervisor | None = None
_SHARED_GUARDIAN_DIR: Path | None = None


def get_default_guardian() -> GuardianSupervisor:
    """Return process-wide GuardianSupervisor bound to `default_guardian_dir()`."""
    global _SHARED_GUARDIAN, _SHARED_GUARDIAN_DIR
    target_dir = default_guardian_dir()
    if _SHARED_GUARDIAN is None or _SHARED_GUARDIAN_DIR != target_dir:
        _SHARED_GUARDIAN = GuardianSupervisor(target_dir)
        _SHARED_GUARDIAN_DIR = target_dir
    else:
        _SHARED_GUARDIAN.heartbeat()
    return _SHARED_GUARDIAN

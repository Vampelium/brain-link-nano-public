"""Versioned Guardian security policy, resource limits, and trusted resource allowlists.

Stored outside guest and room workspaces. Every job admission and documentation
import checks the active policy revision and pinned VampShell runtime SHA-256 digest.
Runs natively via VampShell with zero Docker or external VM daemons.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import copy
import json
from pathlib import Path

POLICY_SCHEMA_VERSION = 1
DEFAULT_POLICY_REVISION = "guardian-policy-v2.0-vampshell"
DEFAULT_WORKER_TAG = "vampshell-native-kernel:1.0"


TRUSTED_WEB_DOC_HOSTS: tuple[str, ...] = (
    "docs.python.org",
    "developer.mozilla.org",
    "doc.rust-lang.org",
    "httpwg.org",
    "w3.org",
    "html.spec.whatwg.org",
    "datatracker.ietf.org",
    "owasp.org",
)


TRUSTED_DOC_RESOURCES: dict[str, dict] = {
    "python-builtin-functions": {
        "resource_id": "python-builtin-functions",
        "title": "Python Built-in Functions Reference (sum, len, min, max, round)",
        "language": "python",
        "url": "https://docs.python.org/3/library/functions.html",
        "allowed_hosts": ["docs.python.org"],
        "license": "PSF-2.0",
    },
    "python-stdtypes-seq": {
        "resource_id": "python-stdtypes-seq",
        "title": "Python Sequence & String Methods Reference",
        "language": "python",
        "url": "https://docs.python.org/3/library/stdtypes.html",
        "allowed_hosts": ["docs.python.org"],
        "license": "PSF-2.0",
    },
    "rust-std-slice": {
        "resource_id": "rust-std-slice",
        "title": "Rust Primitive Slice & Iterator Bounds Reference",
        "language": "rust",
        "url": "https://doc.rust-lang.org/std/primitive.slice.html",
        "allowed_hosts": ["doc.rust-lang.org"],
        "license": "MIT OR Apache-2.0",
    },
    "mdn-js-array": {
        "resource_id": "mdn-js-array",
        "title": "MDN JavaScript Array Reference",
        "language": "javascript",
        "url": "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Array",
        "allowed_hosts": ["developer.mozilla.org"],
        "license": "CC-BY-SA-2.5",
    },
}


@dataclass(frozen=True)
class JobLimits:
    """Enforced per-job resource ceilings for disposable VampShell kernel sandboxes."""

    wall_seconds: float = 10.0
    cpu_cores: float = 0.75
    cpu_seconds: int = 8
    memory_mb: int = 512
    pids_limit: int = 32
    scratch_mb: int = 32
    max_file_bytes: int = 8 * 1024 * 1024
    max_open_files: int = 256
    max_input_bytes: int = 131_072
    max_output_bytes: int = 65_536

    def validated(self) -> "JobLimits":
        if not (0.2 <= float(self.wall_seconds) <= 60.0):
            raise ValueError("wall_seconds out of bounds")
        if not (0.1 <= float(self.cpu_cores) <= 4.0):
            raise ValueError("cpu_cores out of bounds")
        if not (1 <= int(self.cpu_seconds) <= 60):
            raise ValueError("cpu_seconds out of bounds")
        if not (32 <= int(self.memory_mb) <= 2048):
            raise ValueError("memory_mb out of bounds")
        if not (2 <= int(self.pids_limit) <= 256):
            raise ValueError("pids_limit out of bounds")
        if not (4 <= int(self.scratch_mb) <= 256):
            raise ValueError("scratch_mb out of bounds")
        if not (65_536 <= int(self.max_file_bytes) <= 64 * 1024 * 1024):
            raise ValueError("max_file_bytes out of bounds")
        if not (16 <= int(self.max_open_files) <= 512):
            raise ValueError("max_open_files out of bounds")
        if not (1024 <= int(self.max_input_bytes) <= 524_288):
            raise ValueError("max_input_bytes out of bounds")
        if not (1024 <= int(self.max_output_bytes) <= 262_144):
            raise ValueError("max_output_bytes out of bounds")
        return self

    def clamp_override(self, overrides: dict | None) -> "JobLimits":
        """Apply caller-requested tighter limits while never exceeding policy ceilings."""
        if not overrides:
            return self
        return JobLimits(
            wall_seconds=min(self.wall_seconds, max(0.2, float(overrides.get("wall_seconds", self.wall_seconds)))),
            cpu_cores=min(self.cpu_cores, max(0.1, float(overrides.get("cpu_cores", self.cpu_cores)))),
            cpu_seconds=min(self.cpu_seconds, max(1, int(overrides.get("cpu_seconds", self.cpu_seconds)))),
            memory_mb=min(self.memory_mb, max(32, int(overrides.get("memory_mb", self.memory_mb)))),
            pids_limit=min(self.pids_limit, max(2, int(overrides.get("pids_limit", self.pids_limit)))),
            scratch_mb=min(self.scratch_mb, max(4, int(overrides.get("scratch_mb", self.scratch_mb)))),
            max_file_bytes=min(self.max_file_bytes, max(65_536, int(overrides.get("max_file_bytes", self.max_file_bytes)))),
            max_open_files=min(self.max_open_files, max(16, int(overrides.get("max_open_files", self.max_open_files)))),
            max_input_bytes=min(self.max_input_bytes, max(1024, int(overrides.get("max_input_bytes", self.max_input_bytes)))),
            max_output_bytes=min(self.max_output_bytes, max(1024, int(overrides.get("max_output_bytes", self.max_output_bytes)))),
        ).validated()


@dataclass
class GuardianPolicy:
    schema_version: int = POLICY_SCHEMA_VERSION
    policy_revision: str = DEFAULT_POLICY_REVISION
    backend_kind: str = "vampshell"
    worker_image_tag: str = DEFAULT_WORKER_TAG
    pinned_image_id: str = ""
    pinned_toolchains: dict[str, str] = field(default_factory=dict)
    supported_languages: tuple[str, ...] = ("python", "rust", "javascript")
    default_deny_network: bool = True
    forbid_host_mounts: bool = True
    read_only_rootfs: bool = True
    worker_uid: int = 10001
    worker_gid: int = 10001
    max_concurrent_jobs: int = 3
    max_queued_jobs: int = 8
    heartbeat_timeout_s: float = 12.0
    job_limits: JobLimits = field(default_factory=JobLimits)
    doc_importer_enabled_by_default: bool = False
    doc_max_bytes: int = 524_288
    doc_timeout_s: float = 8.0
    doc_max_redirects: int = 2
    doc_hourly_quota: int = 30
    trusted_web_doc_hosts: tuple[str, ...] = TRUSTED_WEB_DOC_HOSTS
    trusted_doc_resources: dict[str, dict] = field(
        default_factory=lambda: copy.deepcopy(TRUSTED_DOC_RESOURCES)
    )

    def validate(self) -> "GuardianPolicy":
        if self.schema_version != POLICY_SCHEMA_VERSION:
            raise ValueError(f"unsupported Guardian policy schema: {self.schema_version!r}")
        if not self.policy_revision or not isinstance(self.policy_revision, str):
            raise ValueError("policy_revision must be non-empty")
        if self.backend_kind not in ("vampshell", "trusted_fixture", "disabled"):
            raise ValueError(f"unsupported Guardian backend_kind: {self.backend_kind!r}")
        if not self.default_deny_network or not self.forbid_host_mounts or not self.read_only_rootfs:
            raise ValueError("Guardian containment invariants cannot be weakened in policy")
        if self.worker_uid <= 0 or self.worker_gid <= 0:
            raise ValueError("worker UID/GID must be unprivileged non-root (>0)")
        if not (1 <= int(self.max_concurrent_jobs) <= 16):
            raise ValueError("max_concurrent_jobs out of bounds")
        if not (1 <= int(self.max_queued_jobs) <= 64):
            raise ValueError("max_queued_jobs out of bounds")
        self.job_limits.validated()
        return self

    def to_dict(self) -> dict:
        data = asdict(self)
        data["supported_languages"] = list(self.supported_languages)
        data["trusted_web_doc_hosts"] = list(self.trusted_web_doc_hosts)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "GuardianPolicy":
        if not isinstance(data, dict):
            raise ValueError("invalid GuardianPolicy dictionary")
        jl = JobLimits(**data.get("job_limits", {})).validated()
        langs = tuple(str(x) for x in data.get("supported_languages", ("python", "rust", "javascript")))
        raw_backend = str(data.get("backend_kind", "vampshell"))
        if raw_backend == "docker-wsl2-vm":
            # Auto-upgrade legacy saved policy.json files to zero-daemon VampShell
            raw_backend = "vampshell"
        merged_docs = copy.deepcopy(TRUSTED_DOC_RESOURCES)
        merged_docs.update(copy.deepcopy(data.get("trusted_doc_resources", {})))
        web_hosts = tuple(str(x) for x in data.get("trusted_web_doc_hosts", TRUSTED_WEB_DOC_HOSTS))
        obj = cls(
            schema_version=int(data.get("schema_version", POLICY_SCHEMA_VERSION)),
            policy_revision=str(data.get("policy_revision", DEFAULT_POLICY_REVISION)),
            backend_kind=raw_backend,
            worker_image_tag=str(data.get("worker_image_tag", DEFAULT_WORKER_TAG)),
            pinned_image_id=str(data.get("pinned_image_id", "")),
            pinned_toolchains=dict(data.get("pinned_toolchains", {})),
            supported_languages=langs,
            default_deny_network=bool(data.get("default_deny_network", True)),
            forbid_host_mounts=bool(data.get("forbid_host_mounts", True)),
            read_only_rootfs=bool(data.get("read_only_rootfs", True)),
            worker_uid=int(data.get("worker_uid", 10001)),
            worker_gid=int(data.get("worker_gid", 10001)),
            max_concurrent_jobs=int(data.get("max_concurrent_jobs", 3)),
            max_queued_jobs=int(data.get("max_queued_jobs", 8)),
            heartbeat_timeout_s=float(data.get("heartbeat_timeout_s", 12.0)),
            job_limits=jl,
            doc_importer_enabled_by_default=bool(data.get("doc_importer_enabled_by_default", False)),
            doc_max_bytes=max(524_288, int(data.get("doc_max_bytes", 524_288))),
            doc_timeout_s=max(8.0, float(data.get("doc_timeout_s", 8.0))),
            doc_max_redirects=max(2, int(data.get("doc_max_redirects", 2))),
            doc_hourly_quota=max(30, int(data.get("doc_hourly_quota", 30))),
            trusted_web_doc_hosts=web_hosts,
            trusted_doc_resources=merged_docs,
        )
        return obj.validate()

    def save(self, path: Path) -> None:
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "GuardianPolicy":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(payload)

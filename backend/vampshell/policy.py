"""OpenShell-Compatible Declarative Policy (`version: 1`) & Cedar-Style Safety Prover.

Implements NVIDIA OpenShell's `version: 1` YAML schema (`filesystem_policy`,
`landlock` / `kernel_isolation`, `process`, `network_policies`, `credential_providers`)
paired with a deterministic Cedar-style policy evaluator (`forbid` strictly overrides
`permit`, default-deny on unmatched actions) and static formal safety verifier.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import ipaddress
from pathlib import Path
import re
from typing import Any
import yaml

VAMPSHELL_POLICY_VERSION = 1

FORBIDDEN_WRITE_PATTERNS: tuple[str, ...] = (
    r"(^|[\\/])\.ssh([\\/]|$)",
    r"(^|[\\/])\.gnupg([\\/]|$)",
    r"(^|[\\/])\.aws([\\/]|$)",
    r"(^|[\\/])\.git([\\/]|$)",
    r"\.db(-wal|-shm)?$",
    r"(^|[\\/])windows([\\/]|$)",
    r"(^|[\\/])system32([\\/]|$)",
    r"(^|[\\/])program files",
    r"^/etc([\\/]|$)",
    r"^/usr([\\/]|$)",
    r"^/bin([\\/]|$)",
    r"^/sbin([\\/]|$)",
)


@dataclass(frozen=True)
class FilesystemPolicy:
    """Static filesystem boundary enforced at sandbox creation (NTFS DACL / Landlock LSM)."""

    include_workdir: bool = False
    read_only: tuple[str, ...] = ()
    read_write: tuple[str, ...] = ("/scratch",)

    def to_dict(self) -> dict:
        return {
            "include_workdir": self.include_workdir,
            "read_only": list(self.read_only),
            "read_write": list(self.read_write),
        }


@dataclass(frozen=True)
class ProcessPolicy:
    """Process identity, privilege, and kernel resource ceilings."""

    run_as_user: str = "appcontainer"
    run_as_group: str = "appcontainer"
    no_new_privileges: bool = True
    wall_seconds: float = 6.0
    cpu_cores: float = 0.5
    cpu_seconds: int = 4
    memory_mb: int = 256
    pids_limit: int = 32
    scratch_mb: int = 32
    max_file_bytes: int = 8 * 1024 * 1024
    max_open_files: int = 256
    max_output_bytes: int = 65_536

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class EndpointRule:
    host: str
    port: int = 443
    protocol: str = "https"  # "https" | "rest"
    tls: str = "verify"
    methods: tuple[str, ...] = ("GET",)
    path_prefix: str = "/"

    def to_dict(self) -> dict:
        return {
            "host": self.host,
            "port": self.port,
            "protocol": self.protocol,
            "tls": self.tls,
            "methods": list(self.methods),
            "path_prefix": self.path_prefix,
        }


@dataclass(frozen=True)
class NetworkPolicyRule:
    """Per-binary dynamic outbound egress rule (OpenShell `network_policies` block)."""

    rule_id: str
    name: str
    endpoints: tuple[EndpointRule, ...] = ()
    binaries: tuple[str, ...] = ()
    access: str = "read-only"  # "read-only" | "full" | "deny"
    enforcement: str = "enforce"  # "enforce" | "audit"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "endpoints": [e.to_dict() for e in self.endpoints],
            "binaries": [{"path": b} for b in self.binaries],
            "access": self.access,
            "enforcement": self.enforcement,
        }


@dataclass(frozen=True)
class CedarDecision:
    allowed: bool
    effect: str  # "permit" | "forbid" | "default_deny"
    matched_rule: str | None
    reason: str


@dataclass(frozen=True)
class PolicyLintResult:
    valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    formal_proofs: dict[str, bool]

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "formal_proofs": dict(self.formal_proofs),
        }


@dataclass
class VampShellPolicy:
    """Declarative `version: 1` policy compatible with NVIDIA OpenShell YAML."""

    version: int = VAMPSHELL_POLICY_VERSION
    name: str = "vampshell-default-offline"
    filesystem_policy: FilesystemPolicy = field(default_factory=FilesystemPolicy)
    landlock_compatibility: str = "strict"  # "strict" | "best_effort"
    kernel_driver: str = "auto"  # "auto" | "win32_appcontainer" | "posix_landlock"
    process: ProcessPolicy = field(default_factory=ProcessPolicy)
    network_policies: dict[str, NetworkPolicyRule] = field(default_factory=dict)
    credential_providers: dict[str, dict[str, str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "name": self.name,
            "filesystem_policy": self.filesystem_policy.to_dict(),
            "landlock": {"compatibility": self.landlock_compatibility},
            "kernel_isolation": {"driver": self.kernel_driver},
            "process": self.process.to_dict(),
            "network_policies": {k: v.to_dict() for k, v in self.network_policies.items()},
            "credential_providers": dict(self.credential_providers),
        }

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "VampShellPolicy":
        if not isinstance(raw, dict):
            raise ValueError("policy root must be a mapping")
        version = raw.get("version")
        if version != VAMPSHELL_POLICY_VERSION:
            raise ValueError(f"unsupported policy version: {version!r} (expected 1)")

        fs_raw = raw.get("filesystem_policy") or {}
        if not isinstance(fs_raw, dict):
            raise ValueError("filesystem_policy must be a mapping")
        ro_list = fs_raw.get("read_only", fs_raw.get("read_paths", [])) or []
        rw_list = fs_raw.get("read_write", fs_raw.get("read_write_paths", ["/scratch"])) or []
        fs_pol = FilesystemPolicy(
            include_workdir=bool(fs_raw.get("include_workdir", False)),
            read_only=tuple(str(p) for p in ro_list),
            read_write=tuple(str(p) for p in rw_list),
        )

        ll_raw = raw.get("landlock") or {}
        compat = str(ll_raw.get("compatibility", "strict"))
        ki_raw = raw.get("kernel_isolation") or {}
        k_driver = str(ki_raw.get("driver", "auto"))

        proc_raw = raw.get("process") or {}
        if not isinstance(proc_raw, dict):
            raise ValueError("process section must be a mapping")
        proc_pol = ProcessPolicy(
            run_as_user=str(proc_raw.get("run_as_user", proc_raw.get("user", "appcontainer"))),
            run_as_group=str(proc_raw.get("run_as_group", proc_raw.get("group", "appcontainer"))),
            no_new_privileges=bool(proc_raw.get("no_new_privileges", True)),
            wall_seconds=float(proc_raw.get("wall_seconds", 6.0)),
            cpu_cores=float(proc_raw.get("cpu_cores", 0.5)),
            cpu_seconds=int(proc_raw.get("cpu_seconds", 4)),
            memory_mb=int(proc_raw.get("memory_mb", 256)),
            pids_limit=int(proc_raw.get("pids_limit", 32)),
            scratch_mb=int(proc_raw.get("scratch_mb", 32)),
            max_file_bytes=int(proc_raw.get("max_file_bytes", 8 * 1024 * 1024)),
            max_open_files=int(proc_raw.get("max_open_files", 256)),
            max_output_bytes=int(proc_raw.get("max_output_bytes", 65_536)),
        )

        net_rules: dict[str, NetworkPolicyRule] = {}
        net_raw = raw.get("network_policies") or {}
        if isinstance(net_raw, list):
            # Support OpenShell list-style network_policies as well as map-style
            net_iter = [(f"rule_{i}", item) for i, item in enumerate(net_raw)]
        elif isinstance(net_raw, dict):
            net_iter = list(net_raw.items())
        else:
            raise ValueError("network_policies must be a mapping or list")

        for r_id, r_body in net_iter:
            if not isinstance(r_body, dict):
                raise ValueError(f"network policy {r_id!r} must be a mapping")
            raw_eps = r_body.get("endpoints", r_body.get("destinations", [])) or []
            eps: list[EndpointRule] = []
            for ep in raw_eps:
                if not isinstance(ep, dict) or not ep.get("host"):
                    raise ValueError(f"endpoint in {r_id!r} missing host")
                methods_raw = ep.get("methods")
                if not methods_raw:
                    access_mode = str(r_body.get("access", "read-only"))
                    methods_raw = ("GET", "HEAD") if access_mode == "read-only" else ("GET", "HEAD", "POST", "PUT")
                eps.append(
                    EndpointRule(
                        host=str(ep["host"]).strip().lower(),
                        port=int(ep.get("port", 443)),
                        protocol=str(ep.get("protocol", "https")).lower(),
                        tls=str(ep.get("tls", "verify")).lower(),
                        methods=tuple(str(m).upper() for m in methods_raw),
                        path_prefix=str(ep.get("path_prefix", "/")),
                    )
                )
            bins: list[str] = []
            for b in r_body.get("binaries", []) or []:
                if isinstance(b, dict) and b.get("path"):
                    bins.append(str(b["path"]))
                elif isinstance(b, str):
                    bins.append(b)
            net_rules[str(r_id)] = NetworkPolicyRule(
                rule_id=str(r_id),
                name=str(r_body.get("name", r_id)),
                endpoints=tuple(eps),
                binaries=tuple(bins),
                access=str(r_body.get("access", "read-only")).lower(),
                enforcement=str(r_body.get("enforcement", "enforce")).lower(),
            )

        creds_raw = raw.get("credential_providers") or {}
        if not isinstance(creds_raw, dict):
            raise ValueError("credential_providers must be a mapping")
        creds: dict[str, dict[str, str]] = {}
        for cname, cspec in creds_raw.items():
            if isinstance(cspec, dict):
                creds[str(cname)] = {str(k): str(v) for k, v in cspec.items()}

        return cls(
            version=VAMPSHELL_POLICY_VERSION,
            name=str(raw.get("name", "vampshell-policy")),
            filesystem_policy=fs_pol,
            landlock_compatibility=compat,
            kernel_driver=k_driver,
            process=proc_pol,
            network_policies=net_rules,
            credential_providers=creds,
        )

    @classmethod
    def from_yaml(cls, text: str) -> "VampShellPolicy":
        loaded = yaml.safe_load(text)
        return cls.from_dict(loaded)


def _is_private_or_wildcard_host(host: str) -> bool:
    if not host or "*" in host or host in ("localhost", "host.docker.internal", "0.0.0.0", "::"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_unspecified
            or ip.is_reserved
        )
    except ValueError:
        return False


def prove_policy_safety(policy: VampShellPolicy, *, protected_host_roots: tuple[Path, ...] = ()) -> PolicyLintResult:
    """Formal static safety prover for VampShell policies (Cedar-inspired invariant verification).

    Proves before admission:
    1. `no_privilege_escalation`: root/admin identities forbidden; `no_new_privileges` required.
    2. `no_sensitive_write_exposure`: no `read_write` path targets `.ssh`, `.git`, `.db`, OS system dirs, or protected host roots.
    3. `bounded_kernel_quotas`: CPU, memory, PIDs, wall time, file bytes, and output bytes are strictly finite and positive.
    4. `no_unscoped_egress`: any `network_policies` rule binds explicit binaries, HTTPS/443, and non-private/non-wildcard hosts.
    5. `no_raw_credential_leak`: credential providers declare `env_var` placeholders only, never literal raw secrets.
    """
    errors: list[str] = []
    warnings: list[str] = []

    p_no_priv = True
    if policy.process.run_as_user.strip().lower() in ("root", "0", "administrator", "system", "nt authority\\system"):
        p_no_priv = False
        errors.append(f"process.run_as_user={policy.process.run_as_user!r} violates unprivileged execution invariant")
    if not policy.process.no_new_privileges:
        p_no_priv = False
        errors.append("process.no_new_privileges must be true")

    p_fs_safe = True
    if policy.filesystem_policy.include_workdir:
        warnings.append("filesystem_policy.include_workdir=true grants host workdir access; prefer explicit scratch staging")
    for rw in policy.filesystem_policy.read_write:
        norm = rw.replace("\\", "/").lower()
        for pat in FORBIDDEN_WRITE_PATTERNS:
            if re.search(pat, norm):
                p_fs_safe = False
                errors.append(f"filesystem_policy.read_write path {rw!r} matches forbidden sensitive pattern {pat!r}")
        for hroot in protected_host_roots:
            try:
                rw_res = Path(rw).resolve()
                hr_res = hroot.resolve()
                if rw_res == hr_res or hr_res in rw_res.parents or rw_res in hr_res.parents:
                    p_fs_safe = False
                    errors.append(f"filesystem_policy.read_write {rw!r} overlaps protected host root {str(hr_res)!r}")
            except Exception:
                pass

    p_quotas = True
    pr = policy.process
    if not (0.2 <= pr.wall_seconds <= 120.0):
        p_quotas = False
        errors.append(f"process.wall_seconds={pr.wall_seconds} outside safe bounds [0.2, 120.0]")
    if not (0.1 <= pr.cpu_cores <= 4.0):
        p_quotas = False
        errors.append(f"process.cpu_cores={pr.cpu_cores} outside safe bounds [0.1, 4.0]")
    if not (1 <= pr.cpu_seconds <= 120):
        p_quotas = False
        errors.append(f"process.cpu_seconds={pr.cpu_seconds} outside safe bounds [1, 120]")
    if not (32 <= pr.memory_mb <= 2048):
        p_quotas = False
        errors.append(f"process.memory_mb={pr.memory_mb} outside safe bounds [32, 2048]")
    if not (2 <= pr.pids_limit <= 256):
        p_quotas = False
        errors.append(f"process.pids_limit={pr.pids_limit} outside safe bounds [2, 256]")
    if not (65_536 <= pr.max_file_bytes <= 64 * 1024 * 1024):
        p_quotas = False
        errors.append(f"process.max_file_bytes={pr.max_file_bytes} outside safe bounds")
    if not (1024 <= pr.max_output_bytes <= 262_144):
        p_quotas = False
        errors.append(f"process.max_output_bytes={pr.max_output_bytes} outside safe bounds")

    p_net_safe = True
    if policy.landlock_compatibility not in ("strict", "best_effort"):
        errors.append(f"landlock.compatibility={policy.landlock_compatibility!r} must be 'strict' or 'best_effort'")
    for rid, rule in policy.network_policies.items():
        if rule.access not in ("read-only", "full", "deny"):
            p_net_safe = False
            errors.append(f"network_policies.{rid}.access={rule.access!r} invalid")
        if rule.access != "deny" and not rule.binaries:
            p_net_safe = False
            errors.append(f"network_policies.{rid} grants egress without binary pinning (`binaries` empty)")
        for ep in rule.endpoints:
            if rule.access != "deny":
                if ep.protocol not in ("https", "rest") or ep.port != 443:
                    p_net_safe = False
                    errors.append(f"network_policies.{rid} endpoint {ep.host}:{ep.port} ({ep.protocol}) must use HTTPS/443")
                if _is_private_or_wildcard_host(ep.host):
                    p_net_safe = False
                    errors.append(f"network_policies.{rid} endpoint host {ep.host!r} is wildcard, loopback, or private")

    p_creds_safe = True
    for cname, cspec in policy.credential_providers.items():
        if "secret" in cspec or "value" in cspec or "token" in cspec:
            p_creds_safe = False
            errors.append(f"credential_providers.{cname} contains literal secret material; specify host env_var reference only")
        if not cspec.get("source_env") or not cspec.get("allowed_host"):
            p_creds_safe = False
            errors.append(f"credential_providers.{cname} must declare 'source_env' and 'allowed_host'")

    proofs = {
        "no_privilege_escalation": p_no_priv,
        "no_sensitive_write_exposure": p_fs_safe,
        "bounded_kernel_quotas": p_quotas,
        "no_unscoped_egress": p_net_safe,
        "no_raw_credential_leak": p_creds_safe,
    }
    return PolicyLintResult(
        valid=(len(errors) == 0 and all(proofs.values())),
        errors=tuple(errors),
        warnings=tuple(warnings),
        formal_proofs=proofs,
    )


def lint_policy_yaml(yaml_text: str) -> PolicyLintResult:
    try:
        pol = VampShellPolicy.from_yaml(yaml_text)
    except Exception as exc:
        return PolicyLintResult(
            valid=False,
            errors=(f"schema error: {exc}",),
            warnings=(),
            formal_proofs={},
        )
    return prove_policy_safety(pol)


def lint_policy_file(path: str | Path) -> PolicyLintResult:
    p = Path(path)
    if not p.exists():
        return PolicyLintResult(valid=False, errors=(f"file not found: {p}",), warnings=(), formal_proofs={})
    return lint_policy_yaml(p.read_text(encoding="utf-8"))


def evaluate_cedar_access(
    policy: VampShellPolicy,
    *,
    action: str,  # "fs:read" | "fs:write" | "net:connect"
    resource: str,
    binary: str = "",
    method: str = "GET",
    port: int = 443,
    protocol: str = "https",
) -> CedarDecision:
    """Deterministic Cedar-style evaluator: explicit `forbid` overrides `permit`; unmatched -> `default_deny`."""
    act = action.strip().lower()

    if act in ("fs:read", "fs:write"):
        norm_res = resource.replace("\\", "/").rstrip("/") or "/"
        for pat in FORBIDDEN_WRITE_PATTERNS:
            if act == "fs:write" and re.search(pat, norm_res.lower()):
                return CedarDecision(False, "forbid", "builtin:sensitive_write_guard", f"write forbidden on {resource!r}")

        for rw in policy.filesystem_policy.read_write:
            norm_rw = rw.replace("\\", "/").rstrip("/") or "/"
            if norm_res == norm_rw or norm_res.startswith(norm_rw + "/"):
                return CedarDecision(True, "permit", f"filesystem_policy.read_write:{rw}", "permitted by read_write")

        if act == "fs:read":
            for ro in policy.filesystem_policy.read_only:
                norm_ro = ro.replace("\\", "/").rstrip("/") or "/"
                if norm_res == norm_ro or norm_res.startswith(norm_ro + "/"):
                    return CedarDecision(True, "permit", f"filesystem_policy.read_only:{ro}", "permitted by read_only")

        return CedarDecision(False, "default_deny", None, f"{act} denied on {resource!r} (not in policy)")

    if act == "net:connect":
        host = resource.strip().lower()
        if _is_private_or_wildcard_host(host):
            return CedarDecision(False, "forbid", "builtin:private_network_forbid", f"private/loopback host {host!r} forbidden")

        norm_bin = binary.replace("\\", "/").lower()
        permit_match: str | None = None

        # Pass 1: check all explicit `deny` rules first (`forbid` overrides `permit`!)
        for rid, rule in policy.network_policies.items():
            if rule.access == "deny":
                for ep in rule.endpoints:
                    if ep.host == host and ep.port == port:
                        return CedarDecision(False, "forbid", f"network_policies.{rid}", f"explicitly forbidden by {rid}")

        # Pass 2: check `permit` rules
        for rid, rule in policy.network_policies.items():
            if rule.access in ("read-only", "full"):
                bin_ok = any(norm_bin == b.replace("\\", "/").lower() or norm_bin.endswith("/" + Path(b).name.lower()) for b in rule.binaries)
                if not bin_ok:
                    continue
                if rule.access == "read-only" and method.upper() not in ("GET", "HEAD"):
                    continue
                for ep in rule.endpoints:
                    if ep.host == host and ep.port == port and ep.protocol in (protocol.lower(), "rest"):
                        if method.upper() in ep.methods:
                            permit_match = f"network_policies.{rid}"
                            break

        if permit_match:
            return CedarDecision(True, "permit", permit_match, f"egress permitted via {permit_match}")
        return CedarDecision(False, "default_deny", None, f"outbound network denied to {host}:{port} for binary {binary!r}")

    return CedarDecision(False, "default_deny", None, f"unknown action {action!r}")

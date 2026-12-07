"""VampShell — Zero-Daemon Policy-Enforced Native OS Kernel Sandbox for Autonomous Agents.

Inspired by NVIDIA OpenShell (`version: 1` declarative YAML policy schema,
Cedar-style formal policy verification where `forbid` overrides `permit`,
credential brokering, and OCSF v1.8.0 security telemetry), built to run
directly on the Windows NT Kernel (`AppContainer` + `WFP` + `JobObject` + NTFS DACLs)
and POSIX (`Landlock` + `rlimit`) with zero Docker, zero VM daemons, and 0 MB idle RAM.
"""
from __future__ import annotations

from backend.vampshell.ocsf import OCSFEventLogger, OCSF_SCHEMA_VERSION
from backend.vampshell.policy import (
    CedarDecision,
    EndpointRule,
    FilesystemPolicy,
    NetworkPolicyRule,
    PolicyLintResult,
    ProcessPolicy,
    VampShellPolicy,
    evaluate_cedar_access,
    lint_policy_file,
    lint_policy_yaml,
    prove_policy_safety,
)
from backend.vampshell.runtime import (
    SandboxExecutionResult,
    SandboxHandle,
    VampShellGateway,
    VampShellRuntimeInfo,
    compute_vampshell_runtime_digest,
    discover_host_toolchains,
)

__all__ = [
    "CedarDecision",
    "EndpointRule",
    "FilesystemPolicy",
    "NetworkPolicyRule",
    "OCSFEventLogger",
    "OCSF_SCHEMA_VERSION",
    "PolicyLintResult",
    "ProcessPolicy",
    "SandboxExecutionResult",
    "SandboxHandle",
    "VampShellGateway",
    "VampShellPolicy",
    "VampShellRuntimeInfo",
    "compute_vampshell_runtime_digest",
    "discover_host_toolchains",
    "evaluate_cedar_access",
    "lint_policy_file",
    "lint_policy_yaml",
    "prove_policy_safety",
]

"""External Guardian security, zero-daemon VampShell kernel isolation, audit, and doc importer package."""
from backend.guardian.audit import GuardianAuditLog, GuardianControlAuth, QuarantineStore, current_os_identity
from backend.guardian.doc_importer import DocumentationImporter, normalize_inert_text, validate_trusted_https_url
from backend.guardian.policy import DEFAULT_POLICY_REVISION, DEFAULT_WORKER_TAG, GuardianPolicy, JobLimits
from backend.guardian.supervisor import GuardianJobRequest, GuardianJobResult, GuardianSupervisor, get_default_guardian

__all__ = [
    "DEFAULT_POLICY_REVISION",
    "DEFAULT_WORKER_TAG",
    "DocumentationImporter",
    "GuardianAuditLog",
    "GuardianControlAuth",
    "GuardianJobRequest",
    "GuardianJobResult",
    "GuardianPolicy",
    "GuardianSupervisor",
    "JobLimits",
    "QuarantineStore",
    "current_os_identity",
    "get_default_guardian",
    "normalize_inert_text",
    "validate_trusted_https_url",
]

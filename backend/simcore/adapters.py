"""Language Adapters (Python, Rust, JavaScript) under Guardian VM Supervision.

Each adapter implements the uniform `LanguageAdapter` execution, public-test,
evaluation-IO, diagnostic-sanitization, shutdown, and conformance interface.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import secrets

from backend.cpe.execution_grading import ExecutionState, compute_candidate_digest, values_strictly_equal
from backend.guardian.supervisor import GuardianJobRequest, GuardianSupervisor
from backend.simcore.tasks import LessonSpec
from backend.simcore.workspace import sanitize_guest_text


def decode_typed_value(typed: dict | None) -> tuple[bool, object]:
    """Decode worker typed output representation without trusting guest assertions."""
    if not isinstance(typed, dict) or "__type__" not in typed:
        return False, None
    kind = typed["__type__"]
    val = typed.get("value")
    if kind == "none":
        return True, None
    if kind == "bool":
        return True, bool(val)
    if kind == "int":
        return True, int(val)
    if kind == "float":
        return True, float(val)
    if kind == "nan":
        return True, float("nan")
    if kind == "inf":
        return True, float("inf") if val == "+Inf" else float("-inf")
    if kind == "str":
        return True, str(val)
    if kind == "list":
        out_list = []
        for item in val or []:
            ok, dec = decode_typed_value(item)
            if not ok:
                return False, None
            out_list.append(dec)
        return True, out_list
    if kind == "tuple":
        out_tup = []
        for item in val or []:
            ok, dec = decode_typed_value(item)
            if not ok:
                return False, None
            out_tup.append(dec)
        return True, tuple(out_tup)
    if kind == "dict":
        out_dict = {}
        for k_enc, v_enc in val or []:
            ok_k, dk = decode_typed_value(k_enc)
            ok_v, dv = decode_typed_value(v_enc)
            if not (ok_k and ok_v):
                return False, None
            out_dict[dk] = dv
        return True, out_dict
    return False, val


@dataclass
class PublicTestRunResult:
    execution_state: str  # finished | error | timed_out | blocked | cancelled
    all_passed: bool
    passed_count: int
    total_count: int
    diagnostics: list[str]
    case_details: list[dict]
    elapsed_ms: float
    compile_ms: float = 0.0
    limit_breach: str | None = None


class LanguageAdapter:
    """Base protocol for VM-isolated language execution and test harnesses."""

    language_id: str = "base"

    def __init__(self, guardian: GuardianSupervisor) -> None:
        self.guardian = guardian
        self._closed = False

    def probe_toolchain(self) -> dict:
        health = self.guardian.verify_isolation_health()
        version = health.get("pinned_toolchains", {}).get(self.language_id, "unknown")
        return {
            "language": self.language_id,
            "available": bool(health.get("ok") and self.language_id in self.guardian.policy.supported_languages),
            "pinned_version": version,
            "isolation_status": health.get("status"),
        }

    def run_public_tests(
        self,
        *,
        run_id: str,
        lesson: LessonSpec,
        files: dict[str, str],
    ) -> PublicTestRunResult:
        if self._closed:
            return PublicTestRunResult(
                execution_state=ExecutionState.CANCELLED.value,
                all_passed=False,
                passed_count=0,
                total_count=len(lesson.public_cases),
                diagnostics=["adapter has been shut down"],
                case_details=[],
                elapsed_ms=0.0,
            )

        # Strip expected values before sending to guest so guest cannot inspect expected outputs!
        guest_cases = [
            {"case_id": c["case_id"], "args": c["args"], "kwargs": c.get("kwargs", {})}
            for c in lesson.public_cases
        ]
        payload = {
            "files": files,
            "entry_file": lesson.entry_file,
            "entrypoint": lesson.entrypoint,
            "signature_kind": lesson.signature_kind,
            "cases": guest_cases,
        }
        job_res = self.guardian.execute_job(
            GuardianJobRequest(
                job_id=f"pub-{self.language_id[:2]}-{secrets.token_hex(4)}",
                run_id=run_id,
                language=self.language_id,
                mode="run_cases",
                payload=payload,
                candidate_digest=compute_candidate_digest(files),
                is_generated=True,
                origin="room",
            )
        )

        if job_res.execution_state != ExecutionState.FINISHED.value:
            return PublicTestRunResult(
                execution_state=job_res.execution_state,
                all_passed=False,
                passed_count=0,
                total_count=len(lesson.public_cases),
                diagnostics=[sanitize_guest_text(job_res.reason, max_chars=240)],
                case_details=[],
                elapsed_ms=job_res.elapsed_ms,
                compile_ms=float(job_res.response.get("compile_ms", 0.0)),
                limit_breach=job_res.limit_breach,
            )

        runner = job_res.response.get("runner", {})
        compile_ms = float(job_res.response.get("compile_ms", 0.0))
        if not runner.get("load_ok"):
            err_kind = sanitize_guest_text(runner.get("error_type", "LoadError"), max_chars=64)
            err_msg = sanitize_guest_text(runner.get("error", "failed to load/compile candidate"), max_chars=320)
            return PublicTestRunResult(
                execution_state=ExecutionState.FINISHED.value,
                all_passed=False,
                passed_count=0,
                total_count=len(lesson.public_cases),
                diagnostics=[f"{err_kind}: {err_msg}"],
                case_details=[],
                elapsed_ms=job_res.elapsed_ms,
                compile_ms=compile_ms,
            )

        by_id = {r.get("case_id"): r for r in runner.get("results", [])}
        passed_cnt = 0
        diags: list[str] = []
        details: list[dict] = []

        for pub_case in lesson.public_cases:
            cid = pub_case["case_id"]
            expected = pub_case["expected"]
            raw_r = by_id.get(cid)
            if raw_r is None:
                diags.append(f"{cid}: missing result from worker")
                details.append({"case_id": cid, "passed": False, "reason": "missing_result"})
                continue
            if not raw_r.get("ok"):
                et = sanitize_guest_text(raw_r.get("error_type", "Error"), max_chars=64)
                em = sanitize_guest_text(raw_r.get("error", ""), max_chars=180)
                diags.append(f"{cid} args={pub_case['args']!r} -> raised {et}: {em}")
                details.append({"case_id": cid, "passed": False, "error_type": et, "error": em})
                continue

            dec_ok, actual = decode_typed_value(raw_r.get("typed_output"))
            matched = dec_ok and values_strictly_equal(actual, expected, float_tol=1e-4)
            if matched:
                passed_cnt += 1
                details.append({"case_id": cid, "passed": True, "actual": actual, "expected": expected})
            else:
                act_repr = "NaN" if (isinstance(actual, float) and math.isnan(actual)) else repr(actual)[:120]
                diags.append(
                    f"{cid} args={pub_case['args']!r} -> got {sanitize_guest_text(act_repr)}, expected {expected!r}"
                )
                details.append({"case_id": cid, "passed": False, "actual": act_repr, "expected": expected})

        return PublicTestRunResult(
            execution_state=ExecutionState.FINISHED.value,
            all_passed=(passed_cnt == len(lesson.public_cases) and len(lesson.public_cases) > 0),
            passed_count=passed_cnt,
            total_count=len(lesson.public_cases),
            diagnostics=diags[:8],
            case_details=details,
            elapsed_ms=job_res.elapsed_ms,
            compile_ms=compile_ms,
        )

    def evaluate_io_vectors(
        self,
        *,
        run_id: str,
        job_id: str,
        entry_file: str,
        entrypoint: str,
        signature_kind: str,
        files: dict[str, str],
        input_cases: list[dict],
        candidate_digest: str,
    ):
        """Execute candidate on raw input vectors inside disposable VM for IndependentEvaluator."""
        if self._closed:
            raise RuntimeError("language adapter is shut down")
        return self.guardian.execute_job(
            GuardianJobRequest(
                job_id=job_id,
                run_id=run_id,
                language=self.language_id,
                mode="evaluate_io",
                payload={
                    "files": files,
                    "entry_file": entry_file,
                    "entrypoint": entrypoint,
                    "signature_kind": signature_kind,
                    "cases": input_cases,
                },
                candidate_digest=candidate_digest,
                is_generated=True,
                origin="coordinator",
            )
        )

    def shutdown(self, run_id: str | None = None) -> dict:
        self._closed = True
        if run_id:
            return self.guardian.stop_room(run_id, reason=f"adapter_shutdown:{self.language_id}")
        return {"ok": True, "language": self.language_id, "closed": True}


class PythonLanguageAdapter(LanguageAdapter):
    language_id = "python"


class RustLanguageAdapter(LanguageAdapter):
    language_id = "rust"


class JavaScriptLanguageAdapter(LanguageAdapter):
    language_id = "javascript"


def create_language_adapter(language: str, guardian: GuardianSupervisor) -> LanguageAdapter:
    lang = str(language).lower().strip()
    if lang == "python":
        return PythonLanguageAdapter(guardian)
    if lang == "rust":
        return RustLanguageAdapter(guardian)
    if lang == "javascript":
        return JavaScriptLanguageAdapter(guardian)
    raise ValueError(f"unsupported language adapter: {language!r}")

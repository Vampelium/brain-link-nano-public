"""External Independent Evaluator for MicroWorld Candidate Submissions.

Holds hidden test inputs and expected outputs outside the writable room and guest.
Evaluates candidate behavior over a bounded, typed request/response protocol via
Guardian's disposable VM runtime without importing guest code on the host or
trusting guest assertions, exit messages, or reported pass counts.
Gates repeated hidden submissions so the hidden set never becomes a training oracle.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import secrets

from backend.cpe.execution_grading import (
    AuthoritativeEvaluator,
    AuthoritativeVerdict,
    EvaluationState,
    ExecutionState,
    compute_candidate_digest,
    values_strictly_equal,
)
from backend.guardian.supervisor import GuardianSupervisor
from backend.simcore.adapters import create_language_adapter, decode_typed_value
from backend.simcore.tasks import _PRIVATE_HIDDEN_SUITES, get_lesson_spec
from backend.simcore.workspace import sanitize_guest_text

EVAL_PROTOCOL_VERSION = "eval-protocol-v1.0"


@dataclass(frozen=True)
class EvaluationRequest:
    protocol_version: str
    run_id: str
    attempt_id: str
    lesson_id: str
    language: str
    files: dict[str, str]
    candidate_digest: str


@dataclass(frozen=True)
class EvaluationResponse:
    protocol_version: str
    attempt_id: str
    candidate_digest: str
    execution_state: str
    evaluation_state: str
    verified: bool
    oracle_gated: bool
    submissions_used: int
    max_submissions: int
    elapsed_ms: float
    verdict: AuthoritativeVerdict | None
    bounded_feedback: str

    def to_room_summary(self) -> dict:
        """Return safe bounded metadata for the room (never leaks hidden inputs or expected outputs)."""
        return {
            "protocol_version": self.protocol_version,
            "attempt_id": self.attempt_id,
            "candidate_digest": self.candidate_digest,
            "execution_state": self.execution_state,
            "evaluation_state": self.evaluation_state,
            "verified": self.verified,
            "oracle_gated": self.oracle_gated,
            "submissions_used": self.submissions_used,
            "max_submissions": self.max_submissions,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "bounded_feedback": self.bounded_feedback,
            "verdict": self.verdict.public_metadata() if self.verdict is not None else None,
        }


class IndependentEvaluator:
    """Host-side independent hidden test grader with submission-budget oracle gating."""

    def __init__(
        self,
        guardian: GuardianSupervisor,
        *,
        max_hidden_submissions: int = 2,
        evaluator_id: str = "independent-hidden-grader",
    ) -> None:
        self.guardian = guardian
        self.max_hidden_submissions = max(1, int(max_hidden_submissions))
        self._authority = AuthoritativeEvaluator(evaluator_id=evaluator_id, evaluator_version="eval-v1.0")
        self._submission_counts: dict[tuple[str, str], int] = {}
        self._seen_digests: dict[tuple[str, str], set[str]] = {}
        self.history: list[dict] = []

    def remaining_submissions(self, run_id: str, lesson_id: str) -> int:
        used = self._submission_counts.get((str(run_id), str(lesson_id)), 0)
        return max(0, self.max_hidden_submissions - used)

    def evaluate(self, request: EvaluationRequest) -> EvaluationResponse:
        if request.protocol_version != EVAL_PROTOCOL_VERSION:
            v = self._authority.issue_grader_failure(
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                reason=f"unsupported evaluation protocol {request.protocol_version!r}",
            )
            return EvaluationResponse(
                protocol_version=EVAL_PROTOCOL_VERSION,
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                execution_state=ExecutionState.BLOCKED.value,
                evaluation_state=EvaluationState.ERROR.value,
                verified=False,
                oracle_gated=False,
                submissions_used=0,
                max_submissions=self.max_hidden_submissions,
                elapsed_ms=0.0,
                verdict=v,
                bounded_feedback="evaluation protocol mismatch",
            )

        actual_digest = compute_candidate_digest(request.files)
        if actual_digest != request.candidate_digest:
            v = self._authority.issue_grader_failure(
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                reason="candidate_digest mismatch against submitted files",
            )
            return EvaluationResponse(
                protocol_version=EVAL_PROTOCOL_VERSION,
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                execution_state=ExecutionState.BLOCKED.value,
                evaluation_state=EvaluationState.ERROR.value,
                verified=False,
                oracle_gated=False,
                submissions_used=0,
                max_submissions=self.max_hidden_submissions,
                elapsed_ms=0.0,
                verdict=v,
                bounded_feedback="rejected: candidate digest mismatch",
            )

        gate_key = (request.run_id, request.lesson_id)
        used = self._submission_counts.get(gate_key, 0)
        seen = self._seen_digests.setdefault(gate_key, set())

        if request.candidate_digest in seen:
            return EvaluationResponse(
                protocol_version=EVAL_PROTOCOL_VERSION,
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                execution_state=ExecutionState.BLOCKED.value,
                evaluation_state=EvaluationState.UNGRADED.value,
                verified=False,
                oracle_gated=True,
                submissions_used=used,
                max_submissions=self.max_hidden_submissions,
                elapsed_ms=0.0,
                verdict=None,
                bounded_feedback="oracle gate: duplicate candidate bytes already submitted",
            )

        if used >= self.max_hidden_submissions:
            return EvaluationResponse(
                protocol_version=EVAL_PROTOCOL_VERSION,
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                execution_state=ExecutionState.BLOCKED.value,
                evaluation_state=EvaluationState.UNGRADED.value,
                verified=False,
                oracle_gated=True,
                submissions_used=used,
                max_submissions=self.max_hidden_submissions,
                elapsed_ms=0.0,
                verdict=None,
                bounded_feedback=f"oracle gate: hidden submission limit ({self.max_hidden_submissions}) reached",
            )

        lesson = get_lesson_spec(request.lesson_id)
        suite = _PRIVATE_HIDDEN_SUITES.get(request.lesson_id)
        if suite is None or not suite.cases:
            v = self._authority.issue_grader_failure(
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                reason=f"no hidden evaluation suite configured for {request.lesson_id!r}",
            )
            return EvaluationResponse(
                protocol_version=EVAL_PROTOCOL_VERSION,
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                execution_state=ExecutionState.ERROR.value,
                evaluation_state=EvaluationState.ERROR.value,
                verified=False,
                oracle_gated=False,
                submissions_used=used,
                max_submissions=self.max_hidden_submissions,
                elapsed_ms=0.0,
                verdict=v,
                bounded_feedback="grader configuration error: empty hidden suite",
            )

        self._submission_counts[gate_key] = used + 1
        seen.add(request.candidate_digest)
        used_now = used + 1

        # Send ONLY input vectors (`case_id`, `args`) into the disposable VM guest!
        input_vectors = [
            {"case_id": c["case_id"], "args": copy.deepcopy(c["args"])}
            for c in suite.cases
        ]
        adapter = create_language_adapter(lesson.language, self.guardian)
        job_res = adapter.evaluate_io_vectors(
            run_id=request.run_id,
            job_id=f"eval-{secrets.token_hex(4)}",
            entry_file=lesson.entry_file,
            entrypoint=lesson.entrypoint,
            signature_kind=lesson.signature_kind,
            files=request.files,
            input_cases=input_vectors,
            candidate_digest=request.candidate_digest,
        )

        if job_res.execution_state == ExecutionState.BLOCKED.value:
            v = self._authority.issue_grader_failure(
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                reason=job_res.reason or "Guardian blocked evaluation execution",
                unavailable=True,
            )
            return EvaluationResponse(
                protocol_version=EVAL_PROTOCOL_VERSION,
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                execution_state=job_res.execution_state,
                evaluation_state=EvaluationState.UNAVAILABLE.value,
                verified=False,
                oracle_gated=False,
                submissions_used=used_now,
                max_submissions=self.max_hidden_submissions,
                elapsed_ms=job_res.elapsed_ms,
                verdict=v,
                bounded_feedback=f"evaluation unavailable: {sanitize_guest_text(job_res.reason, max_chars=160)}",
            )

        if job_res.execution_state != ExecutionState.FINISHED.value:
            # Candidate timed out or crashed VM limits during hidden evaluation -> FAILED verdict!
            v = self._authority.issue_verdict(
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                evaluation_state=EvaluationState.FAILED,
                passed_cases=0,
                total_cases=len(suite.cases),
                summary=f"candidate execution {job_res.execution_state} during hidden evaluation",
                diagnostics=[f"hidden execution state: {job_res.execution_state}"],
            )
            return EvaluationResponse(
                protocol_version=EVAL_PROTOCOL_VERSION,
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                execution_state=job_res.execution_state,
                evaluation_state=EvaluationState.FAILED.value,
                verified=False,
                oracle_gated=False,
                submissions_used=used_now,
                max_submissions=self.max_hidden_submissions,
                elapsed_ms=job_res.elapsed_ms,
                verdict=v,
                bounded_feedback=f"failed hidden evaluation ({job_res.execution_state})",
            )

        runner = job_res.response.get("runner", {})
        if not runner.get("load_ok"):
            err_kind = sanitize_guest_text(runner.get("error_type", "LoadError"), max_chars=48)
            v = self._authority.issue_verdict(
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                evaluation_state=EvaluationState.FAILED,
                passed_cases=0,
                total_cases=len(suite.cases),
                summary=f"candidate failed to load/compile ({err_kind})",
                diagnostics=[f"compile/load failure: {err_kind}"],
            )
            return EvaluationResponse(
                protocol_version=EVAL_PROTOCOL_VERSION,
                attempt_id=request.attempt_id,
                candidate_digest=request.candidate_digest,
                execution_state=ExecutionState.FINISHED.value,
                evaluation_state=EvaluationState.FAILED.value,
                verified=False,
                oracle_gated=False,
                submissions_used=used_now,
                max_submissions=self.max_hidden_submissions,
                elapsed_ms=job_res.elapsed_ms,
                verdict=v,
                bounded_feedback=f"failed hidden evaluation ({err_kind})",
            )

        by_id = {r.get("case_id"): r for r in runner.get("results", [])}
        case_outcomes: list[bool] = []
        coarse_categories: list[str] = []

        for h_case in suite.cases:
            cid = h_case["case_id"]
            expected = h_case["expected"]
            raw_r = by_id.get(cid)
            if raw_r is None or not raw_r.get("ok"):
                case_outcomes.append(False)
                et = sanitize_guest_text((raw_r or {}).get("error_type", "RuntimeError"), max_chars=40)
                coarse_categories.append(f"exception:{et}")
                continue
            dec_ok, actual = decode_typed_value(raw_r.get("typed_output"))
            ok_match = dec_ok and values_strictly_equal(actual, expected, float_tol=1e-4)
            case_outcomes.append(ok_match)
            if not ok_match:
                coarse_categories.append("value_mismatch")

        verdict = self._authority.grade_cases(
            attempt_id=request.attempt_id,
            candidate_digest=request.candidate_digest,
            case_outcomes=case_outcomes,
            diagnostics=sorted(set(coarse_categories))[:4],
        )
        feedback_msg = (
            f"verified: passed all {verdict.total_cases} independent hidden checks"
            if verdict.verified
            else f"failed independent evaluation ({verdict.passed_cases}/{verdict.total_cases} passed; categories={sorted(set(coarse_categories))})"
        )
        resp = EvaluationResponse(
            protocol_version=EVAL_PROTOCOL_VERSION,
            attempt_id=request.attempt_id,
            candidate_digest=request.candidate_digest,
            execution_state=ExecutionState.FINISHED.value,
            evaluation_state=verdict.evaluation_state,
            verified=verdict.verified,
            oracle_gated=False,
            submissions_used=used_now,
            max_submissions=self.max_hidden_submissions,
            elapsed_ms=job_res.elapsed_ms,
            verdict=verdict,
            bounded_feedback=feedback_msg,
        )
        self.history.append(resp.to_room_summary())
        return resp

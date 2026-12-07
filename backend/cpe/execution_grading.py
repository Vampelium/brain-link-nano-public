"""Independent Execution State, Evaluation State, and Authoritative Verdict Ledger.

Separates operational execution (`queued`, `running`, `finished`, `error`,
`timed_out`, `blocked`, `cancelled`) from correctness grading (`ungraded`,
`passed`, `failed`, `unavailable`, `error`).

Invariants:
1. Ungraded execution earns zero correctness reward (`0.0`), `verified=False`,
   and cannot promote skills or memories.
2. Guest outputs, caller assertions inside candidate source, candidate metadata
   (`CandidateSolution.verified`), stale digests, duplicate/replayed events,
   conflicting verdicts, and late results after cancellation can never impersonate
   a verifier or grant positive correctness reward.
3. Each attempt admits at most one authoritative final verdict and at most one
   idempotent learning update for that accepted verdict.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import hashlib
import hmac
import json
import math
import secrets
import time
from typing import Callable


class ExecutionState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    FINISHED = "finished"
    ERROR = "error"
    TIMED_OUT = "timed_out"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


class EvaluationState(StrEnum):
    UNGRADED = "ungraded"
    PASSED = "passed"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


VALID_EXECUTION_STATES: frozenset[str] = frozenset(s.value for s in ExecutionState)
VALID_EVALUATION_STATES: frozenset[str] = frozenset(s.value for s in EvaluationState)


def compute_candidate_digest(candidate_or_payload: object) -> str:
    """Compute canonical SHA-256 digest of candidate bytes/operations/answer."""
    if hasattr(candidate_or_payload, "action_type") and hasattr(candidate_or_payload, "operations"):
        canonical = {
            "action_type": str(getattr(candidate_or_payload, "action_type", "")),
            "strategy": str(getattr(candidate_or_payload, "strategy", "")),
            "operations": getattr(candidate_or_payload, "operations", []),
            "answer": getattr(candidate_or_payload, "answer", None),
        }
    elif isinstance(candidate_or_payload, (bytes, bytearray)):
        return hashlib.sha256(bytes(candidate_or_payload)).hexdigest()
    elif isinstance(candidate_or_payload, str):
        return hashlib.sha256(candidate_or_payload.encode("utf-8")).hexdigest()
    else:
        canonical = candidate_or_payload
    encoded = json.dumps(canonical, sort_keys=True, default=repr).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def values_strictly_equal(actual: object, expected: object, *, float_tol: float = 1e-9) -> bool:
    """Strict type-aware comparison preventing `True == 1`, `False == 0`, or NaN spoofing."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is bool and type(expected) is bool and actual is expected
    if expected is None or actual is None:
        return actual is None and expected is None
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if math.isnan(float(actual)) or math.isnan(float(expected)):
            return False
        if isinstance(expected, int) and not isinstance(actual, int):
            return False
        return math.isclose(float(actual), float(expected), rel_tol=float_tol, abs_tol=float_tol)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(actual) == len(expected) and all(
            values_strictly_equal(a, e, float_tol=float_tol) for a, e in zip(actual, expected)
        )
    if isinstance(expected, tuple) and isinstance(actual, tuple):
        return len(actual) == len(expected) and all(
            values_strictly_equal(a, e, float_tol=float_tol) for a, e in zip(actual, expected)
        )
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(values_strictly_equal(actual[k], expected[k], float_tol=float_tol) for k in expected)
    return type(actual) is type(expected) and actual == expected


# Process-private capability secret ensuring untrusted dicts or guest JSON cannot forge an AuthoritativeVerdict.
_VERIFIER_CAPABILITY_SECRET = secrets.token_bytes(32)


def _sign_verdict(verdict_id: str, attempt_id: str, candidate_digest: str, evaluation_state: str, evaluator_version: str) -> str:
    msg = f"{verdict_id}|{attempt_id}|{candidate_digest}|{evaluation_state}|{evaluator_version}".encode("utf-8")
    return hmac.new(_VERIFIER_CAPABILITY_SECRET, msg, hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class AuthoritativeVerdict:
    """Cryptographically capability-tagged verdict issued exclusively by a trusted evaluator."""

    verdict_id: str
    attempt_id: str
    candidate_digest: str
    evaluation_state: str  # passed | failed | unavailable | error
    passed_cases: int = 0
    total_cases: int = 0
    correctness_reward: float = 0.0
    evaluator_id: str = "host-evaluator"
    evaluator_version: str = "eval-v1.0"
    summary: str = ""
    diagnostics: list[str] = field(default_factory=list)
    issued_monotonic_s: float = field(default_factory=time.monotonic)
    _seal: str = ""

    @property
    def is_authentic(self) -> bool:
        if not isinstance(self._seal, str) or not self._seal:
            return False
        expected = _sign_verdict(
            self.verdict_id,
            self.attempt_id,
            self.candidate_digest,
            self.evaluation_state,
            self.evaluator_version,
        )
        return hmac.compare_digest(self._seal, expected)

    @property
    def verified(self) -> bool:
        return (
            self.is_authentic
            and self.evaluation_state == EvaluationState.PASSED.value
            and self.total_cases > 0
            and self.passed_cases == self.total_cases
        )

    def public_metadata(self) -> dict:
        """Safe bounded metadata for timelines, traces, and persistence (excludes internal seal)."""
        return {
            "verdict_id": self.verdict_id,
            "attempt_id": self.attempt_id,
            "candidate_digest": self.candidate_digest,
            "evaluation_state": self.evaluation_state,
            "verified": self.verified,
            "passed_cases": self.passed_cases,
            "total_cases": self.total_cases,
            "correctness_reward": round(float(self.correctness_reward), 4),
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "summary": self.summary[:240],
            "diagnostics": [str(d)[:240] for d in self.diagnostics[:8]],
        }


class AuthoritativeEvaluator:
    """Trusted host-side evaluator factory issuing sealed `AuthoritativeVerdict` instances."""

    def __init__(self, evaluator_id: str = "host-evaluator", evaluator_version: str = "eval-v1.0") -> None:
        self.evaluator_id = str(evaluator_id)
        self.evaluator_version = str(evaluator_version)
        self._seq = 0

    def _next_verdict_id(self) -> str:
        self._seq += 1
        return f"vrd-{self.evaluator_id}-{self._seq}-{secrets.token_hex(4)}"

    def issue_verdict(
        self,
        *,
        attempt_id: str,
        candidate_digest: str,
        evaluation_state: EvaluationState | str,
        passed_cases: int = 0,
        total_cases: int = 0,
        pass_reward: float = 1.0,
        fail_penalty: float = -0.6,
        summary: str = "",
        diagnostics: list[str] | None = None,
        verdict_id: str | None = None,
    ) -> AuthoritativeVerdict:
        ev_str = evaluation_state.value if isinstance(evaluation_state, EvaluationState) else str(evaluation_state)
        if ev_str not in VALID_EVALUATION_STATES or ev_str == EvaluationState.UNGRADED.value:
            raise ValueError(f"AuthoritativeEvaluator cannot issue invalid evaluation_state={ev_str!r}")

        p_cnt = max(0, int(passed_cases))
        t_cnt = max(0, int(total_cases))

        # Partial test failures or empty test suites can NEVER be marked PASSED!
        if ev_str == EvaluationState.PASSED.value and (t_cnt == 0 or p_cnt < t_cnt):
            ev_str = EvaluationState.FAILED.value if t_cnt > 0 else EvaluationState.ERROR.value
            if not summary:
                summary = "empty test suite" if t_cnt == 0 else f"partial test failure ({p_cnt}/{t_cnt} passed)"

        if ev_str == EvaluationState.PASSED.value:
            reward = max(0.0, float(pass_reward))
        elif ev_str == EvaluationState.FAILED.value:
            reward = min(0.0, float(fail_penalty))
        else:
            # Unavailable / error grader verdict always grants zero correctness reward.
            reward = 0.0

        vid = str(verdict_id or self._next_verdict_id())
        seal = _sign_verdict(vid, str(attempt_id), str(candidate_digest), ev_str, self.evaluator_version)
        return AuthoritativeVerdict(
            verdict_id=vid,
            attempt_id=str(attempt_id),
            candidate_digest=str(candidate_digest),
            evaluation_state=ev_str,
            passed_cases=p_cnt,
            total_cases=t_cnt,
            correctness_reward=round(reward, 4),
            evaluator_id=self.evaluator_id,
            evaluator_version=self.evaluator_version,
            summary=str(summary)[:240],
            diagnostics=list(diagnostics or [])[:8],
            _seal=seal,
        )

    def grade_expected_value(
        self,
        *,
        attempt_id: str,
        candidate_digest: str,
        actual_output: object,
        expected_output: object,
        pass_reward: float = 1.0,
        fail_penalty: float = -0.6,
    ) -> AuthoritativeVerdict:
        matched = values_strictly_equal(actual_output, expected_output)
        return self.issue_verdict(
            attempt_id=attempt_id,
            candidate_digest=candidate_digest,
            evaluation_state=EvaluationState.PASSED if matched else EvaluationState.FAILED,
            passed_cases=1 if matched else 0,
            total_cases=1,
            pass_reward=pass_reward,
            fail_penalty=fail_penalty,
            summary="matched expected output" if matched else f"output mismatch: got {actual_output!r}, expected {expected_output!r}",
            diagnostics=[] if matched else [f"expected {expected_output!r}, got {actual_output!r}"],
        )

    def grade_cases(
        self,
        *,
        attempt_id: str,
        candidate_digest: str,
        case_outcomes: list[bool],
        diagnostics: list[str] | None = None,
        pass_reward: float = 1.0,
        fail_penalty: float = -0.6,
    ) -> AuthoritativeVerdict:
        if not case_outcomes:
            return self.issue_verdict(
                attempt_id=attempt_id,
                candidate_digest=candidate_digest,
                evaluation_state=EvaluationState.ERROR,
                passed_cases=0,
                total_cases=0,
                summary="empty grading suite (0 test cases)",
                diagnostics=["grader configured with zero cases"],
            )
        passed = sum(1 for ok in case_outcomes if ok is True)
        total = len(case_outcomes)
        all_ok = passed == total
        return self.issue_verdict(
            attempt_id=attempt_id,
            candidate_digest=candidate_digest,
            evaluation_state=EvaluationState.PASSED if all_ok else EvaluationState.FAILED,
            passed_cases=passed,
            total_cases=total,
            pass_reward=pass_reward,
            fail_penalty=fail_penalty,
            summary=f"passed {passed}/{total} cases",
            diagnostics=diagnostics,
        )

    def issue_grader_failure(
        self,
        *,
        attempt_id: str,
        candidate_digest: str,
        reason: str,
        unavailable: bool = False,
    ) -> AuthoritativeVerdict:
        return self.issue_verdict(
            attempt_id=attempt_id,
            candidate_digest=candidate_digest,
            evaluation_state=EvaluationState.UNAVAILABLE if unavailable else EvaluationState.ERROR,
            passed_cases=0,
            total_cases=0,
            summary=f"grader {'unavailable' if unavailable else 'error'}: {reason}",
            diagnostics=[str(reason)[:240]],
        )


@dataclass
class AttemptRecord:
    attempt_id: str
    candidate_digest: str
    execution_state: str = ExecutionState.QUEUED.value
    evaluation_state: str = EvaluationState.UNGRADED.value
    final_verdict: AuthoritativeVerdict | None = None
    learning_applied_verdict_id: str | None = None
    cancelled: bool = False
    conflicts: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class VerdictResolution:
    """Explicit outcome of submitting a verdict or feedback event to the attempt ledger.

    Documented `outcome` values:
    - `accepted`: First valid authoritative verdict for a finished, non-cancelled attempt.
    - `ignored_duplicate_verdict`: Replayed verdict ID or duplicate identical verdict; idempotent no-op.
    - `rejected_conflicting_verdict`: Conflicting verdict after attempt already has an authoritative verdict.
    - `rejected_late_after_cancel`: Verdict arrived after the attempt was cancelled.
    - `rejected_stale_digest`: Verdict's candidate_digest does not match the executed candidate bytes.
    - `rejected_unfinished_attempt`: Attempt did not finish execution (e.g., blocked, error, timed_out) and verdict is not a grader error.
    - `rejected_unknown_attempt`: Unknown attempt_id (stale or fabricated attempt reference).
    - `rejected_untrusted_verdict`: Object is not a capability-sealed `AuthoritativeVerdict`.
    """

    accepted: bool
    outcome: str
    evaluation_state: str
    verified: bool
    correctness_reward: float
    learning_allowed: bool
    verdict: AuthoritativeVerdict | None = None


class AttemptVerdictLedger:
    """Enforces single authoritative final verdict and single idempotent learning update per attempt."""

    def __init__(self, max_attempts: int = 2048) -> None:
        self.max_attempts = max(64, int(max_attempts))
        self.attempts: dict[str, AttemptRecord] = {}
        self.seen_verdict_ids: set[str] = set()

    def register_attempt(
        self,
        attempt_id: str,
        candidate_digest: str,
        execution_state: ExecutionState | str = ExecutionState.QUEUED,
    ) -> AttemptRecord:
        ex_str = execution_state.value if isinstance(execution_state, ExecutionState) else str(execution_state)
        if ex_str not in VALID_EXECUTION_STATES:
            raise ValueError(f"invalid execution_state: {ex_str!r}")
        rec = AttemptRecord(
            attempt_id=str(attempt_id),
            candidate_digest=str(candidate_digest),
            execution_state=ex_str,
            cancelled=(ex_str == ExecutionState.CANCELLED.value),
        )
        self.attempts[rec.attempt_id] = rec
        if len(self.attempts) > self.max_attempts:
            oldest = next(iter(self.attempts))
            if oldest != rec.attempt_id:
                self.attempts.pop(oldest, None)
        return rec

    def update_execution_state(self, attempt_id: str, execution_state: ExecutionState | str) -> AttemptRecord:
        rec = self.attempts.get(str(attempt_id))
        if rec is None:
            raise KeyError(f"unknown attempt_id: {attempt_id!r}")
        ex_str = execution_state.value if isinstance(execution_state, ExecutionState) else str(execution_state)
        if ex_str not in VALID_EXECUTION_STATES:
            raise ValueError(f"invalid execution_state: {ex_str!r}")
        if rec.cancelled:
            # Once cancelled, late execution state transitions cannot resurrect the attempt!
            return rec
        rec.execution_state = ex_str
        if ex_str == ExecutionState.CANCELLED.value:
            rec.cancelled = True
        return rec

    def cancel_attempt(self, attempt_id: str) -> AttemptRecord:
        return self.update_execution_state(attempt_id, ExecutionState.CANCELLED)

    def resolve_verdict(self, candidate_verdict: object) -> VerdictResolution:
        if not isinstance(candidate_verdict, AuthoritativeVerdict) or not candidate_verdict.is_authentic:
            return VerdictResolution(
                accepted=False,
                outcome="rejected_untrusted_verdict",
                evaluation_state=EvaluationState.UNGRADED.value,
                verified=False,
                correctness_reward=0.0,
                learning_allowed=False,
            )

        rec = self.attempts.get(candidate_verdict.attempt_id)
        if rec is None:
            return VerdictResolution(
                accepted=False,
                outcome="rejected_unknown_attempt",
                evaluation_state=EvaluationState.UNGRADED.value,
                verified=False,
                correctness_reward=0.0,
                learning_allowed=False,
            )

        if rec.cancelled or rec.execution_state == ExecutionState.CANCELLED.value:
            return VerdictResolution(
                accepted=False,
                outcome="rejected_late_after_cancel",
                evaluation_state=EvaluationState.UNGRADED.value,
                verified=False,
                correctness_reward=0.0,
                learning_allowed=False,
            )

        if candidate_verdict.candidate_digest != rec.candidate_digest:
            return VerdictResolution(
                accepted=False,
                outcome="rejected_stale_digest",
                evaluation_state=rec.evaluation_state,
                verified=rec.final_verdict.verified if rec.final_verdict else False,
                correctness_reward=0.0,
                learning_allowed=False,
            )

        if rec.final_verdict is not None:
            prev = rec.final_verdict
            same_outcome = (
                candidate_verdict.verdict_id == prev.verdict_id
                or (
                    candidate_verdict.evaluation_state == prev.evaluation_state
                    and candidate_verdict.passed_cases == prev.passed_cases
                    and candidate_verdict.total_cases == prev.total_cases
                )
            )
            if same_outcome:
                return VerdictResolution(
                    accepted=False,
                    outcome="ignored_duplicate_verdict",
                    evaluation_state=prev.evaluation_state,
                    verified=prev.verified,
                    correctness_reward=0.0,
                    learning_allowed=False,
                    verdict=prev,
                )
            rec.conflicts.append({
                "rejected_verdict_id": candidate_verdict.verdict_id,
                "rejected_state": candidate_verdict.evaluation_state,
                "kept_verdict_id": prev.verdict_id,
                "kept_state": prev.evaluation_state,
            })
            return VerdictResolution(
                accepted=False,
                outcome="rejected_conflicting_verdict",
                evaluation_state=prev.evaluation_state,
                verified=prev.verified,
                correctness_reward=0.0,
                learning_allowed=False,
                verdict=prev,
            )

        if rec.execution_state != ExecutionState.FINISHED.value and candidate_verdict.evaluation_state not in (
            EvaluationState.ERROR.value,
            EvaluationState.UNAVAILABLE.value,
        ):
            return VerdictResolution(
                accepted=False,
                outcome="rejected_unfinished_attempt",
                evaluation_state=EvaluationState.UNGRADED.value,
                verified=False,
                correctness_reward=0.0,
                learning_allowed=False,
            )

        rec.final_verdict = candidate_verdict
        rec.evaluation_state = candidate_verdict.evaluation_state
        self.seen_verdict_ids.add(candidate_verdict.verdict_id)

        learning_ok = (
            rec.learning_applied_verdict_id is None
            and candidate_verdict.evaluation_state in (EvaluationState.PASSED.value, EvaluationState.FAILED.value)
        )
        return VerdictResolution(
            accepted=True,
            outcome="accepted",
            evaluation_state=candidate_verdict.evaluation_state,
            verified=candidate_verdict.verified,
            correctness_reward=candidate_verdict.correctness_reward,
            learning_allowed=learning_ok,
            verdict=candidate_verdict,
        )

    def claim_learning_update(self, attempt_id: str, verdict_id: str) -> bool:
        """Atomically claim the single idempotent learning update slot for an accepted verdict."""
        rec = self.attempts.get(str(attempt_id))
        if rec is None or rec.cancelled or rec.final_verdict is None:
            return False
        if rec.final_verdict.verdict_id != verdict_id:
            return False
        if rec.learning_applied_verdict_id is not None:
            return False
        if rec.final_verdict.evaluation_state not in (EvaluationState.PASSED.value, EvaluationState.FAILED.value):
            return False
        rec.learning_applied_verdict_id = verdict_id
        return True


def invoke_verifier_safely(
    verifier: Callable | AuthoritativeEvaluator,
    *,
    attempt_id: str,
    candidate_digest: str,
    output: object,
    evaluator_fallback: AuthoritativeEvaluator | None = None,
) -> AuthoritativeVerdict:
    """Invoke a verifier callable safely, turning grader exceptions or malformed outputs into explicit error verdicts."""
    ev_helper = evaluator_fallback or AuthoritativeEvaluator(evaluator_id="verifier-adapter")
    try:
        raw = verifier(output, attempt_id=attempt_id, candidate_digest=candidate_digest)
    except TypeError:
        try:
            raw = verifier(output)
        except ConnectionError as exc:
            return ev_helper.issue_grader_failure(
                attempt_id=attempt_id,
                candidate_digest=candidate_digest,
                reason=f"transport unavailable: {exc}",
                unavailable=True,
            )
        except Exception as exc:
            return ev_helper.issue_grader_failure(
                attempt_id=attempt_id,
                candidate_digest=candidate_digest,
                reason=f"{type(exc).__name__}: {exc}",
            )
    except ConnectionError as exc:
        return ev_helper.issue_grader_failure(
            attempt_id=attempt_id,
            candidate_digest=candidate_digest,
            reason=f"transport unavailable: {exc}",
            unavailable=True,
        )
    except Exception as exc:
        return ev_helper.issue_grader_failure(
            attempt_id=attempt_id,
            candidate_digest=candidate_digest,
            reason=f"{type(exc).__name__}: {exc}",
        )

    if isinstance(raw, AuthoritativeVerdict):
        return raw
    if isinstance(raw, bool):
        return ev_helper.issue_verdict(
            attempt_id=attempt_id,
            candidate_digest=candidate_digest,
            evaluation_state=EvaluationState.PASSED if raw else EvaluationState.FAILED,
            passed_cases=1 if raw else 0,
            total_cases=1,
            summary="boolean verifier passed" if raw else "boolean verifier failed",
        )
    return ev_helper.issue_grader_failure(
        attempt_id=attempt_id,
        candidate_digest=candidate_digest,
        reason=f"malformed verifier return type {type(raw).__name__}",
    )

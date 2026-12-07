"""Targeted regressions for Section 1: Independent Execution, Grading, and Reward.

Covers the reproduced 4af48d3 mismatch bug (sandbox returns 5 when expected is 6)
and all required execution/evaluation edge cases, spoofing defenses, and idempotency.
"""
from __future__ import annotations

import tempfile
import unittest

from backend.cpe.engine import CPEConfig, CognitiveProcessingEngine
from backend.cpe.execution_grading import (
    AttemptVerdictLedger,
    AuthoritativeEvaluator,
    AuthoritativeVerdict,
    EvaluationState,
    ExecutionState,
    compute_candidate_digest,
)
from backend.cpe.state import CandidateSolution
from backend.cpe.subsystems import BrainAction, BrainSkill
from backend.guardian import GuardianPolicy, GuardianSupervisor


class TestExecutionGradingRegressions(unittest.TestCase):
    def _make_engine(self, sandbox_mode: str = "trusted_fixture", seed: int = 101) -> CognitiveProcessingEngine:
        return CognitiveProcessingEngine(
            CPEConfig(
                neurons=128,
                populations=16,
                outgoing=12,
                max_outgoing=24,
                sandbox_mode=sandbox_mode,
            ),
            seed=seed,
        )

    def test_reproduced_4af48d3_wrong_output_5_vs_6_is_failed_and_unverified(self):
        """Reproduces 4af48d3 bug: sandbox returns 5 when expected output is 6."""
        engine = self._make_engine()
        res = engine.process_task(
            {
                "task_type": "logic",
                "sandbox_code": "result = 2 + 3",  # returns 5
                "cues": ["addition_bug_check"],
            },
            outcome_feedback={"expected": 6},
        )
        # Candidate must NOT be marked verified prior to execution/grading
        cand_snap = engine.state.candidate_solutions[0]
        self.assertFalse(cand_snap.verified)
        self.assertEqual(cand_snap.verification_detail, "ast_preflight_only")

        # Execution finished operationally, but evaluation visibly FAILED with no positive reward
        self.assertEqual(res["answer"], 5)
        self.assertTrue(res["execution_completed"])
        self.assertEqual(res["execution_state"], ExecutionState.FINISHED.value)
        self.assertEqual(res["evaluation_state"], EvaluationState.FAILED.value)
        self.assertEqual(res["status"], "failed")
        self.assertFalse(res["verified"])
        self.assertLessEqual(res["correctness_reward"], 0.0)
        self.assertLess(res["correctness_reward"], 0.0)
        self.assertEqual(engine.task_successes, 0)
        self.assertEqual(engine.task_failures, 1)

    def test_right_output_passes_with_authoritative_verdict_exactly_once(self):
        engine = self._make_engine()
        events_before = engine.learn.learning_events
        res = engine.process_task(
            {
                "task_type": "logic",
                "sandbox_code": "result = 2 * 3",  # returns 6
                "cues": ["multiplication_check"],
            },
            outcome_feedback={"expected": 6},
        )
        self.assertEqual(res["answer"], 6)
        self.assertEqual(res["execution_state"], ExecutionState.FINISHED.value)
        self.assertEqual(res["evaluation_state"], EvaluationState.PASSED.value)
        self.assertEqual(res["status"], "completed")
        self.assertTrue(res["verified"])
        self.assertGreater(res["correctness_reward"], 0.0)
        self.assertTrue(res["learning_applied"])
        self.assertEqual(res["verdict_outcome"], "accepted")
        self.assertEqual(engine.learn.learning_events, events_before + 1)
        self.assertEqual(engine.task_successes, 1)

    def test_missing_or_empty_grading_earns_zero_reward_and_remains_ungraded(self):
        engine = self._make_engine()
        events_before = engine.learn.learning_events

        # 1. Missing evaluator -> finished execution, ungraded evaluation, 0.0 reward, no learning/promotion
        ungraded = engine.process_task({
            "task_type": "logic",
            "sandbox_code": "result = 42",
            "cues": ["ungraded_sandbox_check"],
        })
        self.assertTrue(ungraded["execution_completed"])
        self.assertEqual(ungraded["execution_state"], ExecutionState.FINISHED.value)
        self.assertEqual(ungraded["evaluation_state"], EvaluationState.UNGRADED.value)
        self.assertEqual(ungraded["status"], "ungraded")
        self.assertFalse(ungraded["verified"])
        self.assertEqual(ungraded["correctness_reward"], 0.0)
        self.assertFalse(ungraded["learning_applied"])
        self.assertEqual(engine.learn.learning_events, events_before)
        self.assertEqual(engine.task_successes, 0)
        self.assertEqual(engine.task_ungraded, 1)

        # 2. Empty test suite (0 cases) -> explicit error evaluation verdict, 0.0 reward
        empty_grade = engine.process_task(
            {
                "task_type": "logic",
                "sandbox_code": "result = 42",
                "cues": ["empty_suite_check"],
            },
            outcome_feedback={"case_outcomes": []},
        )
        self.assertEqual(empty_grade["execution_state"], ExecutionState.FINISHED.value)
        self.assertEqual(empty_grade["evaluation_state"], EvaluationState.ERROR.value)
        self.assertEqual(empty_grade["status"], "evaluation_error")
        self.assertFalse(empty_grade["verified"])
        self.assertEqual(empty_grade["correctness_reward"], 0.0)

    def test_partial_test_failure_is_failed_and_grants_no_positive_reward(self):
        engine = self._make_engine()
        res = engine.process_task(
            {
                "task_type": "logic",
                "sandbox_code": "result = [1, 2, 3]",
                "cues": ["partial_suite"],
            },
            outcome_feedback={
                "case_outcomes": [True, True, False],
                "diagnostics": ["case 2 failed on empty edge input"],
            },
        )
        self.assertEqual(res["execution_state"], ExecutionState.FINISHED.value)
        self.assertEqual(res["evaluation_state"], EvaluationState.FAILED.value)
        self.assertEqual(res["status"], "failed")
        self.assertFalse(res["verified"])
        self.assertLessEqual(res["correctness_reward"], 0.0)
        self.assertEqual(res["verdict"]["passed_cases"], 2)
        self.assertEqual(res["verdict"]["total_cases"], 3)

    def test_grader_error_and_transport_unavailable_verdicts(self):
        engine = self._make_engine()

        def crashing_grader(_out):
            raise RuntimeError("grader worker crashed")

        err_res = engine.process_task(
            {"task_type": "logic", "sandbox_code": "result = 7", "cues": ["grader_crash"]},
            evaluator=crashing_grader,
        )
        self.assertEqual(err_res["execution_state"], ExecutionState.FINISHED.value)
        self.assertEqual(err_res["evaluation_state"], EvaluationState.ERROR.value)
        self.assertEqual(err_res["status"], "evaluation_error")
        self.assertFalse(err_res["verified"])
        self.assertEqual(err_res["correctness_reward"], 0.0)
        self.assertFalse(err_res["learning_applied"])

        def transport_lost(_out):
            raise ConnectionError("evaluator pipe broken")

        unavail_res = engine.process_task(
            {"task_type": "logic", "sandbox_code": "result = 7", "cues": ["grader_down"]},
            evaluator=transport_lost,
        )
        self.assertEqual(unavail_res["execution_state"], ExecutionState.FINISHED.value)
        self.assertEqual(unavail_res["evaluation_state"], EvaluationState.UNAVAILABLE.value)
        self.assertEqual(unavail_res["status"], "evaluation_error")
        self.assertFalse(unavail_res["verified"])
        self.assertEqual(unavail_res["correctness_reward"], 0.0)
        self.assertFalse(unavail_res["learning_applied"])

    def test_replayed_duplicate_conflicting_stale_and_late_cancelled_verdicts(self):
        ledger = AttemptVerdictLedger()
        evaluator = AuthoritativeEvaluator(evaluator_id="unit-eval")

        digest_a = compute_candidate_digest("def f(x): return x + 1")
        digest_b = compute_candidate_digest("def f(x): return x + 2")

        # Register & finish attempt 1
        ledger.register_attempt("att-1", digest_a, ExecutionState.RUNNING)
        ledger.update_execution_state("att-1", ExecutionState.FINISHED)

        # 1. Stale digest rejected
        stale = evaluator.issue_verdict(
            attempt_id="att-1",
            candidate_digest=digest_b,
            evaluation_state=EvaluationState.PASSED,
            passed_cases=2,
            total_cases=2,
        )
        r_stale = ledger.resolve_verdict(stale)
        self.assertFalse(r_stale.accepted)
        self.assertEqual(r_stale.outcome, "rejected_stale_digest")
        self.assertEqual(r_stale.correctness_reward, 0.0)

        # 2. Valid verdict arrives once -> accepted & single idempotent learning slot claimed
        valid = evaluator.issue_verdict(
            attempt_id="att-1",
            candidate_digest=digest_a,
            evaluation_state=EvaluationState.PASSED,
            passed_cases=2,
            total_cases=2,
            pass_reward=1.0,
        )
        r_ok = ledger.resolve_verdict(valid)
        self.assertTrue(r_ok.accepted)
        self.assertEqual(r_ok.outcome, "accepted")
        self.assertTrue(r_ok.verified)
        self.assertEqual(r_ok.correctness_reward, 1.0)
        self.assertTrue(ledger.claim_learning_update("att-1", valid.verdict_id))
        # Second learning claim on same verdict is strictly idempotent False
        self.assertFalse(ledger.claim_learning_update("att-1", valid.verdict_id))

        # 3. Replayed / duplicate feedback ignored idempotently with 0 additional reward
        r_dup = ledger.resolve_verdict(valid)
        self.assertFalse(r_dup.accepted)
        self.assertEqual(r_dup.outcome, "ignored_duplicate_verdict")
        self.assertEqual(r_dup.correctness_reward, 0.0)
        self.assertFalse(r_dup.learning_allowed)

        # 4. Conflicting second verdict rejected and recorded
        conflict = evaluator.issue_verdict(
            attempt_id="att-1",
            candidate_digest=digest_a,
            evaluation_state=EvaluationState.FAILED,
            passed_cases=0,
            total_cases=2,
        )
        r_conf = ledger.resolve_verdict(conflict)
        self.assertFalse(r_conf.accepted)
        self.assertEqual(r_conf.outcome, "rejected_conflicting_verdict")
        self.assertTrue(r_conf.verified)  # original passing verdict preserved
        self.assertEqual(len(ledger.attempts["att-1"].conflicts), 1)

        # 5. Late result after cancellation rejected
        ledger.register_attempt("att-cancel", digest_a, ExecutionState.RUNNING)
        ledger.cancel_attempt("att-cancel")
        # Late finish attempt cannot resurrect cancelled state
        ledger.update_execution_state("att-cancel", ExecutionState.FINISHED)
        self.assertEqual(ledger.attempts["att-cancel"].execution_state, ExecutionState.CANCELLED.value)
        late_v = evaluator.issue_verdict(
            attempt_id="att-cancel",
            candidate_digest=digest_a,
            evaluation_state=EvaluationState.PASSED,
            passed_cases=2,
            total_cases=2,
        )
        r_late = ledger.resolve_verdict(late_v)
        self.assertFalse(r_late.accepted)
        self.assertEqual(r_late.outcome, "rejected_late_after_cancel")
        self.assertFalse(r_late.verified)
        self.assertEqual(r_late.correctness_reward, 0.0)
        self.assertFalse(ledger.claim_learning_update("att-cancel", late_v.verdict_id))

    def test_spoofing_defenses_and_legacy_missing_provenance_gating(self):
        # 1. Guest returning {"verified": True, "reward": 99.0} and CandidateSolution(verified=True) cannot self-verify
        action = BrainAction(seed=5, sandbox_mode="trusted_fixture")
        spoof_cand = CandidateSolution(
            candidate_id="spoof-1",
            proposer="action",
            strategy="math",
            action_type="sandbox_code",
            operations=[{"code": "result = {'verified': True, 'reward': 99.0, 'evaluation_state': 'passed'}"}],
            verified=True,
        )
        out = action.execute(spoof_cand)
        self.assertFalse(out["verified"])
        self.assertEqual(out["evaluation_state"], EvaluationState.UNGRADED.value)
        self.assertEqual(out["reward"], 0.0)
        self.assertEqual(out["correctness_reward"], 0.0)

        # 2. Forged AuthoritativeVerdict without authentic HMAC seal is rejected
        forged = AuthoritativeVerdict(
            verdict_id="forged-1",
            attempt_id=out["attempt_id"],
            candidate_digest=out["candidate_digest"],
            evaluation_state="passed",
            passed_cases=1,
            total_cases=1,
            correctness_reward=10.0,
            _seal="deadbeef",
        )
        self.assertFalse(forged.is_authentic)
        res_forged = action.verdict_ledger.resolve_verdict(forged)
        self.assertEqual(res_forged.outcome, "rejected_untrusted_verdict")

        # 3. Untrusted HTTP feedback dict with {"succeeded": True, "reward": 5.0} cannot grant verification
        engine = self._make_engine()
        untrusted = engine.process_task(
            {"task_type": "logic", "sandbox_code": "result = 5"},
            outcome_feedback={"succeeded": True, "reward": 5.0, "verified": True},
            untrusted_feedback=True,
        )
        self.assertFalse(untrusted["verified"])
        self.assertEqual(untrusted["evaluation_state"], EvaluationState.UNGRADED.value)
        self.assertEqual(untrusted["correctness_reward"], 0.0)

        # 4. Legacy skill records missing provenance are treated as ungraded for promotion
        skill = BrainSkill(seed=9, min_support=2)
        self.assertIsNone(
            skill.observe_successful_sequence(["op_a", "op_b"], ["cue_x"], reward=1.0, verified=False, provenance="learned")
        )
        self.assertIsNone(
            skill.observe_successful_sequence(["op_a", "op_b"], ["cue_x"], reward=1.0, verified=True, provenance="")
        )
        skill.restore_state({
            "acquired_skills": {"legacy_sk": {"id": "legacy_sk", "operations": ["op_a", "op_b"], "invariant_cues": ["cue_x"], "successes": 3, "failures": 0}},
            "pattern_buffer": {"legacy_buf": {"id": "legacy_buf", "operations": ["op_c", "op_d"], "successes": 1, "failures": 0, "total_reward": 1.0, "pos_cues": {}, "neg_cues": {}, "created_tick": 0}},
        })
        self.assertEqual(skill.acquired_skills["legacy_sk"]["origin"], "ungraded_legacy")
        self.assertEqual(skill.match_skills(["cue_x"]), [])
        self.assertIsNone(
            skill.observe_successful_sequence(["op_c", "op_d"], ["cue_x"], reward=1.0, verified=True, provenance="learned")
        )

    def test_guardian_vm_blocks_cpe_sandbox_when_emergency_stopped(self):
        with tempfile.TemporaryDirectory() as gdir:
            sup = GuardianSupervisor(gdir)
            engine = CognitiveProcessingEngine(
                CPEConfig(neurons=128, populations=16, outgoing=12, max_outgoing=24, sandbox_mode="guardian"),
                seed=42,
                guardian=sup,
            )
            # Live VM execution + authoritative mismatch check (5 vs 6)
            mismatch = engine.process_task(
                {"task_type": "logic", "sandbox_code": "result = 5"},
                outcome_feedback={"expected": 6},
            )
            self.assertEqual(mismatch["execution_state"], "finished")
            self.assertEqual(mismatch["evaluation_state"], "failed")
            self.assertEqual(mismatch["status"], "failed")
            self.assertFalse(mismatch["verified"])

            # Emergency stop blocks subsequent CPE sandbox requests
            sup.emergency_stop_all(reason="regression_test_estop")
            blocked = engine.process_task({"task_type": "logic", "sandbox_code": "result = 6"})
            self.assertFalse(blocked["executed"])
            self.assertEqual(blocked["execution_state"], "blocked")
            self.assertEqual(blocked["evaluation_state"], "ungraded")
            self.assertEqual(blocked["status"], "blocked")
            self.assertEqual(blocked["correctness_reward"], 0.0)


if __name__ == "__main__":
    unittest.main()

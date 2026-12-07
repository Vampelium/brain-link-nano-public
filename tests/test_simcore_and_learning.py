"""Focused tests for SimCore, Workspace Confinement, Memory/Coordinator, and Polyglot Rooms."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from backend.cpe.execution_grading import AuthoritativeEvaluator, EvaluationState
from backend.guardian import GuardianSupervisor
from backend.simcore import (
    MicroWorld,
    RoomMemoryStore,
    RoomWorkspace,
    SharedKnowledgeCoordinator,
    SimCore,
    StaleOrRejectedEditError,
)
from backend.simcore.experiments import (
    run_cross_language_transfer_experiment,
    run_thirty_day_clock_experiment,
)


class TestSimCoreAndLearning(unittest.TestCase):
    def test_workspace_confinement_allowlist_byte_limit_and_stale_edit_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = RoomWorkspace(tmp, allowed_files=["solution.py"], max_file_bytes=256)
            ws.preload_starter_files({"solution.py": "def f(x):\n    return x\n"})
            init = ws.read_file("solution.py")
            self.assertEqual(init["version"], 1)

            # 1. Path traversal, hidden files, and non-allowlisted files rejected
            for bad_path in ("../escape.py", "/etc/passwd", "C:/evil.py", ".hidden.py", "other.py"):
                with self.assertRaises(StaleOrRejectedEditError):
                    ws.propose_source(bad_path, "x = 1\n", expected_version=1)

            # 2. Byte limit rejected -> prior file version & bytes remain intact
            with self.assertRaises(StaleOrRejectedEditError):
                ws.propose_source("solution.py", "x = " + ("1" * 400) + "\n", expected_version=1)
            self.assertEqual(ws.read_file("solution.py"), init)

            # 3. Missing precondition or stale version/digest rejected -> prior file intact
            with self.assertRaises(StaleOrRejectedEditError):
                ws.propose_source("solution.py", "def f(x):\n    return x + 1\n")
            with self.assertRaises(StaleOrRejectedEditError):
                ws.propose_source("solution.py", "def f(x):\n    return x + 1\n", expected_version=99)
            with self.assertRaises(StaleOrRejectedEditError):
                ws.apply_patch(
                    "solution.py",
                    target_snippet="nonexistent_snippet",
                    replacement_snippet="return 0",
                    expected_sha256=init["sha256"],
                )
            self.assertEqual(ws.read_file("solution.py"), init)

            # 4. Valid patch increments version & produces unified diff
            patched = ws.apply_patch(
                "solution.py",
                target_snippet="    return x\n",
                replacement_snippet="    return x + 1\n",
                expected_version=1,
                expected_sha256=init["sha256"],
            )
            self.assertEqual(patched["new_version"], 2)
            self.assertIn("+    return x + 1", patched["diff"])

    def test_memory_promotion_quarantine_and_coordinator_raw_source_rejection(self):
        store = RoomMemoryStore(learning_enabled=True)
        evaluator = AuthoritativeEvaluator(evaluator_id="test-eval")

        # 1. Candidate memory starts unproven
        cm = store.store_candidate_memory(
            task_family="guard_division",
            strategy_operator="op_guard_divisor_and_post_slice",
            language="python",
            runtime_version="Python 3.11.2",
            precondition_cues=["guard_division"],
            concept_summary="Guard non-positive denominator",
            candidate_digest="abc123digest",
        )
        self.assertEqual(cm.status, "candidate")
        self.assertEqual(len(store.verified_lessons), 0)

        # 2. Failed verdict cannot promote; quarantines invalid promotion attempt
        fail_v = evaluator.issue_verdict(
            attempt_id="a1",
            candidate_digest="abc123digest",
            evaluation_state=EvaluationState.FAILED,
            passed_cases=1,
            total_cases=3,
        )
        self.assertIsNone(
            store.promote_with_independent_verdict(
                verdict=fail_v,
                lesson_id="python-repair",
                task_family="guard_division",
                strategy_operator="op_guard_divisor_and_post_slice",
                language="python",
                runtime_version="Python 3.11.2",
                applicability_cues=["guard_division"],
                concept_summary="Guard non-positive denominator",
            )
        )
        self.assertGreaterEqual(len(store.quarantined_memories), 1)

        # 3. Raw source in concept summary is rejected
        pass_v = evaluator.issue_verdict(
            attempt_id="a2",
            candidate_digest="abc123digest",
            evaluation_state=EvaluationState.PASSED,
            passed_cases=3,
            total_cases=3,
        )
        with self.assertRaises(ValueError):
            store.promote_with_independent_verdict(
                verdict=pass_v,
                lesson_id="python-repair",
                task_family="guard_division",
                strategy_operator="op_guard_divisor_and_post_slice",
                language="python",
                runtime_version="Python 3.11.2",
                applicability_cues=["guard_division"],
                concept_summary="def safe_mean(x): return 0.0",
            )

        # 4. Valid independent verdict promotes compact lesson
        promoted = store.promote_with_independent_verdict(
            verdict=pass_v,
            lesson_id="python-repair",
            task_family="guard_division",
            strategy_operator="op_guard_divisor_and_post_slice",
            language="python",
            runtime_version="Python 3.11.2",
            applicability_cues=["guard_division"],
            concept_summary="Guard non-positive denominator before division",
        )
        self.assertIsNotNone(promoted)
        self.assertEqual(promoted.verified_languages, ["python"])

        # 5. Coordinator rejects proposals containing raw `files` or missing verdict provenance,
        # promotes valid compact lesson, and supports operator quarantine/approve maintenance!
        coord = SharedKnowledgeCoordinator()
        rej = coord.submit_promotion_proposal(
            source_room_id="r1",
            lesson_data={**promoted.to_dict(), "files": {"solution.py": "print(1)"}},
        )
        self.assertEqual(rej["status"], "rejected")

        ok_prom = coord.submit_promotion_proposal(source_room_id="r1", lesson_data=promoted.to_dict())
        self.assertEqual(ok_prom["status"], "promoted")
        self.assertEqual(coord.version, 1)

        # Deduplication no-op on identical re-submission
        dup_prom = coord.submit_promotion_proposal(source_room_id="r1", lesson_data=promoted.to_dict())
        self.assertEqual(dup_prom["status"], "deduplicated_noop")

        # Operator maintenance quarantines disputed concept
        coord.operator_maintain(action="quarantine", concept_id=promoted.concept_id, reason="disputed_scope")
        self.assertEqual(len(coord.read_snapshot().lessons), 0)

    def test_checkpoint_inflight_cancellation_oracle_gate_and_separate_reset_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = GuardianSupervisor(Path(tmp) / "guardian")
            rroot = Path(tmp) / "runs"

            room = MicroWorld(
                lesson="python-repair-window",
                seed=101,
                virtual_days=7,
                runs_root=rroot,
                guardian=sup,
            )
            # Step 1 (inspect) and simulate crash with an interrupted in-flight operation
            room.step_once()
            room._mark_inflight("room:run_public_tests", "att-inflight-crash")

            recovered, rec_report = MicroWorld.recover_from_checkpoint(room.run_dir, guardian=sup)
            self.assertIsNotNone(rec_report["cancelled_inflight"])
            self.assertEqual(rec_report["cancelled_inflight"]["attempt_id"], "att-inflight-crash")

            # Resume recovered room under fresh Guardian admission to verified completion
            final_snap = recovered.run_to_completion()
            self.assertTrue(final_snap["verified"])

            # Verify hidden submission oracle gate blocks repeated identical candidate submission
            dup_sub = recovered._exec_submit_candidate_handler("att-oracle-probe")
            self.assertTrue(dup_sub["oracle_gated"])

            # Distinct Room Reset vs Run Archive operations
            reset_info = recovered.reset_room(new_lesson="python-heldout-repair", new_seed=202, keep_verified_memory=True)
            self.assertEqual(reset_info["operation"], "room_reset")
            self.assertGreaterEqual(reset_info["retained_verified_lessons"], 1)

            heldout_snap = recovered.run_to_completion()
            self.assertTrue(heldout_snap["verified"])
            self.assertEqual(heldout_snap["budgets"]["attempts_used"], 1)  # Retained lesson solved in 1 attempt!

            arch_info = recovered.archive_run()
            self.assertTrue(Path(arch_info["archive_dir"]).exists())
            self.assertEqual(recovered.lifecycle_state, "archived")

    def test_thirty_day_clock_concurrent_two_python_adapters_and_cross_language_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = GuardianSupervisor(Path(tmp) / "guardian")
            rroot = Path(tmp) / "runs"

            # 1. 30 virtual days / 3s target experiment
            clk_rep = run_thirty_day_clock_experiment(guardian=sup, runs_root=rroot, seed=101)
            self.assertTrue(clk_rep["verified"])
            self.assertEqual(clk_rep["virtual_days_achieved"], 30.0)
            self.assertTrue(clk_rep["virtual_advancement_under_3s_target"])

            # 2. Two concurrent Python rooms with isolated workspaces, seeds, clocks, and grades
            sim = SimCore(runs_root=rroot, guardian=sup, max_active_rooms=2)
            two_py = sim.run_parallel_rooms([
                {"lesson": "python-repair", "seed": 301, "virtual_days": 1, "world_label": "World A"},
                {"lesson": "python-stub-text", "seed": 302, "virtual_days": 7, "world_label": "World B"},
            ])
            self.assertEqual(len(two_py["rooms"]), 2)
            self.assertTrue(all(r["verified"] for r in two_py["rooms"].values()))

            # 3. Cross-language transfer gated on independent testing in Rust and JS
            poly = run_cross_language_transfer_experiment(guardian=sup, runs_root=rroot, seed=404)
            self.assertTrue(poly["unverified_in_rust_before_rust_test"])
            self.assertTrue(poly["python_room"]["verified"])
            self.assertTrue(poly["rust_room"]["verified"])
            self.assertTrue(poly["javascript_room"]["verified"])
            self.assertGreaterEqual(len(poly["coordinator"]["cross_language_transfers"]), 2)


if __name__ == "__main__":
    unittest.main()

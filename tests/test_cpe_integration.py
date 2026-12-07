import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from backend.cpe.benchmark import CPEBenchmarkSuite
from backend.cpe.developmental import DevelopmentalEnvironment
from backend.cpe.engine import CPEConfig, CognitiveProcessingEngine
from backend.cpe.observability import CognitiveObservability

ROOT = Path(__file__).resolve().parents[1]


class TestCPEIntegration(unittest.TestCase):
    def test_sixteen_step_cycle_and_standalone_checkpoint(self):
        engine = CognitiveProcessingEngine(
            CPEConfig(neurons=128, populations=16, outgoing=12, max_outgoing=24),
            seed=77,
        )
        res = engine.process_task({"task_type": "logic", "expression": "(7 * 6) + 8"})
        self.assertEqual(res["answer"], 50)
        self.assertEqual(res["cycle_logs"][0]["steps"], list(engine.STEP_NAMES))

        # Teach vocabulary & learned op, checkpoint to disk, reload, and verify exact retention.
        engine.process_task("Define vibranium as shockproof metal.")
        engine.process_task({
            "task_type": "logic",
            "synthesize_operation": "quad_plus_1",
            "examples": [(1, 5), (2, 9), (3, 13)],
        })

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "standalone_cpe"
            meta = engine.save_checkpoint(ckpt)
            self.assertTrue(Path(meta["cpe_file"]).exists())
            self.assertTrue(Path(meta["fabric_file"]).exists())

            restored = CognitiveProcessingEngine.load_checkpoint(ckpt)
            q_vocab = restored.process_task({
                "text": "vibranium",
                "task_type": "reasoning",
                "query": {"subject": "vibranium", "relation": "is_a", "object": "metal"},
            })
            self.assertIs(q_vocab["answer"], True)
            q_op = restored.process_task({"task_type": "logic", "expression": "quad_plus_1(5)"})
            self.assertEqual(q_op["answer"], 21)
            self.assertEqual(q_op["provenance"], "learned")

    def test_developmental_gating_requires_measured_competence(self):
        full_eng = CognitiveProcessingEngine(
            CPEConfig(neurons=128, populations=16, outgoing=12, max_outgoing=24),
            seed=101,
        )
        env = DevelopmentalEnvironment(seed=2001, trials_per_stage=6)
        full_report = env.run_curriculum(full_eng, stop_on_failure=True)
        self.assertEqual(full_report["highest_stage_mastered"], 8)
        self.assertTrue(full_report["completed_all_stages"])

        frozen_eng = CognitiveProcessingEngine(
            CPEConfig(neurons=128, populations=16, outgoing=12, max_outgoing=24, learning_enabled=False),
            seed=101,
        )
        frozen_env = DevelopmentalEnvironment(seed=2001, trials_per_stage=6)
        frozen_report = frozen_env.run_curriculum(frozen_eng, stop_on_failure=True)
        self.assertLess(frozen_report["highest_stage_mastered"], 8)
        self.assertEqual(frozen_report["highest_stage_mastered"], 1)

    def test_observability_export_cli_status_and_deterministic_benchmark(self):
        engine = CognitiveProcessingEngine(
            CPEConfig(neurons=128, populations=16, outgoing=12, max_outgoing=24),
            seed=123,
        )
        out = engine.process_task("Define aetherium as luminous crystal.")
        self.assertEqual(out["status"], "completed")

        with tempfile.TemporaryDirectory() as tmp:
            html_file = Path(tmp) / "monitor.html"
            CognitiveObservability(engine).export_html(html_file)
            self.assertTrue(html_file.exists())
            self.assertIn("Subsystem Activation Levels", html_file.read_text(encoding="utf-8"))

        p_cli = subprocess.run(
            [sys.executable, "-m", "backend.main", "cpe", "status", "--seed", "123"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(p_cli.returncode, 0, p_cli.stderr)
        obs_data = json.loads(p_cli.stdout)
        self.assertIn("1_activation_levels", obs_data)

        b1 = CPEBenchmarkSuite(seed=303, trials_per_capability=4).evaluate_engine(
            CPEConfig(neurons=128, populations=16, outgoing=12, max_outgoing=24)
        )
        b2 = CPEBenchmarkSuite(seed=303, trials_per_capability=4).evaluate_engine(
            CPEConfig(neurons=128, populations=16, outgoing=12, max_outgoing=24)
        )
        self.assertEqual(b1["mean_accuracy"], b2["mean_accuracy"])
        self.assertEqual(b1["capabilities"], b2["capabilities"])


if __name__ == "__main__":
    unittest.main()

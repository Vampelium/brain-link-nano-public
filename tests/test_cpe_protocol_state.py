import unittest
import numpy as np

from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig
from backend.cpe.protocol import (
    SUBSYSTEM_IDS,
    CognitiveSignal,
    CognitiveSignalRouter,
    SignalType,
)
from backend.cpe.state import (
    CandidateSolution,
    ComputationalBudget,
    GlobalCognitiveState,
    GlobalWorkspace,
    GoalRecord,
)


class TestCPEProtocolAndState(unittest.TestCase):
    def test_signal_validation_and_expiration(self):
        sig = CognitiveSignal(
            signal_id="sig-1",
            source="comm",
            destination="language",
            classification=SignalType.OBSERVATION.value,
            activation_strength=0.75,
            confidence=0.9,
            priority=0.8,
            context_id="ctx-1",
            associated_concepts=["alpha", "beta"],
            payload={"text": "hello"},
            timestamp={"tick": 2, "cycle": 3, "created_at": 1.0},
            prediction_error=0.1,
            learning_value=0.4,
            provenance={"origin": "observed", "subsystem": "comm", "parent_signals": []},
            expiration={"max_cycles": 2, "expires_at_cycle": 5, "min_activation": 0.1},
        )
        self.assertFalse(sig.is_expired(5))
        self.assertTrue(sig.is_expired(6))

        roundtrip = CognitiveSignal.from_dict(sig.to_dict())
        self.assertEqual(roundtrip.signal_id, "sig-1")
        self.assertEqual(roundtrip.provenance["origin"], "observed")

        with self.assertRaises(ValueError):
            CognitiveSignal(
                signal_id="bad",
                source="comm",
                destination="language",
                classification="invalid_type",
            )
        with self.assertRaises(ValueError):
            CognitiveSignal(
                signal_id="nan",
                source="comm",
                destination="language",
                classification=SignalType.GOAL.value,
                activation_strength=float("nan"),
            )
        with self.assertRaises(ValueError):
            CognitiveSignal(
                signal_id="prov",
                source="comm",
                destination="language",
                classification=SignalType.GOAL.value,
                provenance={"origin": "hallucinated"},
            )

    def test_sparse_routing_and_pathway_reinforcement(self):
        router = CognitiveSignalRouter(seed=11, sparse_threshold=0.30)
        fabric = NeuralFabric(FabricConfig(neurons=128, populations=16, outgoing=8, max_outgoing=16), seed=11)

        # Low-activation non-critical signal should be suppressed by sparse threshold.
        weak_sig = router.create_signal(
            source="social",
            destination="logic",
            classification=SignalType.HYPOTHESIS,
            activation_strength=0.15,
            priority=0.2,
            tick=1,
            cycle=1,
        )
        delivered = router.route(weak_sig, current_cycle=1, fabric=fabric)
        self.assertEqual(delivered, [])
        self.assertEqual(router.metrics["suppressed"], 1)

        # Strong routed signal delivers, updates eligibility, and drives NeuralFabric population.
        strong_sig = router.create_signal(
            source="language",
            destination="reason",
            classification=SignalType.INTERPRETATION,
            activation_strength=0.90,
            priority=0.80,
            tick=1,
            cycle=1,
        )
        before_w = router.pathway_strength("language", "reason")
        delivered_strong = router.route(strong_sig, current_cycle=1, fabric=fabric)
        self.assertEqual(delivered_strong, ["reason"])
        self.assertGreater(float(fabric.activation.sum()), 0.0)

        res = router.reinforce_pathways(reward_signal=1.0, learning_rate=0.15)
        self.assertGreaterEqual(res["strengthened"], 1)
        self.assertGreater(router.pathway_strength("language", "reason"), before_w)
        # Row budget invariant holds across all subsystems.
        self.assertTrue(np.all(router.weights >= router.MIN_WEIGHT - 1e-9))
        self.assertTrue(np.all(router.weights <= router.MAX_WEIGHT + 1e-9))
        self.assertTrue(np.all(router.weights.sum(axis=1) <= router.ROW_BUDGET + 1e-6))

        saved = router.saved_state()
        restored = CognitiveSignalRouter(seed=99)
        restored.restore_state(saved)
        self.assertAlmostEqual(
            restored.pathway_strength("language", "reason"),
            router.pathway_strength("language", "reason"),
            places=6,
        )
        self.assertEqual(len(SUBSYSTEM_IDS), 14)

    def test_global_workspace_and_persistent_state(self):
        state = GlobalCognitiveState(working_memory_limit=4)
        for idx in range(6):
            state.push_working_memory(f"k{idx}", f"val-{idx}", activation=0.3 + 0.1 * idx, concepts=[f"c{idx}"])
        self.assertEqual(len(state.working_memory), 4)
        self.assertEqual(state.working_memory[0]["key"], "k5")

        state.activate_concept("Gravity", 0.8, "reason")
        self.assertIn("gravity", state.active_concepts)
        state.record_prediction_error("reward", -0.45, {"step": 1})
        state.add_unresolved_problem("p1", "missing_info", "Need mass value")

        router = CognitiveSignalRouter(seed=3)
        ws = GlobalWorkspace(capacity=3, ignition_threshold=0.30)
        s_low = router.create_signal(
            source="social", destination="*", classification=SignalType.HYPOTHESIS,
            activation_strength=0.1, priority=0.1, confidence=0.1,
        )
        s_high = router.create_signal(
            source="reason", destination="*", classification=SignalType.CANDIDATE_SOLUTION,
            activation_strength=0.9, priority=0.85, confidence=0.9,
        )
        ws.submit(s_low)
        ws.submit(s_high)
        ignited = ws.ignite(current_cycle=1)
        self.assertEqual(len(ignited), 1)
        self.assertEqual(ignited[0].source, "reason")

        state.active_goals.append(GoalRecord(goal_id="g1", description="solve x"))
        state.candidate_solutions.append(
            CandidateSolution(candidate_id="c1", proposer="logic", strategy="math", action_type="cognitive_answer", answer=42)
        )
        sig1 = state.state_signature()
        saved = state.saved_state()

        clone = GlobalCognitiveState(working_memory_limit=4)
        clone.restore_state(saved)
        self.assertEqual(clone.state_signature(), sig1)
        self.assertEqual(len(clone.unresolved_problems), 1)

        budget = ComputationalBudget(max_cycles=2, max_signals=10, max_simulations=1)
        budget.reset_for_task()
        self.assertEqual(budget.can_run_cycle()[0], True)
        budget.cycles_used = 2
        self.assertEqual(budget.can_run_cycle(), (False, "cycle_budget_exhausted"))


if __name__ == "__main__":
    unittest.main()

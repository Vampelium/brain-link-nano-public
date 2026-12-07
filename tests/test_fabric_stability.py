import unittest
from scripts.fabric_benchmark import run
from scripts.fabric_demo import chain_experiment


class StabilityTests(unittest.TestCase):
    def test_mixed_input_long_run(self):
        result = run(ticks=5000, neurons=64, seed=1234)
        self.assertEqual(result['ticks'], 5000)
        self.assertTrue(result['invariants_passed'])
        self.assertLessEqual(result['synapses'], result['max_synapses'])
        self.assertLess(result['max_average_activity'], .9)

    def test_chain_has_learned_recruitment_and_ablation_control(self):
        results = [chain_experiment(seed, trials=300) for seed in range(1, 6)]
        self.assertGreater(sum(r['trained_b'] - r['untrained_b'] for r in results), .01)
        self.assertGreater(sum(r['trained_c'] - r['untrained_c'] for r in results), .001)
        self.assertGreater(sum(r['trained_c'] - r['ablated_c'] for r in results), .001)


if __name__ == '__main__': unittest.main()

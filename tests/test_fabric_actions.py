import unittest
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig


class ActionTests(unittest.TestCase):
    def make(self, seed=1):
        f = NeuralFabric(FabricConfig(neurons=64, populations=8, outgoing=4, max_outgoing=16,
                                     noise=0, exploration=.2), seed=seed)
        f.bind_actions(['approach', 'avoid'])
        return f

    def test_competition_and_legal_subsets(self):
        f = self.make()
        self.assertIsNone(f.choose_action([]))
        with self.assertRaises(ValueError): f.choose_action(['unknown'])
        self.assertEqual(f.choose_action(['avoid'], exploration=0), 'avoid')
        self.assertEqual(f.choose_action(['approach'], exploration=0), 'approach')
        with self.assertRaises(ValueError): f.reward(float('nan'))

    def test_reward_changes_actual_pathways(self):
        f = self.make()
        signal = np.zeros(64); signal[2] = .8
        f.step(signal)
        before = f.synapses.weight.copy()
        for _ in range(40):
            f.step(signal)
            f.choose_action(['approach'], exploration=0)
            f.reward(1)
        self.assertFalse(np.array_equal(before, f.synapses.weight))
        f.step(signal)
        self.assertEqual(f.choose_action(['approach', 'avoid'], exploration=0), 'approach')

    def test_multi_seed_learning_and_reversal(self):
        from scripts.fabric_demo import action_experiment
        reports = [action_experiment(seed, trials=2000) for seed in range(1, 6)]
        self.assertGreaterEqual(np.mean([r['trained_accuracy'] for r in reports]), .8)
        self.assertGreaterEqual(np.mean([r['reversed_accuracy'] for r in reports]), .8)
        self.assertGreaterEqual(np.mean([r['trained_accuracy'] - r['frozen_accuracy'] for r in reports]), .2)

    def test_negative_reward_does_not_reflect_weights(self):
        f = self.make()
        signal = np.zeros(64); signal[2] = .8
        for _ in range(100):
            f.step(signal)
            f.choose_action(['approach'], exploration=0)
            f.reward(-1)
        selected = np.isin(f.synapses.target, f.action_bindings['approach']) & (f.synapses.source == 2)
        self.assertTrue(selected.any())
        self.assertLessEqual(f.synapses.weight[selected].max(), .002)


if __name__ == '__main__': unittest.main()

import unittest
import numpy as np
from test_fabric_dynamics import tiny
from backend.brain.populations import NeuronType
from backend.brain.populations import FabricConfig
from backend.brain.fabric import NeuralFabric


class PlasticityTests(unittest.TestCase):
    def test_paired_and_competing_pathways(self):
        f = tiny(); f.synapses.add(0, 5, .2); f.synapses.add(0, 6, .2)
        f.activation[[0, 5]] = .8
        for _ in range(100): f.learn()
        self.assertGreater(f.synapses.weight[0], .2)
        self.assertLess(f.synapses.weight[1], .2)

    def test_weight_budget_and_inhibitory_polarity(self):
        f = tiny(); f.types[1] = NeuronType.INHIBITORY
        f.synapses.add(1, 5, -.8)
        for target in range(2, 10): f.synapses.add(0, target, .8)
        f.activation[:] = .9
        for _ in range(10000): f.learn()
        self.assertLessEqual(abs(f.synapses.weight).max(), f.config.max_weight)
        self.assertLess(f.synapses.weight[0], 0)
        totals = np.bincount(f.synapses.source, weights=abs(f.synapses.weight), minlength=16)
        self.assertLessEqual(totals.max(), f.config.weight_budget + 1e-10)

    def test_homeostasis_and_atomic_reward_error(self):
        f = tiny(); f.threshold[:] = .1
        f.recent_activity[:8] = .9
        f.homeostasis()
        self.assertGreater(f.threshold[0], .1)
        self.assertLess(f.threshold[12], .1)
        with self.assertRaises(ValueError): f.learn(float('nan'))

    def test_normalization_reserves_minimum_weight(self):
        f = NeuralFabric(FabricConfig(neurons=16, populations=4, outgoing=0, max_outgoing=8,
                                     weight_budget=.001), seed=1)
        f.types[:] = NeuronType.EXCITATORY
        f.synapses.add(0, 1, f.config.min_weight)
        for target in range(2, 9): f.synapses.add(0, target, .8)
        f.learn()
        self.assertGreaterEqual(abs(f.synapses.weight).min(), f.config.min_weight)
        self.assertLessEqual(abs(f.synapses.weight).sum(), f.config.weight_budget+1e-12)


if __name__ == '__main__': unittest.main()

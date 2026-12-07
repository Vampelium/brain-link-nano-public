import unittest
import numpy as np
from test_fabric_dynamics import tiny


class StructureTests(unittest.TestCase):
    def test_growth_pruning_and_grace(self):
        f = tiny()
        f.activation[[0, 5, 6]] = .8
        f.recent_activity[:] = f.activation
        for _ in range(f.config.growth_min_samples-1): f.adapt_structure()
        result = f.adapt_structure()
        self.assertGreater(result['created'], 0)
        before = len(f.synapses)
        f.synapses.weight[:] = f.config.min_weight
        f.synapses.usage[:] = 0
        f.activation[:] = 0; f.recent_activity[:] = 0
        self.assertEqual(f.adapt_structure()['pruned'], 0)
        self.assertEqual(len(f.synapses), before)
        f.synapses.age[:] = f.config.prune_age + 1
        self.assertEqual(f.adapt_structure()['pruned'], before)
        self.assertEqual(len(f.synapses), 0)

    def test_capacity_and_array_alignment(self):
        f = tiny(); f.activation[:] = .8; f.recent_activity[:] = .8
        for _ in range(100): f.adapt_structure()
        self.assertLessEqual(np.bincount(f.synapses.source, minlength=16).max(), f.config.max_outgoing)
        self.assertLessEqual(len(f.synapses), 16 * f.config.max_outgoing)
        self.assertEqual(len(f.action_eligibility), len(f.synapses))
        f.check_invariants()


if __name__ == '__main__': unittest.main()

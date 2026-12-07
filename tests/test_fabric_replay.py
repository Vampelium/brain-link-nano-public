import unittest
import numpy as np
from test_fabric_dynamics import tiny


class ReplayTests(unittest.TestCase):
    def test_neural_replay_strengthens_trace(self):
        f, control = tiny(), tiny()
        for brain in (f, control):
            brain.synapses.add(0, 5, .05)
        pattern = np.zeros(16); pattern[[0, 5]] = .8
        f.remember(pattern, .8)
        result = f.sleep(20)
        self.assertGreater(result['replayed'], 0)
        self.assertGreater(f.synapses.weight[0], control.synapses.weight[0])
        self.assertEqual(len(f.reward_history), 0)
        self.assertIsNone(f.last_action)

    def test_empty_replay_and_bounds(self):
        f = tiny()
        self.assertEqual(f.sleep(20)['replayed'], 0)
        f.check_invariants()
        with self.assertRaises(ValueError): f.sleep(-1)


if __name__ == '__main__': unittest.main()

import unittest
import numpy as np
from test_fabric_dynamics import tiny


class PredictionTests(unittest.TestCase):
    def test_learned_transition_and_reward_prediction(self):
        f = tiny(); f.synapses.add(0, 5, .2)
        first = np.zeros(16); first[0] = .8
        second = np.zeros(16); second[5] = .8
        f.step(first, learn=False)
        before = f.observe_outcome(second, .7)['sensory_error']
        for _ in range(100):
            f.step(first, learn=False)
            f.observe_outcome(second, .7)
        f.step(first, learn=False)
        estimate = f.predict()
        self.assertGreater(estimate['sensory'][5], .6)
        self.assertAlmostEqual(estimate['reward'], .7, delta=.1)
        after = f.observe_outcome(second, .7)['sensory_error']
        self.assertLess(after, before * .25)


if __name__ == '__main__': unittest.main()

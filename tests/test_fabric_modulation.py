import unittest
import numpy as np
from test_fabric_dynamics import tiny


class ModulationTests(unittest.TestCase):
    def test_channels_affect_learning_and_dynamics(self):
        a, b = tiny(), tiny()
        for f in (a, b):
            f.synapses.add(0, 5, .2)
            f.activation[[0, 5]] = .8
        a.set_modulators(reward=1, novelty=1)
        b.set_modulators(reward=-1, fatigue=1)
        a.learn(); b.learn()
        self.assertGreater(a.synapses.weight[0], b.synapses.weight[0])
        a.propagate(); b.propagate()
        self.assertGreater(a.activation[5], b.activation[5])

    def test_state_validation_is_atomic(self):
        f = tiny(); before = f.neuromodulators.copy()
        with self.assertRaises(ValueError): f.set_modulators(novelty=.9, stress=float('nan'))
        self.assertEqual(f.neuromodulators, before)
        with self.assertRaises(ValueError): f.set_modulators(unknown=1)
        f.update_internal_state({'energy': .3, 'social_drive': .8, 'danger': .7, 'curiosity': .9})
        self.assertEqual(f.internal_state['social_drive'], .8)
        self.assertAlmostEqual(f.neuromodulators['fatigue'], .7)
        self.assertAlmostEqual(f.neuromodulators['stress'], .7)

    def test_confidence_modulates_exploration(self):
        a, b = tiny(), tiny()
        for brain in (a, b):
            brain.bind_actions(['left', 'right'])
            brain.activation[brain.action_bindings['left']] = 1
            brain.config.exploration = 1
        a.set_modulators(confidence=0); b.set_modulators(confidence=1)
        low = sum(a.choose_action(['left', 'right']) == 'left' for _ in range(1000))
        high = sum(b.choose_action(['left', 'right']) == 'left' for _ in range(1000))
        self.assertGreater(high, low + 50)


if __name__ == '__main__': unittest.main()

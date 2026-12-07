import unittest
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig, NeuronType
from backend.encoding.sensory import SensoryEncoder


def tiny():
    f = NeuralFabric(FabricConfig(neurons=16, populations=4, outgoing=0, max_outgoing=8,
                                 noise=0, threshold=0, competition=0, cycles=1), seed=3)
    f.types[:] = NeuronType.EXCITATORY
    return f


class DynamicsTests(unittest.TestCase):
    def test_propagation_and_inhibition(self):
        f = tiny()
        f.synapses.add(0, 5, .5)
        f.activation[0] = 1
        f.propagate()
        self.assertGreater(f.activation[5], 0)
        f.types[0] = NeuronType.INHIBITORY
        f.synapses.weight[0] = -.5
        f.activation[:] = 0
        f.activation[[0, 5]] = 1
        f.propagate()
        self.assertLess(f.activation[5], f.config.leak)

    def test_recurrence_persistence_and_decay(self):
        f = tiny()
        f.synapses.add(0, 5, .3)
        f.synapses.add(5, 0, .3)
        signal = np.zeros(16); signal[0] = .8
        f.step(signal, learn=False)
        f.step(learn=False)
        self.assertGreater(f.activation[5], 0)
        for _ in range(100):
            f.step(learn=False)
        self.assertLess(f.activation.max(), .01)

    def test_delay_and_refractory(self):
        f = tiny()
        f.synapses.add(0, 5, .5, delay=2)
        f.activation[0] = 1
        f.propagate(); self.assertEqual(f.activation[5], 0)
        f.propagate(); self.assertEqual(f.activation[5], 0)
        f.propagate(); self.assertGreater(f.activation[5], 0)
        f.refractory[5] = 2
        f.propagate(); self.assertEqual(f.activation[5], 0)
        f.propagate(); self.assertEqual(f.refractory[5], 0)

    def test_bad_signal_is_atomic(self):
        f = tiny()
        for signal in (np.zeros(2), np.full(16, np.nan)):
            before = f.activation.copy()
            with self.assertRaises(ValueError):
                f.step(signal)
            np.testing.assert_array_equal(before, f.activation)
            self.assertEqual(f.age, 0)

    def test_encoding_excludes_hidden_outcomes_and_labels_do_not_dispatch(self):
        f = tiny(); g = tiny()
        encoder = SensoryEncoder(16, np.arange(8), seed=3)
        obs = {'properties': {'color': 'red'}, 'reward': 1, 'outcome': 'helpful'}
        np.testing.assert_array_equal(encoder.encode(obs), encoder.encode({'properties': {'color': 'red'}}))
        f.populations[0].label = 'memory'
        signal = encoder.encode(obs)
        f.step(signal); g.step(signal)
        np.testing.assert_array_equal(f.activation, g.activation)


if __name__ == '__main__':
    unittest.main()

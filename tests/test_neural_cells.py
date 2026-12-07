import unittest
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig


class CellTests(unittest.TestCase):
    def test_shared_cell_view(self):
        f = NeuralFabric(FabricConfig(neurons=16, populations=4, outgoing=2, max_outgoing=8), seed=1)
        f.membrane[3] = .4
        n = f.neurons[3]
        self.assertEqual(n.membrane_state, .4)
        self.assertEqual(n.cell_type, n.neuron_type)
        np.testing.assert_array_equal(n.incoming_synapses, np.flatnonzero(f.synapses.target == 3))
        np.testing.assert_array_equal(n.outgoing_synapses, n.outgoing_connections)
        self.assertEqual(n.plasticity_rate, 1.)
        self.assertEqual(n.homeostatic_target, f.config.target_activity)
        self.assertEqual(n.firing_history, [])

    def test_validated_cell_config(self):
        self.assertEqual(FabricConfig(cell_model='spiking').cell_model, 'spiking')
        for values in ({'cell_model':'memory'}, {'history_cycles':0}, {'refractory_period':-1},
                       {'stdp_rate':float('nan')}, {'stdp_enabled':1}, {'timing_decay':1.1}):
            with self.subTest(values=values), self.assertRaises(ValueError): FabricConfig(**values)

    def test_history_bounds_and_rate_defaults(self):
        f = NeuralFabric(FabricConfig(neurons=16, populations=4, outgoing=2, max_outgoing=8,
                                     history_cycles=4), seed=1)
        self.assertEqual(f.config.cell_model, 'rate')
        self.assertEqual(f.firing_history.shape, (4,16))
        self.assertTrue((f.last_fired == -1).all())
        for _ in range(8): f.step(np.zeros(16))
        self.assertFalse(f.firing_history.any())
        f.check_invariants()


if __name__ == '__main__': unittest.main()

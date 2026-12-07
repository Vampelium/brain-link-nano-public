import unittest
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig, NeuronType


class GraphTests(unittest.TestCase):
    def test_seeded_sparse_graph(self):
        f = NeuralFabric(seed=4)
        g = NeuralFabric(seed=4)
        self.assertEqual(len(f.activation), 1024)
        self.assertEqual(len(f.populations), 16)
        np.testing.assert_array_equal(f.synapses.source, g.synapses.source)
        np.testing.assert_array_equal(f.synapses.weight, g.synapses.weight)
        pairs = np.stack([f.synapses.source, f.synapses.target], axis=1)
        self.assertEqual(len(np.unique(pairs, axis=0)), len(pairs))
        self.assertLess(len(pairs), 1024 * 1023)
        self.assertLessEqual(np.bincount(f.synapses.source).max(), 24)
        self.assertFalse(np.array_equal(f.synapses.target, NeuralFabric(seed=5).synapses.target))

    def test_population_views_share_state(self):
        f = NeuralFabric(FabricConfig(neurons=32, populations=4, outgoing=4, max_outgoing=8), seed=1)
        f.activation[0] = .7
        self.assertEqual(f.neurons[0].activation, .7)
        self.assertEqual(f.neurons[0].population_id, 0)
        self.assertIn(f.neurons[0].neuron_type, list(NeuronType))
        self.assertAlmostEqual(f.populations[0].activity_vector[0], .7)
        self.assertEqual(len(f.neurons[0].outgoing_connections), 4)

    def test_population_projections_connected(self):
        f = NeuralFabric(seed=12)
        reachable = {0}
        pairs = set(zip(f.population_ids[f.synapses.source], f.population_ids[f.synapses.target]))
        for _ in f.populations:
            reachable |= {int(t) for s, t in pairs if s in reachable}
        self.assertEqual(len(reachable), len(f.populations))

    def test_caps_and_invalid_config(self):
        for args in ({'neurons': 0}, {'populations': 2048}, {'outgoing': 1024},
                     {'learning_rate': float('nan')}, {'leak': 1.1}, {'max_outgoing': 1}):
            with self.assertRaises(ValueError):
                FabricConfig(**args)

    def test_initial_weights_obey_custom_limits(self):
        f = NeuralFabric(FabricConfig(neurons=32, populations=4, outgoing=4, max_outgoing=8,
                                     max_weight=.01, weight_budget=.01), seed=1)
        self.assertLessEqual(abs(f.synapses.weight).max(), .01)
        self.assertLessEqual(np.bincount(f.synapses.source, weights=abs(f.synapses.weight)).max(), .01 + 1e-12)
        f.check_invariants()

    def test_full_local_preference_retains_population_ring(self):
        f = NeuralFabric(FabricConfig(neurons=16, populations=4, outgoing=2, max_outgoing=8,
                                     local_fraction=1), seed=1)
        routes = set(zip(f.population_ids[f.synapses.source], f.population_ids[f.synapses.target]))
        self.assertTrue(all((i, (i+1)%4) in routes for i in range(4)))


if __name__ == '__main__':
    unittest.main()

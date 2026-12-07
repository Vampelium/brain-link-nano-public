import unittest
import numpy as np
from test_fabric_dynamics import tiny


class DiagnosticsTests(unittest.TestCase):
    def test_metrics_and_bounded_graph(self):
        f = tiny(); f.synapses.add(0, 5, .2)
        f.activation[:4] = .8
        metrics = f.diagnostics()
        self.assertAlmostEqual(metrics['average_activity'], .2)
        self.assertAlmostEqual(metrics['sparsity'], 1 - 1/(16*15))
        self.assertLessEqual(len(f.graph_view(1)['edges']), 1)
        self.assertEqual(f.graph_view(0)['edges'], [])

    def test_category_evidence_and_development_does_not_dispatch(self):
        f = tiny()
        for _ in range(30):
            f.activation[:] = 0; f.activation[:4] = .8
            f.record_category('navigation')
            f.activation[:] = 0; f.activation[8:12] = .8
            f.record_category('other')
        reports = f.specialization()
        self.assertTrue(any(r['population'] == 0 and r['category'] == 'navigation' for r in reports))
        self.assertFalse(any('hippocampus' in str(r).lower() for r in reports))
        self.assertAlmostEqual(f.diagnostics()['category_mutual_information'][0], 1.)
        g = tiny(); f.activation[:] = 0
        f.development['stage'] = 6
        signal = np.zeros(16); signal[0] = .8
        f.step(signal, learn=False); g.step(signal, learn=False)
        np.testing.assert_array_equal(f.activation, g.activation)

    def test_stability_alerts(self):
        f = tiny(); f.recent_activity[:] = 0
        f.age = 1000
        self.assertIn('activity_collapse', f.diagnostics()['alerts'])
        f.recent_activity[:] = 1
        self.assertIn('runaway_activation', f.diagnostics()['alerts'])

    def test_development_requires_recorded_measured_evidence(self):
        f = tiny()
        f.record_development_evidence('sensory_association', .9, 20)
        self.assertEqual(f.development['stage'], 1)
        with self.assertRaises(ValueError): f.record_development_evidence('skills', float('nan'), 100)
        with self.assertRaises(ValueError): f.record_development_evidence('unknown', 1, 100)


if __name__ == '__main__': unittest.main()

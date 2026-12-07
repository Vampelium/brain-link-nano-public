import unittest
import numpy as np
from test_cell_dynamics import spike


class CellStabilityTests(unittest.TestCase):
    def test_quiet_homeostasis_does_not_create_zero_threshold_spikes(self):
        f=spike(threshold=.0001,homeostasis_rate=1)
        f.homeostasis(); f.step(learn=False)
        self.assertEqual(float(f.activation.sum()),0)
        self.assertGreater(float(f.threshold.min()),0)

    def test_driven_collapse_and_domination(self):
        f=spike(); f.age=1000
        self.assertNotIn('activity_collapse',f.diagnostics()['alerts'])
        f.drive_history[:]=True
        self.assertIn('activity_collapse',f.diagnostics()['alerts'])
        f.activity_history.extend([[1.,0.,0.,0.]]*30)
        self.assertIn('population_domination',f.diagnostics()['alerts'])

    def test_fast_cell_stability_and_development_preset(self):
        from scripts.cell_benchmark import run,benchmark_config
        c=benchmark_config(5000,'development')
        self.assertEqual((c.neurons,c.populations,c.outgoing,c.cycles),(5000,32,32,8))
        self.assertEqual(c.cell_model,'spiking'); self.assertEqual(c.propagation_mode,'sparse')
        report=run(cycles=5000,neurons=64,seed=1234)
        self.assertEqual(report['actual_neural_cycles'],5000)
        self.assertTrue(report['invariants_passed'])
        self.assertLessEqual(report['synapses'],report['max_synapses'])
        self.assertLess(report['max_average_activity'],.9)


if __name__=='__main__': unittest.main()

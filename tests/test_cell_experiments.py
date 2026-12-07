import unittest
import numpy as np


class CellExperimentTests(unittest.TestCase):
    def test_propagation_experiment(self):
        from scripts.cell_demo import propagation_experiment
        r=propagation_experiment()
        self.assertEqual(r['first_firing_cycles'],[1,2,3])
        self.assertEqual(r['weakened_c_firings'],0)

    def test_selector_names_and_frozen_reward_control(self):
        from scripts.cell_demo import action_brain,action_experiment
        f=action_brain(1,['approach','avoid']); g=action_brain(1,['left','right'])
        x=np.zeros(128); x[[1,4,8,12]]=.8
        f.step(x); g.step(x)
        np.testing.assert_array_equal(f.activation,g.activation)
        a=f.choose_action(['approach','avoid'],exploration=0)
        b=g.choose_action(['left','right'],exploration=0)
        self.assertEqual(['approach','avoid'].index(a),['left','right'].index(b))
        r=action_experiment(1,80)
        self.assertTrue(r['frozen_weights_unchanged'])
        self.assertEqual(r['direct_sensory_output_edges'],0)

    def test_sequence_controls_and_order_measurement(self):
        from scripts.cell_demo import sequence_experiment
        r=sequence_experiment(1,20)
        self.assertFalse(r['lookup_assisted'])
        for k in ('untrained','trained','shuffled','reversed','ablated'):
            self.assertEqual(len(r[k]['b_curve']),13)
            self.assertIn('ordered',r[k])

    def test_partial_association_lookup_off(self):
        from scripts.cell_demo import association_experiment
        r=association_experiment(1,80)
        self.assertFalse(r['lookup_assisted'])
        self.assertGreater(r['missing_cells'],0)
        self.assertGreaterEqual(r['trained_missing_recruitment'],r['ablated_missing_recruitment'])


if __name__=='__main__': unittest.main()

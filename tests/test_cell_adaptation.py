import unittest
import numpy as np
from test_cell_dynamics import spike


class CellAdaptationTests(unittest.TestCase):
    def test_growth_requires_repeated_evidence(self):
        f=spike(growth_min_samples=3,growth_candidates=32)
        f.activation[[0,3]]=.8; f.recent_activity[:]=f.activation
        self.assertEqual(f.adapt_structure()['created'],0)
        self.assertEqual(f.adapt_structure()['created'],0)
        self.assertGreater(f.adapt_structure()['created'],0)
        self.assertTrue(all(r['samples']>=3 for r in f.connection_candidates.values()))

    def test_capacity_replaces_only_inferior_old_edge(self):
        f=spike(max_outgoing=2,growth_min_samples=1,growth_candidates=32,prune_age=2)
        f.synapses.add(0,1,.004,protected=True); f.synapses.add(0,2,.003)
        f.synapses.age[:]=10
        f.activation[[0,3]]=.8; f.recent_activity[:]=f.activation
        result=f.adapt_structure()
        self.assertGreater(result['replaced'],0)
        self.assertTrue(np.any((f.synapses.source==0)&(f.synapses.target==1)))
        self.assertTrue(np.any((f.synapses.source==0)&(f.synapses.target==3)))
        self.assertFalse(np.any((f.synapses.source==0)&(f.synapses.target==2)))
        f.check_invariants()

    def test_backbone_survives_pruning(self):
        f=spike(outgoing=1,prune_age=0)
        f.synapses.weight[:]=f.config.min_weight; f.synapses.age[:]=2
        self.assertEqual(f.adapt_structure()['pruned'],0)
        self.assertEqual(len(f.synapses),16)

    def test_energy_and_candidate_bounds(self):
        f=spike(growth_min_samples=1,growth_candidates=4,trace_limit=4)
        f.internal_state['energy']=0
        f.activation[:]=.8; f.recent_activity[:]=.8
        for _ in range(30): self.assertEqual(f.adapt_structure()['created'],0)
        self.assertLessEqual(len(f.connection_candidates),16)
        self.assertEqual(len(f.synapses),0)

    def test_balance_bounds(self):
        f=spike(adaptive_inhibition=True)
        f.types[0]=1; f.synapses.add(0,2,-1.)
        x=np.zeros(16); x[0]=.2
        for _ in range(50): f.step(x,learn=False)
        self.assertGreaterEqual(f.inhibitory_gain,.25)
        self.assertLessEqual(f.inhibitory_gain,4.)
        self.assertGreater(f.delivered_inhibition,0)


if __name__=='__main__': unittest.main()

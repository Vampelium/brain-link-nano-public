import copy
import unittest
import numpy as np
from test_cell_dynamics import spike


class SparseTests(unittest.TestCase):
    def test_sparse_matches_reference(self):
        f=spike(neurons=64,populations=8,outgoing=4,max_outgoing=12,propagation_mode='reference',noise=.001)
        f.types[1]=1; f.types[2]=2
        f.synapses.weight[:]=np.where(f.types[f.synapses.source]==1,-abs(f.synapses.weight),abs(f.synapses.weight))
        f.synapses.delay[:]=np.arange(len(f.synapses))%4
        g=copy.deepcopy(f); g.config.propagation_mode='sparse'
        rng=np.random.default_rng(99)
        for _ in range(200):
            x=np.zeros(64); x[rng.choice(64,3,replace=False)]=.2
            f.step(x,learn=False); g.step(x,learn=False)
        for name in f.ARRAY_NAMES: np.testing.assert_allclose(getattr(f,name),getattr(g,name),atol=1e-12,rtol=0)
        np.testing.assert_allclose(f.synapses.eligibility,g.synapses.eligibility,atol=1e-12,rtol=0)

    def test_index_invalidation_and_inactive_trace_decay(self):
        f=spike(propagation_mode='sparse')
        s=f.synapses; s.add(0,1,.4)
        self.assertEqual(s.outgoing_edges([0]).tolist(),[0])
        s.add(0,2,.4)
        self.assertEqual(s.outgoing_edges([0]).tolist(),[0,1])
        self.assertEqual(s.incoming_edges([2]).tolist(),[1])
        s.retain(np.array([False,True])); self.assertEqual(s.incoming_edges([2]).tolist(),[0])
        s.eligibility[:]=1
        for _ in range(10): f.step(learn=False)
        self.assertAlmostEqual(s.eligibility[0],.9**10)

    def test_delay_without_current_firing_and_sparse_work(self):
        f=spike(neurons=64,populations=8,outgoing=4,max_outgoing=12,propagation_mode='sparse')
        f.synapses.delay[:]=2
        x=np.zeros(64); x[0]=.2; f.step(x,learn=False)
        f.step(learn=False); f.step(learn=False); f.step(learn=False)
        self.assertGreater(f.propagation_metrics['active_edges'],0)
        self.assertLess(f.propagation_metrics['visited_edges'],len(f.synapses))


if __name__=='__main__': unittest.main()

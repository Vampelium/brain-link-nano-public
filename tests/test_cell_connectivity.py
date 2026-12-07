import copy
import unittest
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig


class ConnectivityTests(unittest.TestCase):
    def test_invalid_batch_preserves_every_column_and_revision(self):
        f=NeuralFabric(FabricConfig(neurons=16,populations=4,outgoing=0,max_outgoing=3),seed=2)
        s=f.synapses
        invalid=[{'created_cycle':2**64},{'usage':float('nan')},{'age':-1},
                 {'last_used_cycle':2**64},{'eligibility':-1},{'timing_credit':2}]
        for extra in invalid:
            arrays={n:getattr(s,n).copy() for n in s.ARRAY_NAMES}; revision=s.revision
            with self.assertRaises(ValueError):
                s.append_batch([dict(source=0,target=1,weight=.1,**extra)])
            self.assertEqual(revision,s.revision)
            for n,v in arrays.items(): np.testing.assert_array_equal(v,getattr(s,n))

    def test_creation_normalizes_source_resource_budget(self):
        f=NeuralFabric(FabricConfig(neurons=16,populations=4,outgoing=0,max_outgoing=3,weight_budget=.2),seed=2)
        f.types[:]=0
        self.assertTrue(f.synapses.add(0,1,.5))
        self.assertTrue(f.synapses.add(0,2,.5))
        self.assertLessEqual(float(abs(f.synapses.weight).sum()),.2+1e-12)
        self.assertGreaterEqual(float(abs(f.synapses.weight).min()),f.config.min_weight)
        f.check_invariants()

    def test_cell_backbone(self):
        f = NeuralFabric(FabricConfig(neurons=32, populations=4, outgoing=1, max_outgoing=8), seed=2)
        s = f.synapses
        reached = {0}
        for _ in range(32): reached |= {int(t) for a,t in zip(s.source,s.target) if int(a) in reached}
        self.assertEqual(len(reached),32)
        self.assertEqual(int(s.protected.sum()),32)

    def test_directional_fan_in_out_and_metadata(self):
        f = NeuralFabric(FabricConfig(neurons=16, populations=4, outgoing=0, max_outgoing=3,
                                     max_incoming=2, max_synapses=4), seed=2)
        s = f.synapses
        f.cycle_age=17
        self.assertTrue(s.add(0,2,.2,created_cycle=17))
        self.assertTrue(s.add(1,2,.3))
        self.assertFalse(s.add(3,2,.2))
        self.assertFalse(np.any((s.source==2)&(s.target==0)))
        self.assertEqual(s.created_cycle[0],17)
        self.assertEqual(s.last_used_cycle[0],-1)
        old = s.revision
        s.retain(np.array([True,False]))
        self.assertGreater(s.revision,old)
        self.assertEqual(s.created_cycle.tolist(),[17])
        f.check_invariants()

    def test_custom_limits_and_atomic_binding(self):
        f = NeuralFabric(FabricConfig(neurons=16,populations=4,outgoing=1,max_outgoing=8,
                                     max_incoming=1,max_synapses=16),seed=2)
        before = copy.deepcopy(f.metadata())
        arrays = {n:getattr(f.synapses,n).copy() for n in f.synapses.ARRAY_NAMES}
        with self.assertRaises(ValueError): f.bind_actions(['a','b'])
        self.assertEqual(before,f.metadata())
        for n,v in arrays.items(): np.testing.assert_array_equal(v,getattr(f.synapses,n))
        self.assertEqual(np.bincount(f.synapses.target,minlength=16).max(),1)

    def test_hidden_output_routing(self):
        f = NeuralFabric(FabricConfig(neurons=32,populations=4,outgoing=0,max_outgoing=8),seed=2)
        f.types[:] = 0
        f.bind_actions(['a','b'],source_indices=np.arange(8,24))
        self.assertTrue(np.all((f.synapses.source>=8)&(f.synapses.source<24)))
        f.check_invariants()


if __name__=='__main__': unittest.main()

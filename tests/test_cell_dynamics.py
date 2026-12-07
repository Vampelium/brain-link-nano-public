import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig
from backend.persistence.checkpoints import save_checkpoint,load_checkpoint


def spike(**kwargs):
    config=dict(neurons=16,populations=4,outgoing=0,max_outgoing=8,cell_model='spiking',
                threshold=.05,noise=0,competition=0,cycles=1,homeostasis_interval=1000,structural_interval=1000)
    config.update(kwargs)
    f=NeuralFabric(FabricConfig(**config),seed=3); f.types[:]=0
    f.synapses.weight[:]=np.abs(f.synapses.weight)
    return f


class CellDynamicsTests(unittest.TestCase):
    def test_subthreshold_accumulation(self):
        f=spike(leak=.9); x=np.zeros(16); x[0]=.025
        f.step(x,learn=False); self.assertEqual(f.activation[0],0); self.assertAlmostEqual(f.membrane[0],.025)
        f.step(x,learn=False); self.assertEqual(f.activation[0],0)
        f.step(x,learn=False); self.assertEqual(f.activation[0],1); self.assertEqual(f.membrane[0],0)

    def test_temporal_chain_and_weakening(self):
        for weight,expected in ((1.,1.),(.01,0.)):
            f=spike(); f.synapses.add(0,1,1.); f.synapses.add(1,2,weight)
            x=np.zeros(16); x[0]=.2
            f.step(x,learn=False); np.testing.assert_array_equal(f.activation[:3],[1,0,0])
            f.step(learn=False); np.testing.assert_array_equal(f.activation[:3],[0,1,0])
            f.step(learn=False); self.assertEqual(f.activation[2],expected)
            self.assertEqual(f.neurons[1].firing_history,[2])

    def test_reset_refractory_and_delayed_pulse(self):
        f=spike(); x=np.zeros(16); x[0]=.2
        f.synapses.add(0,1,1.,delay=2)
        f.step(x,learn=False); self.assertEqual(f.refractory[0],2)
        f.step(x,learn=False); self.assertEqual(f.activation[0],0)
        f.step(x,learn=False); self.assertEqual(f.activation[0],0)
        f.step(learn=False); self.assertEqual(f.activation[1],1)
        g=spike();
        for _ in range(4): g.step(x,learn=False)
        self.assertEqual(g.neurons[0].firing_history,[1,4])

    def test_signed_fanin(self):
        def run(inhibition):
            f=spike(); f.synapses.add(0,3,.4); f.synapses.add(1,3,.4)
            if inhibition: f.types[2]=1; f.synapses.add(2,3,-.8)
            x=np.zeros(16); x[:3]=.2
            f.step(x,learn=False); f.step(learn=False)
            return f.activation[3]
        self.assertEqual(run(False),1)
        self.assertEqual(run(True),0)

    def test_recurrent_persistence_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=spike(refractory_period=0)
            for a,b in ((0,1),(1,2),(2,0)): f.synapses.add(a,b,1.)
            f.action_eligibility=np.zeros(len(f.synapses))
            x=np.zeros(16); x[0]=.2; f.step(x,learn=False)
            for _ in range(5): f.step(learn=False)
            self.assertEqual(f.activation.sum(),1)
            p=Path(tmp)/'spikes.npz'; save_checkpoint(f,p,f.age); g=load_checkpoint(p)
            for _ in range(5): f.step(learn=False); g.step(learn=False)
            for n in f.ARRAY_NAMES: np.testing.assert_array_equal(getattr(f,n),getattr(g,n))

    def test_invalid_drive_is_atomic_and_sleep_restores(self):
        f=spike(); x=np.zeros(16); x[0]=.2; f.step(x)
        before={n:getattr(f,n).copy() for n in f.ARRAY_NAMES}; state=copy.deepcopy(f.metadata())
        with self.assertRaises(ValueError): f.step(np.full(16,np.nan))
        self.assertEqual(state,f.metadata())
        for n,v in before.items(): np.testing.assert_array_equal(v,getattr(f,n))
        f.remember(x); f.sleep(1)
        for n in ('activation','last_signal','membrane','firing_rate','refractory'):
            np.testing.assert_array_equal(before[n],getattr(f,n))


if __name__=='__main__': unittest.main()

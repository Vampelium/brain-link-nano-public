import copy
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig
from backend.persistence.checkpoints import load_checkpoint, save_checkpoint

V1_CELLS = ('activation','threshold','bias','refractory','types','population_ids',
            'recent_activity','previous_activation','delay_buffer','last_signal','reward_prediction_weights')
V1_EDGES = ('source','target','weight','plasticity','delay','age','usage','eligibility','prediction_weight')
V1_CONFIG = ('neurons','populations','outgoing','max_outgoing','cycles','max_delay','leak',
             'threshold','competition','noise','local_fraction','inhibitory_fraction','modulatory_fraction',
             'learning_rate','reward_rate','activity_threshold','decay','min_weight','max_weight',
             'weight_budget','target_activity','homeostasis_rate','homeostasis_interval','structural_interval',
             'growth_candidates','prune_age','prune_weight','trace_limit','exploration')


def write_v1(f,path):
    metadata = dict(version=1,generation='old',brain_tick=f.age,
                    config={k:v for k,v in asdict(f.config).items() if k in V1_CONFIG},state=f.metadata())
    arrays = {k:getattr(f,k) for k in V1_CELLS}
    arrays.update({'synapse_'+k:getattr(f.synapses,k) for k in V1_EDGES})
    arrays['metadata'] = np.asarray(json.dumps(metadata))
    np.savez(path,**arrays)


class CellCheckpointTests(unittest.TestCase):
    def test_v1_preserves_rate_continuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NeuralFabric(FabricConfig(neurons=32,populations=4,outgoing=4,max_outgoing=16),seed=7)
            signal = np.zeros(32); signal[2]=.8
            for _ in range(8): f.step(signal)
            path=Path(tmp)/'old.npz'; write_v1(f,path)
            g=load_checkpoint(path,'old')
            self.assertEqual(g.config.cell_model,'rate')
            self.assertTrue((g.synapses.created_cycle == -1).all())
            self.assertFalse(g.firing_history.any())
            for _ in range(8): f.step(signal); g.step(signal)
            for n in V1_CELLS: np.testing.assert_array_equal(getattr(f,n),getattr(g,n))
            for n in V1_EDGES: np.testing.assert_array_equal(getattr(f.synapses,n),getattr(g.synapses,n))
            self.assertEqual(f.rng.bit_generator.state,g.rng.bit_generator.state)

    def test_v1_high_fanin_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=NeuralFabric(FabricConfig(neurons=160,populations=4,outgoing=0,max_outgoing=4,max_incoming=159),seed=7)
            f.types[:]=0
            f.synapses.append_batch([dict(source=i,target=0,weight=.02) for i in range(1,160)])
            f.action_eligibility=np.zeros(len(f.synapses))
            path=Path(tmp)/'old.npz'; write_v1(f,path)
            g=load_checkpoint(path)
            self.assertGreaterEqual(g.config.effective_max_incoming,159)
            np.testing.assert_array_equal(f.synapses.weight,g.synapses.weight)

    def test_v2_cell_state_roundtrip_and_bad_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=NeuralFabric(FabricConfig(neurons=16,populations=4,outgoing=2,max_outgoing=8),seed=7)
            f.membrane[2]=.12; f.cycle_age=3; f.last_fired[2]=2; f.firing_count[2]=1
            f.firing_history[1,2]=True
            path=Path(tmp)/'new.npz'; save_checkpoint(f,path,0)
            with np.load(path,allow_pickle=False) as a:
                arrays={k:a[k].copy() for k in a.files}
            self.assertEqual(json.loads(str(arrays['metadata']))['version'],2)
            g=load_checkpoint(path)
            np.testing.assert_array_equal(f.membrane,g.membrane)
            self.assertEqual(g.neurons[2].firing_history,[2])
            arrays['last_fired'][2]=4
            np.savez(path,**arrays)
            with self.assertRaises(ValueError): load_checkpoint(path)


if __name__=='__main__': unittest.main()

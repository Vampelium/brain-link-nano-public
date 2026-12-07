import tempfile
import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig
from backend.persistence.checkpoints import save_checkpoint, load_checkpoint, clear_brain_checkpoints


class CheckpointTests(unittest.TestCase):
    def test_deterministic_continuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NeuralFabric(FabricConfig(neurons=32, populations=4, outgoing=4, max_outgoing=16), seed=1)
            signal = np.zeros(32); signal[2] = .8
            for _ in range(20): f.step(signal)
            path = Path(tmp) / 'brain.npz'
            generation = save_checkpoint(f, path, 20)
            g = load_checkpoint(path, generation)
            for _ in range(20):
                f.step(signal); g.step(signal)
            for name in f.ARRAY_NAMES:
                np.testing.assert_array_equal(getattr(f, name), getattr(g, name))
            for name in f.synapses.ARRAY_NAMES:
                np.testing.assert_array_equal(getattr(f.synapses, name), getattr(g.synapses, name))
            self.assertEqual(f.snapshot(), g.snapshot())

    def test_atomic_replace_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NeuralFabric(FabricConfig(neurons=16, populations=4, outgoing=2, max_outgoing=8), seed=3)
            path = Path(tmp) / 'brain.npz'
            generation = save_checkpoint(f, path, 0)
            with patch('backend.persistence.checkpoints.os.replace', side_effect=OSError('interrupted')):
                with self.assertRaises(OSError): save_checkpoint(f, path, 1)
            self.assertEqual(load_checkpoint(path, generation).age, 0)
            with self.assertRaises(ValueError): load_checkpoint(path, 'wrong-generation')

    def test_rejects_corrupt_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NeuralFabric(FabricConfig(neurons=16, populations=4, outgoing=2, max_outgoing=8), seed=3)
            path = Path(tmp) / 'brain.npz'
            save_checkpoint(f, path, 0)
            with np.load(path, allow_pickle=False) as archive:
                arrays = {k: archive[k].copy() for k in archive.files}
            arrays['activation'][0] = np.nan
            np.savez(path, **arrays)
            with self.assertRaises(ValueError): load_checkpoint(path)

    def test_learning_state_and_action_continuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NeuralFabric(FabricConfig(neurons=64, populations=8, outgoing=4, max_outgoing=16), seed=4)
            f.bind_actions(['left', 'right'])
            signal = np.zeros(64); signal[2] = .8
            for _ in range(50):
                f.step(signal)
                f.choose_action(['left', 'right']); f.reward(.7)
                f.record_category('cue'); f.observe_outcome(signal, .7)
            f.adapt_structure(); f.sleep(5)
            path = Path(tmp)/'full.npz'; save_checkpoint(f, path, 50)
            g = load_checkpoint(path)
            for _ in range(10):
                f.step(signal); g.step(signal)
                self.assertEqual(f.choose_action(['left', 'right']), g.choose_action(['left', 'right']))
                f.reward(.4); g.reward(.4)
            for name in f.synapses.ARRAY_NAMES:
                np.testing.assert_array_equal(getattr(f.synapses, name), getattr(g.synapses, name))
            self.assertEqual(f.metadata(), g.metadata())

    def test_metadata_and_dtype_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NeuralFabric(FabricConfig(neurons=16, populations=4, outgoing=2, max_outgoing=8), seed=3)
            f.bind_actions(['left', 'right'])
            path = Path(tmp)/'brain.npz'; save_checkpoint(f, path, 0)
            with np.load(path, allow_pickle=False) as archive:
                original = {k: archive[k].copy() for k in archive.files}
            mutations = [lambda m: m['state']['modulators'].update(reward=float('nan')),
                         lambda m: m['state']['modulators'].update(fatigue=2),
                         lambda m: m['state'].update(delay_cursor=.5),
                         lambda m: m['state']['actions'].update(left=[999]),
                         lambda m: m['state'].update(action_eligibility=[]),
                         lambda m: m['state'].update(last_action='missing'),
                         lambda m: m['state'].update(traces=[{'indices':[999], 'values':[.8], 'reward':0., 'category':'bad', 'age':0}])]
            for index, mutate in enumerate(mutations):
                with self.subTest(metadata=index):
                    arrays = copy.deepcopy(original)
                    metadata = json.loads(str(arrays['metadata'])); mutate(metadata)
                    arrays['metadata'] = np.asarray(json.dumps(metadata))
                    np.savez(path, **arrays)
                    with self.assertRaises(ValueError): load_checkpoint(path)
            for name in ('types', 'population_ids', 'refractory'):
                with self.subTest(dtype=name):
                    arrays = copy.deepcopy(original)
                    arrays[name] = arrays[name].astype(float)
                    np.savez(path, **arrays)
                    with self.assertRaises(ValueError): load_checkpoint(path)

    def test_reset_treats_database_filename_literally(self):
        with tempfile.TemporaryDirectory() as tmp:
            own = Path(tmp)/('brain[1].db.fabric-'+'a'*32+'.npz')
            other = Path(tmp)/('brain1.db.fabric-'+'b'*32+'.npz')
            own.write_bytes(b'own'); other.write_bytes(b'other')
            clear_brain_checkpoints(Path(tmp)/'brain[1].db')
            self.assertFalse(own.exists())
            self.assertTrue(other.exists())


if __name__ == '__main__': unittest.main()

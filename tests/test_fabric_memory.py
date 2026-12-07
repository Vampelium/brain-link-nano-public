import unittest
import numpy as np
from test_fabric_dynamics import tiny


class MemoryTests(unittest.TestCase):
    def train(self):
        f = tiny()
        for source in (0, 1, 2):
            for target in (5, 6, 7): f.synapses.add(source, target, .02)
        pattern = np.zeros(16); pattern[[0, 1, 2, 5, 6, 7]] = .8
        for _ in range(300):
            f.activation[:] = pattern
            f.learn()
        f.remember(pattern, category='pair')
        f.activation[:] = 0
        return f

    def test_completion_and_ablation(self):
        f = self.train()
        cue = np.zeros(16); cue[0] = .8
        recalled = f.recall(cue, lookup=False)
        self.assertGreater(recalled[5:8].mean(), recalled[8:11].mean() + .03)
        f.synapses.weight[:] = 0
        f.activation[:] = 0
        ablated = f.recall(cue, lookup=False)
        self.assertGreater(recalled[5:8].mean(), ablated[5:8].mean() + .03)

    def test_lookup_and_bounded_traces(self):
        f = self.train()
        cue = np.zeros(16); cue[0] = .8
        self.assertGreater(f.recall(cue, lookup=True)[5:8].mean(), .1)
        for _ in range(f.config.trace_limit + 5): f.remember(cue)
        self.assertEqual(len(f.traces), f.config.trace_limit)
        before = len(f.traces)
        f.remember(np.zeros(16))
        self.assertEqual(len(f.traces), before)

    def test_retention_probes_preserve_state_and_detect_loss(self):
        f = self.train()
        before = f.metadata()
        baseline = f.probe_memories()
        self.assertEqual(f.age, before['age'])
        self.assertGreater(baseline['mean_similarity'], .5)
        f.synapses.weight[:] = f.config.min_weight
        loss = f.probe_memories()
        self.assertLess(loss['mean_similarity'], baseline['mean_similarity']-.15)
        self.assertIn('catastrophic_forgetting', f.diagnostics()['alerts'])


if __name__ == '__main__': unittest.main()

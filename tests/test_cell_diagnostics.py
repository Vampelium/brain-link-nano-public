import copy
import unittest
import numpy as np
from test_cell_dynamics import spike


class CellDiagnosticsTests(unittest.TestCase):
    def test_inspection_metadata_and_absence(self):
        f=spike(); f.cycle_age=20
        f.synapses.add(0,1,.8,delay=2,created_cycle=17); f.synapses.add(2,1,.4)
        f.synapses.last_used_cycle[0]=19; f.synapses.eligibility[0]=.13
        n=f.inspect_neuron(1,limit=1)
        self.assertEqual(n['incoming_synapses'],2); self.assertEqual(n['outgoing_synapses'],0)
        self.assertEqual(n['strongest_incoming'][0]['source'],0)
        edge=f.inspect_connection(0,1)
        self.assertEqual(edge['delay'],2); self.assertEqual(edge['created_cycle'],17)
        self.assertAlmostEqual(edge['eligibility'],.13)
        self.assertIsNone(f.inspect_connection(1,0))
        with self.assertRaises(ValueError): f.inspect_neuron(-1)
        with self.assertRaises(IndexError): f.inspect_neuron(16)

    def test_overlapping_assemblies_and_shuffled_control(self):
        f=spike(history_cycles=32); f.cycle_age=32
        for a,b in ((0,1),(0,2),(3,2),(3,4)): f.synapses.add(a,b,.8)
        for tick in range(32): f.firing_history[tick,[0,1,2] if tick%2 else [2,3,4]]=True
        reports=f.detect_assemblies()
        self.assertTrue(any(set((0,1,2)).issubset(r['members']) for r in reports))
        self.assertTrue(any(set((2,3,4)).issubset(r['members']) for r in reports))
        shuffled=copy.deepcopy(f); rng=np.random.default_rng(55)
        for cell in range(16): rng.shuffle(shuffled.firing_history[:,cell])
        controls=shuffled.detect_assemblies()
        self.assertGreater(max(r['coactivity'] for r in reports),max([r['coactivity'] for r in controls] or [0]))
        f.cycle_age=7
        self.assertEqual(f.detect_assemblies(),[])

    def test_bounded_graph_and_read_only_diagnostics(self):
        f=spike(outgoing=2)
        before=copy.deepcopy(f.metadata())
        nodes=f.population_graph(limit=2)
        self.assertLessEqual(len(nodes['nodes']),2); self.assertLessEqual(len(nodes['edges']),2)
        cells=f.population_graph(population=1,limit=2)
        self.assertTrue(all(n['population']==1 for n in cells['nodes']))
        d=f.diagnostics()
        self.assertIn('average_fan_in',d); self.assertIn('active_assemblies',d)
        self.assertEqual(before,f.metadata())

    def test_type_counts_do_not_depend_on_category_count(self):
        f=spike(); f.record_category('one')
        self.assertEqual(f.diagnostics()['cell_type_counts']['excitatory'],16)


if __name__=='__main__': unittest.main()

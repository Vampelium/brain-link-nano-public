"""One persistent sparse recurrent substrate. Labels never dispatch cognition."""
from dataclasses import asdict
from collections import deque
import numpy as np
from backend.brain.populations import FabricConfig, NeuralPopulation, NeuronViews
from backend.brain.synapses import SynapticGraph
from backend.brain import dynamics
from backend.brain import plasticity
from backend.brain import modulation, prediction
from backend.brain import structural_plasticity, development
from backend.diagnostics import fabric as diagnostics
from backend.diagnostics import assemblies, connectivity
from backend.consolidation import replay
from backend.encoding import actions


class NeuralFabric:
    ARRAY_NAMES = ('activation', 'threshold', 'bias', 'refractory', 'types',
                   'population_ids', 'recent_activity', 'previous_activation', 'delay_buffer', 'last_signal', 'reward_prediction_weights',
                   'membrane', 'resting', 'reset', 'firing_rate', 'last_fired', 'firing_count',
                   'pre_trace', 'post_trace', 'cell_plasticity', 'homeostatic_targets', 'firing_history', 'drive_history')

    def __init__(self, config=None, seed=None):
        self.config = config or FabricConfig()
        c = self.config
        self.seed = int(seed) if seed is not None else int(np.random.SeedSequence().entropy)
        self.rng = np.random.default_rng(self.seed)
        self.activation = np.zeros(c.neurons)
        self.threshold = np.full(c.neurons, c.threshold, dtype=np.float64)
        self.bias = np.zeros(c.neurons)
        self.membrane = np.zeros(c.neurons)
        self.resting = np.zeros(c.neurons)
        self.reset = np.zeros(c.neurons)
        self.firing_rate = np.zeros(c.neurons)
        self.last_fired = np.full(c.neurons, -1, dtype=np.int64)
        self.firing_count = np.zeros(c.neurons, dtype=np.int64)
        self.pre_trace = np.zeros(c.neurons)
        self.post_trace = np.zeros(c.neurons)
        self.cell_plasticity = np.ones(c.neurons)
        self.homeostatic_targets = np.full(c.neurons, c.target_activity, dtype=np.float64)
        self.firing_history = np.zeros((c.history_cycles, c.neurons), dtype=np.bool_)
        self.drive_history = np.zeros(c.history_cycles,dtype=np.bool_)
        self.refractory = np.zeros(c.neurons, dtype=np.int32)
        self.types = self.rng.choice([0, 1, 2], c.neurons,
                                    p=[1-c.inhibitory_fraction-c.modulatory_fraction,
                                       c.inhibitory_fraction, c.modulatory_fraction]).astype(np.int32)
        self.population_ids = np.minimum(np.arange(c.neurons) * c.populations // c.neurons, c.populations-1).astype(np.int32)
        self.population_sizes = np.bincount(self.population_ids, minlength=c.populations)
        self.populations = []
        for i in range(c.populations):
            indices = np.flatnonzero(self.population_ids == i)
            self.populations.append(NeuralPopulation(self, i, int(indices[0]), int(indices[-1])+1))
        self.neurons = NeuronViews(self)
        self.synapses = SynapticGraph(c)
        self.synapses.initialize(self.rng, self.population_ids, self.types)
        plasticity.normalize(self)
        self.recent_activity = np.zeros(c.neurons)
        self.previous_activation = np.zeros(c.neurons)
        self.delay_buffer = np.zeros((c.max_delay+1, c.neurons))
        self.delay_cursor = 0
        self.age = self.cycle_age = 0
        self.neuromodulators = dict(reward=0., novelty=0., arousal=0., stress=0., curiosity=.5, confidence=.5, fatigue=0.)
        self.internal_state = dict(energy=1., fatigue=0., stress=0., reward=0., novelty=0., social_drive=.5, danger=0., curiosity=.5, confidence=.5)
        self.events = dict(strengthened=0, weakened=0, created=0, pruned=0, replaced=0)
        self.connection_candidates = {}
        self.structural_age = 0
        self.inhibitory_gain = 1.
        self.delivered_excitation = self.delivered_inhibition = 0.
        self.propagation_metrics = {'active_edges':0,'visited_edges':0,'total_edges':len(self.synapses)}
        self.last_signal = np.zeros(c.neurons)
        self.traces = deque(maxlen=c.trace_limit)
        self.memory_recurrence = 0
        self.reward_prediction_weights = np.zeros(c.neurons)
        self.prediction_errors = deque(maxlen=c.trace_limit)
        self.action_bindings = {}
        self.last_action = None
        self.action_scores = {}
        self.action_counts = {}
        self.action_eligibility = np.zeros(len(self.synapses))
        self.reward_history = deque(maxlen=c.trace_limit)
        self.activity_history = deque(maxlen=c.trace_limit)
        self.category_statistics = {}
        self.development = {'stage': 0, 'evidence': {}, 'milestones': {}}
        self.retention_baselines = {}
        self.retention_metrics = {'samples': 0, 'mean_similarity': 0., 'lost_fraction': 0.}

    def validate_signal(self, signal):
        array = np.asarray(signal, dtype=np.float64)
        if array.shape != (self.config.neurons,) or not np.isfinite(array).all() or (array < 0).any() or (array > 1).any():
            raise ValueError('signal must be a finite activity vector in [0,1]')
        return array

    def propagate(self): dynamics.propagate(self)
    def homeostasis(self): dynamics.homeostasis(self)
    def learn(self, reward_error=None): return plasticity.learn(self, reward_error)
    def remember(self, pattern, reward=0., category=''): return replay.remember(self, pattern, reward, category)
    def recall(self, cue, lookup=True): return replay.recall(self, cue, lookup)
    def set_modulators(self, **channels): return modulation.set_modulators(self, **channels)
    def update_internal_state(self, values): return modulation.update_internal_state(self, values)
    def predict(self): return prediction.predict(self)
    def observe_outcome(self, signal, reward): return prediction.observe_outcome(self, signal, reward)
    def bind_actions(self, identities, source_indices=None):
        if self.action_bindings:
            return actions.bind_actions(self, identities, source_indices)
        result = actions.bind_actions(self, identities, source_indices)
        self.action_eligibility = np.zeros(len(self.synapses))
        return result
    def choose_action(self, available, exploration=None): return actions.choose_action(self, available, exploration)
    def reward(self, value, action=None): return actions.reward(self, value, action)
    def adapt_structure(self): return structural_plasticity.adapt_structure(self)
    def sleep(self, replay_count=30): return replay.sleep(self, replay_count)
    def diagnostics(self): return diagnostics.diagnostics(self)
    def graph_view(self, limit=200): return diagnostics.graph_view(self, limit)
    def record_category(self, category): return diagnostics.record_category(self, category)
    def specialization(self): return diagnostics.specialization(self)
    def detect_assemblies(self, limit=16): return assemblies.detect_assemblies(self,limit)
    def inspect_neuron(self, index, limit=10): return connectivity.inspect_neuron(self,index,limit)
    def inspect_connection(self, source, target): return connectivity.inspect_connection(self,source,target)
    def population_graph(self, population=None, limit=200): return connectivity.population_graph(self,population,limit)
    def probe_memories(self, limit=8): return replay.probe_memories(self, limit)
    def record_development_evidence(self, name, score, samples): return development.record_evidence(self, name, score, samples)

    def step(self, signal=None, cycles=None, learn=True):
        cycles = self.config.cycles if cycles is None else cycles
        if not isinstance(cycles, int) or isinstance(cycles, bool) or cycles < 1:
            raise ValueError('cycles must be a positive integer')
        signal = np.zeros(self.config.neurons) if signal is None else self.validate_signal(signal)
        self.last_signal = signal.copy()
        self._collect_timing = bool(learn)
        self.synapses.timing_credit[:] = 0
        for _ in range(cycles):
            if self.config.cell_model == 'rate': self.activation[:] = np.maximum(self.activation, signal)
            self.propagate()
        self.age += 1
        self._collect_timing = True
        if learn and hasattr(self, 'learn'):
            self.learn()
        if learn and self.age % self.config.homeostasis_interval == 0:
            self.homeostasis()
        if learn and self.age % self.config.structural_interval == 0:
            self.adapt_structure()
        self.activity_history.append(diagnostics.population_activity(self).tolist())
        development.update(self)
        return self.snapshot()

    def snapshot(self):
        return {'age': self.age, 'cycles': self.cycle_age, 'neurons': self.config.neurons, 'cell_model': self.config.cell_model,
                'synapses': len(self.synapses), 'average_activity': float(self.activation.mean()),
                'populations': [{'id': p.id, 'activity': float(p.activity_vector.mean())} for p in self.populations],
                'modulators': self.neuromodulators.copy(), 'events': self.events.copy()}

    def configuration(self): return asdict(self.config)

    def metadata(self):
        return {'seed': self.seed, 'rng': self.rng.bit_generator.state, 'age': self.age,
                'cycle_age': self.cycle_age, 'delay_cursor': self.delay_cursor,
                'modulators': self.neuromodulators, 'internal_state': self.internal_state,
                'events': self.events, 'traces': [asdict(t) for t in self.traces],
                'connection_candidates':self.connection_candidates, 'structural_age':self.structural_age,
                'inhibitory_gain':self.inhibitory_gain, 'delivered_excitation':self.delivered_excitation,
                'delivered_inhibition':self.delivered_inhibition,
                'propagation_metrics':self.propagation_metrics,
                'memory_recurrence': self.memory_recurrence,
                'prediction_errors': list(self.prediction_errors),
                'actions': self.action_bindings, 'last_action': self.last_action,
                'action_scores': self.action_scores, 'action_counts': self.action_counts,
                'action_eligibility': self.action_eligibility.tolist(), 'reward_history': list(self.reward_history),
                'activity_history': list(self.activity_history), 'category_statistics': self.category_statistics,
                'development': self.development,
                'retention_baselines': self.retention_baselines, 'retention_metrics': self.retention_metrics,
                'populations': [{'label': p.label, 'local_state': p.local_state}
                                                     for p in self.populations]}

    def restore_metadata(self, state):
        self.rng.bit_generator.state = state['rng']
        self.age, self.cycle_age, self.delay_cursor = state['age'], state['cycle_age'], state['delay_cursor']
        self.neuromodulators = state['modulators']
        self.internal_state = state['internal_state']
        self.events = state['events']
        self.events.setdefault('replaced',0)
        self.connection_candidates = state.get('connection_candidates',{})
        self.structural_age = state.get('structural_age',0)
        self.inhibitory_gain = state.get('inhibitory_gain',1.)
        self.delivered_excitation = state.get('delivered_excitation',0.)
        self.delivered_inhibition = state.get('delivered_inhibition',0.)
        self.propagation_metrics = state.get('propagation_metrics',{'active_edges':0,'visited_edges':0,'total_edges':len(self.synapses)})
        self.traces = deque((replay.ActivityTrace(**t) for t in state['traces']), maxlen=self.config.trace_limit)
        self.memory_recurrence = state['memory_recurrence']
        self.prediction_errors = deque(state['prediction_errors'], maxlen=self.config.trace_limit)
        self.action_bindings = state['actions']
        self.last_action, self.action_scores, self.action_counts = state['last_action'], state['action_scores'], state['action_counts']
        self.action_eligibility = np.asarray(state['action_eligibility'], dtype=np.float64)
        self.reward_history = deque(state['reward_history'], maxlen=self.config.trace_limit)
        self.activity_history = deque(state['activity_history'], maxlen=self.config.trace_limit)
        self.category_statistics, self.development = state['category_statistics'], state['development']
        self.retention_baselines = state.get('retention_baselines', {})
        self.retention_metrics = state.get('retention_metrics', {'samples': 0, 'mean_similarity': 0., 'lost_fraction': 0.})
        for p, saved in zip(self.populations, state['populations']):
            p.label, p.local_state = saved['label'], saved['local_state']

    def check_invariants(self):
        c, s = self.config, self.synapses
        for name in self.ARRAY_NAMES:
            if not np.isfinite(getattr(self, name)).all(): raise ValueError(f'nonfinite {name}')
        if (self.activation < 0).any() or (self.activation > 1).any(): raise ValueError('activity out of bounds')
        for name in ('threshold', 'recent_activity', 'previous_activation', 'delay_buffer', 'last_signal'):
            value = getattr(self, name)
            upper = .5 if name == 'threshold' else 1
            if (value < 0).any() or (value > upper).any(): raise ValueError(f'{name} out of bounds')
        if (self.refractory < 0).any(): raise ValueError('negative refractory state')
        for name in ('membrane', 'resting', 'reset'):
            if (np.abs(getattr(self, name)) > 1).any(): raise ValueError(f'{name} out of bounds')
        for name in ('firing_rate', 'homeostatic_targets'):
            if (getattr(self, name) < 0).any() or (getattr(self, name) > 1).any(): raise ValueError(f'{name} out of bounds')
        if (self.last_fired < -1).any() or (self.last_fired > self.cycle_age).any(): raise ValueError('invalid firing clock')
        if (self.firing_count < 0).any() or (self.cell_plasticity < 0).any(): raise ValueError('invalid cell count/plasticity')
        if (self.firing_count > self.cycle_age).any(): raise ValueError('firing count exceeds clock')
        for name in ('last_fired','firing_count'):
            if not np.issubdtype(getattr(self,name).dtype,np.integer): raise ValueError('invalid firing dtype')
        if self.firing_history.dtype != np.bool_ or self.firing_history.shape != (c.history_cycles,c.neurons):
            raise ValueError('invalid firing history')
        if (self.pre_trace < 0).any() or (self.post_trace < 0).any(): raise ValueError('negative timing traces')
        if (self.pre_trace > 1).any() or (self.post_trace > 1).any(): raise ValueError('timing traces out of bounds')
        for name in ('types', 'population_ids', 'refractory'):
            if not np.issubdtype(getattr(self, name).dtype, np.integer): raise ValueError(f'invalid {name} dtype')
        for name in s.ARRAY_NAMES:
            value = getattr(s, name)
            if value.shape != (len(s),) or not np.isfinite(value).all(): raise ValueError(f'invalid edge array {name}')
        if (s.age < 0).any() or (s.plasticity < 0).any() or (s.usage < 0).any() or (s.usage > 1+1e-10).any():
            raise ValueError('invalid edge age/plasticity/usage')
        if (s.prediction_weight < 0).any() or (s.prediction_weight > 1).any(): raise ValueError('prediction weights out of bounds')
        for name in ('source', 'target', 'delay', 'age'):
            if not np.issubdtype(getattr(s, name).dtype, np.integer): raise ValueError('invalid edge index type')
        for name in ('created_cycle','last_used_cycle'):
            value = getattr(s,name)
            if not np.issubdtype(value.dtype,np.integer) or (value < -1).any() or (value > self.cycle_age).any():
                raise ValueError('invalid synapse clock')
        if s.protected.dtype != np.bool_: raise ValueError('invalid protected dtype')
        if (np.abs(s.timing_credit)>1).any(): raise ValueError('timing credit out of bounds')
        if ((s.source < 0).any() or (s.source >= c.neurons).any()
                or (s.target < 0).any() or (s.target >= c.neurons).any()
                or (s.source == s.target).any() or (s.delay < 0).any() or (s.delay > c.max_delay).any()):
            raise ValueError('invalid graph index')
        if (len(s) > c.edge_capacity or np.bincount(s.source, minlength=c.neurons).max() > c.max_outgoing
                or np.bincount(s.target, minlength=c.neurons).max() > c.effective_max_incoming):
            raise ValueError('graph exceeds capacity')
        if len(np.unique(s.source.astype(np.int64)*c.neurons + s.target)) != len(s): raise ValueError('duplicate edges')
        if not np.isfinite(s.weight).all() or (np.abs(s.weight) > c.max_weight + 1e-12).any(): raise ValueError('weight limit exceeded')
        if (np.abs(s.weight) < c.min_weight - 1e-12).any(): raise ValueError('weight minimum violated')
        totals = np.bincount(s.source, weights=np.abs(s.weight), minlength=c.neurons)
        if (totals > c.weight_budget + 1e-10).any(): raise ValueError('outgoing weight budget exceeded')
        if (s.weight[self.types[s.source] == 1] > 0).any() or (s.weight[self.types[s.source] != 1] < 0).any():
            raise ValueError('source polarity mismatch')
        if not 0 <= self.delay_cursor <= c.max_delay or self.age < 0: raise ValueError('invalid simulation age')
        expected = np.minimum(np.arange(c.neurons)*c.populations//c.neurons, c.populations-1)
        if not np.array_equal(self.population_ids, expected): raise ValueError('population layout mismatch')
        if not np.isin(self.types, [0, 1, 2]).all(): raise ValueError('invalid neuron type')

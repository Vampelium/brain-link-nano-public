"""Bounded sparse traces; optional similarity lookup seeds the shared dynamics."""
from dataclasses import dataclass
import copy
import hashlib
import json
import numpy as np


@dataclass
class ActivityTrace:
    indices: list[int]
    values: list[float]
    reward: float
    category: str
    age: int

    def vector(self, size):
        result = np.zeros(size)
        result[self.indices] = self.values
        return result


def remember(fabric, pattern, reward=0., category=''):
    pattern = fabric.validate_signal(pattern)
    if not np.isfinite(reward): raise ValueError('reward must be finite')
    indices = np.flatnonzero(pattern >= fabric.config.activity_threshold)
    indices = indices[pattern[indices] > 0]
    if not len(indices): return
    fabric.traces.append(ActivityTrace(indices.tolist(), pattern[indices].tolist(), float(reward),
                                       str(category)[:100], fabric.age))


def recall(fabric, cue, lookup=True):
    cue = fabric.validate_signal(cue).copy()
    if lookup and np.linalg.norm(cue) > 0 and fabric.traces:
        best, similarity = None, 0
        for trace in fabric.traces:
            pattern = trace.vector(fabric.config.neurons)
            cosine = float(cue @ pattern / max(1e-12, np.linalg.norm(cue)*np.linalg.norm(pattern)))
            if cosine > similarity: best, similarity = pattern, cosine
        if similarity >= .2:
            cue = np.maximum(cue, best * similarity)
            fabric.memory_recurrence += 1
    fabric.step(cue, cycles=max(4, fabric.config.cycles), learn=False)
    return fabric.activation.copy()


def sleep(fabric, replay_count=30):
    if not isinstance(replay_count, int) or isinstance(replay_count, bool) or replay_count < 0:
        raise ValueError('replay count must be a nonnegative integer')
    f = fabric
    saved_activity, saved_signal = f.activation.copy(), f.last_signal.copy()
    saved_cells = {name:getattr(f,name).copy() for name in ('membrane','firing_rate','refractory')}
    saved_modulation = f.neuromodulators.copy()
    saved_action, saved_eligibility = f.last_action, f.action_eligibility.copy()
    selected = list(f.traces)[-min(replay_count, len(f.traces)): ] if replay_count else []
    replayed = 0
    try:
        for trace in selected:
            f.set_modulators(reward=float(np.clip(trace.reward, -1, 1)), fatigue=0)
            pattern = trace.vector(f.config.neurons)
            f.step(pattern, learn=False)
            # Replay uses actual local coactivity, never calls reward() or executes actions.
            if f.config.cell_model == 'rate': f.activation[:] = np.maximum(f.activation, pattern)
            f.learn()
            replayed += 1
        from backend.brain.plasticity import normalize
        normalize(f)
        structure = f.adapt_structure()
    finally:
        f.activation[:] = saved_activity
        for name,value in saved_cells.items(): getattr(f,name)[:] = value
        f.last_signal[:] = saved_signal
        f.neuromodulators = saved_modulation
        f.last_action = saved_action
        # Structural changes remap eligibility; sleep discards motor credit afterward.
        f.action_eligibility = np.zeros(len(f.synapses))
    return {'replayed': replayed, **structure}


def probe_memories(fabric, limit=8):
    """Explicit retention experiment; restore simulation/RNG state after probing."""
    if not isinstance(limit, int) or isinstance(limit, bool) or not 0 <= limit <= fabric.config.trace_limit:
        raise ValueError('retention probe limit exceeds trace capacity')
    f = fabric
    arrays = {name: getattr(f, name).copy() for name in f.ARRAY_NAMES}
    edges = {name: getattr(f.synapses, name).copy() for name in f.synapses.ARRAY_NAMES}
    state = copy.deepcopy(f.metadata())
    baselines = f.retention_baselines.copy()
    results = []
    traces = list(f.traces)[-limit:] if limit else []
    try:
        for trace in traces:
            pattern = trace.vector(f.config.neurons)
            cue = np.zeros(f.config.neurons)
            indices = trace.indices[:max(1, len(trace.indices)//2)]
            cue[indices] = pattern[indices]
            f.activation[:] = 0; f.delay_buffer[:] = 0
            completed = recall(f, cue, lookup=False)
            similarity = float(completed @ pattern / max(1e-12, np.linalg.norm(completed)*np.linalg.norm(pattern)))
            key = hashlib.sha256(json.dumps([trace.age, trace.indices, trace.values]).encode()).hexdigest()[:24]
            baseline = baselines.get(key, similarity)
            baselines[key] = max(baseline, similarity)
            results.append({'similarity': similarity, 'baseline': baseline,
                            'loss': baseline >= .5 and baseline-similarity > .15})
    finally:
        for name, value in arrays.items(): setattr(f, name, value)
        for name, value in edges.items(): setattr(f.synapses, name, value)
        f.restore_metadata(state)
    # Diagnostic evidence changes intentionally; cognition and simulation age do not.
    f.retention_baselines = dict(list(baselines.items())[-f.config.trace_limit:])
    metrics = {'samples': len(results), 'mean_similarity': float(np.mean([r['similarity'] for r in results])) if results else 0.,
               'lost_fraction': float(np.mean([r['loss'] for r in results])) if results else 0.}
    f.retention_metrics = metrics
    return metrics

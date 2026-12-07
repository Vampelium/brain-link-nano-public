"""Bounded local Hebbian competition and eligibility-based reinforcement."""
import numpy as np
from backend.brain import timing


def normalize(fabric):
    s, c = fabric.synapses, fabric.config
    magnitude = np.clip(np.abs(s.weight), c.min_weight, c.max_weight)
    # Reserve each edge's floor first. Scaling the whole magnitude can violate it.
    excess = magnitude - c.min_weight
    sums = np.bincount(s.source, weights=excess, minlength=c.neurons)
    counts = np.bincount(s.source, minlength=c.neurons)
    remaining = np.maximum(0, c.weight_budget - counts*c.min_weight)
    magnitude = c.min_weight + excess*np.minimum(1, remaining[s.source]/np.maximum(sums[s.source], 1e-12))
    s.weight[:] = np.where(fabric.types[s.source] == 1, -magnitude, magnitude)


def learn(fabric, reward_error=None):
    if reward_error is not None and not np.isfinite(reward_error):
        raise ValueError('reward error must be finite')
    f, c, s = fabric, fabric.config, fabric.synapses
    before = np.abs(s.weight).copy()
    pre, post = f.activation[s.source], f.activation[s.target]
    active_pre = np.where(pre >= c.activity_threshold, pre, 0)
    active_post = np.where(post >= c.activity_threshold, post, 0)
    channels = f.neuromodulators
    gain = np.clip(1 + channels['reward'] + .5*channels['novelty'] + .25*channels['curiosity']
                   - .5*channels['fatigue'] - .25*channels['stress'], .1, 3)
    delta = c.learning_rate * gain * s.plasticity * active_pre * (active_post - .1 * (1 - active_post))
    if reward_error is not None:
        delta += c.reward_rate * np.clip(reward_error, -2, 2) * s.eligibility * s.plasticity
    delta += timing.apply(f)*gain*s.plasticity
    delta *= f.cell_plasticity[s.source]*f.cell_plasticity[s.target]
    magnitude = before * (1-c.decay) + delta
    s.weight[:] = np.where(f.types[s.source] == 1, -magnitude, magnitude)
    # Clip magnitudes before enforcing polarity; negative reinforcement cannot flip a source.
    magnitude = np.clip(magnitude, c.min_weight, c.max_weight)
    s.weight[:] = np.where(f.types[s.source] == 1, -magnitude, magnitude)
    normalize(f)
    after = np.abs(s.weight)
    result = {'strengthened': int(np.count_nonzero(after > before + 1e-12)),
              'weakened': int(np.count_nonzero(after < before - 1e-12))}
    for key, count in result.items(): f.events[key] += count
    return result

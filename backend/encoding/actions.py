"""Generic output bindings and reinforcement of actual active sparse pathways."""
import numpy as np
import copy
from backend.brain.plasticity import normalize


def bind_actions(fabric, actions, source_indices=None):
    f, c, s = fabric, fabric.config, fabric.synapses
    if len(set(actions)) != len(actions) or any(not isinstance(a, str) or not a for a in actions):
        raise ValueError('actions must have unique nonempty identities')
    if f.action_bindings:
        if list(f.action_bindings) != actions: raise ValueError('action bindings cannot be changed on a learned graph')
        return
    outputs = np.arange(c.neurons * 3 // 4, c.neurons)
    if len(actions) > len(outputs) or len(actions) + c.outgoing > c.max_outgoing:
        raise ValueError('insufficient graph capacity for action outputs')
    groups = np.array_split(outputs, len(actions)) if actions else []
    sources = np.arange(c.neurons//2) if source_indices is None else np.asarray(source_indices)
    if (sources.ndim != 1 or not np.issubdtype(sources.dtype,np.integer) or (sources<0).any()
            or (sources>=c.neurons*3//4).any() or len(np.unique(sources))!=len(sources)):
        raise ValueError('invalid output projection sources')
    sources = sources[f.types[sources]==0]
    rng_state = copy.deepcopy(f.rng.bit_generator.state)
    existing = set(zip(map(int, s.source), map(int, s.target)))
    added = []
    incoming = np.bincount(s.target,minlength=c.neurons)
    for action, group in zip(actions, groups):
        for source in sources:
            # Identity controls only routing; initial preferences are random, never semantic.
            pool = [int(t) for t in group if incoming[t]<c.effective_max_incoming
                    and (int(source),int(t)) not in existing]
            if not pool:
                if any((int(source),int(t)) in existing for t in group): continue
                f.rng.bit_generator.state = rng_state
                raise ValueError('insufficient incoming output capacity')
            target = int(f.rng.choice(pool))
            if (int(source), target) not in existing:
                added.append((int(source), target, float(np.clip(f.rng.uniform(.06, .10), c.min_weight, c.max_weight))))
                existing.add((int(source), target))
                incoming[target] += 1
    try:
        s.append_batch([dict(source=a,target=b,weight=w,created_cycle=f.cycle_age) for a,b,w in added])
    except ValueError:
        f.rng.bit_generator.state = rng_state
        raise
    f.action_bindings = {action: group.tolist() for action, group in zip(actions, groups)}
    normalize(f)


def choose_action(fabric, available, exploration=None):
    f = fabric
    if any(action not in f.action_bindings for action in available): raise ValueError('unbound action')
    rate = f.config.exploration if exploration is None else exploration
    if not np.isfinite(rate) or not 0 <= rate <= 1: raise ValueError('invalid exploration rate')
    if exploration is None:
        rate = float(np.clip(rate*(.5+f.neuromodulators['curiosity'])*(1-.5*f.neuromodulators['fatigue'])
                             *(1.25-.5*f.neuromodulators['confidence']), 0, 1))
    if not available:
        f.last_action = None
        return None
    activity = f.firing_rate if f.config.cell_model == 'spiking' else f.activation
    scores = {action: float(activity[f.action_bindings[action]].mean()) for action in available}
    if rate and f.rng.random() < rate:
        action = str(f.rng.choice(available))
    else:
        winners = [a for a in available if scores[a] == max(scores.values())]
        action = str(f.rng.choice(winners))
    f.last_action, f.action_scores = action, scores
    f.action_counts[action] = f.action_counts.get(action, 0) + 1
    credit_action(f, action)
    return action


def credit_action(f, action):
    """Assign execution credit without recording another independent decision."""
    if action not in f.action_bindings: raise ValueError('unbound executed action')
    f.last_action = action
    # The selected circuit remains active for an eligibility trace, just as executed
    # motor activity would. This is action credit assignment, not a preference rule.
    s = f.synapses
    active = np.isin(s.target, f.action_bindings[action]) & (f.types[s.source] == 0)
    f.action_eligibility[:] *= .5
    activity = f.firing_rate if f.config.cell_model == 'spiking' else np.maximum(f.activation, f.last_signal)
    f.action_eligibility[active] = activity[s.source[active]]


def reward(fabric, value, action=None):
    if not np.isfinite(value): raise ValueError('reward must be finite')
    f, s, c = fabric, fabric.synapses, fabric.config
    action = f.last_action if action is None else action
    if action is not None and action not in f.action_bindings: raise ValueError('unbound rewarded action')
    f.set_modulators(reward=float(np.clip(value, -1, 1)))
    f.reward_history.append(float(value))
    if action is None: return {'reward_error': float(value), 'strengthened': 0, 'weakened': 0}
    mask = np.isin(s.target, f.action_bindings[action]) & (f.types[s.source] == 0)
    eligibility = f.action_eligibility * mask
    # Estimate value from the active pathway's learned efficacy; no lookup table.
    total = float(eligibility.sum())
    expected = float(np.tanh(4*(float(s.weight @ eligibility)/total - .08))) if total else 0.
    error = float(np.clip(value, -1, 1) - expected)
    before = s.weight.copy()
    s.weight[:] += c.reward_rate * error * eligibility * s.plasticity
    s.weight[mask] = np.maximum(c.min_weight, s.weight[mask])
    normalize(f)
    result = {'reward_error': error, 'strengthened': int(np.count_nonzero(s.weight > before + 1e-12)),
              'weakened': int(np.count_nonzero(s.weight < before - 1e-12))}
    for key in ('strengthened', 'weakened'): f.events[key] += result[key]
    f.remember(f.firing_rate if c.cell_model=='spiking' else f.activation, value)
    return result

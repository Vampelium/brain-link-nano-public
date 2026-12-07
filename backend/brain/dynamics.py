"""Synchronous leaky rate dynamics with sparse signed currents."""
import numpy as np
from backend.brain import cells, timing


def signals(fabric):
    f, c, s = fabric, fabric.config, fabric.synapses
    if c.propagation_mode=='sparse':
        selected=[]
        for delay in range(c.max_delay+1):
            active=np.flatnonzero(f.delay_buffer[(f.delay_cursor-delay)%len(f.delay_buffer)])
            edges=s.outgoing_edges(active)
            selected.append(edges[s.delay[edges]==delay])
        indices=np.unique(np.concatenate(selected))
    else: indices=np.arange(len(s))
    delayed=f.delay_buffer[(f.delay_cursor-s.delay[indices])%len(f.delay_buffer),s.source[indices]]
    types=f.types[s.source[indices]]
    ordinary = types != 2
    delivered = delayed*s.weight[indices]
    inhibited = types == 1
    delivered[inhibited] *= f.inhibitory_gain
    current = np.bincount(s.target[indices[ordinary]], weights=delivered[ordinary], minlength=c.neurons)
    # An incoming current budget bounds the recurrence gain even after learning/growth.
    budget_edges=s.incoming_edges(np.unique(s.target[indices[ordinary]])) if c.propagation_mode=='sparse' else np.arange(len(s))
    budget_edges=budget_edges[f.types[s.source[budget_edges]]!=2]
    incoming = np.bincount(s.target[budget_edges], weights=np.abs(s.weight[budget_edges]), minlength=c.neurons)
    current = current.astype(np.float64) * (.18 / np.maximum(1, incoming))
    scale = .18/np.maximum(1,incoming[s.target[indices]])
    f.delivered_excitation = float(np.sum(delivered[types==0]*scale[types==0])/c.neurons)
    f.delivered_inhibition = float(-np.sum(delivered[inhibited]*scale[inhibited])/c.neurons)
    if c.adaptive_inhibition:
        f.inhibitory_gain = float(np.clip(f.inhibitory_gain+.01*(f.delivered_excitation-f.delivered_inhibition),.25,4))
    modulation = np.bincount(s.target[indices[~ordinary]], weights=delayed[~ordinary] * s.weight[indices[~ordinary]], minlength=c.neurons)
    f.propagation_metrics={'active_edges':int(np.count_nonzero(delayed)),
                           'visited_edges':int(len(indices)+len(budget_edges)), 'total_edges':len(s)}
    return current,modulation,indices,delayed


def propagate(fabric):
    f,c,s=fabric,fabric.config,fabric.synapses
    pre=f.activation.copy()
    f.delay_buffer[f.delay_cursor]=pre
    current,modulation,indices,delayed=signals(f)
    channels = f.neuromodulators
    gain = np.clip(1 + .4 * channels['novelty'] + .2 * channels['arousal'] - .3 * channels['fatigue'] + modulation, .25, 2)
    if c.cell_model == 'spiking':
        cells.integrate(f,current,modulation,f.last_signal)
        timing.update(f,f.activation)
        activity = f.activation
    else:
        activity = c.leak * pre + gain * current + f.bias - f.threshold
        if c.noise:
            activity += f.rng.uniform(0, c.noise, c.neurons)
        activity[f.refractory > 0] = 0
        f.refractory[:] = np.maximum(0, f.refractory - 1)
        activity = np.clip(activity, 0, 1)
        if c.competition:
            means = np.bincount(f.population_ids, weights=activity, minlength=c.populations) / f.population_sizes
            activity = np.maximum(0, activity - c.competition * means[f.population_ids])
        f.activation[:] = activity
    f.recent_activity[:] = .98 * f.recent_activity + .02 * activity
    f.previous_activation[:] = pre
    f.drive_history[f.cycle_age % c.history_cycles] = bool(np.any(f.last_signal>0))
    s.usage[:] *= .99
    s.usage[indices] += .01*np.abs(delayed*activity[s.target[indices]])
    s.eligibility[:] *= c.eligibility_decay
    if c.cell_model=='spiking':
        f.action_eligibility[:] *= c.eligibility_decay
    s.eligibility[indices] += delayed*activity[s.target[indices]]
    s.last_used_cycle[indices[np.abs(delayed)>0]] = f.cycle_age+1
    s.age += 1
    f.delay_cursor = (f.delay_cursor + 1) % len(f.delay_buffer)
    f.cycle_age += 1


def homeostasis(fabric):
    f, c = fabric, fabric.config
    lower=c.spiking_threshold_floor if c.cell_model=='spiking' else 0
    f.threshold[:] = np.clip(f.threshold + c.homeostasis_rate * (f.recent_activity - f.homeostatic_targets), lower, .5)

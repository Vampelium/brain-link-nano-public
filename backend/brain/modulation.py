"""Computational global gain channels, without biological equivalence claims."""
import numpy as np


def set_modulators(fabric, **channels):
    if any(name not in fabric.neuromodulators for name in channels): raise ValueError('unknown modulator')
    if any(not np.isfinite(value) for value in channels.values()): raise ValueError('nonfinite modulator')
    updates = {name: float(np.clip(value, -1 if name == 'reward' else 0, 1)) for name, value in channels.items()}
    fabric.neuromodulators.update(updates)


def update_internal_state(fabric, values):
    if any(name not in fabric.internal_state for name in values): raise ValueError('unknown internal measurement')
    if any(not np.isfinite(value) for value in values.values()): raise ValueError('nonfinite internal measurement')
    updates = {name: float(np.clip(value, -1 if name == 'reward' else 0, 1)) for name, value in values.items()}
    fabric.internal_state.update(updates)
    state = fabric.internal_state
    channels = {key: state[key] for key in fabric.neuromodulators if key in state}
    channels['fatigue'] = max(state['fatigue'], 1-state['energy'])
    channels['stress'] = max(state['stress'], state['danger'])
    set_modulators(fabric, **channels)

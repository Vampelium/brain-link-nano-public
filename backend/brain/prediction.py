"""Learned sparse sensory projection and distributed reward readout."""
import numpy as np


def predict(fabric):
    f, s = fabric, fabric.synapses
    signal = f.last_signal
    counts = np.bincount(s.target, weights=signal[s.source], minlength=f.config.neurons)
    expected = np.bincount(s.target, weights=signal[s.source] * s.prediction_weight, minlength=f.config.neurons)
    expected /= np.maximum(1, counts)
    features = np.maximum(f.activation, f.last_signal)
    reward = float(np.clip(f.reward_prediction_weights @ features, -1, 1))
    return {'sensory': np.clip(expected, 0, 1), 'reward': reward}


def observe_outcome(fabric, signal, reward):
    signal = fabric.validate_signal(signal)
    if not np.isfinite(reward): raise ValueError('reward must be finite')
    f, s = fabric, fabric.synapses
    estimate = predict(f)
    error = signal - estimate['sensory']
    pre = f.last_signal[s.source]
    # A generic projection on the same sparse topology; no feature-specific rules.
    s.prediction_weight[:] = np.clip(s.prediction_weight + .15 * pre * error[s.target], 0, 1)
    reward_error = float(reward - estimate['reward'])
    features = np.maximum(f.activation, f.last_signal)
    norm = max(1e-9, float(features @ features))
    f.reward_prediction_weights[:] = np.clip(f.reward_prediction_weights + .1*reward_error*features/norm, -1, 1)
    result = {'sensory_error': float(np.mean(np.abs(error))), 'reward_error': reward_error}
    f.prediction_errors.append(result)
    return result

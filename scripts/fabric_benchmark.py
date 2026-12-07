"""Bounded mixed-input fabric stress run; no environment or legacy cognition."""
import argparse
import json
import time
import tracemalloc
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig


def run(ticks=100000, neurons=1024, seed=1234):
    if ticks < 1 or neurons < 32: raise ValueError('positive ticks and at least 32 neurons required')
    config = FabricConfig(neurons=neurons, populations=min(16, neurons//4),
                          outgoing=min(24, neurons//4), max_outgoing=min(48, neurons-1))
    f = NeuralFabric(config, seed)
    f.bind_actions(['approach', 'avoid'])
    rng = np.random.default_rng(seed+1)
    inputs = []
    for _ in range(8):
        pattern = np.zeros(neurons)
        pattern[rng.choice(neurons//2, min(16, neurons//8), replace=False)] = .8
        inputs.append(pattern)
    blank = np.zeros(neurons)
    minimum, maximum = 1., 0.
    started = time.perf_counter()
    tracemalloc.start()
    sample_peak = 0
    for tick in range(ticks):
        # Include blank windows, varied cues, changing outcomes and offline replay.
        signal = blank if tick % 5000 < 100 else inputs[int(rng.integers(len(inputs)))]
        f.step(signal)
        action = f.choose_action(['approach', 'avoid'])
        if tick % 5 == 0:
            reward = (1 if action == 'approach' else -1) * (1 if tick < ticks//2 else -1)
            f.reward(reward)
        if tick % 2000 == 1999: f.sleep(10)
        average = float(f.activation.mean())
        minimum, maximum = min(minimum, average), max(maximum, average)
        if tick % 100 == 0 or tick == ticks-1:
            f.check_invariants()
            if len(f.traces) > config.trace_limit or len(f.activity_history) > config.trace_limit:
                raise AssertionError('unbounded trace/history growth')
            if average >= .9: raise AssertionError('runaway total activation')
        if tick == min(999, ticks-1):
            _, sample_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
    elapsed = time.perf_counter()-started
    array_bytes = sum(getattr(f, name).nbytes for name in f.ARRAY_NAMES)
    array_bytes += sum(getattr(f.synapses, name).nbytes for name in f.synapses.ARRAY_NAMES)
    array_bytes += f.action_eligibility.nbytes
    return {'ticks': ticks, 'tick_kind': 'fabric', 'neurons': neurons, 'seed': seed,
            'seconds': elapsed, 'ticks_per_second': ticks/elapsed,
            'array_bytes': array_bytes, 'traced_peak_first_1000_ticks_bytes': sample_peak,
            'synapses': len(f.synapses), 'max_synapses': config.neurons*config.max_outgoing,
            'min_average_activity': minimum, 'max_average_activity': maximum,
            'invariants_passed': True, 'events': f.events.copy(), 'diagnostics': f.diagnostics()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ticks', type=int, default=100000)
    parser.add_argument('--neurons', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.ticks, args.neurons, args.seed), indent=2))


if __name__ == '__main__': main()

"""Environment-only contingencies; the neural substrate never sees reward labels."""
import argparse
import json
import numpy as np
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig
from backend.encoding.sensory import SensoryEncoder


def action_experiment(seed=1, trials=2000):
    config = FabricConfig(neurons=128, populations=8, outgoing=6, max_outgoing=20, noise=.0001,
                          exploration=.2, structural_interval=1000000)
    f = NeuralFabric(config, seed)
    f.bind_actions(['approach', 'avoid'])
    frozen = NeuralFabric(config, seed); frozen.bind_actions(['approach', 'avoid'])
    encoder = SensoryEncoder(128, np.arange(64), seed)
    signals = [encoder.encode({'properties': {'color': color}}) for color in ('red', 'blue')]

    def outcome(stimulus, action, reverse=False):
        # This is environment ground truth, never passed to the encoder/selector.
        desired = ('avoid', 'approach') if reverse else ('approach', 'avoid')
        return 1. if action == desired[stimulus] else -1.

    def evaluate(brain, reverse=False):
        hits = 0
        for tick in range(200):
            stimulus = tick % 2
            brain.step(signals[stimulus], learn=False)
            action = brain.choose_action(['approach', 'avoid'], exploration=0)
            hits += outcome(stimulus, action, reverse) > 0
        return hits / 200

    baseline = evaluate(f)
    frozen_accuracy = evaluate(frozen)
    def train(reverse=False):
        for tick in range(trials):
            stimulus = int(f.rng.integers(2))
            f.step(signals[stimulus])
            action = f.choose_action(['approach', 'avoid'])
            f.reward(outcome(stimulus, action, reverse))
    train()
    trained = evaluate(f)
    train(True)
    reversed_accuracy = evaluate(f, True)
    return {'seed': seed, 'trials_per_phase': trials, 'baseline_accuracy': baseline,
            'frozen_accuracy': frozen_accuracy, 'trained_accuracy': trained,
            'reversed_accuracy': reversed_accuracy, 'control_mode': 'neural'}


def chain_experiment(seed=1, trials=2000):
    """Paired experiences build connections; application code only presents cues."""
    config = FabricConfig(neurons=64, populations=8, outgoing=12, max_outgoing=24,
                          noise=0, threshold=0, competition=0, learning_rate=.03,
                          inhibitory_fraction=0, modulatory_fraction=0, local_fraction=.2,
                          structural_interval=1000000, homeostasis_rate=0)
    f = NeuralFabric(config, seed)
    control = NeuralFabric(config, seed)
    shuffled = NeuralFabric(config, seed)
    for brain in (f, control, shuffled): brain.bind_actions(['approach', 'avoid'])
    rng = np.random.default_rng(seed)
    locations = rng.permutation(32)
    patterns = []
    for offset in (0, 4, 8):
        pattern = np.zeros(64); pattern[locations[offset:offset+4]] = .8
        patterns.append(pattern)

    def probe(brain):
        brain.activation[:] = 0
        brain.delay_buffer[:] = 0
        brain.recall(patterns[0], lookup=False)
        return (float(brain.activation[locations[4:8]].mean()),
                float(brain.activation[locations[8:12]].mean()),
                brain.choose_action(['approach', 'avoid'], exploration=0))

    untrained = probe(control)
    # Sequence order belongs to the environment, not to the graph implementation.
    def train_pairs(brain, random_order=False):
        for _ in range(trials):
            for first, second in ((0, 1), (1, 2)):
                if random_order: first, second = map(int, rng.integers(3, size=2))
                brain.activation[:] = 0; brain.delay_buffer[:] = 0
                brain.step(patterns[first], cycles=1, learn=False)
                brain.step(patterns[second], cycles=1, learn=True)
    train_pairs(f); train_pairs(shuffled, True)
    # Reward is experienced with C; A and B receive no reward directly.
    for _ in range(max(100, trials//2)):
        for brain in (f, shuffled):
            brain.activation[:] = 0; brain.delay_buffer[:] = 0
            brain.step(patterns[2], learn=False)
            brain.choose_action(['approach'], exploration=0)
            brain.reward(1)
    trained, shuffled_probe = probe(f), probe(shuffled)
    s = f.synapses
    associative = np.isin(s.source, locations[:8]) & np.isin(s.target, locations[4:12])
    s.weight[associative] = config.min_weight
    ablated = probe(f)
    return {'seed': seed, 'trials': trials, 'untrained_b': untrained[0], 'untrained_c': untrained[1],
            'trained_b': trained[0], 'trained_c': trained[1], 'trained_action': trained[2],
            'shuffled_b': shuffled_probe[0], 'shuffled_c': shuffled_probe[1],
            'ablated_b': ablated[0], 'ablated_c': ablated[1], 'lookup_assisted': False,
            'action_supervision': 'C approach execution followed by environmental reward; A/B not rewarded'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--trials', type=int, default=2000)
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--experiment', choices=['actions', 'chain', 'all'], default='actions')
    args = parser.parse_args()
    if args.trials < 1: parser.error('trials must be positive')
    result = {}
    if args.experiment in ('actions', 'all'):
        result['actions'] = [action_experiment(seed, args.trials) for seed in args.seeds]
    if args.experiment in ('chain', 'all'):
        result['chain'] = [chain_experiment(seed, args.trials) for seed in args.seeds]
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()

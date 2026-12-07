"""Stable distributed encoding of visible features, without outcome leakage."""
import hashlib
import json
import math
import numpy as np


class SensoryEncoder:
    VISIBLE = ('content', 'target', 'category', 'properties', 'biome', 'weather', 'location', 'novelty', 'consent')

    def __init__(self, neuron_count, indices, seed=0):
        self.neuron_count = neuron_count
        self.indices = np.asarray(indices, dtype=np.int32)
        self.seed = int(seed)
        if not len(self.indices) or (self.indices < 0).any() or (self.indices >= neuron_count).any():
            raise ValueError('invalid encoder indices')

    def encode(self, observation):
        def validate(value):
            if isinstance(value, float) and not math.isfinite(value): raise ValueError('nonfinite observation')
            if isinstance(value, dict):
                for child in value.values(): validate(child)
            elif isinstance(value, (list, tuple)):
                for child in value: validate(child)
        validate(observation)
        if isinstance(observation, str):
            tokens = ['text:' + word for word in observation.split()]
        elif isinstance(observation, dict):
            tokens = []
            for key in self.VISIBLE:
                value = observation.get(key)
                if value is None: continue
                if isinstance(value, dict):
                    tokens.extend(f'{key}:{k}={json.dumps(v, sort_keys=True)}' for k, v in sorted(value.items()))
                else:
                    tokens.append(f'{key}={json.dumps(value, sort_keys=True)}')
        else:
            raise ValueError('observation must be a string or dictionary')
        signal = np.zeros(self.neuron_count)
        for token in tokens:
            digest = hashlib.blake2b(f'{self.seed}:{token}'.encode(), digest_size=16).digest()
            # Multiple sparse locations per feature share representations across contexts.
            for offset in (0, 4, 8, 12):
                slot = int.from_bytes(digest[offset:offset+4], 'little') % len(self.indices)
                signal[self.indices[slot]] = .8
        return signal

"""Stable agent traits and reproducible cycle-to-cycle variation."""

import random
from dataclasses import asdict, dataclass


@dataclass
class FemalePhysiologyProfile:
    cycle_length_mean: float = 28.0
    cycle_variability: float = 1.2
    period_days: int = 5
    cramp_sensitivity: float = 0.6
    hormonal_sensitivity: float = 0.5
    baseline_libido: float = 0.5
    pain_sensitivity: float = 0.6
    seed: int = 1

    def __post_init__(self):
        if not 21 <= self.cycle_length_mean <= 35:
            raise ValueError("cycle_length_mean must be within 21-35 days")
        if not 0 <= self.cycle_variability <= 4:
            raise ValueError("cycle_variability must be within 0-4 days")
        if not 2 <= self.period_days <= 7:
            raise ValueError("period_days must be within 2-7 days")
        for name in ("cramp_sensitivity", "hormonal_sensitivity", "baseline_libido", "pain_sensitivity"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be within 0-1")

    def cycle_length_for(self, index):
        value = random.Random(self.seed + index * 7919).gauss(self.cycle_length_mean, self.cycle_variability)
        return round(max(21.0, min(35.0, value)), 2)

    def variation(self, index, signal):
        salt = sum((position + 1) * ord(char) for position, char in enumerate(signal))
        return random.Random(self.seed + index * 7919 + salt).uniform(0.72, 1.28)

    def saved_state(self):
        return asdict(self)

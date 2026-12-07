"""Smooth, normalized endocrine curves; illustrative rather than clinical."""

import math


def clamp(value):
    return max(0.0, min(1.0, value))


def peak(day, center, width):
    return math.exp(-0.5 * ((day - center) / width) ** 2)


class EndocrineSystem:
    def __init__(self, values=None):
        self.values = values or {"gnrh": 0.42, "fsh": 0.35, "lh": 0.15,
                                 "estradiol": 0.25, "progesterone": 0.1,
                                 "inhibin": 0.2, "prolactin": 0.22}
        self.update_count = 0

    def update(self, clock, immediate=False):
        day = clock.day
        ovulation = clock.ovulation_day
        index = clock.cycle_index
        profile = clock.profile
        amplitude = profile.variation(index, "hormones")
        preov = peak(day, ovulation - 1.0, 3.0)
        surge = peak(day, ovulation, 0.85)
        luteal = peak(day, ovulation + 7.0, 4.2)
        follicular_start = peak(day, 1.0, 2.6)
        targets = {
            "estradiol": 0.18 + amplitude * (0.62 * preov + 0.18 * luteal),
            "progesterone": 0.09 + amplitude * 0.76 * luteal,
            "lh": 0.12 + amplitude * 0.82 * surge,
            "fsh": 0.21 + 0.28 * follicular_start + 0.34 * surge,
            "inhibin": 0.18 + amplitude * (0.38 * preov + 0.27 * luteal),
            "prolactin": 0.22 + 0.06 * luteal,
        }
        targets["gnrh"] = (0.46 + 0.28 * surge - 0.19 * targets["progesterone"]
                           - 0.13 * targets["inhibin"])
        blend = 1.0 if immediate else 0.38
        self.values = {name: clamp(self.values[name] + blend * (clamp(value) - self.values[name]))
                       for name, value in targets.items()}
        self.update_count += 1

    def snapshot(self):
        return {name: round(value, 3) for name, value in self.values.items()}

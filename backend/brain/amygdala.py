from dataclasses import dataclass

@dataclass
class Amygdala:
    fear: float = 0.1
    curiosity: float = 0.5
    reward: float = 0.1
    stress: float = 0.1
    safety: float = 0.7

    def process(self, outcome, target=""):
        self.fear = max(0, min(1, self.fear * 0.85 + max(0, -outcome) * 0.8))
        self.stress = max(0, min(1, self.stress * 0.9 + max(0, -outcome) * 0.5))
        self.reward = max(0, min(1, self.reward * 0.85 + max(0, outcome) * 0.55))
        self.safety = max(0, min(1, self.safety * 0.96 + max(0, outcome) * 0.04 - max(0, -outcome) * 0.3))
        self.curiosity = max(0, min(1, self.curiosity * 0.98 + (0.02 if target else 0)))
        return max(abs(outcome), self.fear * 0.6, self.curiosity * 0.2)

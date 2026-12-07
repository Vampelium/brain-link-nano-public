from dataclasses import dataclass

@dataclass
class Hypothalamus:
    energy: float = 0.9
    curiosity: float = 0.5
    safety: float = 0.8
    novelty: float = 0.5

    def tick(self, interesting=False, body_burden=0.0):
        self.energy = max(0, self.energy - 0.002 - 0.0015 * body_burden)
        self.curiosity = max(0, min(1, self.curiosity + (-0.025 if interesting else 0.002)))
        self.novelty = max(0, min(1, self.novelty + (-0.03 if interesting else 0.002)))
        self.safety = min(1, self.safety + 0.001)

    def outcome(self, reward):
        if reward < 0:
            self.safety = max(0, self.safety + reward * 0.25)
        elif reward > 0:
            self.energy = min(1, self.energy + reward * 0.07)

    def restore(self):
        self.energy = min(1, self.energy + 0.55)

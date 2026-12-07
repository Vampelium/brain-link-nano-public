"""Fast reward and social motivation signals; never selects an action."""

from dataclasses import asdict, dataclass

from backend.physiology.endocrine import clamp


@dataclass
class RewardPleasureSystem:
    dopamine: float = 0.2
    serotonin: float = 0.45
    oxytocin: float = 0.2
    endogenous_opioid_activity: float = 0.2
    sexual_interest: float = 0.5
    arousal: float = 0.0
    physical_pleasure: float = 0.0
    reward_expectation: float = 0.2
    social_attraction: float = 0.2
    attachment: float = 0.2
    satisfaction: float = 0.2
    sexual_satiety: float = 0.0

    @property
    def endorphins(self):
        return self.endogenous_opioid_activity

    @property
    def pleasure(self):
        return self.physical_pleasure

    def respond(self, reward, social=False, intimate=False):
        positive = max(0.0, reward)
        self.dopamine = clamp(self.dopamine + positive * 0.42)
        self.serotonin = clamp(self.serotonin + positive * 0.05 - max(0, -reward) * 0.06)
        self.endogenous_opioid_activity = clamp(self.endogenous_opioid_activity + positive * (0.4 if intimate else 0.09))
        self.reward_expectation = clamp(self.reward_expectation * 0.9 + positive * 0.2)
        self.physical_pleasure = clamp(self.physical_pleasure * 0.4 + positive * (0.85 if intimate else 0.5))
        if social or intimate:
            self.oxytocin = clamp(self.oxytocin + positive * (0.5 if intimate else 0.22))
            self.social_attraction = clamp(self.social_attraction + positive * 0.13)
            self.attachment = clamp(self.attachment + positive * 0.06)
        if intimate and reward > 0:
            self.arousal = clamp(self.arousal + positive * 0.2)
            self.sexual_satiety = clamp(self.sexual_satiety + positive * 0.75)
            self.satisfaction = clamp(self.satisfaction + positive * 0.45)
        elif reward < 0:
            self.physical_pleasure = clamp(self.physical_pleasure + reward * 0.5)

    def tick(self, libido=None, stress=0.0, fatigue=0.0):
        for name, baseline, retention in (("dopamine", 0.2, 0.96), ("serotonin", 0.45, 0.995),
                                          ("oxytocin", 0.2, 0.97), ("endogenous_opioid_activity", 0.2, 0.96),
                                          ("social_attraction", 0.2, 0.997), ("attachment", 0.2, 0.999),
                                          ("satisfaction", 0.2, 0.997)):
            setattr(self, name, baseline + (getattr(self, name) - baseline) * retention)
        self.physical_pleasure *= 0.9
        self.arousal *= 0.96
        self.sexual_satiety *= 0.985
        if libido is not None:
            target = clamp(libido * (1 - 0.35 * stress - 0.25 * fatigue) * (1 - 0.45 * self.sexual_satiety))
            self.sexual_interest = clamp(self.sexual_interest * 0.92 + target * 0.08)

    def snapshot(self):
        return {name: round(value, 3) for name, value in asdict(self).items()}

    def legacy_snapshot(self):
        return {"dopamine": round(self.dopamine, 3), "oxytocin": round(self.oxytocin, 3),
                "endorphins": round(self.endorphins, 3), "pleasure": round(self.pleasure, 3)}

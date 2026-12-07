"""One bounded interface between a simulated body and the cognitive loop."""

from dataclasses import asdict
from backend.physiology.endocrine import EndocrineSystem, clamp, peak
from backend.physiology.interoception import InteroceptionSystem
from backend.physiology.physiology_profile import FemalePhysiologyProfile
from backend.physiology.reproductive_clock import ReproductiveClock
from backend.physiology.reproductive_state import reproductive_state
from backend.physiology.reward_pleasure import RewardPleasureSystem


class ReproductiveView:
    """Compatibility surface for the Nano dashboard and older integrations."""

    def __init__(self, physiology):
        self.body = physiology

    @property
    def day(self):
        return int(self.body.clock.day)

    @property
    def intimacy_cooldown(self):
        return self.body.intimacy_cooldown

    def set_day(self, day):
        self.body.clock.set_day(day)
        self.body.endocrine.update(self.body.clock, immediate=True)
        self.body.refresh_body(immediate=True)

    def care(self):
        self.body.apply_outcome("self_care", 0)

    def record_intimacy(self):
        self.body.intimacy_cooldown = self.body.ticks_per_day * 2

    def snapshot(self):
        body = self.body
        if not getattr(body, 'reproductive_enabled', True):
            return {"enabled": False, "day": self.day, "cycle_length": body.clock.cycle_length,
                    "period_days": 0, "phase": "disabled", "hormones": {k: 0. for k in ('estradiol','progesterone','lh','fsh')},
                    "symptoms": {k: 0. for k in ('cramps','fatigue','bloating','mood_sensitivity')},
                    "libido": body.libido, "relief": body.relief, "intimacy_cooldown": body.intimacy_cooldown,
                    "ticks_until_next_day": 0}
        hormones = body.endocrine.snapshot()
        symptoms = body.symptoms
        return {"day": self.day, "cycle_length": body.clock.cycle_length,
                "period_days": body.profile.period_days, "phase": body.clock.phase,
                "hormones": {name: hormones[name] for name in ("estradiol", "progesterone", "lh", "fsh")},
                "symptoms": {name: round(symptoms[name], 3) for name in
                             ("cramps", "fatigue", "bloating", "mood_sensitivity")},
                "libido": round(body.libido, 3), "relief": round(body.relief, 3),
                "intimacy_cooldown": body.intimacy_cooldown,
                "ticks_until_next_day": max(1, round((int(body.clock.day) + 1 - body.clock.day) * body.ticks_per_day))}


class FemalePhysiologySystem:
    def __init__(self, profile=None, ticks_per_day=50, saved=None,
                 legacy_reproductive=None, legacy_pleasure=None):
        saved = saved or {}
        self.profile = FemalePhysiologyProfile(**saved["profile"]) if "profile" in saved else (profile or FemalePhysiologyProfile())
        self.ticks_per_day = ticks_per_day
        old = legacy_reproductive or {}
        clock_state = saved.get("clock", {})
        if not clock_state and old:
            clock_state = {"day": old.get("day", 1) + old.get("tick_in_day", 0) / ticks_per_day}
        self.clock = ReproductiveClock(self.profile, **clock_state)
        self.endocrine = EndocrineSystem(saved.get("endocrine"))
        if "endocrine" not in saved:
            self.endocrine.update(self.clock, immediate=True)
        reward_state = saved.get("reward", {})
        if not reward_state and legacy_pleasure:
            reward_state = {"dopamine": legacy_pleasure.get("dopamine", 0.2),
                            "oxytocin": legacy_pleasure.get("oxytocin", 0.2),
                            "endogenous_opioid_activity": legacy_pleasure.get("endorphins", 0.2),
                            "physical_pleasure": legacy_pleasure.get("pleasure", 0.0)}
        self.reward = RewardPleasureSystem(**reward_state)
        self.relief = saved.get("relief", old.get("relief", 0.0))
        self.rest_relief = saved.get("rest_relief", 0.0)
        self.sleep_pressure = saved.get("sleep_pressure", 0.15)
        self.hunger = saved.get("hunger", 0.35)
        self.tension = saved.get("tension", 0.2)
        self.intimacy_cooldown = saved.get("intimacy_cooldown", old.get("intimacy_cooldown", 0))
        self.hour_accumulator = saved.get("hour_accumulator", 0.0)
        self.symptoms = saved.get("symptoms", {})
        self.libido = saved.get("libido", self.profile.baseline_libido)
        self.interoception = InteroceptionSystem(self)
        self.reproductive = ReproductiveView(self)
        if not self.symptoms:
            self.refresh_body(immediate=True)

    def refresh_body(self, immediate=False):
        day = self.clock.day
        index = self.clock.cycle_index
        profile = self.profile
        hormones = self.endocrine.values
        reproductive = getattr(self, 'reproductive_enabled', True)
        endocrine = getattr(self, 'endocrine_enabled', True)
        nociception = getattr(self, 'nociception_enabled', True)
        menstrual = peak(day, 1.8, 2.0) if reproductive else 0.
        premenstrual = peak(day, self.clock.cycle_length - 0.5, 3.0) if reproductive else 0.
        if not endocrine: hormones = {name: 0. for name in hormones}
        varied = lambda name: profile.variation(index, name)
        targets = {
            "cramps": (.06 + .72 * profile.cramp_sensitivity * menstrual * varied("cramps")) * (1 - .72 * self.relief),
            "fatigue": (.08 + .20 * menstrual * varied("fatigue") + .18 * premenstrual
                        + .30 * self.sleep_pressure) * (1 - .35 * self.rest_relief),
            "headache": .04 + .20 * premenstrual * varied("headache") + .07 * menstrual,
            "bloating": .03 + .32 * premenstrual * varied("bloating"),
            "breast_tenderness": .02 + .27 * hormones["progesterone"] * varied("breast_tenderness"),
            "temperature_delta": .06 + .22 * hormones["progesterone"],
            "sleep_disruption": .04 + .20 * premenstrual * varied("sleep_disruption") + .16 * self.tension,
            "appetite": .25 + .20 * premenstrual * varied("appetite") + .15 * self.hunger,
            "stress_sensitivity": .18 + .25 * premenstrual * profile.hormonal_sensitivity + .20 * self.tension,
            "mood_sensitivity": .08 + .32 * premenstrual * profile.hormonal_sensitivity * varied("mood"),
            "irritability_bias": .05 + .19 * premenstrual * profile.hormonal_sensitivity * varied("irritability"),
            "pain_sensitivity": .15 + .28 * menstrual * profile.pain_sensitivity,
        }
        targets["pain"] = (targets["cramps"] * (.38 + .55 * profile.pain_sensitivity)
                           + targets["headache"] * .28)
        if not reproductive:
            for name in ('cramps', 'bloating', 'breast_tenderness', 'mood_sensitivity', 'irritability_bias'):
                targets[name] = 0.
        if not endocrine: targets['temperature_delta'] = 0.
        if not nociception:
            for name in ('pain', 'cramps', 'headache', 'breast_tenderness', 'pain_sensitivity'): targets[name] = 0.
        elif not reproductive:
            targets['pain'] = targets['headache'] * .28
        blend = 1.0 if immediate else 0.3
        self.symptoms = {name: clamp(self.symptoms.get(name, value) * (1 - blend) + clamp(value) * blend)
                         for name, value in targets.items()}
        hormone_effect = (profile.hormonal_sensitivity * (.18 * (hormones["estradiol"] - .4)
                                                         - .10 * (hormones["progesterone"] - .3))) if endocrine and reproductive else 0.
        self.libido = clamp(profile.baseline_libido + hormone_effect - .14 * self.symptoms["pain"]
                            - .12 * self.symptoms["fatigue"] + .04 * (varied("libido") - 1))

    def tick(self, endocrine_enabled=True, cycle_enabled=True):
        hours = 24.0 / self.ticks_per_day
        day_changed = self.clock.advance(hours) if cycle_enabled else False
        self.hour_accumulator += hours
        while self.hour_accumulator >= 1.0 - 1e-9:
            self.hour_accumulator -= 1.0
            if endocrine_enabled: self.endocrine.update(self.clock)
        self.relief *= 0.997
        self.rest_relief *= 0.985
        self.sleep_pressure = clamp(self.sleep_pressure + 0.0008 + self.symptoms.get("sleep_disruption", 0) * 0.0004)
        self.hunger = clamp(self.hunger + 0.0007)
        self.tension = clamp(self.tension * 0.999)
        self.intimacy_cooldown = max(0, self.intimacy_cooldown - 1)
        self.refresh_body()
        self.reward.tick(self.libido, self.symptoms["stress_sensitivity"], self.symptoms["fatigue"])
        return day_changed

    def apply_outcome(self, action, environmental_reward):
        before_pain = self.symptoms["pain"]
        before_fatigue = self.symptoms["fatigue"]
        if action == "self_care":
            self.relief = clamp(self.relief + 0.8)
        elif action == "rest":
            self.rest_relief = clamp(self.rest_relief + 0.6)
            self.sleep_pressure = clamp(self.sleep_pressure - 0.06)
        elif action == "socialize" and environmental_reward > 0:
            self.tension = clamp(self.tension - 0.05)
        if environmental_reward < 0:
            self.tension = clamp(self.tension + abs(environmental_reward) * 0.12)
        self.refresh_body(immediate=True)
        pain_relief = max(0, before_pain - self.symptoms["pain"])
        fatigue_relief = max(0, before_fatigue - self.symptoms["fatigue"])
        body_reward = 0.75 * pain_relief + 0.32 * fatigue_relief
        total = max(-1.0, min(1.0, environmental_reward + body_reward))
        if action == "sex" and total > 0:
            self.intimacy_cooldown = self.ticks_per_day * 2
        if action == "interact" and environmental_reward > 0:
            self.hunger = clamp(self.hunger - environmental_reward * 0.2)
        return total, {"pain_relief": round(pain_relief, 4), "fatigue_relief": round(fatigue_relief, 4),
                       "body_reward": round(body_reward, 4)}

    def on_sleep(self):
        self.sleep_pressure = clamp(self.sleep_pressure - 0.55)
        self.rest_relief = clamp(self.rest_relief + 0.45)
        self.tension = clamp(self.tension * 0.7)
        self.refresh_body(immediate=True)

    def modifiers(self):
        symptoms = self.symptoms
        return {"reward_sensitivity": round(clamp(.75 + self.reward.dopamine * .45), 3),
                "stress_sensitivity": round(symptoms["stress_sensitivity"], 3),
                "threat_sensitivity": round(clamp(.7 + symptoms["pain"] * .45 + self.tension * .2), 3),
                "attention_stability": round(clamp(1 - .45 * symptoms["fatigue"] - .25 * self.sleep_pressure), 3),
                "working_memory_capacity": max(4, 7 - round(2 * symptoms["fatigue"] + self.sleep_pressure)),
                "decision_threshold": round(.1 + .18 * symptoms["fatigue"] + .12 * symptoms["pain"], 3),
                "impulse_control_cost": round(.1 + .15 * self.sleep_pressure, 3),
                "cognitive_effort": round(clamp(.25 + .35 * symptoms["fatigue"]), 3),
                "rest_motivation": round(clamp(symptoms["fatigue"] * .6 + self.sleep_pressure * .3), 3),
                "sexual_motivation": round(self.reward.sexual_interest, 3)}

    def memory_context(self):
        return {"cycle_day": round(self.clock.day, 2), "phase": self.clock.phase,
                "pain": round(self.symptoms["pain"], 3), "fatigue": round(self.symptoms["fatigue"], 3),
                "stress": round(self.symptoms["stress_sensitivity"], 3),
                "estradiol": round(self.endocrine.values["estradiol"], 3),
                "progesterone": round(self.endocrine.values["progesterone"], 3)}

    def snapshot(self):
        return {"clock": {"cycle_day": round(self.clock.day, 2),
                          "cycle_length": self.clock.cycle_length,
                          "cycle_index": self.clock.cycle_index, "phase": self.clock.phase},
                "endocrine": self.endocrine.snapshot(), "endocrine_enabled": getattr(self, 'endocrine_enabled', True),
                "reproductive_enabled": getattr(self, 'reproductive_enabled', True),
                "symptoms": {name: round(value, 3) for name, value in self.symptoms.items()},
                "reproductive_state": (reproductive_state(self.clock, self.endocrine) if getattr(self, 'reproductive_enabled', True)
                                       else {"enabled": False, "fertility_probability": 0., "ovulation_state": "disabled", "uterine_state": "disabled", "menstrual_state": "disabled"}),
                "reward": self.reward.snapshot(), "interoception": self.interoception.snapshot(),
                "modifiers": self.modifiers(), "profile": self.profile.saved_state(),
                "libido": round(self.libido, 3), "energy": round(1 - self.symptoms["fatigue"], 3),
                "sleep_pressure": round(self.sleep_pressure, 3)}

    def saved_state(self):
        return {"profile": self.profile.saved_state(), "clock": self.clock.saved_state(),
                "endocrine": self.endocrine.values, "reward": asdict(self.reward),
                "symptoms": self.symptoms, "libido": self.libido, "relief": self.relief,
                "rest_relief": self.rest_relief, "sleep_pressure": self.sleep_pressure,
                "hunger": self.hunger, "tension": self.tension,
                "intimacy_cooldown": self.intimacy_cooldown,
                "hour_accumulator": self.hour_accumulator}

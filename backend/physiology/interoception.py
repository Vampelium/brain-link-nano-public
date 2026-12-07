"""Internal sensations sent to the brain as observations."""

from backend.physiology.endocrine import clamp


class InteroceptionSystem:
    def __init__(self, physiology):
        self.physiology = physiology

    def snapshot(self):
        body = self.physiology
        symptoms = body.symptoms
        result = {"pain": round(symptoms["pain"], 3),
                "cramps": round(symptoms["cramps"], 3),
                "fatigue": round(symptoms["fatigue"], 3),
                "hunger": round(body.hunger, 3),
                "temperature": round(symptoms["temperature_delta"], 3),
                "arousal": round(body.reward.arousal, 3),
                "tension": round(body.tension, 3)}
        if not getattr(body, 'interoception_enabled', True): result = {key: 0. for key in result}
        return {**result, 'enabled': getattr(body, 'interoception_enabled', True)}

    def dominant(self):
        signal = self.snapshot()
        name, value = max(((key, value) for key, value in signal.items() if key != 'enabled'), key=lambda item: item[1])
        return {"content": f"body:{name}", "target": f"body:{name}",
                "importance": clamp(0.15 + value * 0.65), "value": value}

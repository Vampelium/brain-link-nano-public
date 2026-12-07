"""Derived reproductive context, not a fertility prediction tool."""

from backend.physiology.endocrine import clamp, peak


def reproductive_state(clock, endocrine):
    distance = abs(clock.day - clock.ovulation_day)
    fertility = clamp(0.06 + 0.84 * peak(clock.day, clock.ovulation_day, 2.2))
    if clock.phase == "menstrual":
        uterine = "shedding"
    elif clock.phase == "luteal":
        uterine = "secretory"
    else:
        uterine = "proliferative"
    return {"fertility_probability": round(fertility, 3),
            "ovulation_state": "surge" if distance <= 0.8 else "outside_surge",
            "uterine_state": uterine,
            "menstrual_state": "bleeding" if clock.phase == "menstrual" else "inactive"}

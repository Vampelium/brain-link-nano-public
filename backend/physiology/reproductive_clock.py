"""A configurable clock; one simulated day is a configured number of ticks."""


class ReproductiveClock:
    def __init__(self, profile, day=1.0, cycle_index=0, cycle_length=None):
        self.profile = profile
        self.cycle_index = cycle_index
        self.cycle_length = cycle_length or profile.cycle_length_for(cycle_index)
        self.day = float(day)

    @property
    def ovulation_day(self):
        return self.cycle_length - 14.0

    @property
    def phase(self):
        if self.day < self.profile.period_days + 1:
            return "menstrual"
        if abs(self.day - self.ovulation_day) <= 1.25:
            return "ovulatory"
        if self.day < self.ovulation_day:
            return "follicular"
        return "luteal"

    def set_day(self, day):
        if not 1 <= day < self.cycle_length + 1:
            raise ValueError("day must be within the current cycle")
        self.day = float(day)

    def advance(self, hours):
        old_day = int(self.day)
        self.day += hours / 24.0
        wrapped = False
        while self.day >= self.cycle_length + 1:
            self.day -= self.cycle_length
            self.cycle_index += 1
            self.cycle_length = self.profile.cycle_length_for(self.cycle_index)
            wrapped = True
        return wrapped or int(self.day) != old_day

    def saved_state(self):
        return {"day": self.day, "cycle_index": self.cycle_index, "cycle_length": self.cycle_length}

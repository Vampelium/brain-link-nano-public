"""Deterministic Event-Driven Virtual Clock for SimCore MicroWorlds.

Supports 1-, 7-, and 30-day virtual presets, O(1) idle skipping over scheduled
intervals, pause/resume, bounded single/multi-event stepping, and separate
persistence of virtual time vs. real monotonic elapsed phase measurements.
Guardian execution deadlines always remain tied to real `time.monotonic()`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import copy
import heapq
import time

VIRTUAL_DAY_SECONDS = 86_400.0
PRESET_VIRTUAL_DAYS: frozenset[int] = frozenset({1, 7, 30})

VALID_CLOCK_PHASES: frozenset[str] = frozenset({
    "initialized",
    "study",
    "authoring",
    "testing",
    "evaluating",
    "consolidating",
    "idle_skip",
    "paused",
    "completed",
    "stopped",
})


@dataclass(order=True)
class ScheduledVirtualEvent:
    virtual_time_s: float
    seq: int
    kind: str = field(compare=False)
    payload: dict = field(default_factory=dict, compare=False)


class VirtualClock:
    """Deterministic discrete-event virtual clock decoupled from wall-clock sleep."""

    def __init__(
        self,
        *,
        virtual_days: int = 1,
        seed: int = 101,
        forever: bool = False,
    ) -> None:
        days = int(virtual_days)
        self.forever: bool = bool(forever)
        if days < 1 or (not self.forever and days > 365):
            raise ValueError(f"virtual_days must be in 1..365, got {virtual_days!r}")
        self.virtual_days = days
        self.target_virtual_s = float(days) * VIRTUAL_DAY_SECONDS
        self.seed = int(seed)
        self._sessions_per_day: int = 3
        self._scheduled_days: int = 0

        self.virtual_time_s: float = 0.0
        self.phase: str = "initialized"
        self.paused: bool = False
        self.steps_advanced: int = 0
        self.idle_skips: int = 0
        self.idle_skipped_virtual_s: float = 0.0
        self._event_seq: int = 0
        self._queue: list[ScheduledVirtualEvent] = []

        # Separate real monotonic wall-time phase breakdown (milliseconds).
        self._created_monotonic = time.monotonic()
        self._active_started_monotonic = time.monotonic()
        self._accumulated_wall_ms: float = 0.0
        self.phase_timings_ms: dict[str, float] = {
            "setup_ms": 0.0,
            "cpe_ms": 0.0,
            "compile_ms": 0.0,
            "public_test_ms": 0.0,
            "hidden_eval_ms": 0.0,
            "consolidation_ms": 0.0,
            "clock_overhead_ms": 0.0,
        }

    def _seed_day_events(self, day: int, sessions_per_day: int) -> int:
        added = 0
        day_base = day * VIRTUAL_DAY_SECONDS
        for s_idx in range(sessions_per_day):
            # Study/practice windows at e.g. 09:00, 14:00, 19:00 virtual time
            offset = (9 + s_idx * 5) * 3600.0
            ev_t = day_base + offset
            if (self.forever or ev_t < self.target_virtual_s) and ev_t >= self.virtual_time_s:
                self.schedule(ev_t, "practice_window", {"day": day + 1, "session": s_idx + 1})
                added += 1
        # Overnight consolidation at 23:00 virtual time
        sleep_t = day_base + 23 * 3600.0
        if (self.forever or sleep_t <= self.target_virtual_s) and sleep_t >= self.virtual_time_s:
            self.schedule(sleep_t, "consolidation_window", {"day": day + 1})
            added += 1
        return added

    def _ensure_forever_schedule(self, lookahead_days: int = 7) -> int:
        """Roll the virtual schedule horizon forward in O(1) when running in `--forever` mode."""
        if not self.forever:
            return 0
        cur_day = int(self.virtual_time_s // VIRTUAL_DAY_SECONDS)
        desired_days = max(self.virtual_days, cur_day + max(2, int(lookahead_days)))
        start_day = max(self._scheduled_days, cur_day)
        added = 0
        if start_day < desired_days:
            self.target_virtual_s = max(self.target_virtual_s, float(desired_days) * VIRTUAL_DAY_SECONDS)
            for day in range(start_day, desired_days):
                added += self._seed_day_events(day, self._sessions_per_day)
            self._scheduled_days = desired_days
        else:
            self.target_virtual_s = max(
                self.target_virtual_s,
                float(max(self._scheduled_days, cur_day + 1)) * VIRTUAL_DAY_SECONDS,
            )
        return added

    def set_forever(self, enabled: bool = True) -> None:
        """Enable or disable unbounded continuous virtual-day progression."""
        self.forever = bool(enabled)
        if self.forever:
            self._queue = [ev for ev in self._queue if ev.kind != "horizon_reached"]
            heapq.heapify(self._queue)
            self._ensure_forever_schedule()
        else:
            self.target_virtual_s = float(self.virtual_days) * VIRTUAL_DAY_SECONDS

    def seed_standard_schedule(self, sessions_per_day: int = 3) -> int:
        """Populate deterministic study, practice, and overnight consolidation events."""
        sessions_per_day = max(1, min(8, int(sessions_per_day)))
        self._sessions_per_day = sessions_per_day
        if self.forever:
            self._scheduled_days = 0
            return self._ensure_forever_schedule(lookahead_days=max(7, self.virtual_days))
        added = 0
        for day in range(self.virtual_days):
            added += self._seed_day_events(day, sessions_per_day)
        self._scheduled_days = self.virtual_days
        self.schedule(self.target_virtual_s, "horizon_reached", {"virtual_days": self.virtual_days})
        added += 1
        return added

    def schedule(self, at_virtual_s: float, kind: str, payload: dict | None = None) -> int:
        raw_t = float(at_virtual_s)
        if self.forever:
            target_t = max(self.virtual_time_s, raw_t)
            self.target_virtual_s = max(self.target_virtual_s, target_t)
        else:
            target_t = max(self.virtual_time_s, min(self.target_virtual_s, raw_t))
        self._event_seq += 1
        heapq.heappush(
            self._queue,
            ScheduledVirtualEvent(target_t, self._event_seq, str(kind), copy.deepcopy(payload or {})),
        )
        return self._event_seq

    def advance_action_cost(self, virtual_seconds: float, phase: str) -> float:
        """Advance virtual time deterministically for an executed cognitive/room action."""
        if self.paused:
            return self.virtual_time_s
        t0 = time.monotonic()
        if phase in VALID_CLOCK_PHASES:
            self.phase = phase
        delta = max(0.0, float(virtual_seconds))
        nxt_time = round(self.virtual_time_s + delta, 3)
        if self.forever:
            self.virtual_time_s = nxt_time
            self._ensure_forever_schedule()
        else:
            self.virtual_time_s = min(self.target_virtual_s, nxt_time)
        self.steps_advanced += 1
        # Drop any queued schedule markers now behind current virtual_time_s
        while self._queue and self._queue[0].virtual_time_s <= self.virtual_time_s:
            heapq.heappop(self._queue)
        self.record_phase_ms("clock_overhead_ms", (time.monotonic() - t0) * 1000.0)
        return self.virtual_time_s

    def skip_idle_to_next_event(self, *, max_virtual_advance_s: float | None = None) -> dict | None:
        """Deterministically jump over idle virtual time to the next scheduled event in O(1)."""
        if self.paused:
            return None
        t0 = time.monotonic()
        if self.forever:
            self._ensure_forever_schedule()
        while self._queue and self._queue[0].virtual_time_s <= self.virtual_time_s:
            heapq.heappop(self._queue)
        if not self._queue:
            if self.virtual_time_s < self.target_virtual_s:
                jump = self.target_virtual_s - self.virtual_time_s
                if max_virtual_advance_s is not None:
                    jump = min(jump, max(0.0, float(max_virtual_advance_s)))
                self.virtual_time_s = round(self.virtual_time_s + jump, 3)
                self.idle_skips += 1
                self.idle_skipped_virtual_s = round(self.idle_skipped_virtual_s + jump, 3)
                self.steps_advanced += 1
                self.record_phase_ms("clock_overhead_ms", (time.monotonic() - t0) * 1000.0)
                return {"kind": "horizon_jump", "virtual_time_s": self.virtual_time_s, "skipped_s": jump}
            return None

        nxt = self._queue[0]
        gap = max(0.0, nxt.virtual_time_s - self.virtual_time_s)
        if max_virtual_advance_s is not None and gap > max_virtual_advance_s:
            jump = max(0.0, float(max_virtual_advance_s))
            self.virtual_time_s = round(self.virtual_time_s + jump, 3)
            self.phase = "idle_skip"
            self.idle_skips += 1
            self.idle_skipped_virtual_s = round(self.idle_skipped_virtual_s + jump, 3)
            self.steps_advanced += 1
            self.record_phase_ms("clock_overhead_ms", (time.monotonic() - t0) * 1000.0)
            return {"kind": "partial_idle_skip", "virtual_time_s": self.virtual_time_s, "skipped_s": jump}

        ev = heapq.heappop(self._queue)
        self.virtual_time_s = round(ev.virtual_time_s, 3)
        self.phase = "idle_skip"
        if gap > 0:
            self.idle_skips += 1
            self.idle_skipped_virtual_s = round(self.idle_skipped_virtual_s + gap, 3)
        self.steps_advanced += 1
        self.record_phase_ms("clock_overhead_ms", (time.monotonic() - t0) * 1000.0)
        return {
            "kind": ev.kind,
            "seq": ev.seq,
            "virtual_time_s": self.virtual_time_s,
            "skipped_s": round(gap, 3),
            "payload": ev.payload,
        }

    def pause(self) -> None:
        if not self.paused:
            self._accumulated_wall_ms += (time.monotonic() - self._active_started_monotonic) * 1000.0
            self.paused = True
            self.phase = "paused"

    def resume(self, phase: str = "authoring") -> None:
        if self.paused:
            self._active_started_monotonic = time.monotonic()
            self.paused = False
            self.phase = phase if phase in VALID_CLOCK_PHASES else "authoring"

    def record_phase_ms(self, key: str, delta_ms: float) -> None:
        if key not in self.phase_timings_ms:
            self.phase_timings_ms[key] = 0.0
        self.phase_timings_ms[key] = round(self.phase_timings_ms[key] + max(0.0, float(delta_ms)), 4)

    def total_wall_ms(self) -> float:
        live = 0.0 if self.paused else (time.monotonic() - self._active_started_monotonic) * 1000.0
        return round(self._accumulated_wall_ms + live, 3)

    @property
    def horizon_reached(self) -> bool:
        if self.forever:
            return False
        return self.virtual_time_s >= self.target_virtual_s - 1e-6

    def snapshot(self) -> dict:
        wall_ms = self.total_wall_ms()
        speedup = (
            round((self.virtual_time_s * 1000.0) / max(0.001, wall_ms), 1)
            if self.virtual_time_s > 0
            else 0.0
        )
        progress = (
            round((self.virtual_time_s % VIRTUAL_DAY_SECONDS) / VIRTUAL_DAY_SECONDS, 4)
            if self.forever
            else round(min(1.0, self.virtual_time_s / max(1.0, self.target_virtual_s)), 4)
        )
        return {
            "virtual_days_preset": self.virtual_days,
            "forever": self.forever,
            "virtual_time_s": round(self.virtual_time_s, 3),
            "target_virtual_s": round(max(self.target_virtual_s, self.virtual_time_s), 3),
            "virtual_days_elapsed": round(self.virtual_time_s / VIRTUAL_DAY_SECONDS, 4),
            "progress_ratio": progress,
            "phase": self.phase,
            "paused": self.paused,
            "steps_advanced": self.steps_advanced,
            "idle_skips": self.idle_skips,
            "idle_skipped_virtual_s": round(self.idle_skipped_virtual_s, 3),
            "queued_events": len(self._queue),
            "real_wall_ms": wall_ms,
            "phase_timings_ms": {k: round(v, 3) for k, v in self.phase_timings_ms.items()},
            "effective_virtual_speedup_x": speedup,
        }

    def saved_state(self) -> dict:
        return {
            "virtual_days": self.virtual_days,
            "forever": self.forever,
            "sessions_per_day": self._sessions_per_day,
            "scheduled_days": self._scheduled_days,
            "seed": self.seed,
            "virtual_time_s": self.virtual_time_s,
            "phase": self.phase,
            "paused": self.paused,
            "steps_advanced": self.steps_advanced,
            "idle_skips": self.idle_skips,
            "idle_skipped_virtual_s": self.idle_skipped_virtual_s,
            "event_seq": self._event_seq,
            "queue": [asdict(ev) for ev in sorted(self._queue)],
            "accumulated_wall_ms": self.total_wall_ms(),
            "phase_timings_ms": dict(self.phase_timings_ms),
        }

    def restore_state(self, state: dict) -> None:
        self.virtual_days = int(state.get("virtual_days", self.virtual_days))
        self.forever = bool(state.get("forever", self.forever))
        self._sessions_per_day = max(1, min(8, int(state.get("sessions_per_day", self._sessions_per_day))))
        self._scheduled_days = int(state.get("scheduled_days", self.virtual_days))
        self.target_virtual_s = float(max(self.virtual_days, self._scheduled_days)) * VIRTUAL_DAY_SECONDS
        self.seed = int(state.get("seed", self.seed))
        self.virtual_time_s = float(state.get("virtual_time_s", 0.0))
        self.phase = str(state.get("phase", "initialized"))
        self.paused = bool(state.get("paused", False))
        self.steps_advanced = int(state.get("steps_advanced", 0))
        self.idle_skips = int(state.get("idle_skips", 0))
        self.idle_skipped_virtual_s = float(state.get("idle_skipped_virtual_s", 0.0))
        self._event_seq = int(state.get("event_seq", 0))
        self._queue = [
            ScheduledVirtualEvent(
                float(item["virtual_time_s"]),
                int(item["seq"]),
                str(item["kind"]),
                copy.deepcopy(item.get("payload", {})),
            )
            for item in state.get("queue", [])
        ]
        heapq.heapify(self._queue)
        if self.forever:
            self.set_forever(True)
        self._accumulated_wall_ms = float(state.get("accumulated_wall_ms", 0.0))
        self._active_started_monotonic = time.monotonic()
        for k, v in (state.get("phase_timings_ms") or {}).items():
            self.phase_timings_ms[str(k)] = float(v)

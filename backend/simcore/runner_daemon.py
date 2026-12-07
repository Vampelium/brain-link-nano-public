"""Background MicroWorld runner process for detached/live-attached room sessions.

Executed via `python -m backend.main room start --detach` (or `--resume` / `room resume`).
Steps the MicroWorld under Guardian supervision while polling viewer/CLI control
commands (`pause`, `resume`, `step`), so read-only viewers can attach, control,
close, and reattach without ever becoming a second runner or DB writer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import traceback

from backend.guardian.audit import utc_iso
from backend.guardian.supervisor import GuardianSupervisor
from backend.simcore.memory_store import SharedKnowledgeCoordinator
from backend.simcore.room import MicroWorld, default_runs_root
from backend.simcore.scheduler import RoomInspectionClient


def _log_daemon_message(log_path: Path, message: str) -> None:
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{utc_iso()}] {message}\n")
    except Exception:
        pass


def _warm_embodiment_bridge_on_resume(room: MicroWorld, runs_root: Path) -> None:
    """Seed `room.embodiment_bridge` from recent `events.jsonl` tail when resuming an older run."""
    client = RoomInspectionClient(runs_root=runs_root, guardian=room.guardian)
    snap = room.snapshot()
    vdays = float(snap.get("clock", {}).get("virtual_days_elapsed", 0.0) or 0.0)
    sleep_cyc = int(room.workstation.sleep_cycles)
    effective_days = max(int(vdays), sleep_cyc // 2)
    cyc_len = max(1, int(room.embodiment_bridge.physiology.clock.cycle_length))
    room.embodiment_bridge.physiology.reproductive.set_day(1 + (effective_days % cyc_len))

    tail_evs = client._read_jsonl_tail(room.events_path, max_bytes=262_144, limit=48)
    for ev in tail_evs:
        if client._apply_room_event_to_bridge(room.embodiment_bridge, ev, snap):
            room.embodiment_bridge.publish_telemetry(room_snapshot=snap)


def main() -> int:
    parser = argparse.ArgumentParser(description="Background MicroWorld runner")
    parser.add_argument("--lesson", default="python-repair")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--virtual-days", type=int, default=1)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--guardian-dir", default=None)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--forever", action="store_true")
    parser.add_argument("--internet-read", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--step-delay-ms", type=int, default=150)
    args = parser.parse_args()

    sup = GuardianSupervisor(args.guardian_dir)
    runs_root = Path(default_runs_root() if not args.runs_dir else args.runs_dir).resolve()
    run_dir = runs_root / args.run_id
    log_path = run_dir / "runner_daemon.log"
    coord = SharedKnowledgeCoordinator(runs_root / "shared_knowledge.json")

    try:
        if args.resume and (run_dir / "checkpoint.json").exists():
            room, _ = MicroWorld.recover_from_checkpoint(run_dir, guardian=sup, coordinator=coord)
            if args.forever:
                room.forever = True
                room._deadline_monotonic = None
                room.clock.set_forever(True)
            if args.internet_read:
                room.allow_internet_read = True
            if not (run_dir / "telemetry_series.jsonl").exists():
                _warm_embodiment_bridge_on_resume(room, runs_root)
            if args.paused:
                room.pause()
            else:
                room.lifecycle_state = "running"
                room.stop_reason = None
                room.clock.resume("authoring")
                room._emit_event(
                    "CLOCK",
                    f"Resumed background runner at attempt {room.attempts_used} (stage={room.stage}, forever={room.forever})",
                    {"attempts_used": room.attempts_used, "forever": room.forever},
                )
                room.save_checkpoint()
                room._publish_snapshot()
        else:
            room = MicroWorld(
                lesson=args.lesson,
                seed=args.seed,
                virtual_days=args.virtual_days,
                run_id=args.run_id,
                runs_root=runs_root,
                max_attempts=args.max_attempts,
                wall_deadline_s=180.0,
                forever=args.forever,
                allow_internet_read=args.internet_read,
                guardian=sup,
                coordinator=coord,
            )
            if args.paused:
                room.pause()

        idle_deadline = None if room.forever else (time.monotonic() + 300.0)
        while idle_deadline is None or time.monotonic() < idle_deadline:
            try:
                sup.heartbeat()
                room.poll_control_commands()
                if not room._check_external_stops_and_deadlines():
                    break
                if room.lifecycle_state in ("completed", "failed", "blocked", "stopped", "archived"):
                    break
                if room.lifecycle_state == "paused":
                    time.sleep(0.05)
                    continue
                res = room.step_once()
                if res.get("done"):
                    break
            except (PermissionError, OSError) as io_err:
                _log_daemon_message(log_path, f"Transient OS I/O contention recovered: {io_err!r}")
                if not room.forever:
                    raise
                time.sleep(0.25)
                continue

            if args.step_delay_ms > 0:
                time.sleep(args.step_delay_ms / 1000.0)
        return 0
    except Exception:
        _log_daemon_message(log_path, "Unhandled daemon exception:\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    raise SystemExit(main())

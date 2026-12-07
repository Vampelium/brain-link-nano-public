"""SimCore Scheduler, Multi-Room Session Coordinator, and Viewer Control Client.

Workstation default is 1 active offline Python room (`max_active_rooms=1`).
Supports bounded parallel rooms (e.g., 2 concurrent Python rooms or heterogeneous
World A / Python, World B / Rust, World C / JavaScript) with isolated guest
lifecycles, workspaces, seeds, checkpoints, virtual clocks, and grades, sharing
knowledge exclusively through `SharedKnowledgeCoordinator`.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import secrets
import time

from backend.cpe.engine import CognitiveProcessingEngine
from backend.guardian.audit import atomic_write_json, file_lock, utc_iso
from backend.guardian.supervisor import GuardianSupervisor, get_default_guardian
from backend.physiology.endocrine import clamp
from backend.simcore.adapters import create_language_adapter
from backend.simcore.embodied_mind_bridge import RoomEmbodimentBridge
from backend.simcore.evaluator import IndependentEvaluator
from backend.simcore.memory_store import SharedKnowledgeCoordinator
from backend.simcore.room import MicroWorld, default_runs_root
from backend.simcore.tasks import get_lesson_spec


WORLD_LABELS: tuple[str, ...] = ("World A", "World B", "World C", "World D")


class SimCore:
    """Bounded session scheduler and multi-room coordinator."""

    def __init__(
        self,
        *,
        runs_root: str | Path | None = None,
        guardian: GuardianSupervisor | None = None,
        coordinator: SharedKnowledgeCoordinator | None = None,
        max_active_rooms: int = 1,  # Single-room offline Python default!
    ) -> None:
        self.runs_root = Path(runs_root or default_runs_root()).resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.guardian = guardian or get_default_guardian()
        self.coordinator = coordinator or SharedKnowledgeCoordinator(self.runs_root / "shared_knowledge.json")
        self.max_active_rooms = max(1, min(4, int(max_active_rooms)))
        self.rooms: dict[str, MicroWorld] = {}

    def create_room(
        self,
        *,
        lesson: str = "python-repair",
        seed: int = 101,
        virtual_days: int = 1,
        run_id: str | None = None,
        world_label: str | None = None,
        max_attempts: int | None = None,
        wall_deadline_s: float = 60.0,
        forever: bool = False,
        learning_enabled: bool = True,
        allow_internet_read: bool = False,
        author_mode: str = "cpe_native",
    ) -> MicroWorld:
        active = [
            r for r in self.rooms.values()
            if r.lifecycle_state in ("ready", "running", "paused")
        ]
        q_pos = max(0, len(active) - self.max_active_rooms + 1) if len(active) >= self.max_active_rooms else 0
        w_label = world_label or WORLD_LABELS[len(self.rooms) % len(WORLD_LABELS)]
        room = MicroWorld(
            lesson=lesson,
            seed=seed,
            virtual_days=virtual_days,
            run_id=run_id,
            world_label=w_label,
            runs_root=self.runs_root,
            max_attempts=max_attempts,
            wall_deadline_s=wall_deadline_s,
            forever=forever,
            learning_enabled=learning_enabled,
            allow_internet_read=allow_internet_read,
            author_mode=author_mode,
            guardian=self.guardian,
            evaluator=IndependentEvaluator(self.guardian, max_hidden_submissions=2),
            coordinator=self.coordinator,
            queue_position=q_pos,
        )
        self.rooms[room.run_id] = room
        self._write_session_index()
        return room

    def run_parallel_rooms(self, room_specs: list[dict], *, max_workers: int | None = None) -> dict:
        """Execute multiple isolated MicroWorld rooms concurrently within `max_active_rooms`."""
        limit = min(self.max_active_rooms, max_workers or self.max_active_rooms)
        created_rooms: list[MicroWorld] = []
        for idx, spec in enumerate(room_specs):
            label = spec.get("world_label") or WORLD_LABELS[idx % len(WORLD_LABELS)]
            rm = self.create_room(
                lesson=spec["lesson"],
                seed=int(spec.get("seed", 101 + idx * 101)),
                virtual_days=int(spec.get("virtual_days", 1)),
                run_id=spec.get("run_id"),
                world_label=label,
                max_attempts=int(spec.get("max_attempts", 4)),
                wall_deadline_s=float(spec.get("wall_deadline_s", 45.0)),
                learning_enabled=bool(spec.get("learning_enabled", True)),
                author_mode=str(spec.get("author_mode", "cpe_native")),
            )
            rm.queue_position = max(0, idx - limit + 1)
            rm._publish_snapshot()
            created_rooms.append(rm)

        t0 = time.monotonic()
        results: dict[str, dict] = {}
        with ThreadPoolExecutor(max_workers=max(1, limit)) as pool:
            fut_map = {pool.submit(rm.run_to_completion): rm for rm in created_rooms}
            for fut in as_completed(fut_map):
                rm = fut_map[fut]
                rm.queue_position = 0
                rm._publish_snapshot()
                results[rm.run_id] = fut.result()

        self._write_session_index()
        return {
            "parallel_rooms_count": len(created_rooms),
            "max_active_rooms": limit,
            "elapsed_wall_ms": round((time.monotonic() - t0) * 1000.0, 3),
            "shared_knowledge": self.coordinator.snapshot(),
            "rooms": results,
        }

    def run_adapter_conformance(self) -> dict:
        """Verify Python, Rust, and JavaScript adapters pass identical execution, grading, and shutdown contracts."""
        report: dict[str, dict] = {}
        conformance_cases = (
            ("python", "python-repair"),
            ("rust", "rust-repair"),
            ("javascript", "js-repair"),
        )
        for lang, lesson_id in conformance_cases:
            lesson = get_lesson_spec(lesson_id)
            adapter = create_language_adapter(lang, self.guardian)
            probe = adapter.probe_toolchain()
            # 1. Faulty starter must finish execution and fail public test cleanly
            initial_pub = adapter.run_public_tests(
                run_id=f"conf-{lang}",
                lesson=lesson,
                files=lesson.starter_files,
            )
            # 2. Run full MicroWorld repair + independent hidden evaluation
            rm = self.create_room(
                lesson=lesson_id,
                seed=700 + len(report),
                virtual_days=1,
                world_label=f"Conformance/{lang}",
            )
            final_snap = rm.run_to_completion()
            # 3. Shutdown contract: after shutdown(), further test calls return cancelled
            shut = adapter.shutdown()
            post_shut = adapter.run_public_tests(
                run_id=f"conf-{lang}",
                lesson=lesson,
                files=lesson.starter_files,
            )
            passed_conf = (
                probe["available"]
                and initial_pub.execution_state == "finished"
                and not initial_pub.all_passed
                and final_snap["verified"]
                and shut.get("closed") is True
                and post_shut.execution_state == "cancelled"
            )
            report[lang] = {
                "conformance_passed": passed_conf,
                "toolchain": probe,
                "starter_failed_as_expected": not initial_pub.all_passed,
                "room_verified": final_snap["verified"],
                "shutdown_cancelled_subsequent": post_shut.execution_state == "cancelled",
                "run_id": rm.run_id,
            }
        return {
            "all_passed": all(v["conformance_passed"] for v in report.values()),
            "adapters": report,
        }

    def _write_session_index(self) -> None:
        index_payload = {
            "updated_at_utc": utc_iso(),
            "max_active_rooms": self.max_active_rooms,
            "shared_knowledge_version": self.coordinator.version,
            "runs": [
                {
                    "run_id": rm.run_id,
                    "world_label": rm.world_label,
                    "language": rm.lesson.language,
                    "lesson_id": rm.lesson.lesson_id,
                    "lifecycle_state": rm.lifecycle_state,
                    "stage": rm.stage,
                    "verified": bool(rm.last_eval_summary and rm.last_eval_summary.get("verified")),
                    "virtual_time_s": round(rm.clock.virtual_time_s, 2),
                    "wall_ms": rm.clock.total_wall_ms(),
                    "public_test_runs": rm.public_test_runs,
                    "queue_position": rm.queue_position,
                }
                for rm in self.rooms.values()
            ],
        }
        atomic_write_json(self.runs_root / "session_index.json", index_payload)


class RoomInspectionClient:
    """Pure read-only snapshot/event reader and control-command sender for CLI & TUI viewers.

    Never instantiates a MicroWorld, database writer, or runner, and never writes into a
    run directory during telemetry inspection! When attaching to a room launched before
    `mind_telemetry.json` / `body_telemetry.json` existed, seamlessly synthesizes live
    coupled Body + Mind telemetry in memory from `snapshot.json`, `room_cpe`, and `events.jsonl`.
    """

    def __init__(self, runs_root: str | Path | None = None, guardian: GuardianSupervisor | None = None) -> None:
        self.runs_root = Path(runs_root or default_runs_root()).resolve()
        self.guardian = guardian or get_default_guardian()
        self.cursors_dir = self.runs_root / "_viewer_cursors"
        self._fallback_states: dict[str, dict] = {}

    def list_runs(self) -> list[dict]:
        if not self.runs_root.exists():
            return []
        items: list[dict] = []
        snap_files: list[tuple[float, Path]] = []
        for snap_file in self.runs_root.glob("*/snapshot.json"):
            try:
                snap_files.append((snap_file.stat().st_mtime, snap_file))
            except OSError:
                continue
        for _, snap_file in sorted(snap_files, key=lambda pair: pair[0], reverse=True):
            s = self._read_json_with_retry(snap_file)
            if not isinstance(s, dict) or "run_id" not in s:
                continue
            items.append({
                "run_id": s["run_id"],
                "world_label": s.get("world_label", "World A"),
                "language": s.get("language", "python"),
                "lesson_id": s.get("lesson", {}).get("lesson_id", "?"),
                "lifecycle_state": s.get("lifecycle_state", "unknown"),
                "stage": s.get("stage", "?"),
                "evaluation_state": s.get("evaluation_state", "ungraded"),
                "verified": bool(s.get("verified", False)),
                "virtual_time_s": s.get("clock", {}).get("virtual_time_s", 0.0),
                "wall_ms": s.get("clock", {}).get("real_wall_ms", 0.0),
                "public_test_runs": s.get("budgets", {}).get("public_test_runs", 0),
                "hidden_submissions": s.get("budgets", {}).get("hidden_submissions_used", 0),
                "queue_position": s.get("queue_position", 0),
                "snapshot_epoch": float(s.get("snapshot_epoch", 0.0) or 0.0),
            })
        items.sort(
            key=lambda r: (
                1 if r.get("lifecycle_state") in ("running", "paused", "ready") else 0,
                float(r.get("snapshot_epoch", 0.0)),
            ),
            reverse=True,
        )
        return items

    def read_snapshot(self, run_id: str | None = None) -> dict | None:
        if run_id is None:
            runs = self.list_runs()
            if not runs:
                return None
            run_id = runs[0]["run_id"]
        snap = self._read_json_with_retry(self.runs_root / str(run_id) / "snapshot.json")
        if snap is None:
            return None
        age_s = max(0.0, round(time.time() - float(snap.get("snapshot_epoch", time.time())), 2))
        snap["data_age_s"] = age_s
        return snap

    def _read_json_with_retry(self, path: Path) -> dict | None:
        if not path.exists():
            return None
        for attempt in range(10):
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (PermissionError, OSError, json.JSONDecodeError):
                if attempt == 9:
                    return None
                time.sleep(0.01)
        return None

    def _read_jsonl_tail(self, path: Path, *, max_bytes: int = 262_144, limit: int = 200) -> list[dict]:
        """Read the tail of a large append-only `.jsonl` file in O(1) time without scanning from byte 0."""
        if not path.exists():
            return []
        raw = b""
        offset = 0
        for attempt in range(8):
            try:
                with open(path, "rb") as f:
                    f.seek(0, os.SEEK_END)
                    size = f.tell()
                    offset = max(0, size - max(4096, int(max_bytes)))
                    f.seek(offset, os.SEEK_SET)
                    raw = f.read()
                break
            except (PermissionError, OSError):
                if attempt == 7:
                    return []
                time.sleep(0.01)
        if not raw:
            return []
        lines = raw.decode("utf-8", errors="replace").splitlines()
        if offset > 0 and lines:
            # Drop potentially truncated leading line when seeking into mid-file
            lines = lines[1:]
        records: list[dict] = []
        for ln in lines:
            s = ln.strip()
            if not s:
                continue
            try:
                records.append(json.loads(s))
            except Exception:
                continue
        return records[-max(1, int(limit)) :]

    def _load_cpe_with_retry(self, rdir: Path, *, fallback_seed: int) -> tuple[CognitiveProcessingEngine, int]:
        cpe_json = rdir / "room_cpe.cpe.json"
        if cpe_json.exists():
            for attempt in range(8):
                try:
                    mtime_ns = cpe_json.stat().st_mtime_ns
                    cpe = CognitiveProcessingEngine.load_checkpoint(rdir / "room_cpe")
                    return cpe, mtime_ns
                except (PermissionError, OSError, ValueError, KeyError, EOFError):
                    if attempt < 7:
                        time.sleep(0.015)
        return CognitiveProcessingEngine(seed=fallback_seed), 0

    @staticmethod
    def _apply_room_event_to_bridge(bridge: RoomEmbodimentBridge, ev: dict, snap: dict) -> bool:
        """Replay a single `events.jsonl` record into the in-memory `RoomEmbodimentBridge`.

        Returns True when the event represents an observable physiological/cognitive step
        worthy of recording a sparkline series point.
        """
        cat = str(ev.get("category", ""))
        summary = str(ev.get("summary", ""))
        detail = ev.get("detail") if isinstance(ev.get("detail"), dict) else {}

        if cat == "CPE" and ("PC Browser" in summary or "Web search" in summary):
            query = str(detail.get("query") or "docs")
            found = 1 if (detail.get("source_url") or ("->" in summary and "0 matching" not in summary)) else 0
            m_sigs = re.search(r"sigs=(\d+)", summary)
            new_sigs = int(m_sigs.group(1)) if m_sigs else (1 if found else 0)
            bridge.on_study_or_search(
                query=query,
                found_docs=found,
                new_sigs=new_sigs,
                workstation_pos=[4, 2],
            )
            return True

        if cat == "DIFF" and ("[VS Code]" in summary or "applied " in summary):
            op = str(detail.get("operator") or "vscode_edit")
            files_mod = detail.get("files_modified") or ["app/server.py"]
            vsc_errs = int(detail.get("vscode_errors", 0) or 0)
            bridge.on_vscode_edit(
                operator_name=op,
                files_count=max(1, len(files_mod)),
                vscode_errors=vsc_errs,
                workstation_pos=[4, 2],
            )
            if isinstance(detail.get("cpe_trace"), dict):
                bridge.cpe.cycle_traces.append(detail["cpe_trace"])
            return False

        if cat == "TESTS":
            op = str(detail.get("operator") or "public_suite")
            att_id = str(detail.get("attempt_id") or "")
            tail_num = att_id.rsplit("-", 1)[-1] if "-" in att_id else ""
            att_num = int(tail_num) if tail_num.isdigit() else int(snap.get("budgets", {}).get("attempts_used", 1))
            if "passed" in detail and "total" in detail:
                passed, total = int(detail["passed"]), max(1, int(detail["total"]))
            else:
                m = re.search(r"\((\d+)/(\d+)\)|(\d+)/(\d+)\s+public", summary)
                if m:
                    g1, g2, g3, g4 = m.groups()
                    passed = int(g1 if g1 is not None else g3)
                    total = max(1, int(g2 if g2 is not None else g4))
                else:
                    passed, total = 0, 5
            diags = detail.get("diagnostics") or []
            exc_cnt = sum(1 for d in diags if "EXC " in str(d))
            exc_free = total if passed == total else max(0, total - exc_cnt)
            bridge.on_test_or_eval_result(
                attempt_num=att_num,
                operator_name=op,
                passed_count=passed,
                total_count=total,
                exception_free=exc_free,
                verified=False,
            )
            return True

        if cat == "EVAL":
            v_info = detail.get("verdict") if isinstance(detail.get("verdict"), dict) else {}
            verified = bool(detail.get("verified", False))
            passed = int(v_info.get("passed_cases", 1 if verified else 0))
            total = max(1, int(v_info.get("total_cases", 1)))
            bridge.on_test_or_eval_result(
                attempt_num=int(snap.get("budgets", {}).get("attempts_used", 1)),
                operator_name=str(snap.get("cpe_summary", {}).get("last_operator") or "submit_eval"),
                passed_count=passed,
                total_count=total,
                exception_free=passed,
                verified=verified,
            )
            return True

        if cat == "CLOCK" and "Sleep Mat" in summary:
            sc = int(detail.get("sleep_cycles") or snap.get("workstation", {}).get("sleep_cycles", 1) or 1)
            bridge.on_sleep_consolidation(sleep_cycle=sc, sleep_pos=[7, 3])
            return True

        if cat == "CLOCK" and "drank water" in summary:
            bridge.on_drink_water(workstation_pos=[7, 2])
            return True

        if cat == "CLOCK" and "ate meal" in summary:
            bridge.on_eat_meal(workstation_pos=[7, 2])
            return True

        if cat == "CLOCK" and "relieved bladder" in summary:
            bridge.on_use_restroom(workstation_pos=[2, 3])
            return True

        if cat == "CLOCK" and "Self-care" in summary:
            bridge.on_self_care_stretch(workstation_pos=[2, 3])
            return True

        return False

    def _get_or_update_live_fallback(self, run_id: str, snap: dict) -> dict:
        """Synthesize and incrementally advance read-only Mind + Body telemetry for pre-bridge runs."""
        rdir = self.runs_root / str(run_id)
        st = self._fallback_states.get(run_id)
        seed = int(snap.get("seed", 101) or 101)
        vdays = float(snap.get("clock", {}).get("virtual_days_elapsed", 0.0) or 0.0)
        sleep_cyc = int((snap.get("workstation") or {}).get("sleep_cycles", 0) or 0)
        effective_days = max(int(vdays), sleep_cyc // 2)

        if st is None:
            cpe, cpe_mtime = self._load_cpe_with_retry(rdir, fallback_seed=seed)
            bridge = RoomEmbodimentBridge(run_dir=rdir, run_id=run_id, seed=seed, cpe=cpe)
            cyc_len = max(1, int(bridge.physiology.clock.cycle_length))
            bridge.physiology.reproductive.set_day(1 + (effective_days % cyc_len))

            series: deque[dict] = deque(maxlen=80)
            tail_evs = self._read_jsonl_tail(rdir / "events.jsonl", max_bytes=262_144, limit=56)
            max_seq = int(snap.get("event_seq", 0) or 0)
            for ev in tail_evs:
                ev_seq = int(ev.get("seq", 0) or 0)
                max_seq = max(max_seq, ev_seq)
                if self._apply_room_event_to_bridge(bridge, ev, snap):
                    _, _, pt = bridge.build_payloads(room_snapshot=snap, advance_series=True)
                    if pt is not None:
                        series.append(pt)

            ws = snap.get("workstation") or {}
            if "fatigue" in ws:
                bridge.body.fatigue = clamp(0.65 * bridge.body.fatigue + 0.35 * float(ws["fatigue"]))
            if isinstance(ws.get("agent_pos"), list) and len(ws["agent_pos"]) == 2:
                bridge.body.posture["position"] = list(ws["agent_pos"])

            mind_p, body_p, pt_final = bridge.build_payloads(
                room_snapshot=snap,
                advance_series=(len(series) == 0),
            )
            if pt_final is not None:
                series.append(pt_final)

            st = {
                "bridge": bridge,
                "series": series,
                "last_event_seq": max_seq,
                "last_cpe_mtime_ns": cpe_mtime,
                "last_snapshot_epoch": float(snap.get("snapshot_epoch", 0.0) or 0.0),
                "mind": mind_p,
                "body": body_p,
            }
            self._fallback_states[run_id] = st
        else:
            bridge = st["bridge"]
            series = st["series"]
            cpe_json = rdir / "room_cpe.cpe.json"
            if cpe_json.exists():
                try:
                    mtime_ns = cpe_json.stat().st_mtime_ns
                except OSError:
                    mtime_ns = st["last_cpe_mtime_ns"]
                if mtime_ns != st["last_cpe_mtime_ns"]:
                    saved_payload = self._read_json_with_retry(cpe_json)
                    if isinstance(saved_payload, dict) and isinstance(saved_payload.get("engine"), dict):
                        kept_traces = list(bridge.cpe.cycle_traces)[-12:]
                        kept_acts = {k: sub.activation_level for k, sub in bridge.cpe.subsystems.items()}
                        bridge.cpe.restore_state(saved_payload["engine"])
                        for k, v in kept_acts.items():
                            if k in bridge.cpe.subsystems and bridge.cpe.subsystems[k].activation_level == 0.0:
                                bridge.cpe.subsystems[k].activation_level = v
                        if not bridge.cpe.cycle_traces and kept_traces:
                            bridge.cpe.cycle_traces.extend(kept_traces)
                        st["last_cpe_mtime_ns"] = mtime_ns

            cyc_len = max(1, int(bridge.physiology.clock.cycle_length))
            target_day = 1 + (effective_days % cyc_len)
            if int(bridge.physiology.reproductive.day) != target_day:
                bridge.physiology.reproductive.set_day(target_day)

            cur_seq = int(snap.get("event_seq", 0) or 0)
            snap_ep = float(snap.get("snapshot_epoch", 0.0) or 0.0)
            if cur_seq > st["last_event_seq"]:
                new_evs = [
                    e for e in self._read_jsonl_tail(rdir / "events.jsonl", max_bytes=131_072, limit=64)
                    if int(e.get("seq", 0) or 0) > st["last_event_seq"]
                ]
                recorded_any = False
                for ev in new_evs:
                    st["last_event_seq"] = max(st["last_event_seq"], int(ev.get("seq", 0) or 0))
                    if self._apply_room_event_to_bridge(bridge, ev, snap):
                        recorded_any = True
                st["last_event_seq"] = max(st["last_event_seq"], cur_seq)
                ws = snap.get("workstation") or {}
                if "fatigue" in ws:
                    bridge.body.fatigue = clamp(0.65 * bridge.body.fatigue + 0.35 * float(ws["fatigue"]))
                mind_p, body_p, pt = bridge.build_payloads(room_snapshot=snap, advance_series=True)
                if pt is not None and (recorded_any or not series):
                    series.append(pt)
                st["mind"] = mind_p
                st["body"] = body_p
                st["last_snapshot_epoch"] = snap_ep
            elif snap_ep != st["last_snapshot_epoch"]:
                mind_p, body_p, _ = bridge.build_payloads(room_snapshot=snap, advance_series=False)
                st["mind"] = mind_p
                st["body"] = body_p
                st["last_snapshot_epoch"] = snap_ep

        age_s = max(0.0, round(time.time() - float(snap.get("snapshot_epoch", time.time())), 2))
        mind_out = dict(st["mind"])
        body_out = dict(st["body"])
        mind_out["data_age_s"] = age_s
        body_out["data_age_s"] = age_s
        return {"mind": mind_out, "body": body_out, "series": list(st["series"])}

    def _resolve_target_run_id(self, run_id: str | None) -> str | None:
        if run_id is not None:
            return str(run_id)
        runs = self.list_runs()
        return runs[0]["run_id"] if runs else None

    def read_mind_telemetry(self, run_id: str | None = None) -> dict | None:
        rid = self._resolve_target_run_id(run_id)
        if rid is None:
            return None
        snap = self.read_snapshot(rid)
        data = self._read_json_with_retry(self.runs_root / rid / "mind_telemetry.json")
        if data is not None:
            if snap is None or (float(snap.get("snapshot_epoch", 0.0)) - float(data.get("telemetry_epoch", 0.0))) <= 5.0:
                data["data_age_s"] = max(0.0, round(time.time() - float(data.get("telemetry_epoch", time.time())), 2))
                return data
        if snap is None:
            return None
        return self._get_or_update_live_fallback(rid, snap)["mind"]

    def read_body_telemetry(self, run_id: str | None = None) -> dict | None:
        rid = self._resolve_target_run_id(run_id)
        if rid is None:
            return None
        snap = self.read_snapshot(rid)
        data = self._read_json_with_retry(self.runs_root / rid / "body_telemetry.json")
        if data is not None:
            if snap is None or (float(snap.get("snapshot_epoch", 0.0)) - float(data.get("telemetry_epoch", 0.0))) <= 5.0:
                data["data_age_s"] = max(0.0, round(time.time() - float(data.get("telemetry_epoch", time.time())), 2))
                return data
        if snap is None:
            return None
        return self._get_or_update_live_fallback(rid, snap)["body"]

    def read_telemetry_series(self, run_id: str | None = None, *, limit: int = 40) -> list[dict]:
        rid = self._resolve_target_run_id(run_id)
        if rid is None:
            return []
        lim = max(1, int(limit))
        spath = self.runs_root / rid / "telemetry_series.jsonl"
        if spath.exists():
            pts = self._read_jsonl_tail(spath, max_bytes=max(65_536, lim * 1024), limit=lim)
            if pts:
                return pts
        snap = self.read_snapshot(rid)
        if snap is None:
            return []
        return self._get_or_update_live_fallback(rid, snap)["series"][-lim:]

    def read_events(self, run_id: str, *, after_seq: int = 0, limit: int = 200) -> list[dict]:
        ev_path = self.runs_root / str(run_id) / "events.jsonl"
        if not ev_path.exists():
            return []
        lim = max(1, int(limit))
        tail = self._read_jsonl_tail(ev_path, max_bytes=max(262_144, lim * 3200), limit=lim + 64)
        events = [rec for rec in tail if int(rec.get("seq", 0)) > after_seq]
        return events[-lim:]

    def read_shared_knowledge(self) -> dict:
        sk_path = self.runs_root / "shared_knowledge.json"
        if not sk_path.exists():
            return {"version": 0, "lessons": {}, "promotion_log": [], "rejected_proposals": []}
        try:
            return json.loads(sk_path.read_text(encoding="utf-8"))
        except Exception:
            return {"version": 0, "lessons": {}, "promotion_log": [], "rejected_proposals": []}

    def load_viewer_cursor(self, run_id: str) -> dict:
        cfile = self.cursors_dir / f"{run_id}.cursor.json"
        if not cfile.exists():
            return {"scroll_offset": 0, "last_seen_seq": 0, "panel_index": 0, "filter": "ALL"}
        try:
            return json.loads(cfile.read_text(encoding="utf-8"))
        except Exception:
            return {"scroll_offset": 0, "last_seen_seq": 0, "panel_index": 0, "filter": "ALL"}

    def save_viewer_cursor(self, run_id: str, cursor_data: dict) -> None:
        self.cursors_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.cursors_dir / f"{run_id}.cursor.json", cursor_data)

    def send_room_command(self, run_id: str, action: str, *, wait_ack_s: float = 1.2) -> dict:
        """Send `pause`, `resume`, or `step` to a running room's control inbox and await ACK."""
        rdir = self.runs_root / str(run_id)
        if not (rdir / "snapshot.json").exists():
            return {"ok": False, "message": f"run {run_id!r} not found"}

        cid = f"cmd-{secrets.token_hex(5)}"
        inbox = rdir / "control_inbox.jsonl"
        ack_path = rdir / "control_acks.jsonl"
        lock_path = rdir / "control.lock"

        with file_lock(lock_path):
            fd = os.open(str(inbox), os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o600)
            try:
                os.write(
                    fd,
                    (json.dumps({"command_id": cid, "action": action, "sent_at_utc": utc_iso()}) + "\n").encode("utf-8"),
                )
            finally:
                os.close(fd)

        deadline = time.monotonic() + max(0.1, wait_ack_s)
        while time.monotonic() < deadline:
            if ack_path.exists():
                for ln in reversed(ack_path.read_text(encoding="utf-8", errors="replace").splitlines()):
                    if not ln.strip():
                        continue
                    try:
                        ack = json.loads(ln)
                        if ack.get("command_id") == cid:
                            return ack
                    except Exception:
                        continue
            time.sleep(0.05)

        # Check if run is already finished/idle (no background runner polling)
        snap = self.read_snapshot(run_id)
        state = snap.get("lifecycle_state", "unknown") if snap else "missing"
        if state in ("completed", "failed", "stopped", "blocked", "archived"):
            return {
                "ok": False,
                "command_id": cid,
                "action": action,
                "message": f"Run {run_id} is already {state} (no active runner)",
            }
        return {
            "ok": False,
            "command_id": cid,
            "action": action,
            "message": f"No active runner acknowledged {action!r} within {wait_ack_s:.1f}s (run state={state})",
        }

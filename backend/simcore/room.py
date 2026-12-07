"""MicroWorld Headless Learning Room State Machine.

Coordinates one isolated learning room with an immutable LessonSpec, ReferenceLibrary,
confined RoomWorkspace, VirtualClock, CPE decision/authoring loop, LanguageAdapter,
IndependentEvaluator, RoomMemoryStore, checkpointing, and read-only snapshot/event files.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random
import secrets
import time
import tracemalloc
from typing import Callable

from backend.cpe.engine import CPEConfig, CognitiveProcessingEngine
from backend.cpe.execution_grading import EvaluationState, ExecutionState, compute_candidate_digest
from backend.cpe.state import CandidateSolution
from backend.guardian.audit import atomic_write_json, file_lock, utc_iso
from backend.guardian.supervisor import GuardianSupervisor, get_default_guardian
from backend.persistence.checkpoints import load_checkpoint as load_fabric_checkpoint
from backend.simcore.adapters import create_language_adapter
from backend.simcore.authoring import CPECodeAuthor, SimpleScriptedBaseline
from backend.simcore.evaluator import EVAL_PROTOCOL_VERSION, EvaluationRequest, IndependentEvaluator
from backend.simcore.embodied_mind_bridge import RoomEmbodimentBridge
from backend.simcore.library import ReferenceLibrary
from backend.simcore.memory_store import RoomMemoryStore, SharedKnowledgeCoordinator, SharedKnowledgeSnapshot
from backend.simcore.open_ended_learner import OpenEndedVSCodeExplorer, compute_public_fitness, extract_technical_curiosity_queries
from backend.simcore.tasks import LessonSpec, get_lesson_spec
from backend.simcore.virtual_clock import VirtualClock
from backend.simcore.workspace import RoomWorkspace, sanitize_guest_text
from backend.simcore.workstation import WorkstationRoom

ROOT = Path(__file__).resolve().parents[2]


def default_runs_root() -> Path:
    env_p = os.environ.get("BRAINLINK_RUNS_DIR")
    if env_p:
        return Path(env_p).resolve()
    return (ROOT / "data" / "sim_runs").resolve()


class MicroWorld:
    """Single headless Virtual Learning Room state machine."""

    def __init__(
        self,
        *,
        lesson: str | LessonSpec,
        seed: int = 101,
        virtual_days: int = 1,
        run_id: str | None = None,
        world_label: str = "World A",
        runs_root: str | Path | None = None,
        max_attempts: int | None = None,
        wall_deadline_s: float = 60.0,
        forever: bool = False,
        learning_enabled: bool = True,
        allow_internet_read: bool = False,
        author_mode: str = "cpe_native",  # "cpe_native" | "scripted_baseline"
        guardian: GuardianSupervisor | None = None,
        evaluator: IndependentEvaluator | None = None,
        coordinator: SharedKnowledgeCoordinator | None = None,
        memory_store: RoomMemoryStore | None = None,
        cpe: CognitiveProcessingEngine | None = None,
        queue_position: int = 0,
        _suppress_init_emit: bool = False,
    ) -> None:
        t_setup0 = time.monotonic()
        self.lesson: LessonSpec = get_lesson_spec(lesson) if isinstance(lesson, str) else lesson
        self.seed = int(seed)
        self.world_label = str(world_label)
        self.author_mode = str(author_mode)
        if self.author_mode not in ("cpe_native", "scripted_baseline"):
            raise ValueError(f"invalid author_mode: {self.author_mode!r}")

        self.run_id = str(run_id or f"run-{self.lesson.language[:2]}-{self.seed}-{secrets.token_hex(3)}")
        self.runs_root = Path(runs_root or default_runs_root()).resolve()
        self.run_dir = self.runs_root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.snapshot_path = self.run_dir / "snapshot.json"
        self.events_path = self.run_dir / "events.jsonl"
        self.checkpoint_path = self.run_dir / "checkpoint.json"
        self.control_inbox_path = self.run_dir / "control_inbox.jsonl"
        self.control_ack_path = self.run_dir / "control_acks.jsonl"
        self.control_lock_path = self.run_dir / "control.lock"

        self.guardian = guardian or get_default_guardian()
        self.evaluator = evaluator or IndependentEvaluator(self.guardian, max_hidden_submissions=2)
        self.coordinator = coordinator
        self.shared_snapshot: SharedKnowledgeSnapshot = (
            self.coordinator.read_snapshot()
            if self.coordinator is not None
            else SharedKnowledgeSnapshot(version=0, created_at_utc=utc_iso())
        )

        self.library = ReferenceLibrary(guardian=self.guardian)
        ws_max_bytes = 32_768 if len(self.lesson.allowed_files) > 1 else 16_384
        self.workspace = RoomWorkspace(
            self.run_dir / "workspace",
            allowed_files=self.lesson.allowed_files,
            max_file_bytes=ws_max_bytes,
        )
        self.workspace.preload_starter_files(self.lesson.starter_files)

        self.forever = bool(forever)
        self.clock = VirtualClock(virtual_days=virtual_days, seed=self.seed, forever=self.forever)
        self.clock.seed_standard_schedule(sessions_per_day=3)

        self.learning_enabled = bool(learning_enabled and self.author_mode == "cpe_native")
        self.allow_internet_read = bool(allow_internet_read)
        self.memory_store = memory_store or RoomMemoryStore(learning_enabled=self.learning_enabled)
        self.cpe = cpe or CognitiveProcessingEngine(
            CPEConfig(
                neurons=256,
                populations=16,
                outgoing=16,
                max_outgoing=32,
                learning_enabled=self.learning_enabled,
                memory_enabled=self.learning_enabled,
                sandbox_mode="guardian",
            ),
            seed=self.seed,
            guardian=self.guardian,
        )
        self.adapter = create_language_adapter(self.lesson.language, self.guardian)
        self._author = CPECodeAuthor()
        self._scripted = SimpleScriptedBaseline()
        self.workstation = WorkstationRoom()
        self.workstation.vscode.sync_workspace(self.workspace, focus_file=self.lesson.entry_file)
        self._open_explorer = OpenEndedVSCodeExplorer(seed=self.seed)
        self._curiosity_rng = random.Random(self.seed + 7919)
        self.embodiment_bridge = RoomEmbodimentBridge(
            run_dir=self.run_dir,
            run_id=self.run_id,
            seed=self.seed,
            cpe=self.cpe,
        )

        default_attempts = 6 if self.lesson.task_family == "fullstack_web_chat" else 4
        self.max_attempts = max(1, int(max_attempts if max_attempts is not None else default_attempts))
        self.wall_deadline_s = max(1.0, float(wall_deadline_s))
        self._deadline_monotonic: float | None = None if self.forever else (time.monotonic() + self.wall_deadline_s)
        self.queue_position = int(queue_position)

        self.lifecycle_state: str = "ready"  # ready | running | paused | completed | failed | blocked | stopped | archived
        self.stage: str = "inspect_lesson"
        self.current_goal: str = f"Solve {self.lesson.lesson_id} ({self.lesson.entrypoint})"
        self.last_action: str = "initialized"
        self.stop_reason: str | None = None
        self.running_attempt_id: str | None = None
        self.in_flight_operation: dict | None = None

        self.attempts_used: int = 0
        self.public_test_runs: int = 0
        self.hidden_submissions: int = 0
        self.failed_operators: set[str] = set()
        self.failed_contexts_in_run: list[dict] = []
        self.last_public_result: dict | None = None
        self.last_eval_summary: dict | None = None
        self.last_chosen_operator: str | None = None
        self.last_author_provenance: str = "none"
        self.docs_read: list[str] = []
        self.searched_queries: set[str] = set()
        self.lesson_inspected: bool = False
        self.event_seq: int = 0
        self._control_cursor: int = 0
        self.peak_memory_bytes: int = 0

        self._bind_cpe_room_actions()
        toolchain_info = self.adapter.probe_toolchain()
        self.runtime_version = str(toolchain_info.get("pinned_version", "unknown"))

        self.clock.record_phase_ms("setup_ms", (time.monotonic() - t_setup0) * 1000.0)
        if not _suppress_init_emit:
            preset_lbl = "forever" if self.forever else f"{virtual_days}d"
            self._emit_event(
                "GUARDIAN",
                f"Room {self.run_id} initialized ({self.lesson.language}/{self.runtime_version}, seed={self.seed}, preset={preset_lbl})",
                {"lesson_id": self.lesson.lesson_id, "spec_digest": self.lesson.spec_digest, "shared_knowledge_v": self.shared_snapshot.version},
            )
            self._publish_snapshot()

    def _bind_cpe_room_actions(self) -> None:
        self.cpe.action.register_room_capabilities({
            "room:read_lesson": lambda _op: self.lesson.to_room_dict(),
            "room:read_docs": lambda op: self.library.read_document(str(op["doc_id"])),
            "room:web_search": lambda op: self.guardian.search_public_web_docs(
                str(op["query"]),
                run_id=self.run_id,
                session_internet_read=self.allow_internet_read,
            ),
            "room:web_read": lambda op: self.guardian.read_public_web_doc(
                str(op["url"]),
                run_id=self.run_id,
                session_internet_read=self.allow_internet_read,
            ),
            "room:list_files": lambda _op: self.workspace.list_files(),
            "room:read_file": lambda op: self.workspace.read_file(str(op["path"])),
            "room:propose_source": lambda op: self.workspace.propose_source(
                str(op["path"]),
                str(op["new_source"]),
                expected_version=op.get("expected_version"),
                expected_sha256=op.get("expected_sha256"),
                strategy=str(op.get("strategy", "propose_source")),
                author=str(op.get("author", "brain.link_cpe")),
            ),
            "room:apply_patch": lambda op: self.workspace.apply_patch(
                str(op["path"]),
                target_snippet=str(op["target_snippet"]),
                replacement_snippet=str(op["replacement_snippet"]),
                expected_version=op.get("expected_version"),
                expected_sha256=op.get("expected_sha256"),
                strategy=str(op.get("strategy", "apply_patch")),
                author=str(op.get("author", "brain.link_cpe")),
            ),
            "room:run_public_tests": lambda _op: self._exec_public_tests_handler(),
            "room:submit_candidate": lambda op: self._exec_submit_candidate_handler(str(op["attempt_id"])),
            "room:finish": lambda op: {"finished": True, "reason": str(op.get("reason", "completed"))},
            "room:abstain": lambda op: {"abstained": True, "reason": str(op.get("reason", "abstain"))},
        })

    def _exec_room_action(self, action_type: str, op_payload: dict | None = None, *, strategy: str = "room_step", provenance: str = "programmed") -> dict:
        cand = CandidateSolution(
            candidate_id=f"rcand-{self.event_seq + 1}",
            proposer="executive",
            strategy=strategy,
            action_type=action_type,
            operations=[op_payload or {}],
            verified=False,
            provenance=provenance,
        )
        self.last_action = action_type
        return self.cpe.action.execute(cand, guardian=self.guardian, run_id=self.run_id)

    def _exec_public_tests_handler(self) -> dict:
        files = self.workspace.export_files_map()
        res = self.adapter.run_public_tests(run_id=self.run_id, lesson=self.lesson, files=files)
        self.public_test_runs += 1
        self.clock.record_phase_ms("compile_ms", res.compile_ms)
        self.clock.record_phase_ms("public_test_ms", max(0.0, res.elapsed_ms - res.compile_ms))
        return {
            "execution_state": res.execution_state,
            "all_passed": res.all_passed,
            "passed_count": res.passed_count,
            "total_count": res.total_count,
            "diagnostics": list(res.diagnostics),
            "case_details": res.case_details,
            "elapsed_ms": round(res.elapsed_ms, 3),
            "compile_ms": round(res.compile_ms, 3),
            "limit_breach": res.limit_breach,
        }

    def _exec_submit_candidate_handler(self, attempt_id: str) -> dict:
        files = self.workspace.export_files_map()
        digest = compute_candidate_digest(files)
        req = EvaluationRequest(
            protocol_version=EVAL_PROTOCOL_VERSION,
            run_id=self.run_id,
            attempt_id=attempt_id,
            lesson_id=self.lesson.lesson_id,
            language=self.lesson.language,
            files=files,
            candidate_digest=digest,
        )
        t0 = time.monotonic()
        eval_resp = self.evaluator.evaluate(req)
        self.clock.record_phase_ms("hidden_eval_ms", (time.monotonic() - t0) * 1000.0)
        self.hidden_submissions += 1
        # Store sealed verdict transiently on room instance for authoritative ledger resolution
        self._latest_sealed_verdict = eval_resp.verdict
        return eval_resp.to_room_summary()

    def _emit_event(self, category: str, summary: str, detail: dict | None = None) -> dict:
        self.event_seq += 1
        rec = {
            "seq": self.event_seq,
            "timestamp_utc": utc_iso(),
            "run_id": self.run_id,
            "world": self.world_label,
            "language": self.lesson.language,
            "category": str(category),
            "virtual_time_s": round(self.clock.virtual_time_s, 3),
            "wall_ms": self.clock.total_wall_ms(),
            "summary": sanitize_guest_text(summary, max_chars=240),
            "detail": detail or {},
        }
        line = (json.dumps(rec, allow_nan=False) + "\n").encode("utf-8")
        fd = os.open(str(self.events_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
        return rec

    def _check_external_stops_and_deadlines(self) -> bool:
        """Check Guardian emergency stop, room stop, and real monotonic deadline between actions."""
        g_status = self.guardian.status()
        if g_status.get("emergency_stop"):
            self.lifecycle_state = "stopped"
            self.stage = "stopped"
            self.stop_reason = f"guardian_emergency_stop:{g_status.get('emergency_stop_reason')}"
            self.running_attempt_id = None
            self.clock.pause()
            self._emit_event("GUARDIAN", f"Halted by Guardian emergency stop ({self.stop_reason})")
            self._publish_snapshot()
            return False

        if self.run_id in g_status.get("stopped_rooms", {}):
            info = g_status["stopped_rooms"][self.run_id]
            self.lifecycle_state = "stopped"
            self.stage = "stopped"
            self.stop_reason = f"guardian_room_stop:{info.get('reason', 'operator_stop')}"
            self.running_attempt_id = None
            self.clock.pause()
            self._emit_event("GUARDIAN", f"Room stopped by Guardian ({self.stop_reason})")
            self._publish_snapshot()
            return False

        if not g_status.get("isolation_ok"):
            self.lifecycle_state = "blocked"
            self.stage = "blocked"
            self.stop_reason = f"isolation_blocked:{g_status.get('isolation_detail', {}).get('reason', 'unavailable')}"
            self.running_attempt_id = None
            self.clock.pause()
            self._emit_event("GUARDIAN", f"Room blocked: {self.stop_reason}")
            self._publish_snapshot()
            return False

        if self._deadline_monotonic is not None and time.monotonic() >= self._deadline_monotonic:
            self.lifecycle_state = "failed"
            self.stage = "stopped"
            self.stop_reason = "monotonic_wall_deadline_exceeded"
            self.running_attempt_id = None
            self._emit_event("CLOCK", "Room halted: monotonic wall-clock deadline exceeded")
            self._publish_snapshot()
            return False

        return True

    def poll_control_commands(self) -> list[dict]:
        """Process external viewer/CLI pause, resume, and bounded step commands safely."""
        if not self.control_inbox_path.exists():
            return []
        acks: list[dict] = []
        with file_lock(self.control_lock_path):
            lines = [ln for ln in self.control_inbox_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            new_lines = lines[self._control_cursor :]
            self._control_cursor = len(lines)

        for raw in new_lines:
            try:
                cmd = json.loads(raw)
            except Exception:
                continue
            cid = str(cmd.get("command_id", secrets.token_hex(4)))
            act = str(cmd.get("action", "")).lower()
            if act == "pause":
                self.pause()
                ack = {
                    "command_id": cid,
                    "action": "pause",
                    "ok": True,
                    "lifecycle_state": self.lifecycle_state,
                    "running_attempt_id": self.running_attempt_id,
                    "message": f"Paused room {self.run_id} (running_attempt={self.running_attempt_id or 'none'})",
                    "timestamp_utc": utc_iso(),
                }
            elif act == "resume":
                if self.lifecycle_state in ("stopped", "completed", "archived"):
                    ack = {
                        "command_id": cid,
                        "action": "resume",
                        "ok": False,
                        "lifecycle_state": self.lifecycle_state,
                        "message": f"Cannot resume room in terminal state {self.lifecycle_state!r}",
                        "timestamp_utc": utc_iso(),
                    }
                else:
                    self.resume()
                    ack = {
                        "command_id": cid,
                        "action": "resume",
                        "ok": True,
                        "lifecycle_state": self.lifecycle_state,
                        "message": f"Resumed room {self.run_id}",
                        "timestamp_utc": utc_iso(),
                    }
            elif act == "step":
                if self.lifecycle_state in ("stopped", "completed", "archived"):
                    ack = {
                        "command_id": cid,
                        "action": "step",
                        "ok": False,
                        "lifecycle_state": self.lifecycle_state,
                        "message": f"Cannot step finished/stopped room ({self.lifecycle_state})",
                        "timestamp_utc": utc_iso(),
                    }
                else:
                    was_paused = (self.lifecycle_state == "paused")
                    if was_paused:
                        self.clock.resume(self.clock.phase if self.clock.phase != "paused" else "authoring")
                    step_res = self.step_once(allow_when_paused=True)
                    if was_paused and self.lifecycle_state == "running":
                        self.pause()
                    ack = {
                        "command_id": cid,
                        "action": "step",
                        "ok": True,
                        "lifecycle_state": self.lifecycle_state,
                        "stage": self.stage,
                        "step_result": step_res,
                        "message": f"Stepped room {self.run_id} -> stage={self.stage}",
                        "timestamp_utc": utc_iso(),
                    }
            elif act == "set_forever":
                enabled = bool(cmd.get("forever", True))
                self.forever = enabled
                self._deadline_monotonic = None if enabled else (time.monotonic() + self.wall_deadline_s)
                self.clock.set_forever(enabled)
                self._emit_event(
                    "CLOCK",
                    f"Operator updated forever_mode={enabled} for room {self.run_id}",
                    {"forever": enabled, "virtual_days_elapsed": round(self.clock.virtual_time_s / 86400.0, 4)},
                )
                self.save_checkpoint()
                ack = {
                    "command_id": cid,
                    "action": "set_forever",
                    "ok": True,
                    "forever_mode": self.forever,
                    "lifecycle_state": self.lifecycle_state,
                    "message": f"Updated forever_mode={self.forever} on room {self.run_id}",
                    "timestamp_utc": utc_iso(),
                }
            else:
                ack = {
                    "command_id": cid,
                    "action": act,
                    "ok": False,
                    "message": f"unsupported room control command {act!r}",
                    "timestamp_utc": utc_iso(),
                }
            acks.append(ack)
            fd = os.open(str(self.control_ack_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o600)
            try:
                os.write(fd, (json.dumps(ack, allow_nan=False) + "\n").encode("utf-8"))
            finally:
                os.close(fd)
        if acks:
            self._publish_snapshot()
        return acks

    def pause(self) -> dict:
        if self.lifecycle_state in ("ready", "running"):
            self.lifecycle_state = "paused"
            self.clock.pause()
            self._emit_event(
                "CLOCK",
                f"Operator paused room (running_attempt={self.running_attempt_id or 'none'})",
                {"running_attempt_id": self.running_attempt_id},
            )
            self._publish_snapshot()
        return {"lifecycle_state": self.lifecycle_state, "running_attempt_id": self.running_attempt_id}

    def resume(self) -> dict:
        if self.lifecycle_state == "paused":
            self.lifecycle_state = "running"
            self.clock.resume("authoring")
            self._emit_event("CLOCK", "Operator resumed room")
            self._publish_snapshot()
        return {"lifecycle_state": self.lifecycle_state}

    def step_once(self, *, allow_when_paused: bool = False) -> dict:
        """Execute one bounded stage transition of the MicroWorld state machine."""
        self.poll_control_commands()
        if self.lifecycle_state in ("completed", "failed", "blocked", "stopped", "archived"):
            return {"done": True, "lifecycle_state": self.lifecycle_state, "stop_reason": self.stop_reason}
        if self.lifecycle_state == "paused" and not allow_when_paused:
            return {"done": False, "lifecycle_state": "paused", "running_attempt_id": self.running_attempt_id}

        if not self._check_external_stops_and_deadlines():
            return {"done": True, "lifecycle_state": self.lifecycle_state, "stop_reason": self.stop_reason}

        if self.lifecycle_state == "ready":
            self.lifecycle_state = "running"

        # STAGE 1: Inspect lesson, approved reference docs, and starter workspace
        if self.stage == "inspect_lesson":
            self.workstation.walk_to("bookshelf")
            self._exec_room_action("room:read_lesson", {}, strategy="read_lesson")
            for doc_id in self.lesson.reference_doc_ids:
                doc_out = self._exec_room_action("room:read_docs", {"doc_id": doc_id}, strategy="read_docs")
                if doc_out["executed"]:
                    self.docs_read.append(doc_id)
            # Also discover any operator-imported snapshots matching this language
            for doc_meta in self.library.list_documents(language=self.lesson.language):
                if doc_meta["kind"] == "imported_snapshot" and doc_meta["doc_id"] not in self.docs_read:
                    imp_out = self._exec_room_action("room:read_docs", {"doc_id": doc_meta["doc_id"]}, strategy="read_docs")
                    if imp_out["executed"]:
                        self.docs_read.append(doc_meta["doc_id"])
            self.workstation.walk_to("desk_pc", active_app="vscode")
            self._exec_room_action("room:list_files", {}, strategy="list_files")
            f_info = self._exec_room_action("room:read_file", {"path": self.lesson.entry_file}, strategy="read_file")
            self.workstation.vscode.sync_workspace(self.workspace, focus_file=self.lesson.entry_file)
            self.lesson_inspected = True
            self.clock.advance_action_cost(900.0, "study")
            self._emit_event(
                "CPE",
                f"Seated at Desk & PC: opened {len(self.workstation.vscode.open_tabs)} file(s) in VS Code & read {len(self.docs_read)} shelf doc(s)",
                {"docs_read": list(self.docs_read), "starter_sha256": f_info["output"]["sha256"][:16] if f_info["executed"] else ""},
            )
            self.stage = "baseline_public_test"
            self.save_checkpoint()
            self._publish_snapshot()
            return {"done": False, "stage": self.stage}

        # STAGE 2: Run public practice tests on untouched starter project to observe initial failure
        if self.stage == "baseline_public_test":
            self.workstation.walk_to("desk_pc", active_app="terminal")
            self._mark_inflight("room:run_public_tests", "att-baseline")
            pub_act = self._exec_room_action("room:run_public_tests", {}, strategy="baseline_probe")
            self._clear_inflight()
            pub_res = pub_act["output"] or {}
            self.last_public_result = pub_res
            self.workstation.terminal.record_command(
                "pytest public_suite [VampShell]",
                pub_res.get("execution_state", "finished"),
                f"{pub_res.get('passed_count', 0)}/{pub_res.get('total_count', 0)} passed",
            )
            self.clock.advance_action_cost(600.0, "testing")

            if pub_res.get("execution_state") in ("blocked", "cancelled"):
                self._check_external_stops_and_deadlines()
                if self.lifecycle_state not in ("blocked", "stopped"):
                    self.lifecycle_state = "blocked"
                    self.stop_reason = f"public_test_{pub_res.get('execution_state')}"
                self._publish_snapshot()
                return {"done": True, "lifecycle_state": self.lifecycle_state, "stop_reason": self.stop_reason}

            diags = pub_res.get("diagnostics", [])
            self._emit_event(
                "TESTS",
                f"Initial starter check: {pub_res.get('passed_count', 0)}/{pub_res.get('total_count', 0)} public passed"
                + (f" ({diags[0]})" if diags else ""),
                {"passed": pub_res.get("passed_count", 0), "total": pub_res.get("total_count", 0), "diagnostics": diags},
            )
            self.stage = "author_and_revise"
            self.save_checkpoint()
            self._publish_snapshot()
            return {"done": False, "stage": self.stage}

        # STAGE 3: Author candidate source/patch via CPE and run public tests
        if self.stage == "author_and_revise":
            if not self.forever and self.attempts_used >= self.max_attempts:
                self._exec_room_action("room:abstain", {"reason": "attempt_budget_exhausted"}, strategy="abstain")
                self.lifecycle_state = "failed"
                self.stage = "finished"
                self.stop_reason = "attempt_budget_exhausted"
                self._emit_event("CPE", f"Stopped: attempt budget ({self.max_attempts}) exhausted")
                self.save_checkpoint()
                self._publish_snapshot()
                return {"done": True, "lifecycle_state": self.lifecycle_state, "stop_reason": self.stop_reason}

            # 1. Autonomous Artificial Human Homeostasis (Restroom, Water, Meals, Self-Care/Stretching)
            human_actions = self.embodiment_bridge.evaluate_and_satisfy_human_needs(self.workstation)
            for h_act in human_actions:
                self.clock.advance_action_cost(float(h_act["virtual_cost_s"]), "consolidation")
                self._emit_event("CLOCK", str(h_act["summary"]), {"kind": h_act["kind"]})

            # 2. Circadian Sleep & Memory Consolidation at Sleep Mat (`Z`) when cognitive/biological fatigue rises
            if self.embodiment_bridge.needs_sleep(self.workstation.fatigue):
                self.workstation.rest_and_recover()
                self.embodiment_bridge.on_sleep_consolidation(
                    sleep_cycle=self.workstation.sleep_cycles,
                    sleep_pos=self.workstation.agent_pos,
                )
                self.clock.advance_action_cost(28_800.0, "consolidation")
                if self.learning_enabled:
                    t_c0 = time.monotonic()
                    self.cpe.consolidate(replay_count=4, replay_fabric=True)
                    self.clock.record_phase_ms("consolidation_ms", (time.monotonic() - t_c0) * 1000.0)
                self._emit_event(
                    "CLOCK",
                    f"Walked to Sleep Mat (7,3) -> 8h rest & CPE consolidation (sleep #{self.workstation.sleep_cycles})",
                    {"sleep_cycles": self.workstation.sleep_cycles, "fatigue": self.workstation.fatigue},
                )
            if human_actions or self.workstation.agent_pos != [4, 2]:
                self.workstation.walk_to("desk_pc", active_app="vscode")

            self.attempts_used += 1
            att_id = f"att-{self.run_id[-6:]}-{self.attempts_used}"
            self.running_attempt_id = att_id

            # Restore clean starter baseline when testing static operators (before open-ended VS Code scratchpad begins)
            if self._open_explorer.best_files is None:
                for rel_p, st_src in self.lesson.starter_files.items():
                    cf = self.workspace.read_file(rel_p)
                    if cf["content"] != st_src:
                        self._exec_room_action(
                            "room:propose_source",
                            {
                                "path": rel_p,
                                "new_source": st_src,
                                "expected_version": cf["version"],
                                "expected_sha256": cf["sha256"],
                                "strategy": "revert_to_starter_for_revision",
                                "author": "room_harness",
                            },
                            strategy="revert_starter",
                        )
            starter_src = self.lesson.starter_files[self.lesson.entry_file]

            t_cpe0 = time.monotonic()
            recalled = self.memory_store.retrieve_verified_strategies(
                task_family=self.lesson.task_family,
                language=self.lesson.language,
                cues=self.lesson.contract_cues,
                shared_snapshot=self.shared_snapshot,
            )

            # Workstation PC Browser & Terminal `pydoc` Study Phase (technical curiosity, zero task hardcoding)
            last_diags = (self.last_public_result or {}).get("diagnostics", [])
            doc_gw_on = bool(self.allow_internet_read or self.guardian.status().get("doc_gateway", {}).get("enabled"))
            if self.author_mode == "cpe_native" and doc_gw_on:
                self.workstation.walk_to("desk_pc", active_app="browser")
                queries = extract_technical_curiosity_queries(
                    prompt=self.lesson.prompt,
                    diagnostics=last_diags,
                    starter_files=self.lesson.starter_files,
                    discovered_modules=self.workstation.browser.discovered_modules,
                    already_searched=self.searched_queries,
                    rng=self._curiosity_rng,
                    limit=2,
                )
                for term in queries:
                    self.searched_queries.add(term)
                    self.workstation.browser.record_search(term)
                    s_act = self._exec_room_action("room:web_search", {"query": term}, strategy="web_search")
                    self.clock.advance_action_cost(300.0, "study")
                    if not s_act["executed"]:
                        self._emit_event(
                            "GUARDIAN",
                            f"PC Browser search blocked ('{term}'): {s_act.get('error', 'disabled')}",
                            {"query": term, "error": s_act.get("error")},
                        )
                        break
                    hits = s_act["output"] or []
                    if not hits:
                        self._emit_event(
                            "CPE",
                            f"PC Browser search '{term}' -> 0 matching public doc pages",
                            {"query": term},
                        )
                        continue
                    top = hits[0]
                    r_act = self._exec_room_action("room:web_read", {"url": top["url"]}, strategy="study_web_docs")
                    self.clock.advance_action_cost(450.0, "study")
                    if r_act["executed"]:
                        doc_snap = r_act["output"] or {}
                        sid = str(doc_snap.get("snapshot_id", ""))
                        if sid and sid not in self.docs_read:
                            self.docs_read.append(sid)
                        b_info = self.workstation.browser.open_doc_snapshot(doc_snap)
                        excerpt = str(doc_snap.get("content", ""))[:600]
                        self.cpe.language.interpret({"text": excerpt}, context_id=self.run_id)
                        self.cpe.language.acquire_word(
                            term,
                            concept=f"doc:{str(top.get('title', term))[:48]}",
                            context=self.lesson.language,
                        )
                        short_url = str(top["url"]).replace("https://", "")
                        self.cpe.memory.store_semantic(
                            term,
                            "documented_at",
                            short_url[:80],
                            provenance="observed",
                        )
                        self.memory_store.record_api_fact(
                            term,
                            {
                                "module": str(top.get("source", "")),
                                "symbols": b_info["new_signatures"][:4] or [term],
                                "source_url": str(top["url"]),
                                "snapshot_id": sid,
                                "sha256": str(doc_snap.get("sha256", "")),
                            },
                        )
                        for mod_name in b_info["new_modules"]:
                            if mod_name not in self.workstation.terminal.inspected_pydocs:
                                self.workstation.terminal.run_pydoc_summary(mod_name)
                        self.embodiment_bridge.on_study_or_search(
                            query=term,
                            found_docs=len(hits),
                            new_sigs=len(b_info["new_signatures"]),
                            workstation_pos=self.workstation.agent_pos,
                        )
                        mod_note = f" +mods={','.join(b_info['new_modules'])}" if b_info["new_modules"] else ""
                        self._emit_event(
                            "CPE",
                            f"PC Browser '{term}' -> {short_url} (sigs={len(b_info['new_signatures'])}{mod_note})",
                            {"query": term, "source_url": top["url"], "snapshot_id": sid},
                        )

            self.workstation.walk_to("desk_pc", active_app="vscode")
            if self.author_mode == "scripted_baseline":
                if self.attempts_used > 1:
                    self.running_attempt_id = None
                    self.lifecycle_state = "failed"
                    self.stage = "finished"
                    self.stop_reason = "scripted_baseline_failed_no_revision"
                    self._publish_snapshot()
                    return {"done": True, "lifecycle_state": "failed", "stop_reason": self.stop_reason}
                proposal = self._scripted.propose_once(self.lesson, starter_src)
            else:
                proposal = self._author.select_and_build_edit(
                    cpe=self.cpe,
                    lesson=self.lesson,
                    starter_source=starter_src,
                    failed_operators=self.failed_operators,
                    last_diagnostics=last_diags,
                    recalled_lessons=recalled,
                    context_id=f"{self.run_id}-a{self.attempts_used}",
                )
                # When static operators are exhausted, transition seamlessly into VS Code Open-Ended AST Exploration!
                if proposal["decision"] == "abstain":
                    proposal = self._open_explorer.propose_vscode_exploration_edit(
                        lesson=self.lesson,
                        current_files=self.workspace.export_files_map(),
                        workstation=self.workstation,
                        attempt_num=self.attempts_used,
                        cognitive_profile=self.embodiment_bridge.cognitive_exploration_profile(),
                    )
            self.clock.record_phase_ms("cpe_ms", (time.monotonic() - t_cpe0) * 1000.0)

            if proposal["decision"] == "abstain":
                self.running_attempt_id = None
                self._exec_room_action("room:abstain", {"reason": proposal.get("reason", "no_viable_edit")})
                self.lifecycle_state = "failed"
                self.stage = "finished"
                self.stop_reason = str(proposal.get("reason", "abstained"))
                self._emit_event("CPE", f"CPE abstained: {self.stop_reason}")
                self._publish_snapshot()
                return {"done": True, "lifecycle_state": "failed", "stop_reason": self.stop_reason}

            op_name = str(proposal["strategy_operator"])
            author_id = str(proposal.get("author", "brain.link_cpe"))
            prov = str(proposal.get("provenance", "programmed"))
            self.last_chosen_operator = op_name
            self.last_author_provenance = f"{author_id}:{prov}"

            edit_specs = proposal.get("edits") or [proposal]
            applied_metas: list[dict] = []
            edit_failed_err: str | None = None
            for espec in edit_specs:
                target_path = str(espec.get("path", self.lesson.entry_file))
                target_cur = self.workspace.read_file(target_path)
                if espec.get("decision") == "apply_patch":
                    er = self._exec_room_action(
                        "room:apply_patch",
                        {
                            "path": target_path,
                            "target_snippet": espec["target_snippet"],
                            "replacement_snippet": espec["replacement_snippet"],
                            "expected_version": target_cur["version"],
                            "expected_sha256": target_cur["sha256"],
                            "strategy": op_name,
                            "author": author_id,
                        },
                        strategy=op_name,
                        provenance=prov,
                    )
                else:
                    er = self._exec_room_action(
                        "room:propose_source",
                        {
                            "path": target_path,
                            "new_source": espec["new_source"],
                            "expected_version": target_cur["version"],
                            "expected_sha256": target_cur["sha256"],
                            "strategy": op_name,
                            "author": author_id,
                        },
                        strategy=op_name,
                        provenance=prov,
                    )
                if not er["executed"]:
                    edit_failed_err = str(er.get("error"))
                    break
                applied_metas.append(er["output"])

            if edit_failed_err is not None or not applied_metas:
                self.running_attempt_id = None
                self.failed_operators.add(op_name)
                self._emit_event("DIFF", f"Edit rejected ({op_name}): {edit_failed_err}")
                self._publish_snapshot()
                return {"done": False, "stage": self.stage}

            edit_meta = applied_metas[-1]
            self.workstation.vscode.edits_made += len(applied_metas)
            self.workstation.vscode.sync_workspace(self.workspace, focus_file=edit_meta["path"])
            vsc_errs, _ = self.workstation.vscode.total_counts()
            self.embodiment_bridge.on_vscode_edit(
                operator_name=op_name,
                files_count=len(applied_metas),
                vscode_errors=vsc_errs,
                workstation_pos=self.workstation.agent_pos,
            )
            combined_diff = "\n".join(m["diff"] for m in applied_metas if m.get("diff"))
            files_desc = (
                f"{edit_meta['path']}@v{edit_meta['new_version']}"
                if len(applied_metas) == 1
                else f"{len(applied_metas)} files ({', '.join(m['path'] for m in applied_metas[:3])}{'...' if len(applied_metas) > 3 else ''})"
            )
            self.clock.advance_action_cost(1200.0, "authoring")
            self._emit_event(
                "DIFF",
                f"Attempt {self.attempts_used} [VS Code]: {author_id} applied {op_name} -> {files_desc}",
                {
                    "attempt_id": att_id,
                    "operator": op_name,
                    "provenance": prov,
                    "author": author_id,
                    "files_modified": [m["path"] for m in applied_metas],
                    "new_sha256": edit_meta["new_sha256"],
                    "diff": combined_diff,
                    "vscode_errors": vsc_errs,
                    "cpe_trace": proposal.get("cpe_trace"),
                },
            )

            # Check stop/deadline between authoring and test execution!
            if not self._check_external_stops_and_deadlines():
                return {"done": True, "lifecycle_state": self.lifecycle_state, "stop_reason": self.stop_reason}

            self.workstation.walk_to("desk_pc", active_app="terminal")
            self._mark_inflight("room:run_public_tests", att_id)
            pub_act = self._exec_room_action("room:run_public_tests", {}, strategy=op_name, provenance=prov)
            self._clear_inflight()
            pub_res = pub_act["output"] or {}
            self.last_public_result = pub_res
            self.workstation.terminal.record_command(
                f"pytest public_suite ({op_name[:28]})",
                pub_res.get("execution_state", "finished"),
                f"{pub_res.get('passed_count', 0)}/{pub_res.get('total_count', 0)} passed",
            )
            self.workstation.add_work_fatigue(0.14)
            self.clock.advance_action_cost(900.0, "testing")

            if pub_res.get("execution_state") in ("blocked", "cancelled"):
                self.running_attempt_id = None
                self._check_external_stops_and_deadlines()
                if self.lifecycle_state not in ("blocked", "stopped"):
                    self.lifecycle_state = "blocked"
                    self.stop_reason = f"public_test_{pub_res.get('execution_state')}"
                self._publish_snapshot()
                return {"done": True, "lifecycle_state": self.lifecycle_state, "stop_reason": self.stop_reason}

            files_now = self.workspace.export_files_map()
            cand_digest = compute_candidate_digest(files_now)
            diags = pub_res.get("diagnostics", [])
            _, exc_free_cnt, _, _ = compute_public_fitness(pub_res, vsc_errs)
            self.embodiment_bridge.on_test_or_eval_result(
                attempt_num=self.attempts_used,
                operator_name=op_name,
                passed_count=int(pub_res.get("passed_count", 0)),
                total_count=int(pub_res.get("total_count", 0)),
                exception_free=exc_free_cnt,
                verified=False,
            )
            if op_name.startswith("vscode_ast_gen_"):
                self._open_explorer.record_outcome(files_now, pub_res, vsc_errs)

            if not pub_res.get("all_passed"):
                self.failed_operators.add(op_name)
                self.failed_contexts_in_run.append({
                    "operator": op_name,
                    "lesson_id": self.lesson.lesson_id,
                    "cue": self.lesson.contract_cues[1] if len(self.lesson.contract_cues) > 1 else "public_case",
                    "diagnostic": diags[0] if diags else "public_test_failed",
                })
                if self.learning_enabled:
                    self.cpe.reflect.record_failure(self.lesson.task_family, op_name, op_name)
                self.memory_store.record_observation(
                    run_id=self.run_id,
                    lesson_id=self.lesson.lesson_id,
                    task_family=self.lesson.task_family,
                    language=self.lesson.language,
                    runtime_version=self.runtime_version,
                    attempt_id=att_id,
                    strategy_operator=op_name,
                    author_provenance=self.last_author_provenance,
                    candidate_digest=cand_digest,
                    execution_state=pub_res.get("execution_state", "finished"),
                    evaluation_state=EvaluationState.UNGRADED.value,
                    verified=False,
                    verdict_id=None,
                    diagnostics=diags,
                    virtual_time_s=self.clock.virtual_time_s,
                    wall_ms=self.clock.total_wall_ms(),
                    cues=self.lesson.contract_cues,
                )
                self._emit_event(
                    "TESTS",
                    f"Attempt {self.attempts_used} ({op_name}) failed public tests ({pub_res.get('passed_count', 0)}/{pub_res.get('total_count', 0)}): {diags[0] if diags else 'failed'}",
                    {"attempt_id": att_id, "operator": op_name, "diagnostics": diags},
                )
                self.running_attempt_id = None
                self.save_checkpoint()
                self._publish_snapshot()
                return {"done": False, "stage": self.stage}

            # Public tests passed! Record unproven CandidateMemory (still ungraded / 0 correctness reward!)
            cmem = self.memory_store.store_candidate_memory(
                task_family=self.lesson.task_family,
                strategy_operator=op_name,
                language=self.lesson.language,
                runtime_version=self.runtime_version,
                precondition_cues=list(self.lesson.contract_cues),
                concept_summary=f"Candidate strategy {op_name} passed public tests on {self.lesson.task_family}",
                candidate_digest=cand_digest,
            )
            self._emit_event(
                "TESTS",
                f"Attempt {self.attempts_used} ({op_name}) passed {pub_res['passed_count']}/{pub_res['total_count']} public tests (unproven candidate memory stored)",
                {"attempt_id": att_id, "candidate_memory_id": cmem.memory_id if cmem else None, "candidate_digest": cand_digest[:16]},
            )
            if self.forever and self.evaluator.remaining_submissions(self.run_id, self.lesson.lesson_id) <= 0:
                self.running_attempt_id = None
                self.save_checkpoint()
                self._publish_snapshot()
                return {"done": False, "stage": self.stage}
            self.stage = "submit_evaluation"
            self.save_checkpoint()
            self._publish_snapshot()
            return {"done": False, "stage": self.stage}

        # STAGE 4: Submit candidate to external IndependentEvaluator (hidden suite)
        if self.stage == "submit_evaluation":
            att_id = self.running_attempt_id or f"att-{self.run_id[-6:]}-{self.attempts_used}"
            files_now = self.workspace.export_files_map()
            cand_digest = compute_candidate_digest(files_now)
            op_name = self.last_chosen_operator or "unknown_op"

            # Register this hidden evaluation attempt in CPE's authoritative AttemptVerdictLedger
            self.cpe.action.verdict_ledger.register_attempt(att_id, cand_digest, ExecutionState.RUNNING)

            self._mark_inflight("room:submit_candidate", att_id)
            self._latest_sealed_verdict = None
            sub_act = self._exec_room_action(
                "room:submit_candidate",
                {"attempt_id": att_id},
                strategy=op_name,
            )
            self._clear_inflight()
            eval_summary = sub_act["output"] or {}
            self.last_eval_summary = eval_summary
            self.clock.advance_action_cost(1500.0, "evaluating")

            ex_state = eval_summary.get("execution_state", "error")
            self.cpe.action.verdict_ledger.update_execution_state(att_id, ex_state)

            sealed_verdict = getattr(self, "_latest_sealed_verdict", None)
            resolution = (
                self.cpe.action.verdict_ledger.resolve_verdict(sealed_verdict)
                if sealed_verdict is not None
                else None
            )
            learning_claimed = (
                self.cpe.action.verdict_ledger.claim_learning_update(att_id, sealed_verdict.verdict_id)
                if (resolution is not None and resolution.learning_allowed and sealed_verdict is not None)
                else False
            )

            verified = bool(resolution.verified if resolution is not None else False)
            ev_state = resolution.evaluation_state if resolution is not None else eval_summary.get("evaluation_state", "ungraded")
            reward = resolution.correctness_reward if resolution is not None else 0.0
            v_info = eval_summary.get("verdict") or {}
            self.embodiment_bridge.on_test_or_eval_result(
                attempt_num=self.attempts_used,
                operator_name=op_name,
                passed_count=int(v_info.get("passed_cases", 0)),
                total_count=max(1, int(v_info.get("total_cases", 1))),
                exception_free=int(v_info.get("passed_cases", 0)),
                verified=verified,
            )

            self.memory_store.record_observation(
                run_id=self.run_id,
                lesson_id=self.lesson.lesson_id,
                task_family=self.lesson.task_family,
                language=self.lesson.language,
                runtime_version=self.runtime_version,
                attempt_id=att_id,
                strategy_operator=op_name,
                author_provenance=self.last_author_provenance,
                candidate_digest=cand_digest,
                execution_state=ex_state,
                evaluation_state=ev_state,
                verified=verified,
                verdict_id=sealed_verdict.verdict_id if sealed_verdict else None,
                diagnostics=[eval_summary.get("bounded_feedback", "")],
                virtual_time_s=self.clock.virtual_time_s,
                wall_ms=self.clock.total_wall_ms(),
                cues=self.lesson.contract_cues,
            )

            self._emit_event(
                "EVAL",
                f"Independent evaluation: {ev_state.upper()} (verified={verified}, reward={reward:+.2f}) — {eval_summary.get('bounded_feedback', '')}",
                eval_summary,
            )

            if verified and sealed_verdict is not None and learning_claimed:
                # Promote candidate memory -> VerifiedLesson only for native CPE (never scripted fixtures!)
                if self.learning_enabled and self.author_mode == "cpe_native":
                    t_cons0 = time.monotonic()
                    self.memory_store.mark_api_facts_verified(set(self.memory_store.learned_api_facts.keys()))
                    promoted_lesson = self.memory_store.promote_with_independent_verdict(
                        verdict=sealed_verdict,
                        lesson_id=self.lesson.lesson_id,
                        task_family=self.lesson.task_family,
                        strategy_operator=op_name,
                        language=self.lesson.language,
                        runtime_version=self.runtime_version,
                        applicability_cues=list(self.lesson.contract_cues),
                        concept_summary=f"Verified compact strategy {op_name} for {self.lesson.task_family}",
                        failed_attempts_in_run=self.failed_contexts_in_run,
                    )
                    self.cpe.learn.update_from_experience(
                        cues=[f"family={self.lesson.task_family}", f"lang={self.lesson.language}"],
                        strategy="skill_reuse",
                        chosen_action_or_answer=op_name,
                        reward=reward,
                        prediction_error=round(reward - 0.7, 4),
                        fabric=self.cpe.fabric if self.cpe.owns_fabric else None,
                        sensory_encoder=self.cpe.sensory_encoder if self.cpe.owns_fabric else None,
                        router=self.cpe.router,
                    )
                    self.cpe.skill.observe_successful_sequence(
                        ["read_lesson", op_name, "submit_candidate"],
                        [f"family={self.lesson.task_family}", *self.lesson.contract_cues[:3]],
                        reward=reward,
                        tick=self.cpe.state.tick,
                        verified=True,
                        provenance="learned",
                    )
                    self.clock.record_phase_ms("consolidation_ms", (time.monotonic() - t_cons0) * 1000.0)

                    if promoted_lesson is not None:
                        coord_res = None
                        if self.coordinator is not None:
                            coord_res = self.coordinator.submit_promotion_proposal(
                                source_room_id=self.run_id,
                                lesson_data=promoted_lesson.to_dict(),
                            )
                        self._emit_event(
                            "MEMORY",
                            f"Promoted VerifiedLesson {promoted_lesson.concept_id} (verdict={sealed_verdict.verdict_id})"
                            + (f" -> coordinator v{coord_res.get('shared_version')}" if coord_res and coord_res.get("status") == "promoted" else ""),
                            {"lesson": promoted_lesson.to_dict(), "coordinator": coord_res},
                        )

                # Advance virtual schedule cleanly across remaining virtual horizon (idle skipping + periodic consolidation)
                self._advance_virtual_schedule_to_horizon()
                self._exec_room_action("room:finish", {"reason": "verified_pass"}, strategy=op_name)
                self.running_attempt_id = None
                self.lifecycle_state = "completed"
                self.stage = "finished"
                self.stop_reason = "verified_pass"
                self.clock.phase = "completed"
                self._emit_event("CLOCK", f"Completed room {self.run_id}: verified_pass at virtual_day={self.clock.virtual_time_s / 86400.0:.2f}d")
                self.save_checkpoint()
                self._publish_snapshot()
                return {"done": True, "lifecycle_state": "completed", "stop_reason": "verified_pass"}

            # Hidden evaluation did not verify
            self.running_attempt_id = None
            self.failed_operators.add(op_name)
            rem_eval = self.evaluator.remaining_submissions(self.run_id, self.lesson.lesson_id)
            if (self.forever or (rem_eval > 0 and self.attempts_used < self.max_attempts)) and ex_state != "blocked":
                self.stage = "author_and_revise"
                self.save_checkpoint()
                self._publish_snapshot()
                return {"done": False, "stage": self.stage}

            self.lifecycle_state = "blocked" if ex_state == "blocked" else "failed"
            self.stage = "finished"
            self.stop_reason = (
                "hidden_submission_gate_exhausted"
                if eval_summary.get("oracle_gated") or rem_eval == 0
                else f"evaluation_{ev_state}"
            )
            self.save_checkpoint()
            self._publish_snapshot()
            return {"done": True, "lifecycle_state": self.lifecycle_state, "stop_reason": self.stop_reason}

        return {"done": True, "lifecycle_state": self.lifecycle_state, "stop_reason": self.stop_reason}

    def _advance_virtual_schedule_to_horizon(self) -> None:
        """Advance event-driven virtual clock across remaining scheduled windows using O(1) idle skips."""
        if self.forever or self.clock.forever:
            return
        consolidations = 0
        while not self.clock.horizon_reached:
            ev = self.clock.skip_idle_to_next_event()
            if ev is None:
                break
            if ev.get("kind") == "consolidation_window" and self.learning_enabled and consolidations < 4:
                t_c0 = time.monotonic()
                self.cpe.consolidate(replay_count=4, replay_fabric=True)
                self.clock.record_phase_ms("consolidation_ms", (time.monotonic() - t_c0) * 1000.0)
                consolidations += 1

    def run_to_completion(self, *, max_steps: int = 32) -> dict:
        """Run the bounded MicroWorld loop to completion, cancellation, or budget limit."""
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            for _ in range(max(1, int(max_steps))):
                res = self.step_once()
                _, peak = tracemalloc.get_traced_memory()
                self.peak_memory_bytes = max(self.peak_memory_bytes, int(peak))
                if res.get("done") or self.lifecycle_state == "paused":
                    break
            self._publish_snapshot()
            return self.snapshot()
        finally:
            if not was_tracing:
                tracemalloc.stop()

    def reset_room(
        self,
        *,
        new_lesson: str | LessonSpec | None = None,
        new_seed: int | None = None,
        virtual_days: int | None = None,
        keep_verified_memory: bool = True,
    ) -> dict:
        """Distinct Room Reset operation: fresh scratch workspace, clock, and unseen/new task."""
        if new_lesson is not None:
            self.lesson = get_lesson_spec(new_lesson) if isinstance(new_lesson, str) else new_lesson
        if new_seed is not None:
            self.seed = int(new_seed)

        self.adapter = create_language_adapter(self.lesson.language, self.guardian)
        self.runtime_version = str(self.adapter.probe_toolchain().get("pinned_version", "unknown"))

        # Fresh workspace allowlist & starter files
        ws_max_bytes = 32_768 if len(self.lesson.allowed_files) > 1 else 16_384
        self.workspace = RoomWorkspace(
            self.run_dir / "workspace",
            allowed_files=self.lesson.allowed_files,
            max_file_bytes=ws_max_bytes,
        )
        self.workspace.preload_starter_files(self.lesson.starter_files)

        # Fresh virtual clock
        vdays = int(virtual_days if virtual_days is not None else self.clock.virtual_days)
        self.clock = VirtualClock(virtual_days=vdays, seed=self.seed, forever=self.forever)
        self.clock.seed_standard_schedule(sessions_per_day=3)

        # Reset transient room state & candidate memories while keeping/clearing verified lessons
        mem_reset = self.memory_store.reset_transient_for_room_reset(keep_verified=keep_verified_memory)
        if not keep_verified_memory:
            self.cpe.learn.contextual_policies.clear()
            self.cpe.skill.acquired_skills.clear()
            self.cpe.skill.pattern_buffer.clear()
        self.cpe.reflect.failure_signatures.clear()

        if self.coordinator is not None:
            self.shared_snapshot = self.coordinator.read_snapshot()

        self.lifecycle_state = "ready"
        self.stage = "inspect_lesson"
        self.current_goal = f"Solve {self.lesson.lesson_id} ({self.lesson.entrypoint})"
        self.last_action = "room_reset"
        self.stop_reason = None
        self.running_attempt_id = None
        self.in_flight_operation = None
        self.attempts_used = 0
        self.public_test_runs = 0
        self.hidden_submissions = 0
        self.failed_operators.clear()
        self.failed_contexts_in_run.clear()
        self.last_public_result = None
        self.last_eval_summary = None
        self.last_chosen_operator = None
        self.docs_read.clear()
        self.searched_queries.clear()
        self._open_explorer.reset()
        self.workstation = WorkstationRoom()
        self.workstation.vscode.sync_workspace(self.workspace, focus_file=self.lesson.entry_file)
        self.lesson_inspected = False
        self._deadline_monotonic = None if self.forever else (time.monotonic() + self.wall_deadline_s)
        self._bind_cpe_room_actions()

        self._emit_event(
            "MEMORY",
            f"Room reset -> lesson={self.lesson.lesson_id} (retained_verified={mem_reset['retained_verified_lessons']}, shared_v={self.shared_snapshot.version})",
            mem_reset,
        )
        self.save_checkpoint()
        self._publish_snapshot()
        return mem_reset

    def archive_run(self, archive_root: str | Path | None = None) -> dict:
        """Distinct Run Archival operation: seals run artifacts into immutable archive manifest."""
        arch_base = Path(archive_root or (self.runs_root / "_archives")).resolve()
        arch_dir = arch_base / f"archive-{self.run_id}"
        arch_dir.mkdir(parents=True, exist_ok=True)
        snap = self.snapshot()
        manifest = {
            "archive_id": f"arch-{self.run_id}",
            "run_id": self.run_id,
            "archived_at_utc": utc_iso(),
            "final_lifecycle_state": self.lifecycle_state,
            "stop_reason": self.stop_reason,
            "lesson_id": self.lesson.lesson_id,
            "language": self.lesson.language,
            "edits_count": self.workspace.total_edits,
            "snapshot": snap,
        }
        atomic_write_json(arch_dir / "archive_manifest.json", manifest)
        self.lifecycle_state = "archived"
        self._emit_event("GUARDIAN", f"Archived run {self.run_id} -> {arch_dir.name}")
        self._publish_snapshot()
        return {"archive_id": manifest["archive_id"], "archive_dir": str(arch_dir)}

    def _mark_inflight(self, action: str, attempt_id: str) -> None:
        self.in_flight_operation = {
            "action": action,
            "attempt_id": attempt_id,
            "started_utc": utc_iso(),
        }
        self.save_checkpoint()
        self._publish_snapshot()

    def _clear_inflight(self) -> None:
        self.in_flight_operation = None

    def save_checkpoint(self) -> dict:
        cpe_base = self.run_dir / "room_cpe"
        cpe_meta = self.cpe.save_checkpoint(cpe_base)
        payload = {
            "checkpoint_version": 1,
            "run_id": self.run_id,
            "world_label": self.world_label,
            "seed": self.seed,
            "lesson_id": self.lesson.lesson_id,
            "author_mode": self.author_mode,
            "forever": self.forever,
            "allow_internet_read": self.allow_internet_read,
            "lifecycle_state": self.lifecycle_state,
            "stage": self.stage,
            "stop_reason": self.stop_reason,
            "attempts_used": self.attempts_used,
            "max_attempts": self.max_attempts,
            "public_test_runs": self.public_test_runs,
            "hidden_submissions": self.hidden_submissions,
            "failed_operators": sorted(self.failed_operators),
            "last_chosen_operator": self.last_chosen_operator,
            "last_author_provenance": self.last_author_provenance,
            "last_public_result": self.last_public_result,
            "last_eval_summary": self.last_eval_summary,
            "in_flight_operation": copy.deepcopy(self.in_flight_operation),
            "clock": self.clock.saved_state(),
            "memory_store": self.memory_store.saved_state(),
            "workstation": self.workstation.saved_state(),
            "embodiment": self.embodiment_bridge.saved_state(),
            "workspace_files": self.workspace.export_files_map(),
            "workspace_files_meta": self.workspace.list_files(),
            "workspace_edits_count": self.workspace.total_edits,
            "docs_read": list(self.docs_read),
            "searched_queries": sorted(self.searched_queries),
            "event_seq": self.event_seq,
            "cpe_checkpoint": cpe_meta,
            "saved_at_utc": utc_iso(),
        }
        atomic_write_json(self.checkpoint_path, payload)
        return payload

    @classmethod
    def recover_from_checkpoint(
        cls,
        run_dir: str | Path,
        *,
        guardian: GuardianSupervisor | None = None,
        coordinator: SharedKnowledgeCoordinator | None = None,
    ) -> tuple["MicroWorld", dict]:
        """Restore MicroWorld from safe boundary; cancel and report any interrupted in-flight work."""
        rdir = Path(run_dir).resolve()
        ckpt = json.loads((rdir / "checkpoint.json").read_text(encoding="utf-8"))
        sup = guardian or get_default_guardian()
        sup.reconcile_orphans()

        try:
            restored_cpe = CognitiveProcessingEngine.load_checkpoint(rdir / "room_cpe")
        except ValueError:
            # Recover cleanly if an interrupted checkpoint replaced .fabric.npz right before .cpe.json
            cpe_payload = json.loads((rdir / "room_cpe.cpe.json").read_text(encoding="utf-8"))
            fabric = load_fabric_checkpoint(rdir / cpe_payload["fabric_file"], expected_generation=None)
            eng_state = cpe_payload["engine"]
            restored_cpe = CognitiveProcessingEngine(
                config=eng_state.get("config"),
                seed=eng_state.get("seed", fabric.seed),
                fabric=fabric,
            )
            restored_cpe.owns_fabric = True
            restored_cpe.restore_state(eng_state)

        restored_cpe._guardian = sup
        restored_cpe.action.sandbox._guardian = sup

        room = cls(
            lesson=ckpt["lesson_id"],
            seed=int(ckpt["seed"]),
            virtual_days=int(ckpt["clock"]["virtual_days"]),
            run_id=ckpt["run_id"],
            world_label=ckpt.get("world_label", "World A"),
            runs_root=rdir.parent,
            max_attempts=int(ckpt.get("max_attempts", 4)),
            forever=bool(ckpt.get("forever", False)),
            learning_enabled=bool(ckpt["memory_store"].get("learning_enabled", True)),
            allow_internet_read=bool(ckpt.get("allow_internet_read", False)),
            author_mode=ckpt.get("author_mode", "cpe_native"),
            guardian=sup,
            coordinator=coordinator,
            cpe=restored_cpe,
            _suppress_init_emit=True,
        )
        room.workspace.preload_starter_files(ckpt.get("workspace_files", room.lesson.starter_files))
        prev_snap: dict = {}
        snap_file = rdir / "snapshot.json"
        if snap_file.exists():
            try:
                prev_snap = json.loads(snap_file.read_text(encoding="utf-8"))
            except Exception:
                prev_snap = {}
        files_meta = ckpt.get("workspace_files_meta") or (prev_snap.get("code_lab", {}) or {}).get("files") or {}
        edits_cnt = int(ckpt.get("workspace_edits_count") or (prev_snap.get("code_lab", {}) or {}).get("edits_count") or 0)
        room.workspace.restore_versions_and_counts(files_meta, edits_count=edits_cnt)

        room.clock.restore_state(ckpt["clock"])
        if room.forever:
            room.clock.set_forever(True)
        room.memory_store.restore_state(ckpt["memory_store"])
        room.workstation.restore_state(ckpt.get("workstation", {}))
        if isinstance(ckpt.get("embodiment"), dict):
            room.embodiment_bridge.restore_state(ckpt["embodiment"])
        room.workstation.vscode.sync_workspace(room.workspace, focus_file=room.lesson.entry_file)
        room.lifecycle_state = ckpt.get("lifecycle_state", "ready")
        room.stage = ckpt.get("stage", "inspect_lesson")
        room.stop_reason = ckpt.get("stop_reason")
        room.attempts_used = int(ckpt.get("attempts_used", 0))
        room.public_test_runs = int(ckpt.get("public_test_runs", 0))
        room.hidden_submissions = int(ckpt.get("hidden_submissions", 0))
        room.failed_operators = set(ckpt.get("failed_operators", []))
        room.last_chosen_operator = ckpt.get("last_chosen_operator")
        room.last_author_provenance = ckpt.get("last_author_provenance", "none")
        room.last_public_result = ckpt.get("last_public_result")
        room.last_eval_summary = ckpt.get("last_eval_summary")
        room.docs_read = list(ckpt.get("docs_read") or (prev_snap.get("library", {}) or {}).get("docs_read") or [])
        room.searched_queries = set(ckpt.get("searched_queries") or room.workstation.browser.search_history)
        if room.control_inbox_path.exists():
            try:
                room._control_cursor = len(
                    [ln for ln in room.control_inbox_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                )
            except Exception:
                pass

        # Restore continuous event sequence number from events.jsonl tail
        max_ev_seq = int(ckpt.get("event_seq") or prev_snap.get("event_seq") or 0)
        if room.events_path.exists():
            try:
                with open(room.events_path, "rb") as ef:
                    ef.seek(0, os.SEEK_END)
                    sz = ef.tell()
                    off = max(0, sz - 65_536)
                    ef.seek(off, os.SEEK_SET)
                    tail_lines = ef.read().decode("utf-8", errors="replace").splitlines()
                if off > 0 and tail_lines:
                    tail_lines = tail_lines[1:]
                for ln in tail_lines:
                    if ln.strip():
                        try:
                            max_ev_seq = max(max_ev_seq, int(json.loads(ln).get("seq", 0)))
                        except Exception:
                            continue
            except OSError:
                pass
        room.event_seq = max_ev_seq

        # Restore OpenEndedVSCodeExplorer scratchpad when resuming an open-ended exploration run
        if any(op.startswith("vscode_ast_gen_") for op in room.failed_operators):
            vsc_errs, _ = room.workstation.vscode.total_counts()
            room._open_explorer.record_outcome(room.workspace.export_files_map(), room.last_public_result, vsc_errs)
            room._open_explorer.generation = room.attempts_used

        inflight = ckpt.get("in_flight_operation")
        recovery_report = {"recovered": True, "cancelled_inflight": None}
        if inflight is not None:
            att = inflight.get("attempt_id")
            if att and att in room.cpe.action.verdict_ledger.attempts:
                room.cpe.action.verdict_ledger.cancel_attempt(att)
            room.in_flight_operation = None
            room.running_attempt_id = None
            recovery_report["cancelled_inflight"] = inflight
            room._emit_event(
                "GUARDIAN",
                f"Checkpoint recovery cancelled interrupted in-flight operation {inflight.get('action')} ({att}); fresh Guardian admission required",
                inflight,
            )
        room.save_checkpoint()
        room._publish_snapshot()
        return room, recovery_report

    def snapshot(self) -> dict:
        g_status = self.guardian.status()
        files_meta = self.workspace.list_files()
        cur_entry = self.workspace.read_file(self.lesson.entry_file)
        last_edit = self.workspace.edit_history[-1] if self.workspace.edit_history else None
        eval_state = (
            self.last_eval_summary.get("evaluation_state", "ungraded")
            if self.last_eval_summary
            else "ungraded"
        )
        exec_state = (
            self.last_eval_summary.get("execution_state")
            if self.last_eval_summary
            else (self.last_public_result or {}).get("execution_state", "queued" if self.lifecycle_state == "ready" else "finished")
        )
        return {
            "snapshot_epoch": round(time.time(), 3),
            "snapshot_utc": utc_iso(),
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "world_label": self.world_label,
            "seed": self.seed,
            "language": self.lesson.language,
            "runtime_version": self.runtime_version,
            "author_mode": self.author_mode,
            "forever_mode": self.forever,
            "internet_read_enabled": bool(self.allow_internet_read or g_status.get("doc_gateway", {}).get("enabled")),
            "lifecycle_state": self.lifecycle_state,
            "stage": self.stage,
            "current_goal": self.current_goal,
            "last_action": self.last_action,
            "stop_reason": self.stop_reason,
            "running_attempt_id": self.running_attempt_id,
            "queue_position": self.queue_position,
            "execution_state": exec_state,
            "evaluation_state": eval_state,
            "verified": bool(self.last_eval_summary and self.last_eval_summary.get("verified")),
            "lesson": {
                "lesson_id": self.lesson.lesson_id,
                "title": self.lesson.title,
                "form": self.lesson.form,
                "task_family": self.lesson.task_family,
                "split": self.lesson.split,
                "entrypoint": self.lesson.entrypoint,
                "entry_file": self.lesson.entry_file,
                "spec_digest": self.lesson.spec_digest,
                "revision": self.lesson.revision,
            },
            "clock": self.clock.snapshot(),
            "budgets": {
                "attempts_used": self.attempts_used,
                "max_attempts": self.max_attempts,
                "public_test_runs": self.public_test_runs,
                "hidden_submissions_used": self.hidden_submissions,
                "hidden_submissions_remaining": self.evaluator.remaining_submissions(self.run_id, self.lesson.lesson_id),
                "wall_deadline_s": self.wall_deadline_s,
                "peak_memory_bytes": self.peak_memory_bytes,
            },
            "code_lab": {
                "files": files_meta,
                "files_count": len(files_meta),
                "all_sources": {
                    fp: sanitize_guest_text(self.workspace.read_file(fp)["content"], max_chars=4096)
                    for fp in files_meta
                },
                "active_file": cur_entry["path"],
                "active_version": cur_entry["version"],
                "active_sha256": cur_entry["sha256"],
                "active_bytes": cur_entry["byte_length"],
                "active_source": sanitize_guest_text(cur_entry["content"], max_chars=4096),
                "edits_count": self.workspace.total_edits,
                "last_edit": {
                    **{k: v for k, v in last_edit.items() if k != "diff"},
                    "diff": sanitize_guest_text(last_edit["diff"], max_chars=4096),
                } if last_edit else None,
                "last_public_tests": self.last_public_result,
            },
            "evaluation": self.last_eval_summary or {
                "evaluation_state": "ungraded",
                "verified": False,
                "submissions_used": 0,
                "max_submissions": self.evaluator.max_hidden_submissions,
            },
            "memory": self.memory_store.snapshot(),
            "workstation": self.workstation.snapshot(),
            "library": {
                "revision": self.library.revision,
                "docs_available": len(self.library.list_documents(language=self.lesson.language)),
                "docs_read": list(self.docs_read),
            },
            "shared_knowledge": {
                "attached_version": self.shared_snapshot.version,
                "coordinator": self.coordinator.snapshot() if self.coordinator is not None else None,
            },
            "cpe_summary": {
                "tick": self.cpe.state.tick,
                "total_cycles": self.cpe.state.total_cycles,
                "last_operator": self.last_chosen_operator,
                "author_provenance": self.last_author_provenance,
                "failed_operators": sorted(self.failed_operators),
                "learning_events": self.cpe.learn.learning_events,
                "acquired_skills": len(self.cpe.skill.acquired_skills),
                "strategy_weights": dict(self.cpe.learn.strategy_weights),
            },
            "guardian": g_status,
            "event_seq": self.event_seq,
        }

    def _publish_snapshot(self) -> dict:
        snap = self.snapshot()
        atomic_write_json(self.snapshot_path, snap)
        self.embodiment_bridge.publish_telemetry(room_snapshot=snap)
        return snap

"""Persistent Global Cognitive State and Global Workspace-inspired coordination.

Maintains goals, observations, capacity-bounded working memory, active concepts,
ongoing reasoning chains, pending actions, candidate solutions, confidence estimates,
computational resource budgets, prediction errors, learned associations, and
unresolved problems without acting as a monolithic reasoning controller.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import copy
import hashlib
import json
import math
import time

from backend.cpe.protocol import SUBSYSTEM_IDS, CognitiveSignal, _finite_float, _nonneg_int

STATE_SCHEMA_VERSION = 2


@dataclass
class ComputationalBudget:
    """Configurable computational resource bounds per task and per cycle."""

    max_cycles: int = 6
    max_signals: int = 256
    max_simulations: int = 16
    max_wall_time_ms: float = 2000.0
    cycles_used: int = 0
    signals_used: int = 0
    simulations_used: int = 0
    elapsed_ms: float = 0.0
    started_at: float = 0.0
    subsystem_shares: dict[str, float] = field(
        default_factory=lambda: {name: round(1.0 / len(SUBSYSTEM_IDS), 4) for name in SUBSYSTEM_IDS}
    )

    def reset_for_task(
        self,
        *,
        max_cycles: int | None = None,
        max_signals: int | None = None,
        max_simulations: int | None = None,
        max_wall_time_ms: float | None = None,
    ) -> None:
        if max_cycles is not None:
            self.max_cycles = max(1, _nonneg_int(max_cycles, "max_cycles"))
        if max_signals is not None:
            self.max_signals = max(8, _nonneg_int(max_signals, "max_signals"))
        if max_simulations is not None:
            self.max_simulations = max(0, _nonneg_int(max_simulations, "max_simulations"))
        if max_wall_time_ms is not None:
            self.max_wall_time_ms = _finite_float(max_wall_time_ms, "max_wall_time_ms", 1.0, 600_000.0)
        self.cycles_used = 0
        self.signals_used = 0
        self.simulations_used = 0
        self.elapsed_ms = 0.0
        self.started_at = time.perf_counter()

    def refresh_elapsed(self) -> float:
        if self.started_at > 0:
            self.elapsed_ms = (time.perf_counter() - self.started_at) * 1000.0
        return self.elapsed_ms

    def can_run_cycle(self) -> tuple[bool, str]:
        self.refresh_elapsed()
        if self.cycles_used >= self.max_cycles:
            return False, "cycle_budget_exhausted"
        if self.signals_used >= self.max_signals:
            return False, "signal_budget_exhausted"
        if self.elapsed_ms >= self.max_wall_time_ms:
            return False, "time_budget_exhausted"
        return True, "ok"

    def can_simulate(self) -> bool:
        return self.simulations_used < self.max_simulations

    def to_dict(self) -> dict:
        return {
            "max_cycles": self.max_cycles,
            "max_signals": self.max_signals,
            "max_simulations": self.max_simulations,
            "max_wall_time_ms": round(self.max_wall_time_ms, 3),
            "cycles_used": self.cycles_used,
            "signals_used": self.signals_used,
            "simulations_used": self.simulations_used,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "subsystem_shares": {k: round(float(v), 4) for k, v in self.subsystem_shares.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ComputationalBudget":
        obj = cls(
            max_cycles=max(1, _nonneg_int(data.get("max_cycles", 6), "max_cycles")),
            max_signals=max(8, _nonneg_int(data.get("max_signals", 256), "max_signals")),
            max_simulations=_nonneg_int(data.get("max_simulations", 16), "max_simulations"),
            max_wall_time_ms=_finite_float(data.get("max_wall_time_ms", 2000.0), "max_wall_time_ms", 1.0),
            cycles_used=_nonneg_int(data.get("cycles_used", 0), "cycles_used"),
            signals_used=_nonneg_int(data.get("signals_used", 0), "signals_used"),
            simulations_used=_nonneg_int(data.get("simulations_used", 0), "simulations_used"),
            elapsed_ms=_finite_float(data.get("elapsed_ms", 0.0), "elapsed_ms", 0.0),
        )
        shares = data.get("subsystem_shares", {})
        if isinstance(shares, dict):
            for name in SUBSYSTEM_IDS:
                if name in shares:
                    obj.subsystem_shares[name] = _finite_float(shares[name], f"share.{name}", 0.0, 1.0)
        return obj


@dataclass
class GoalRecord:
    goal_id: str
    description: str
    goal_type: str = "task"
    target_predicate: dict = field(default_factory=dict)
    parent_id: str | None = None
    subgoals: list[str] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)
    priority: float = 0.7
    status: str = "active"  # active, completed, blocked, failed
    progress: float = 0.0
    created_tick: int = 0
    attempts: int = 0

    def to_dict(self) -> dict:
        return {
            "goal_id": self.goal_id,
            "description": self.description,
            "goal_type": self.goal_type,
            "target_predicate": copy.deepcopy(self.target_predicate),
            "parent_id": self.parent_id,
            "subgoals": list(self.subgoals),
            "requires": list(self.requires),
            "priority": round(float(self.priority), 4),
            "status": self.status,
            "progress": round(float(self.progress), 4),
            "created_tick": int(self.created_tick),
            "attempts": int(self.attempts),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GoalRecord":
        if data.get("status", "active") not in ("active", "completed", "blocked", "failed"):
            raise ValueError("invalid goal status")
        return cls(
            goal_id=str(data["goal_id"]),
            description=str(data["description"]),
            goal_type=str(data.get("goal_type", "task")),
            target_predicate=copy.deepcopy(data.get("target_predicate", {})),
            parent_id=data.get("parent_id"),
            subgoals=list(data.get("subgoals", [])),
            requires=list(data.get("requires", [])),
            priority=_finite_float(data.get("priority", 0.7), "goal.priority", 0.0, 1.0),
            status=str(data.get("status", "active")),
            progress=_finite_float(data.get("progress", 0.0), "goal.progress", 0.0, 1.0),
            created_tick=_nonneg_int(data.get("created_tick", 0), "goal.created_tick"),
            attempts=_nonneg_int(data.get("attempts", 0), "goal.attempts"),
        )


@dataclass
class CandidateSolution:
    candidate_id: str
    proposer: str
    strategy: str
    action_type: str
    operations: list[dict] = field(default_factory=list)
    answer: object = None
    predicted_outcome: dict = field(default_factory=dict)
    confidence: float = 0.5
    utility: float = 0.5
    uncertainty: float = 0.5
    simulated: bool = False
    simulation_outcome: dict | None = None
    verified: bool = False
    verification_detail: str = ""
    provenance: str = "programmed"
    supporting_concepts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "proposer": self.proposer,
            "strategy": self.strategy,
            "action_type": self.action_type,
            "operations": copy.deepcopy(self.operations),
            "answer": copy.deepcopy(self.answer),
            "predicted_outcome": copy.deepcopy(self.predicted_outcome),
            "confidence": round(float(self.confidence), 4),
            "utility": round(float(self.utility), 4),
            "uncertainty": round(float(self.uncertainty), 4),
            "simulated": bool(self.simulated),
            "simulation_outcome": copy.deepcopy(self.simulation_outcome),
            "verified": bool(self.verified),
            "verification_detail": str(self.verification_detail),
            "provenance": str(self.provenance),
            "supporting_concepts": list(self.supporting_concepts[:24]),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CandidateSolution":
        return cls(
            candidate_id=str(data["candidate_id"]),
            proposer=str(data["proposer"]),
            strategy=str(data.get("strategy", "default")),
            action_type=str(data.get("action_type", "cognitive_answer")),
            operations=copy.deepcopy(data.get("operations", [])),
            answer=copy.deepcopy(data.get("answer")),
            predicted_outcome=copy.deepcopy(data.get("predicted_outcome", {})),
            confidence=_finite_float(data.get("confidence", 0.5), "candidate.confidence", 0.0, 1.0),
            utility=_finite_float(data.get("utility", 0.5), "candidate.utility", -10.0, 10.0),
            uncertainty=_finite_float(data.get("uncertainty", 0.5), "candidate.uncertainty", 0.0, 1.0),
            simulated=bool(data.get("simulated", False)),
            simulation_outcome=copy.deepcopy(data.get("simulation_outcome")),
            verified=bool(data.get("verified", False)),
            verification_detail=str(data.get("verification_detail", "")),
            provenance=str(data.get("provenance", "programmed")),
            supporting_concepts=list(data.get("supporting_concepts", [])),
        )


class GlobalWorkspace:
    """Competitive ignition workspace making salient coalitions selectively available.

    Does not perform reasoning itself; subsystems compete to broadcast structured signals.
    """

    def __init__(self, capacity: int = 7, ignition_threshold: float = 0.25) -> None:
        self.capacity = max(3, int(capacity))
        self.ignition_threshold = _finite_float(ignition_threshold, "ignition_threshold", 0.05, 0.95)
        self.candidates: list[CognitiveSignal] = []
        self.broadcast_slots: list[dict] = []
        self.ignition_count: int = 0

    @property
    def items(self) -> list[dict]:
        """Legacy-compatible summary view."""
        return [
            {
                "kind": slot["classification"],
                "source": slot["source"],
                "content": slot["summary"],
                "priority": slot["salience"],
                "origin": slot["origin"],
            }
            for slot in self.broadcast_slots
        ]

    def submit(self, signal: CognitiveSignal) -> None:
        self.candidates.append(signal)

    def ignite(self, current_cycle: int, attention_gains: dict[str, float] | None = None) -> list[CognitiveSignal]:
        """Run competitive selection among candidate coalitions and decay existing slots."""
        # Decay existing slots and drop faded or expired entries.
        retained: list[dict] = []
        for slot in self.broadcast_slots:
            if current_cycle > slot["expires_at_cycle"]:
                continue
            slot["salience"] = round(slot["salience"] * 0.80, 4)
            if slot["salience"] >= self.ignition_threshold * 0.65:
                retained.append(slot)

        scored: list[tuple[float, CognitiveSignal]] = []
        for sig in self.candidates:
            if sig.is_expired(current_cycle):
                continue
            gain = float((attention_gains or {}).get(sig.source, 1.0))
            salience = min(
                1.0,
                (0.45 * sig.activation_strength + 0.35 * sig.priority + 0.20 * sig.confidence) * gain,
            )
            if salience >= self.ignition_threshold:
                scored.append((salience, sig))

        self.candidates.clear()
        scored.sort(key=lambda pair: pair[0], reverse=True)

        ignited: list[CognitiveSignal] = []
        for salience, sig in scored[: self.capacity]:
            ignited.append(sig)
            self.ignition_count += 1
            summary = sig.payload.get("summary") or sig.payload.get("text") or sig.classification
            # Deduplicate identical source+classification slot while keeping fresher coalition.
            retained = [
                r for r in retained
                if not (r["source"] == sig.source and r["classification"] == sig.classification)
            ]
            retained.append({
                "signal_id": sig.signal_id,
                "source": sig.source,
                "classification": sig.classification,
                "salience": round(salience, 4),
                "confidence": round(sig.confidence, 4),
                "origin": sig.provenance["origin"],
                "concepts": list(sig.associated_concepts[:8]),
                "summary": str(summary)[:160],
                "payload": copy.deepcopy(sig.payload),
                "cycle": current_cycle,
                "expires_at_cycle": sig.expiration["expires_at_cycle"],
            })

        retained.sort(key=lambda item: item["salience"], reverse=True)
        self.broadcast_slots = retained[: self.capacity]
        return ignited

    def saved_state(self) -> dict:
        return {
            "capacity": self.capacity,
            "ignition_threshold": self.ignition_threshold,
            "broadcast_slots": copy.deepcopy(self.broadcast_slots),
            "ignition_count": self.ignition_count,
        }

    def restore_state(self, data: dict) -> None:
        self.capacity = max(3, _nonneg_int(data.get("capacity", self.capacity), "workspace.capacity"))
        self.ignition_threshold = _finite_float(
            data.get("ignition_threshold", self.ignition_threshold), "ignition_threshold", 0.05, 0.95
        )
        slots = data.get("broadcast_slots", [])
        if not isinstance(slots, list) or len(slots) > 32:
            raise ValueError("invalid workspace broadcast_slots")
        self.broadcast_slots = copy.deepcopy(slots[: self.capacity])
        self.ignition_count = _nonneg_int(data.get("ignition_count", 0), "ignition_count")


class GlobalCognitiveState:
    """Persistent state coordinating activity across all cognitive subsystems."""

    MAX_GOALS = 32
    MAX_OBSERVATIONS = 32
    MAX_CONCEPTS = 128
    MAX_REASONING = 48
    MAX_PENDING_ACTIONS = 32
    MAX_CANDIDATES = 32
    MAX_UNRESOLVED = 32
    MAX_ASSOCIATIONS = 128

    def __init__(self, working_memory_limit: int = 7) -> None:
        self.tick: int = 0
        self.total_cycles: int = 0
        self.current_task_cycle: int = 0
        self.context_id: str = "ctx-0"
        self.working_memory_limit: int = max(3, int(working_memory_limit))
        self.effective_wm_limit: int = self.working_memory_limit

        self.active_goals: list[GoalRecord] = []
        self.current_observations: list[dict] = []
        self.working_memory: list[dict] = []
        self.active_concepts: dict[str, dict] = {}
        self.ongoing_reasoning: list[dict] = []
        self.pending_actions: list[dict] = []
        self.candidate_solutions: list[CandidateSolution] = []
        self.confidence_estimates: dict[str, float] = {
            "overall": 0.5,
            "reasoning": 0.5,
            "world": 0.5,
            "social": 0.5,
        }
        self.resource_allocation: ComputationalBudget = ComputationalBudget()
        self.recent_prediction_errors: deque[dict] = deque(maxlen=64)
        self.learned_associations: list[dict] = []
        self.unresolved_problems: list[dict] = []
        self.workspace: GlobalWorkspace = GlobalWorkspace(capacity=self.working_memory_limit)

    def push_working_memory(
        self,
        key: str,
        content: object,
        *,
        activation: float = 0.7,
        concepts: list[str] | None = None,
        origin: str = "observed",
    ) -> None:
        act = _finite_float(activation, "wm.activation", 0.0, 1.0)
        # Refresh existing item if matching key exists; otherwise append and enforce capacity.
        self.working_memory = [item for item in self.working_memory if item["key"] != key]
        self.working_memory.append({
            "key": str(key)[:80],
            "content": copy.deepcopy(content),
            "activation": round(act, 4),
            "concepts": list((concepts or [])[:12]),
            "origin": origin,
            "cycle": self.total_cycles,
        })
        self.working_memory.sort(key=lambda item: (item["activation"], item["cycle"]), reverse=True)
        if len(self.working_memory) > self.effective_wm_limit:
            del self.working_memory[self.effective_wm_limit :]

    def decay_working_memory(self, decay: float = 0.88) -> None:
        kept = []
        for item in self.working_memory:
            item["activation"] = round(float(item["activation"]) * decay, 4)
            if item["activation"] >= 0.08:
                kept.append(item)
        self.working_memory = kept[: self.effective_wm_limit]

    def activate_concept(self, concept: str, strength: float, source: str) -> None:
        concept = str(concept).strip().lower()
        if not concept:
            return
        strength = _finite_float(strength, "concept.strength", 0.0, 1.0)
        prev = self.active_concepts.get(concept, {}).get("activation", 0.0)
        combined = min(1.0, max(strength, prev * 0.85 + 0.35 * strength))
        self.active_concepts[concept] = {
            "activation": round(combined, 4),
            "source": str(source),
            "cycle": self.total_cycles,
        }
        if len(self.active_concepts) > self.MAX_CONCEPTS:
            ordered = sorted(
                self.active_concepts.items(),
                key=lambda kv: (kv[1]["activation"], kv[1]["cycle"]),
                reverse=True,
            )[: self.MAX_CONCEPTS]
            self.active_concepts = dict(ordered)

    def decay_concepts(self, decay: float = 0.85) -> None:
        updated = {}
        for name, rec in self.active_concepts.items():
            val = round(float(rec["activation"]) * decay, 4)
            if val >= 0.06:
                updated[name] = {**rec, "activation": val}
        self.active_concepts = updated

    def record_prediction_error(self, kind: str, error: float, detail: dict | None = None) -> None:
        err = _finite_float(error, "prediction_error", -100.0, 100.0)
        self.recent_prediction_errors.append({
            "tick": self.tick,
            "cycle": self.total_cycles,
            "kind": str(kind),
            "error": round(err, 6),
            "detail": copy.deepcopy(detail or {}),
        })

    def add_unresolved_problem(self, problem_id: str, kind: str, description: str, context: dict | None = None) -> None:
        self.unresolved_problems = [p for p in self.unresolved_problems if p["id"] != problem_id]
        self.unresolved_problems.append({
            "id": str(problem_id),
            "kind": str(kind),
            "description": str(description)[:240],
            "context": copy.deepcopy(context or {}),
            "tick": self.tick,
            "cycle": self.total_cycles,
        })
        if len(self.unresolved_problems) > self.MAX_UNRESOLVED:
            self.unresolved_problems = self.unresolved_problems[-self.MAX_UNRESOLVED :]

    def resolve_problem(self, problem_id: str) -> None:
        self.unresolved_problems = [p for p in self.unresolved_problems if p["id"] != problem_id]

    def state_signature(self) -> str:
        """Deterministic digest of task deliberation state for infinite-loop protection."""
        payload = {
            "goals": [(g.goal_id, g.status, round(g.progress, 2), g.attempts) for g in self.active_goals],
            "wm_keys": [item["key"] for item in self.working_memory],
            "candidates": [
                (c.candidate_id, c.strategy, c.verified, round(c.utility, 3), str(c.answer)[:64])
                for c in self.candidate_solutions
            ],
            "unresolved": [(u["id"], u["kind"]) for u in self.unresolved_problems],
            "reasoning_count": len(self.ongoing_reasoning),
        }
        encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.blake2b(encoded, digest_size=12).hexdigest()

    def snapshot(self) -> dict:
        return {
            "tick": self.tick,
            "total_cycles": self.total_cycles,
            "current_task_cycle": self.current_task_cycle,
            "context_id": self.context_id,
            "active_goals": [g.to_dict() for g in self.active_goals],
            "current_observations": copy.deepcopy(self.current_observations[-8:]),
            "working_memory": copy.deepcopy(self.working_memory),
            "working_memory_capacity": self.effective_wm_limit,
            "active_concepts": copy.deepcopy(self.active_concepts),
            "ongoing_reasoning": copy.deepcopy(self.ongoing_reasoning[-12:]),
            "pending_actions": copy.deepcopy(self.pending_actions[-12:]),
            "candidate_solutions": [c.to_dict() for c in self.candidate_solutions[:12]],
            "confidence_estimates": {k: round(float(v), 4) for k, v in self.confidence_estimates.items()},
            "resource_allocation": self.resource_allocation.to_dict(),
            "recent_prediction_errors": list(self.recent_prediction_errors)[-16:],
            "learned_associations": copy.deepcopy(self.learned_associations[-20:]),
            "unresolved_problems": copy.deepcopy(self.unresolved_problems),
            "workspace": self.workspace.saved_state(),
        }

    def saved_state(self) -> dict:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "tick": self.tick,
            "total_cycles": self.total_cycles,
            "context_id": self.context_id,
            "working_memory_limit": self.working_memory_limit,
            "effective_wm_limit": self.effective_wm_limit,
            "active_goals": [g.to_dict() for g in self.active_goals[-self.MAX_GOALS :]],
            "current_observations": copy.deepcopy(self.current_observations[-self.MAX_OBSERVATIONS :]),
            "working_memory": copy.deepcopy(self.working_memory[: self.working_memory_limit]),
            "active_concepts": copy.deepcopy(self.active_concepts),
            "ongoing_reasoning": copy.deepcopy(self.ongoing_reasoning[-self.MAX_REASONING :]),
            "pending_actions": copy.deepcopy(self.pending_actions[-self.MAX_PENDING_ACTIONS :]),
            "candidate_solutions": [c.to_dict() for c in self.candidate_solutions[: self.MAX_CANDIDATES]],
            "confidence_estimates": {k: float(v) for k, v in self.confidence_estimates.items()},
            "resource_allocation": self.resource_allocation.to_dict(),
            "recent_prediction_errors": list(self.recent_prediction_errors),
            "learned_associations": copy.deepcopy(self.learned_associations[-self.MAX_ASSOCIATIONS :]),
            "unresolved_problems": copy.deepcopy(self.unresolved_problems[-self.MAX_UNRESOLVED :]),
            "workspace": self.workspace.saved_state(),
        }

    def restore_state(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("invalid GlobalCognitiveState payload")
        version = state.get("schema_version", 1)
        if version not in (1, STATE_SCHEMA_VERSION):
            raise ValueError(f"unsupported cognitive state schema version: {version!r}")
        self.tick = _nonneg_int(state.get("tick", 0), "state.tick")
        self.total_cycles = _nonneg_int(state.get("total_cycles", 0), "state.total_cycles")
        self.context_id = str(state.get("context_id", "ctx-0"))
        self.working_memory_limit = max(3, _nonneg_int(state.get("working_memory_limit", 7), "wm_limit"))
        self.effective_wm_limit = max(3, min(self.working_memory_limit, _nonneg_int(state.get("effective_wm_limit", self.working_memory_limit), "eff_wm_limit")))
        self.active_goals = [GoalRecord.from_dict(g) for g in state.get("active_goals", [])[: self.MAX_GOALS]]
        self.current_observations = copy.deepcopy(state.get("current_observations", [])[: self.MAX_OBSERVATIONS])
        self.working_memory = copy.deepcopy(state.get("working_memory", [])[: self.working_memory_limit])
        self.active_concepts = {}
        for k, v in (state.get("active_concepts") or {}).items():
            self.active_concepts[str(k)] = {
                "activation": _finite_float(v.get("activation", 0.0), f"concept.{k}", 0.0, 1.0),
                "source": str(v.get("source", "restored")),
                "cycle": _nonneg_int(v.get("cycle", 0), f"concept_cycle.{k}"),
            }
        self.ongoing_reasoning = copy.deepcopy(state.get("ongoing_reasoning", [])[: self.MAX_REASONING])
        self.pending_actions = copy.deepcopy(state.get("pending_actions", [])[: self.MAX_PENDING_ACTIONS])
        self.candidate_solutions = [
            CandidateSolution.from_dict(c) for c in state.get("candidate_solutions", [])[: self.MAX_CANDIDATES]
        ]
        self.confidence_estimates = {
            str(k): _finite_float(v, f"conf.{k}", 0.0, 1.0)
            for k, v in (state.get("confidence_estimates") or {}).items()
        }
        self.resource_allocation = ComputationalBudget.from_dict(state.get("resource_allocation", {}))
        self.recent_prediction_errors = deque(
            copy.deepcopy(state.get("recent_prediction_errors", []))[-64:], maxlen=64
        )
        self.learned_associations = copy.deepcopy(state.get("learned_associations", [])[: self.MAX_ASSOCIATIONS])
        self.unresolved_problems = copy.deepcopy(state.get("unresolved_problems", [])[: self.MAX_UNRESOLVED])
        if "workspace" in state:
            self.workspace.restore_state(state["workspace"])

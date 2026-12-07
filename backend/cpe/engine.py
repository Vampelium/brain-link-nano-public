"""Cognitive Processing Engine (CPE) — 16-step recurrent cognitive loop.

Coordinates the 14 cognitive subsystems, Cognitive Signal Protocol (CSP),
Global Cognitive State / Workspace, and NeuralFabric sparse recurrent substrate
with configurable computational budgets, loop guards, and versioned checkpoints.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import copy
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Callable

import numpy as np

from backend.brain.development import record_evidence as record_fabric_evidence
from backend.brain.fabric import NeuralFabric
from backend.brain.populations import FabricConfig
from backend.cpe.execution_grading import (
    AuthoritativeEvaluator,
    AuthoritativeVerdict,
    EvaluationState,
    ExecutionState,
)
from backend.cpe.protocol import SUBSYSTEM_IDS, CognitiveSignalRouter, SignalType
from backend.cpe.state import CandidateSolution, GlobalCognitiveState
from backend.cpe.subsystems import (
    BrainAction,
    BrainAttention,
    BrainComm,
    BrainExecutive,
    BrainImagine,
    BrainLanguage,
    BrainLearn,
    BrainLogic,
    BrainMemory,
    BrainReason,
    BrainReflect,
    BrainSkill,
    BrainSocial,
    BrainWorld,
)
from backend.encoding.sensory import SensoryEncoder
from backend.persistence.checkpoints import load_checkpoint, save_checkpoint

CPE_CHECKPOINT_VERSION = 2


@dataclass
class CPEConfig:
    neurons: int = 512
    populations: int = 16
    outgoing: int = 20
    max_outgoing: int = 40
    fabric_cycles: int = 4
    cell_model: str = "rate"
    working_memory_limit: int = 7
    max_cycles_per_task: int = 6
    max_signals_per_task: int = 256
    max_simulations_per_task: int = 16
    max_wall_time_ms: float = 2000.0
    sparse_routing_threshold: float = 0.28
    learning_enabled: bool = True
    memory_enabled: bool = True
    sandbox_mode: str = "guardian"  # "guardian" (VM-isolated default) or "trusted_fixture" (unit tests only)
    world_tick_mode: str = "on_demand"  # "on_demand" preserves legacy Brain.tick determinism; "coupled" runs per tick
    disabled_subsystems: list[str] = field(default_factory=list)


class CognitiveProcessingEngine:
    """Integrated multi-cycle cognitive processing engine for brain.link Nano."""

    STEP_NAMES: tuple[str, ...] = (
        "1_receive_signals",
        "2_interpret_information",
        "3_update_cognitive_state",
        "4_retrieve_memories",
        "5_activate_concepts",
        "6_identify_goals_and_problems",
        "7_generate_candidate_solutions",
        "8_simulate_outcomes",
        "9_evaluate_candidates",
        "10_select_action",
        "11_execute_action",
        "12_observe_results",
        "13_calculate_prediction_errors",
        "14_correct_unsuccessful_strategies",
        "15_update_memories_and_pathways",
        "16_consolidate_experiences",
    )

    def __init__(
        self,
        config: CPEConfig | dict | None = None,
        *,
        seed: int = 42,
        fabric: NeuralFabric | None = None,
        sensory_encoder: SensoryEncoder | None = None,
        legacy_world_model=None,
        world_skill_runtime=None,
        guardian=None,
    ) -> None:
        if isinstance(config, dict):
            valid_keys = {k for k in CPEConfig.__dataclass_fields__}
            filtered = {k: v for k, v in config.items() if k in valid_keys}
            self.config = CPEConfig(**filtered)
        else:
            self.config = config or CPEConfig()

        self.seed = int(seed)
        self.owns_fabric = fabric is None
        if fabric is None:
            f_cfg = FabricConfig(
                neurons=max(64, self.config.neurons),
                populations=max(16, self.config.populations),
                outgoing=min(self.config.outgoing, max(64, self.config.neurons) - 2),
                max_outgoing=min(self.config.max_outgoing, max(64, self.config.neurons) - 1),
                cycles=self.config.fabric_cycles,
                cell_model=self.config.cell_model,
            )
            self.fabric = NeuralFabric(f_cfg, seed=self.seed)
        else:
            self.fabric = fabric

        self.sensory_encoder = sensory_encoder or SensoryEncoder(
            self.fabric.config.neurons,
            np.arange(self.fabric.config.neurons // 2),
            self.seed,
        )

        # Label neural populations transparently on standalone CPE fabrics while preserving legacy Brain labels.
        if self.owns_fabric:
            for idx, sub_name in enumerate(SUBSYSTEM_IDS):
                if idx < len(self.fabric.populations):
                    self.fabric.populations[idx].label = f"cpe:{sub_name}"

        self.router = CognitiveSignalRouter(
            seed=self.seed + 17,
            sparse_threshold=self.config.sparse_routing_threshold,
        )
        self.state = GlobalCognitiveState(working_memory_limit=self.config.working_memory_limit)
        self.disabled_subsystems: set[str] = set(self.config.disabled_subsystems)

        # Instantiate all 14 interconnected cognitive subsystems.
        self.comm = BrainComm(seed=self.seed + 1)
        self.language = BrainLanguage(seed=self.seed + 2)
        self.memory = BrainMemory(seed=self.seed + 3, wm_limit=self.config.working_memory_limit)
        self.attention = BrainAttention(seed=self.seed + 4)
        self.reason = BrainReason(seed=self.seed + 5)
        self.logic = BrainLogic(seed=self.seed + 6)
        self.executive = BrainExecutive(seed=self.seed + 7)
        self._guardian = guardian
        self._host_evaluator = AuthoritativeEvaluator(evaluator_id="cpe-host")
        self.imagine = BrainImagine(seed=self.seed + 8)
        self.action = BrainAction(
            seed=self.seed + 9,
            sandbox_mode=self.config.sandbox_mode,
            guardian=guardian,
        )
        self.learn = BrainLearn(seed=self.seed + 10, learning_enabled=self.config.learning_enabled)
        self.reflect = BrainReflect(seed=self.seed + 11)
        self.skill = BrainSkill(seed=self.seed + 12, world_skill_runtime=world_skill_runtime)
        self.world = BrainWorld(seed=self.seed + 13, legacy_world_model=legacy_world_model)
        self.social = BrainSocial(seed=self.seed + 14)

        self.subsystems = {
            "comm": self.comm,
            "language": self.language,
            "memory": self.memory,
            "attention": self.attention,
            "reason": self.reason,
            "logic": self.logic,
            "executive": self.executive,
            "imagine": self.imagine,
            "action": self.action,
            "learn": self.learn,
            "reflect": self.reflect,
            "skill": self.skill,
            "world": self.world,
            "social": self.social,
        }

        self.total_tasks_processed: int = 0
        self.task_successes: int = 0
        self.task_failures: int = 0
        self.task_ungraded: int = 0
        self.task_abstentions: int = 0
        self.cand_seq: int = 0
        self.cycle_traces: deque[dict] = deque(maxlen=64)

    def is_enabled(self, subsystem_id: str) -> bool:
        if subsystem_id == "memory" and not self.config.memory_enabled:
            return False
        if subsystem_id == "learn" and not self.config.learning_enabled:
            return False
        return subsystem_id not in self.disabled_subsystems

    def _next_candidate_id(self) -> str:
        self.cand_seq += 1
        return f"cand-{self.total_tasks_processed}-{self.cand_seq}"

    def _emit_signal(self, **kwargs) -> list[str]:
        if not self.state.resource_allocation.can_run_cycle()[0] and self.state.resource_allocation.signals_used >= self.state.resource_allocation.max_signals:
            return []
        sig = self.router.create_signal(
            tick=self.state.tick,
            cycle=self.state.total_cycles,
            context_id=self.state.context_id,
            **kwargs,
        )
        self.state.resource_allocation.signals_used += 1
        self.state.workspace.submit(sig)
        return self.router.route(
            sig,
            current_cycle=self.state.total_cycles,
            attention_gains=self.attention.subsystem_gains if self.is_enabled("attention") else None,
            fabric=self.fabric if self.owns_fabric else None,
        )

    def process_task(
        self,
        task_input: str | dict,
        *,
        outcome_feedback: dict | Callable | None = None,
        evaluator: Callable | None = None,
        untrusted_feedback: bool = False,
        max_cycles: int | None = None,
        external_executor: Callable | None = None,
        context_id: str | None = None,
        guardian=None,
    ) -> dict:
        """Execute the 16-step recurrent Cognitive Processing Cycle on `task_input`."""
        self.total_tasks_processed += 1
        self.state.tick += 1
        self.state.current_task_cycle = 0
        self.router.active_subsystems_last_cycle.clear()

        if context_id:
            self.state.context_id = str(context_id)
        elif isinstance(task_input, dict) and task_input.get("context_id"):
            self.state.context_id = str(task_input["context_id"])

        budget = self.state.resource_allocation
        budget.reset_for_task(
            max_cycles=max_cycles if max_cycles is not None else self.config.max_cycles_per_task,
            max_signals=self.config.max_signals_per_task,
            max_simulations=self.config.max_simulations_per_task,
            max_wall_time_ms=self.config.max_wall_time_ms,
        )

        self.state.candidate_solutions.clear()
        self.state.ongoing_reasoning.clear()
        seen_signatures: set[str] = set()
        per_cycle_logs: list[dict] = []

        semantic_frame: dict = {}
        cues: list[str] = []
        all_facts: list[dict] = []
        decision_bundle: dict = {"decision": "abstain", "selected": None, "reason": "uninitialized"}
        reflection_report: dict = {"status": "ready", "contradictions": [], "uncertainty": 0.5, "should_recur": False}
        stop_reason = "completed"

        # === RECURRENT DELIBERATION & EXECUTION LOOP (Steps 1..16 across cycles) ===
        while True:
            can_go, budget_reason = budget.can_run_cycle()
            if not can_go:
                stop_reason = budget_reason
                break

            budget.cycles_used += 1
            self.state.total_cycles += 1
            self.state.current_task_cycle += 1
            cycle_idx = self.state.current_task_cycle
            steps_completed: list[str] = []

            # --- STEP 1: Receive external or internal signals ---
            inbound_signals = []
            if cycle_idx == 1:
                obs_sig = self.comm.encode_external(
                    task_input,
                    self.router,
                    tick=self.state.tick,
                    cycle=self.state.total_cycles,
                    context_id=self.state.context_id,
                )
                budget.signals_used += 1
                self.router.route(
                    obs_sig,
                    self.state.total_cycles,
                    attention_gains=self.attention.subsystem_gains,
                    fabric=self.fabric if self.owns_fabric else None,
                )
                inbound_signals.append(obs_sig)
                self.state.current_observations.append(obs_sig.payload)
                if len(self.state.current_observations) > self.state.MAX_OBSERVATIONS:
                    self.state.current_observations = self.state.current_observations[-self.state.MAX_OBSERVATIONS :]
            else:
                inbound_signals.extend(self.router.drain_inbox("executive", self.state.total_cycles, limit=8))
            steps_completed.append("1_receive_signals")

            # --- STEP 2: Interpret incoming information ---
            if cycle_idx == 1:
                semantic_frame = self.language.interpret(inbound_signals[0].payload, context_id=self.state.context_id)
                structured = inbound_signals[0].payload.get("structured") or {}
                raw_cues = structured.get("cues") or semantic_frame.get("concepts") or []
                cues = [str(c).lower() for c in raw_cues if str(c).strip()]
                ttype = semantic_frame.get("task_type", "general")
                target_map = {
                    "logic": ["executive", "logic", "reflect"],
                    "constraints": ["executive", "logic", "reflect"],
                    "reasoning": ["executive", "reason", "memory", "reflect"],
                    "analogy": ["executive", "reason", "reflect"],
                    "planning": ["executive", "reason", "skill", "imagine", "world", "reflect"],
                    "skill": ["executive", "skill", "memory", "reflect"],
                    "creativity": ["executive", "imagine", "reflect"],
                    "social": ["executive", "social", "world", "reflect"],
                }
                self._emit_signal(
                    source="language",
                    destination="*",
                    classification=SignalType.INTERPRETATION,
                    payload={
                        "task_type": ttype,
                        "intent": semantic_frame["intent"],
                        "_targets": target_map.get(ttype, ["executive", "reason", "logic", "memory", "reflect"]),
                    },
                    associated_concepts=cues[:16],
                    activation_strength=0.75,
                    confidence=0.85,
                    priority=0.75,
                    origin="programmed",
                )
            steps_completed.append("2_interpret_information")

            # --- STEP 3: Update cognitive state ---
            self.state.decay_working_memory(0.90)
            self.state.decay_concepts(0.88)
            att_inbox = self.router.drain_inbox("attention", self.state.total_cycles, limit=16)
            if self.is_enabled("attention"):
                selected_sigs, _, novelty = self.attention.evaluate_signals(
                    att_inbox or inbound_signals,
                    cues,
                    task_type=semantic_frame.get("task_type", "general"),
                )
                budget.subsystem_shares = self.attention.normalized_shares()
            else:
                selected_sigs, novelty = att_inbox or inbound_signals, 0.3

            for s_sig in selected_sigs:
                self.state.workspace.submit(s_sig)
            self.state.workspace.ignite(self.state.total_cycles, self.attention.subsystem_gains)
            self.state.push_working_memory(
                f"frame-{self.state.tick}",
                {"intent": semantic_frame.get("intent"), "cues": cues[:8]},
                activation=0.85,
                concepts=cues[:8],
                origin="observed",
            )
            if self.owns_fabric:
                encoded_drive = self.sensory_encoder.encode(" ".join(cues[:12]) if cues else "idle")
                self.fabric.step(encoded_drive, cycles=max(1, self.config.fabric_cycles // 2), learn=self.config.learning_enabled)
            steps_completed.append("3_update_cognitive_state")

            # --- STEP 4: Retrieve relevant memories ---
            retrieved_memories: list[dict] = []
            if self.is_enabled("memory") and cues:
                retrieved_memories = self.memory.retrieve(
                    cues,
                    context_id=self.state.context_id,
                    current_tick=self.state.tick,
                    top_k=6,
                )
                if retrieved_memories:
                    self._emit_signal(
                        source="memory",
                        destination="*",
                        classification=SignalType.MEMORY_RESULT,
                        payload={"count": len(retrieved_memories), "top_score": retrieved_memories[0]["score"]},
                        associated_concepts=cues[:8],
                        activation_strength=0.65,
                        confidence=retrieved_memories[0]["score"],
                        origin="recalled",
                    )
            steps_completed.append("4_retrieve_memories")

            # --- STEP 5: Activate associated concepts ---
            for c in cues[:12]:
                self.state.activate_concept(c, 0.80, source="language")
            if self.is_enabled("memory") and cues:
                spread = self.memory.spread_associations(cues[:8], depth=2, top_k=8)
                for assoc_c, weight in spread.items():
                    self.state.activate_concept(assoc_c, weight, source="memory")
                self.state.learned_associations = [
                    {"concept": k, "activation": v} for k, v in spread.items()
                ]
            steps_completed.append("5_activate_concepts")

            # --- STEP 6: Identify goals and problems ---
            if cycle_idx == 1:
                frame_facts = semantic_frame.get("facts") or []
                premise_contradictions = BrainReflect._detect_fact_contradictions(frame_facts)
                if not premise_contradictions:
                    if self.is_enabled("world") and frame_facts:
                        self.world.observe_facts(frame_facts, tick=self.state.tick)
                    if self.is_enabled("memory") and frame_facts:
                        for f in frame_facts:
                            if f.get("origin") != "simulated":
                                self.memory.store_semantic(
                                    f["subject"],
                                    f["relation"],
                                    f["object"],
                                    confidence=float(f.get("confidence", 0.90)),
                                    provenance=str(f.get("origin", "observed")),
                                    context_id=self.state.context_id,
                                    tick=self.state.tick,
                                )
                if self.is_enabled("reason") and semantic_frame.get("rules"):
                    for r in semantic_frame["rules"]:
                        self.reason.add_rule(tuple(r["antecedent"]), tuple(r["consequent"]), origin=r.get("origin", "observed"))
                if self.is_enabled("social") and semantic_frame.get("social_events"):
                    self.social.process_social_events(semantic_frame["social_events"])
                if self.is_enabled("executive"):
                    goals = self.executive.form_and_decompose_goals(semantic_frame, self.state, tick=self.state.tick)
                    if goals:
                        self._emit_signal(
                            source="executive",
                            destination="*",
                            classification=SignalType.GOAL,
                            payload=goals[0].to_dict(),
                            associated_concepts=cues[:8],
                            activation_strength=0.80,
                            priority=0.85,
                            origin="programmed",
                        )
            steps_completed.append("6_identify_goals_and_problems")

            # --- STEP 7: Generate candidate solutions ---
            structured = (task_input if isinstance(task_input, dict) else {})
            all_facts = self._gather_available_facts(semantic_frame)
            candidates = self._generate_candidates(semantic_frame, structured, cues, all_facts, retrieved_memories)
            self.state.candidate_solutions = candidates
            for cand in candidates[:4]:
                self._emit_signal(
                    source=cand.proposer,
                    destination="*",
                    classification=SignalType.CANDIDATE_SOLUTION,
                    payload={"candidate_id": cand.candidate_id, "strategy": cand.strategy, "answer": str(cand.answer)[:80]},
                    associated_concepts=cand.supporting_concepts[:8],
                    activation_strength=max(0.25, cand.confidence),
                    confidence=cand.confidence,
                    priority=0.70,
                    origin=cand.provenance if cand.provenance in ("programmed", "learned", "acquired_skill", "simulated", "inferred", "recalled", "observed") else "inferred",
                )
            steps_completed.append("7_generate_candidate_solutions")

            # --- STEP 8: Simulate possible outcomes ---
            if self.is_enabled("imagine") and budget.can_simulate():
                initial_sim_state = copy.deepcopy(structured.get("initial_state") or {})
                goal_conds = structured.get("goal_conditions")
                for cand in candidates[:3]:
                    if not budget.can_simulate():
                        break
                    actions_seq = (
                        cand.answer if isinstance(cand.answer, list) and all(isinstance(x, str) for x in cand.answer)
                        else [str(cand.answer)] if cand.action_type in ("world_plan", "environment_act") and cand.answer is not None
                        else []
                    )
                    if actions_seq:
                        budget.simulations_used += 1
                        sim_out = self.imagine.simulate_plan(
                            initial_sim_state,
                            actions_seq,
                            self.world,
                            goal_conditions=goal_conds,
                        )
                        cand.simulated = True
                        cand.simulation_outcome = sim_out
                        self._emit_signal(
                            source="imagine",
                            destination="*",
                            classification=SignalType.SIMULATION_RESULT,
                            payload={"candidate_id": cand.candidate_id, "net_value": sim_out["net_value"]},
                            activation_strength=0.65,
                            confidence=max(0.2, 1.0 - sim_out["uncertainty"]),
                            origin="simulated",
                        )
            steps_completed.append("8_simulate_outcomes")

            # --- STEP 9: Evaluate candidate solutions (Metacognitive Reflection) ---
            ctx_sig = "|".join(sorted(cues[:8])) or self.state.context_id
            if self.is_enabled("reflect"):
                reflection_report = self.reflect.inspect_and_evaluate(
                    candidates=candidates,
                    facts=all_facts,
                    context_signature=ctx_sig,
                    current_cycle=cycle_idx,
                    max_cycles=budget.max_cycles,
                )
                if reflection_report["contradictions"]:
                    self.state.add_unresolved_problem(
                        f"contradiction-{self.state.tick}",
                        "contradiction",
                        "; ".join(reflection_report["contradictions"]),
                    )
                    self._emit_signal(
                        source="reflect",
                        destination="*",
                        classification=SignalType.REFLECTION_ALERT,
                        payload=reflection_report,
                        activation_strength=0.90,
                        confidence=0.90,
                        priority=0.92,
                        origin="programmed",
                    )
            else:
                best_c = max(candidates, key=lambda c: c.utility, default=None)
                reflection_report = {
                    "status": "ready" if best_c and best_c.answer is not None else "insufficient_information",
                    "contradictions": [],
                    "uncertainty": best_c.uncertainty if best_c else 0.9,
                    "should_recur": False,
                    "rejected_failed_candidates": [],
                    "needs_additional_info": best_c is None or best_c.answer is None,
                }
            steps_completed.append("9_evaluate_candidates")

            # Infinite-loop state signature guard + recurrent deliberation check!
            sig_hash = self.state.state_signature()
            loop_detected = sig_hash in seen_signatures
            seen_signatures.add(sig_hash)

            if reflection_report["should_recur"] and not loop_detected and budget.cycles_used < budget.max_cycles:
                if self.is_enabled("executive"):
                    self.executive.replan(self.state)
                per_cycle_logs.append({
                    "cycle": cycle_idx,
                    "steps": steps_completed,
                    "recurred": True,
                    "reason": "reflective_refinement",
                    "candidates_count": len(candidates),
                })
                continue

            # --- STEP 10: Select an action ---
            if reflection_report["status"] == "contradiction":
                decision_bundle = {
                    "decision": "report_contradiction",
                    "selected": None,
                    "reason": "; ".join(reflection_report["contradictions"]),
                    "conflict_detected": True,
                }
            elif reflection_report["status"] == "insufficient_information" and not any(c.answer is not None for c in candidates):
                decision_bundle = {
                    "decision": "request_information",
                    "selected": None,
                    "reason": "insufficient_premises_or_evidence",
                    "conflict_detected": False,
                }
            else:
                decision_bundle = self.executive.arbitrate_and_select(
                    candidates,
                    suppressed_strategies=self.attention.suppressed_cues if self.is_enabled("attention") else None,
                )
            steps_completed.append("10_select_action")

            # --- STEP 11: Execute the action ---
            selected_cand: CandidateSolution | None = decision_bundle.get("selected")
            if decision_bundle["decision"] == "execute" and selected_cand is not None:
                exec_result = self.action.execute(
                    selected_cand,
                    logic_subsystem=self.logic,
                    external_executor=external_executor,
                    verifier=evaluator,
                    guardian=guardian or self._guardian,
                    run_id=self.state.context_id,
                )
            else:
                exec_result = {
                    "attempt_id": None,
                    "candidate_digest": "",
                    "executed": False,
                    "execution_completed": False,
                    "execution_state": ExecutionState.CANCELLED.value if decision_bundle["decision"] == "cancelled" else ExecutionState.BLOCKED.value,
                    "evaluation_state": EvaluationState.UNGRADED.value,
                    "verdict_outcome": "not_executed",
                    "status": decision_bundle["decision"],
                    "action_type": "abstain",
                    "output": None,
                    "verified": False,
                    "reward": 0.0,
                    "correctness_reward": 0.0,
                    "verdict": None,
                    "provenance": "programmed",
                }
            steps_completed.append("11_execute_action")

            # --- STEP 12: Observe results & resolve authoritative grading ---
            fb = outcome_feedback(exec_result["output"], decision_bundle) if callable(outcome_feedback) else copy.deepcopy(outcome_feedback or {})
            if not isinstance(fb, dict):
                fb = {}

            # Resolve correctness verdict strictly via AttemptVerdictLedger (never from guest output or candidate.verified).
            if evaluator is None and exec_result["executed"] and exec_result.get("attempt_id"):
                att_id = exec_result["attempt_id"]
                c_dig = exec_result["candidate_digest"]
                cand_verdict: object = None
                if "verdict" in fb:
                    cand_verdict = fb["verdict"]
                elif "grader_unavailable" in fb and fb["grader_unavailable"]:
                    cand_verdict = self._host_evaluator.issue_grader_failure(
                        attempt_id=att_id,
                        candidate_digest=c_dig,
                        reason=str(fb.get("grader_unavailable")),
                        unavailable=True,
                    )
                elif "grader_error" in fb and fb["grader_error"]:
                    cand_verdict = self._host_evaluator.issue_grader_failure(
                        attempt_id=att_id,
                        candidate_digest=c_dig,
                        reason=str(fb.get("grader_error")),
                        unavailable=False,
                    )
                elif "expected" in fb:
                    pass_r = float(fb["reward"]) if ("reward" in fb and not untrusted_feedback and float(fb["reward"]) > 0) else 1.0
                    fail_r = float(fb["reward"]) if ("reward" in fb and not untrusted_feedback and float(fb["reward"]) < 0) else -0.6
                    cand_verdict = self._host_evaluator.grade_expected_value(
                        attempt_id=att_id,
                        candidate_digest=c_dig,
                        actual_output=exec_result["output"],
                        expected_output=fb["expected"],
                        pass_reward=pass_r,
                        fail_penalty=fail_r,
                    )
                elif "case_outcomes" in fb and not untrusted_feedback:
                    cand_verdict = self._host_evaluator.grade_cases(
                        attempt_id=att_id,
                        candidate_digest=c_dig,
                        case_outcomes=list(fb["case_outcomes"]),
                        diagnostics=fb.get("diagnostics"),
                    )
                elif "succeeded" in fb and isinstance(fb["succeeded"], bool) and not untrusted_feedback:
                    ok_flag = bool(fb["succeeded"])
                    raw_r = float(fb.get("reward", 1.0 if ok_flag else -0.6))
                    cand_verdict = self._host_evaluator.issue_verdict(
                        attempt_id=att_id,
                        candidate_digest=c_dig,
                        evaluation_state=EvaluationState.PASSED if ok_flag else EvaluationState.FAILED,
                        passed_cases=1 if ok_flag else 0,
                        total_cases=1,
                        pass_reward=max(0.0, raw_r) if ok_flag else 1.0,
                        fail_penalty=min(0.0, raw_r) if not ok_flag else -0.6,
                        summary="host feedback evaluation",
                    )

                if cand_verdict is not None:
                    resolution = self.action.verdict_ledger.resolve_verdict(cand_verdict)
                    exec_result["evaluation_state"] = resolution.evaluation_state
                    exec_result["verified"] = resolution.verified
                    exec_result["correctness_reward"] = round(float(resolution.correctness_reward), 4)
                    exec_result["reward"] = round(float(resolution.correctness_reward), 4)
                    exec_result["verdict_outcome"] = resolution.outcome
                    if resolution.verdict is not None:
                        exec_result["verdict"] = resolution.verdict.public_metadata()
                    if exec_result["evaluation_state"] == EvaluationState.FAILED.value:
                        exec_result["status"] = "failed"
                    elif exec_result["evaluation_state"] in (EvaluationState.ERROR.value, EvaluationState.UNAVAILABLE.value):
                        exec_result["status"] = "evaluation_error"

            eval_state = exec_result["evaluation_state"]
            actual_reward = float(exec_result["correctness_reward"])
            learning_claimed = False
            if exec_result.get("verdict") and exec_result.get("attempt_id"):
                learning_claimed = self.action.verdict_ledger.claim_learning_update(
                    exec_result["attempt_id"],
                    exec_result["verdict"]["verdict_id"],
                )

            self._emit_signal(
                source="action",
                destination="*",
                classification=SignalType.ACTION_OUTCOME,
                payload={
                    "status": exec_result["status"],
                    "executed": exec_result["executed"],
                    "execution_state": exec_result["execution_state"],
                    "evaluation_state": eval_state,
                    "verified": exec_result["verified"],
                },
                activation_strength=0.80,
                confidence=0.90 if exec_result["verified"] else (0.30 if eval_state == EvaluationState.FAILED.value else 0.55),
                priority=0.80,
                origin="observed",
            )

            # Operational & educational feedback (kept strictly separate from correctness reward/verification).
            if self.is_enabled("world"):
                if isinstance(fb.get("observed_facts"), list):
                    self.world.observe_facts(fb["observed_facts"], tick=self.state.tick)
                if isinstance(fb.get("post_state"), dict) and selected_cand is not None:
                    self.world.record_transition(
                        structured.get("initial_state") or {},
                        str(selected_cand.answer),
                        fb["post_state"],
                        actual_reward if learning_claimed else 0.0,
                        tick=self.state.tick,
                    )
            if "understood" in fb:
                self.comm.apply_feedback(
                    sender=str(structured.get("sender", "human")),
                    understood=bool(fb["understood"]),
                    clarity_score=float(fb.get("clarity_score", 0.5)),
                )
            steps_completed.append("12_observe_results")

            # --- STEP 13: Calculate prediction errors ---
            is_graded = eval_state in (EvaluationState.PASSED.value, EvaluationState.FAILED.value) and learning_claimed
            predicted_val = selected_cand.utility if (selected_cand is not None and is_graded) else 0.0
            prediction_error = round(actual_reward - predicted_val, 4) if is_graded else 0.0
            if is_graded:
                self.state.record_prediction_error(
                    "task_outcome",
                    prediction_error,
                    {
                        "strategy": selected_cand.strategy if selected_cand else "abstain",
                        "reward": actual_reward,
                        "evaluation_state": eval_state,
                    },
                )
                self._emit_signal(
                    source="world",
                    destination="*",
                    classification=SignalType.PREDICTION_ERROR,
                    payload={"prediction_error": prediction_error, "reward": actual_reward, "evaluation_state": eval_state},
                    prediction_error=prediction_error,
                    learning_value=min(1.0, abs(prediction_error)),
                    activation_strength=min(1.0, 0.35 + abs(prediction_error)),
                    priority=0.75,
                    origin="observed",
                )
            steps_completed.append("13_calculate_prediction_errors")

            # --- STEP 14: Correct unsuccessful strategies ---
            failed_attempt = (
                (decision_bundle["decision"] == "execute" and not exec_result["executed"])
                or eval_state == EvaluationState.FAILED.value
            )
            if failed_attempt and selected_cand is not None:
                if self.is_enabled("reflect"):
                    self.reflect.record_failure(ctx_sig, selected_cand.strategy, selected_cand.answer)
                if self.is_enabled("attention"):
                    self.attention.on_outcome(False, selected_cand.strategy)
                if self.is_enabled("executive"):
                    self.executive.replan(self.state, failed_action=str(selected_cand.answer))
            elif exec_result["verified"] and learning_claimed:
                if self.is_enabled("reflect") and selected_cand is not None:
                    self.reflect.clear_failure(ctx_sig, selected_cand.strategy, selected_cand.answer)
                if self.is_enabled("attention"):
                    self.attention.on_outcome(True)
            steps_completed.append("14_correct_unsuccessful_strategies")

            # --- STEP 15: Update memories and learned pathways (strictly gated on idempotent accepted verdict) ---
            chosen_str = str(exec_result["output"]) if exec_result["executed"] else decision_bundle["decision"]
            strat_name = selected_cand.strategy if selected_cand is not None else "abstain"
            is_option_or_world_task = bool(structured.get("options")) or semantic_frame.get("task_type") == "world"
            policy_cues = cues if (is_option_or_world_task and not isinstance(exec_result["output"], list)) else []
            if self.is_enabled("learn") and learning_claimed:
                self.learn.update_from_experience(
                    cues=policy_cues,
                    strategy=strat_name,
                    chosen_action_or_answer=chosen_str,
                    reward=actual_reward,
                    prediction_error=prediction_error,
                    fabric=self.fabric if self.owns_fabric else None,
                    sensory_encoder=self.sensory_encoder if self.owns_fabric else None,
                    router=self.router,
                )
            if self.is_enabled("memory") and learning_claimed and self.config.learning_enabled:
                self.memory.store_episode(
                    cues=cues,
                    action=strat_name,
                    outcome=exec_result["output"],
                    reward=actual_reward,
                    prediction_error=prediction_error,
                    context_id=self.state.context_id,
                    tick=self.state.tick,
                    fabric=self.fabric if self.owns_fabric else None,
                    sensory_encoder=self.sensory_encoder if self.owns_fabric else None,
                )
            self.router.decay_eligibility(0.85)
            steps_completed.append("15_update_memories_and_pathways")

            # --- STEP 16: Consolidate useful experiences (requires verified authoritative verdict) ---
            if (
                self.is_enabled("skill")
                and self.config.learning_enabled
                and learning_claimed
                and exec_result["verified"]
            ):
                ops_seq = (
                    list(exec_result["output"])
                    if isinstance(exec_result["output"], list) and all(isinstance(x, str) for x in exec_result["output"])
                    else [op.get("op", str(op)) for op in selected_cand.operations]
                    if selected_cand and len(selected_cand.operations) >= 2
                    else []
                )
                if len(ops_seq) >= 2:
                    promoted = self.skill.observe_successful_sequence(
                        ops_seq,
                        cues,
                        actual_reward,
                        tick=self.state.tick,
                        verified=bool(exec_result["verified"]),
                        provenance=selected_cand.provenance if selected_cand else None,
                    )
                    if promoted is not None and self.is_enabled("memory"):
                        self.memory.store_procedural(
                            promoted["id"],
                            promoted["operations"],
                            promoted["invariant_cues"],
                            origin="acquired_skill",
                            tick=self.state.tick,
                        )
            if self.state.tick % 25 == 0:
                self.consolidate(replay_fabric=False)
            steps_completed.append("16_consolidate_experiences")

            per_cycle_logs.append({
                "cycle": cycle_idx,
                "steps": steps_completed,
                "recurred": False,
                "decision": decision_bundle["decision"],
                "strategy": strat_name,
                "execution_state": exec_result["execution_state"],
                "evaluation_state": eval_state,
                "verified": exec_result["verified"],
                "reward": round(actual_reward, 4),
                "prediction_error": prediction_error,
            })

            # If environment allows multi-attempt self-correction within the same task and attempt failed, recur!
            if failed_attempt and fb.get("allow_retry") and budget.cycles_used < budget.max_cycles:
                continue

            # Update executive goal completion & overall confidence estimates.
            succeeded_final = (
                bool(exec_result["verified"])
                or decision_bundle["decision"] in ("request_information", "report_contradiction")
            )
            if self.is_enabled("executive"):
                self.executive.update_completion(self.state, succeeded=succeeded_final, strategy=strat_name)
            if decision_bundle["decision"] in ("request_information", "report_contradiction", "abstain"):
                self.task_abstentions += 1
            elif failed_attempt:
                self.task_failures += 1
            elif exec_result["verified"]:
                self.task_successes += 1
                self.state.resolve_problem(f"contradiction-{self.state.tick}")
            else:
                self.task_ungraded += 1

            conf_final = selected_cand.confidence if selected_cand is not None else (0.85 if decision_bundle["decision"] in ("request_information", "report_contradiction") else 0.2)
            if eval_state == EvaluationState.FAILED.value:
                conf_final = min(conf_final, 0.20)
            unc_final = reflection_report.get("uncertainty", 0.5)
            prov_final = selected_cand.provenance if selected_cand is not None else "programmed"
            sim_flag = bool(selected_cand.simulated and selected_cand.provenance == "simulated") if selected_cand else False

            is_code_or_room = selected_cand is not None and (
                selected_cand.action_type == "sandbox_code" or selected_cand.action_type.startswith("room:")
            )
            if decision_bundle["decision"] == "report_contradiction":
                final_status = "contradiction"
            elif decision_bundle["decision"] == "request_information":
                final_status = "insufficient_information"
            elif not exec_result["executed"]:
                final_status = exec_result["status"]
            elif eval_state == EvaluationState.FAILED.value:
                final_status = "failed"
            elif eval_state in (EvaluationState.ERROR.value, EvaluationState.UNAVAILABLE.value):
                final_status = "evaluation_error"
            elif eval_state == EvaluationState.PASSED.value:
                final_status = "completed"
            elif is_code_or_room:
                final_status = "ungraded"
            else:
                final_status = "completed"

            self.state.confidence_estimates["overall"] = round(float(conf_final), 4)

            text_out = self.language.realize_response(
                status=final_status,
                answer=exec_result["output"],
                strategy=strat_name,
                provenance=prov_final,
                confidence=conf_final,
                simulated=sim_flag,
                missing_info=decision_bundle.get("reason") or exec_result.get("error"),
                verbosity=self.comm.encoding_verbosity,
            )
            outbound = self.comm.decode_outbound(
                text_response=text_out,
                semantic_content={
                    "answer": exec_result["output"],
                    "strategy": strat_name,
                    "cycles_used": budget.cycles_used,
                    "simulated": sim_flag,
                    "execution_state": exec_result["execution_state"],
                    "evaluation_state": eval_state,
                    "verified": exec_result["verified"],
                },
                confidence=conf_final,
                uncertainty=unc_final,
                status=final_status,
                provenance=prov_final,
                context_id=self.state.context_id,
                tick=self.state.tick,
            )
            budget.refresh_elapsed()
            trace_entry = {
                "tick": self.state.tick,
                "context_id": self.state.context_id,
                "attempt_id": exec_result.get("attempt_id"),
                "candidate_digest": exec_result.get("candidate_digest", ""),
                "stop_reason": stop_reason,
                "cycles_used": budget.cycles_used,
                "elapsed_ms": round(budget.elapsed_ms, 3),
                "status": final_status,
                "executed": bool(exec_result.get("executed", False)),
                "execution_completed": bool(exec_result.get("execution_completed", False)),
                "execution_state": exec_result["execution_state"],
                "evaluation_state": eval_state,
                "verified": bool(exec_result["verified"]),
                "correctness_reward": round(actual_reward, 4),
                "verdict": copy.deepcopy(exec_result.get("verdict")),
                "verdict_outcome": exec_result.get("verdict_outcome", "ungraded"),
                "learning_applied": bool(learning_claimed),
                "answer": copy.deepcopy(exec_result["output"]),
                "error": exec_result.get("error"),
                "strategy": strat_name,
                "provenance": prov_final,
                "confidence": round(float(conf_final), 4),
                "uncertainty": round(float(unc_final), 4),
                "prediction_error": prediction_error,
                "active_subsystems": sorted(self.router.active_subsystems_last_cycle),
                "cycle_logs": per_cycle_logs,
                "message": outbound,
            }
            self.cycle_traces.append(trace_entry)
            return trace_entry

        # Budget-exhausted fallback if loop exited before Step 10.
        budget.refresh_elapsed()
        self.task_abstentions += 1
        outbound = self.comm.decode_outbound(
            text_response=f"Halted due to {stop_reason}.",
            semantic_content={"answer": None, "stop_reason": stop_reason},
            confidence=0.0,
            uncertainty=1.0,
            status=stop_reason,
            provenance="programmed",
            context_id=self.state.context_id,
            tick=self.state.tick,
        )
        fallback = {
            "tick": self.state.tick,
            "context_id": self.state.context_id,
            "attempt_id": None,
            "candidate_digest": "",
            "stop_reason": stop_reason,
            "cycles_used": budget.cycles_used,
            "elapsed_ms": round(budget.elapsed_ms, 3),
            "status": stop_reason,
            "executed": False,
            "execution_completed": False,
            "execution_state": ExecutionState.TIMED_OUT.value if "time" in stop_reason else ExecutionState.CANCELLED.value,
            "evaluation_state": EvaluationState.UNGRADED.value,
            "verified": False,
            "correctness_reward": 0.0,
            "verdict": None,
            "verdict_outcome": "not_executed",
            "learning_applied": False,
            "answer": None,
            "error": stop_reason,
            "strategy": "none",
            "provenance": "programmed",
            "confidence": 0.0,
            "uncertainty": 1.0,
            "prediction_error": 0.0,
            "active_subsystems": sorted(self.router.active_subsystems_last_cycle),
            "cycle_logs": per_cycle_logs,
            "message": outbound,
        }
        self.cycle_traces.append(fallback)
        return fallback

    def _gather_available_facts(self, semantic_frame: dict) -> list[dict]:
        facts = copy.deepcopy(semantic_frame.get("facts") or [])
        seeds: set[str] = set()
        for f in facts:
            seeds.add(str(f.get("subject", "")).lower())
            seeds.add(str(f.get("object", "")).lower())
        q = semantic_frame.get("query")
        if isinstance(q, dict):
            if q.get("subject"):
                seeds.add(str(q["subject"]).lower())
            if q.get("object") and q.get("object") != "?":
                seeds.add(str(q["object"]).lower())
        for c in semantic_frame.get("concepts") or []:
            seeds.add(str(c).lower())
        seeds.discard("")
        if not seeds:
            return facts

        pool: list[dict] = []
        if self.is_enabled("world"):
            pool.extend(self.world.current_facts())
        if self.is_enabled("memory"):
            for sf in self.memory.semantic_facts():
                pool.append({
                    "subject": sf["subject"],
                    "relation": sf["relation"],
                    "object": sf["object"],
                    "confidence": sf["confidence"],
                    "origin": sf["provenance"],
                })

        # Expand 3-hop relational neighborhood around task entities.
        frontier = set(seeds)
        for _ in range(3):
            added_entities: set[str] = set()
            for item in pool:
                s = str(item.get("subject", "")).lower()
                o = str(item.get("object", "")).lower()
                if s in frontier or o in frontier:
                    if item not in facts:
                        facts.append(item)
                    added_entities.add(s)
                    added_entities.add(o)
            if added_entities.issubset(frontier):
                break
            frontier.update(added_entities)
        return facts

    def _generate_candidates(
        self,
        semantic_frame: dict,
        structured: dict,
        cues: list[str],
        all_facts: list[dict],
        retrieved_memories: list[dict],
    ) -> list[CandidateSolution]:
        candidates: list[CandidateSolution] = []

        # 1. Acquired Skill Gating (`BrainSkill`) — reusable multi-step procedures.
        if self.is_enabled("skill") and cues:
            matched_skills = self.skill.match_skills(cues)
            for m in matched_skills[:2]:
                sk = m["skill"]
                ev = m["evaluation"]
                avoid = set()
                for g in self.state.active_goals:
                    avoid.update(g.target_predicate.get("avoid_actions", []))
                if any(op in avoid for op in sk["operations"]):
                    continue
                candidates.append(CandidateSolution(
                    candidate_id=self._next_candidate_id(),
                    proposer="skill",
                    strategy="skill_reuse",
                    action_type="world_plan" if structured.get("operators") else "cognitive_answer",
                    operations=[{"op": op} for op in sk["operations"]],
                    answer=list(sk["operations"]),
                    confidence=ev["score"],
                    utility=min(0.98, 0.72 + 0.20 * ev["score"]),
                    uncertainty=round(1.0 - ev["score"], 4),
                    verified=True,
                    verification_detail=f"applicability_gate={ev['score']:.2f}",
                    provenance="acquired_skill",
                    supporting_concepts=list(ev["supporting_cues"]),
                ))

        # 2. Mathematical / Logical / Compositional Synthesis / Constraint Satisfaction (`BrainLogic`).
        if self.is_enabled("logic"):
            if structured.get("synthesize_operation") and structured.get("examples"):
                op_name = str(structured["synthesize_operation"])
                syn = self.logic.synthesize_learned_operation(op_name, structured["examples"])
                if syn["synthesized"]:
                    test_in = structured.get("test_input")
                    ans = (
                        self.logic.execute_operation(op_name, *(test_in if isinstance(test_in, (list, tuple)) else [test_in]))["value"]
                        if test_in is not None
                        else syn["pipeline"]
                    )
                    candidates.append(CandidateSolution(
                        candidate_id=self._next_candidate_id(),
                        proposer="logic",
                        strategy="mathematical",
                        action_type="cognitive_answer",
                        operations=syn["pipeline"],
                        answer=ans,
                        confidence=0.96,
                        utility=0.94,
                        uncertainty=0.04,
                        verified=True,
                        verification_detail=f"verified on {syn['examples_verified']} examples",
                        provenance="learned",
                        supporting_concepts=[op_name],
                    ))

            if semantic_frame.get("math_expression"):
                try:
                    ev = self.logic.evaluate_expression(
                        str(semantic_frame["math_expression"]),
                        structured.get("bindings"),
                    )
                    prov = "learned" if any(op in str(semantic_frame["math_expression"]) for op in self.logic.learned_operations) else "programmed"
                    candidates.append(CandidateSolution(
                        candidate_id=self._next_candidate_id(),
                        proposer="logic",
                        strategy="mathematical",
                        action_type="cognitive_answer",
                        answer=ev["value"],
                        confidence=ev["confidence"],
                        utility=0.95,
                        uncertainty=0.01,
                        verified=True,
                        verification_detail="ast_exact_evaluation",
                        provenance=prov,
                        supporting_concepts=cues[:6],
                    ))
                except Exception:
                    pass

            if structured.get("variables") and structured.get("constraints"):
                csp_res = self.logic.solve_constraints(structured["variables"], structured["constraints"])
                if csp_res["status"] == "satisfied":
                    candidates.append(CandidateSolution(
                        candidate_id=self._next_candidate_id(),
                        proposer="logic",
                        strategy="constraint_solver",
                        action_type="cognitive_answer",
                        answer=csp_res["solution"],
                        confidence=csp_res["confidence"],
                        utility=0.95,
                        uncertainty=0.02,
                        verified=csp_res["verified"],
                        verification_detail="all_constraints_verified",
                        provenance="programmed",
                        supporting_concepts=list(structured["variables"].keys()),
                    ))

        # 3. Social Perspective / Theory-of-Mind (`BrainSocial`).
        q = semantic_frame.get("query")
        if self.is_enabled("social") and isinstance(q, dict) and q.get("type") == "participant_belief":
            soc_res = self.social.query_participant_belief(
                q["agent"], q["subject"], q.get("relation", "located_in")
            )
            if soc_res["status"] == "resolved":
                candidates.append(CandidateSolution(
                    candidate_id=self._next_candidate_id(),
                    proposer="social",
                    strategy="social_perspective",
                    action_type="cognitive_answer",
                    answer=soc_res["belief"],
                    confidence=soc_res["confidence"],
                    utility=0.92,
                    uncertainty=soc_res["uncertainty"],
                    verified=True,
                    verification_detail=f"isolated_perspective:{q['agent']}",
                    provenance="inferred",
                    supporting_concepts=[q["agent"], q["subject"]],
                ))

        # 4. Deductive, Inductive, Analogical & State-Space Reasoning (`BrainReason`).
        if self.is_enabled("reason"):
            if isinstance(q, dict) and "subject" in q and "relation" in q and q.get("type") != "participant_belief":
                ded = self.reason.deduce(q, all_facts, semantic_frame.get("rules"))
                if ded["status"] in ("proved", "disproved"):
                    candidates.append(CandidateSolution(
                        candidate_id=self._next_candidate_id(),
                        proposer="reason",
                        strategy="deductive",
                        action_type="cognitive_answer",
                        answer=ded["answer"],
                        confidence=ded["confidence"],
                        utility=0.92,
                        uncertainty=ded["uncertainty"],
                        verified=True,
                        verification_detail=" -> ".join(ded["proof"][:4]),
                        provenance="programmed",
                        supporting_concepts=[str(q["subject"]), str(q["relation"])],
                    ))
                elif ded["status"] == "contradiction":
                    # Propagate contradiction into all_facts check via reflection
                    all_facts.append({"subject": str(q["subject"]), "relation": str(q["relation"]), "object": str(q.get("object", "x"))})
                    all_facts.append({"subject": str(q["subject"]), "relation": "not_" + str(q["relation"]), "object": str(q.get("object", "x"))})

            if structured.get("analogy"):
                an = structured["analogy"]
                an_res = self.reason.analogize(an["source"], an["target"], tuple(an["query"]))
                if an_res["answer"] is not None:
                    candidates.append(CandidateSolution(
                        candidate_id=self._next_candidate_id(),
                        proposer="reason",
                        strategy="analogical",
                        action_type="cognitive_answer",
                        answer=an_res["answer"],
                        confidence=an_res["confidence"],
                        utility=0.86,
                        uncertainty=an_res["uncertainty"],
                        verified=True,
                        verification_detail=f"structure_mapping:{an_res['mapping']}",
                        provenance="inferred",
                        supporting_concepts=cues[:6],
                    ))

            if semantic_frame.get("examples") and not structured.get("synthesize_operation"):
                ind = self.reason.induce_from_examples(
                    semantic_frame["examples"],
                    structured.get("query_features"),
                )
                if ind.get("answer") is not None:
                    candidates.append(CandidateSolution(
                        candidate_id=self._next_candidate_id(),
                        proposer="reason",
                        strategy="inductive",
                        action_type="cognitive_answer",
                        answer=ind["answer"],
                        confidence=ind["confidence"],
                        utility=0.84,
                        uncertainty=ind["uncertainty"],
                        verified=ind["confidence"] >= 0.70,
                        verification_detail="induced_invariant_features",
                        provenance="learned",
                        supporting_concepts=cues[:6],
                    ))

            if structured.get("initial_state") is not None and structured.get("goal_conditions") and structured.get("operators"):
                avoid_ops: list[str] = []
                for g in self.state.active_goals:
                    avoid_ops.extend(g.target_predicate.get("avoid_actions", []))
                plan_res = self.reason.solve_state_space(
                    structured["initial_state"],
                    structured["goal_conditions"],
                    structured["operators"],
                    avoid_actions=avoid_ops,
                )
                if plan_res["status"] == "solved":
                    candidates.append(CandidateSolution(
                        candidate_id=self._next_candidate_id(),
                        proposer="reason",
                        strategy="state_space_plan",
                        action_type="world_plan",
                        operations=[{"op": step} for step in plan_res["plan"]],
                        answer=plan_res["plan"],
                        predicted_outcome=plan_res["final_state"],
                        confidence=plan_res["confidence"],
                        utility=0.90,
                        uncertainty=round(1.0 - plan_res["confidence"], 4),
                        verified=True,
                        verification_detail=f"state_search_expansions={plan_res['expansions']}",
                        provenance="programmed",
                        supporting_concepts=cues[:6],
                    ))

        # 5. Creative Conceptual Blending (`BrainImagine`).
        if self.is_enabled("imagine") and structured.get("concept_catalog") and structured.get("required_properties"):
            existing_set = {tuple(sorted(x)) for x in structured.get("existing_combinations", [])}
            blend = self.imagine.combine_concepts(
                structured["concept_catalog"],
                structured["required_properties"],
                structured.get("forbidden_properties"),
                existing_combinations=existing_set,
            )
            if blend["best"] is not None:
                best_b = blend["best"]
                candidates.append(CandidateSolution(
                    candidate_id=self._next_candidate_id(),
                    proposer="imagine",
                    strategy="creative_blend",
                    action_type="cognitive_answer",
                    answer=best_b["components"],
                    predicted_outcome={"emergent_properties": best_b["emergent_properties"]},
                    confidence=best_b["score"],
                    utility=0.88,
                    uncertainty=round(1.0 - best_b["score"], 4),
                    simulated=True,
                    verified=True,
                    verification_detail="constraints_and_novelty_verified",
                    provenance="simulated",
                    supporting_concepts=best_b["components"],
                ))

        # 6. Isolated Sandbox Code Execution Candidate (`BrainAction` + Guardian).
        # Candidate is NEVER marked verified before execution + authoritative grading!
        if structured.get("sandbox_code"):
            candidates.append(CandidateSolution(
                candidate_id=self._next_candidate_id(),
                proposer="action",
                strategy="mathematical",
                action_type="sandbox_code",
                operations=[{"code": structured["sandbox_code"], "inputs": structured.get("sandbox_inputs", {})}],
                answer=None,
                confidence=0.85,
                utility=0.88,
                uncertainty=0.15,
                verified=False,
                verification_detail="ast_preflight_only",
                provenance=str(structured.get("sandbox_provenance", "programmed")),
                supporting_concepts=cues[:4],
            ))

        # 7. Contextual Experience Policy & Associative Memory Recall (`BrainLearn` + `BrainMemory`).
        options = structured.get("options")
        if self.is_enabled("learn") and cues:
            pol = self.learn.predict_from_cues(cues, available_options=options)
            if pol["predicted"] is not None and (pol["value"] > -0.05 or options is None):
                candidates.append(CandidateSolution(
                    candidate_id=self._next_candidate_id(),
                    proposer="learn",
                    strategy="associative_memory",
                    action_type="cognitive_answer",
                    answer=pol["predicted"],
                    confidence=max(0.35, pol["confidence"]),
                    utility=round(0.65 + 0.30 * pol["value"], 4),
                    uncertainty=round(1.0 - pol["confidence"], 4),
                    verified=pol["confidence"] >= 0.55 and pol["value"] > 0.2,
                    verification_detail="learned_contextual_policy",
                    provenance="learned",
                    supporting_concepts=cues[:6],
                ))

        if options:
            # Exploratory candidate over unexplored or least-penalized options for adaptive learning!
            tried_bad = set()
            if self.is_enabled("learn"):
                all_sc = self.learn.predict_from_cues(cues, available_options=options).get("all_scores", {})
                tried_bad = {opt for opt, sc in all_sc.items() if sc < -0.05}
            untried = [opt for opt in options if opt not in tried_bad]
            choice_pool = untried or list(options)
            # Deterministic exploration choice indexed by tick/cues when no positive learned policy exists yet.
            pick = choice_pool[(self.seed + self.state.tick) % len(choice_pool)]
            candidates.append(CandidateSolution(
                candidate_id=self._next_candidate_id(),
                proposer="executive",
                strategy="associative_memory",
                action_type="cognitive_answer",
                answer=pick,
                confidence=0.45,
                utility=0.52,
                uncertainty=0.55,
                verified=False,
                verification_detail="bounded_option_exploration",
                provenance="programmed",
                supporting_concepts=cues[:4],
            ))

        # 8. Declarative vocabulary/fact ingestion acknowledgement when no query or option is requested.
        if (
            not candidates
            and semantic_frame.get("query") is None
            and not structured.get("options")
            and (semantic_frame.get("learned_words") or semantic_frame.get("facts"))
        ):
            candidates.append(CandidateSolution(
                candidate_id=self._next_candidate_id(),
                proposer="language",
                strategy="associative_memory",
                action_type="cognitive_answer",
                answer={
                    "learned_words": list(semantic_frame.get("learned_words", [])),
                    "facts_integrated": len(semantic_frame.get("facts", [])),
                },
                confidence=0.95,
                utility=0.90,
                uncertainty=0.05,
                verified=True,
                verification_detail="declarative_grounding_committed",
                provenance="learned" if semantic_frame.get("learned_words") else "observed",
                supporting_concepts=cues[:6],
            ))

        # 9. Direct Episodic / Working Memory Recall Candidate when querying previously stored cue-based items.
        if self.is_enabled("memory") and retrieved_memories and not candidates and semantic_frame.get("query") is None:
            top_mem = retrieved_memories[0]
            rec = top_mem["record"]
            recalled_ans = rec.get("outcome") if "outcome" in rec else rec.get("object") or rec.get("value")
            if recalled_ans is not None and top_mem["score"] >= 0.35:
                candidates.append(CandidateSolution(
                    candidate_id=self._next_candidate_id(),
                    proposer="memory",
                    strategy="associative_memory",
                    action_type="cognitive_answer",
                    answer=recalled_ans,
                    confidence=top_mem["score"],
                    utility=round(0.60 + 0.25 * top_mem["score"], 4),
                    uncertainty=round(1.0 - top_mem["score"], 4),
                    verified=top_mem["score"] >= 0.65,
                    verification_detail=f"recalled_from_{top_mem['store']}",
                    provenance="recalled",
                    supporting_concepts=cues[:6],
                ))

        return candidates

    def consolidate(self, replay_count: int = 16, *, replay_fabric: bool = True) -> dict:
        """Consolidate STM/episodic memories, decay weak traces, and optionally run NeuralFabric sleep replay."""
        mem_res = self.memory.consolidate(current_tick=self.state.tick) if self.is_enabled("memory") else {"promoted_ltm": 0, "promoted_semantic": 0}
        forget_res = self.memory.decay_and_forget(current_tick=self.state.tick) if self.is_enabled("memory") else {"forgotten": 0}
        neural_res = (
            self.fabric.sleep(replay_count)
            if replay_fabric and self.owns_fabric and replay_count > 0
            else {"replayed": 0}
        )
        return {
            "memory_consolidation": mem_res,
            "forgetting": forget_res,
            "neural_replay": neural_res,
            "acquired_skills": len(self.skill.acquired_skills),
        }

    def record_developmental_milestone(self, milestone: str, score: float, samples: int) -> None:
        if milestone in ("sensory_association", "recurrent_persistence", "action_reward", "associative_recall", "planning", "skills"):
            record_fabric_evidence(self.fabric, milestone, float(score), int(samples))

    def snapshot(self) -> dict:
        total = max(1, self.total_tasks_processed)
        return {
            "version": CPE_CHECKPOINT_VERSION,
            "tick": self.state.tick,
            "total_cycles": self.state.total_cycles,
            "total_tasks": self.total_tasks_processed,
            "rates": {
                "success_rate": round(self.task_successes / total, 4),
                "failure_rate": round(self.task_failures / total, 4),
                "ungraded_rate": round(self.task_ungraded / total, 4),
                "abstention_rate": round(self.task_abstentions / total, 4),
            },
            "config": asdict(self.config),
            "disabled_subsystems": sorted(self.disabled_subsystems),
            "state": self.state.snapshot(),
            "router": self.router.snapshot(),
            "subsystems": {name: sub.snapshot() for name, sub in self.subsystems.items()},
            "fabric_summary": self.fabric.snapshot(),
            "recent_traces": list(self.cycle_traces)[-8:],
        }

    def saved_state(self) -> dict:
        return {
            "cpe_version": CPE_CHECKPOINT_VERSION,
            "seed": self.seed,
            "config": asdict(self.config),
            "disabled_subsystems": sorted(self.disabled_subsystems),
            "total_tasks_processed": self.total_tasks_processed,
            "task_successes": self.task_successes,
            "task_failures": self.task_failures,
            "task_ungraded": self.task_ungraded,
            "task_abstentions": self.task_abstentions,
            "cand_seq": self.cand_seq,
            "state": self.state.saved_state(),
            "router": self.router.saved_state(),
            "subsystems": {name: sub.saved_state() for name, sub in self.subsystems.items()},
        }

    def restore_state(self, saved: dict) -> None:
        if not isinstance(saved, dict):
            raise ValueError("invalid CPE checkpoint dictionary")
        ver = saved.get("cpe_version", 1)
        if ver not in (1, CPE_CHECKPOINT_VERSION):
            raise ValueError(f"unsupported CPE checkpoint version: {ver!r}")
        self.total_tasks_processed = int(saved.get("total_tasks_processed", 0))
        self.task_successes = int(saved.get("task_successes", 0))
        self.task_failures = int(saved.get("task_failures", 0))
        self.task_ungraded = int(saved.get("task_ungraded", 0))
        self.task_abstentions = int(saved.get("task_abstentions", 0))
        self.cand_seq = int(saved.get("cand_seq", 0))
        if "disabled_subsystems" in saved:
            self.disabled_subsystems = set(saved["disabled_subsystems"])
        if "state" in saved:
            self.state.restore_state(saved["state"])
        if "router" in saved:
            self.router.restore_state(saved["router"])
        subs = saved.get("subsystems", {})
        for name, sub in self.subsystems.items():
            if name in subs:
                sub.restore_state(subs[name])

    def save_checkpoint(self, base_path: str | Path) -> dict:
        """Atomically save standalone CPE state + NeuralFabric .npz checkpoint."""
        base = Path(base_path)
        base.parent.mkdir(parents=True, exist_ok=True)
        fabric_path = base.with_suffix(".fabric.npz")
        json_path = base.with_suffix(".cpe.json")

        generation = save_checkpoint(self.fabric, fabric_path, self.state.tick)
        payload = {
            "cpe_checkpoint_version": CPE_CHECKPOINT_VERSION,
            "fabric_file": fabric_path.name,
            "fabric_generation": generation,
            "engine": self.saved_state(),
        }
        fd, tmp = tempfile.mkstemp(prefix=json_path.name + ".", suffix=".tmp", dir=base.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            for attempt in range(40):
                try:
                    os.replace(tmp, json_path)
                    break
                except PermissionError:
                    if attempt == 39:
                        raise
                    time.sleep(0.01)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return {"cpe_file": str(json_path), "fabric_file": str(fabric_path), "generation": generation}

    @classmethod
    def load_checkpoint(cls, base_path: str | Path) -> "CognitiveProcessingEngine":
        base = Path(base_path)
        json_path = base if base.suffix == ".json" else base.with_suffix(".cpe.json")
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if payload.get("cpe_checkpoint_version") not in (1, CPE_CHECKPOINT_VERSION):
            raise ValueError("unsupported standalone CPE checkpoint version")
        fabric_path = json_path.parent / payload["fabric_file"]
        fabric = load_checkpoint(fabric_path, expected_generation=payload["fabric_generation"])
        engine_state = payload["engine"]
        engine = cls(config=engine_state.get("config"), seed=engine_state.get("seed", fabric.seed), fabric=fabric)
        engine.owns_fabric = True
        engine.restore_state(engine_state)
        return engine

"""BrainAttention and BrainExecutive subsystems.

BrainAttention selects relevant signals, inhibits distractors, allocates compute
resources dynamically, detects novelty, and shifts focus after repeated failure.
BrainExecutive handles goal formation, hierarchical goal decomposition, scheduling,
planning, conflict resolution, decision-making, dynamic replanning, and completion checks.
"""
from __future__ import annotations

import copy

from backend.cpe.protocol import SUBSYSTEM_IDS, CognitiveSignal
from backend.cpe.state import CandidateSolution, GlobalCognitiveState, GoalRecord
from backend.cpe.subsystems.base import CognitiveSubsystem


class BrainAttention(CognitiveSubsystem):
    """Dynamic salience filtering, distractor inhibition, and failure-driven focus shift."""

    subsystem_id = "attention"

    def __init__(self, seed: int = 0, top_k_focus: int = 5) -> None:
        super().__init__(seed)
        self.top_k_focus = max(2, int(top_k_focus))
        self.current_focus: list[str] = []
        self.suppressed_cues: dict[str, float] = {}
        self.concept_familiarity: dict[str, int] = {}
        self.subsystem_gains: dict[str, float] = {name: 1.0 for name in SUBSYSTEM_IDS}
        self.consecutive_failures: int = 0
        self.attention_shifts: int = 0
        self.suppressed_signals_count: int = 0
        self.capabilities_manifest = {
            "salience_k_wta_filtering": "programmed",
            "dynamic_resource_allocation": "programmed",
            "novelty_familiarity_tracking": "learned",
            "failure_driven_focus_shift": "learned",
        }

    def evaluate_signals(
        self,
        signals: list[CognitiveSignal],
        active_goal_concepts: list[str],
        *,
        task_type: str = "general",
    ) -> tuple[list[CognitiveSignal], list[CognitiveSignal], float]:
        """Select salient signals, suppress irrelevant distractors, and compute novelty."""
        goal_set = {str(c).lower() for c in active_goal_concepts}
        scored: list[tuple[float, CognitiveSignal]] = []
        novelties: list[float] = []

        for sig in signals:
            sig_concepts = [c.lower() for c in sig.associated_concepts]
            if sig_concepts:
                fam = sum(min(1.0, self.concept_familiarity.get(c, 0) / 8.0) for c in sig_concepts) / len(sig_concepts)
                novelty = round(1.0 - fam, 4)
            else:
                novelty = 0.35
            novelties.append(novelty)
            for c in sig_concepts[:12]:
                self.concept_familiarity[c] = min(1000, self.concept_familiarity.get(c, 0) + 1)

            goal_overlap = (
                len(goal_set & set(sig_concepts)) / max(1, len(goal_set))
                if goal_set and sig_concepts
                else 0.35
            )
            suppression = max((self.suppressed_cues.get(c, 0.0) for c in sig_concepts), default=0.0)
            surprise = min(1.0, abs(sig.prediction_error))
            salience = (
                0.30 * sig.priority
                + 0.25 * sig.activation_strength
                + 0.20 * goal_overlap
                + 0.15 * novelty
                + 0.10 * surprise
                - 0.45 * suppression
            )
            if sig.payload.get("distractor") is True:
                salience *= 0.25
            scored.append((round(max(0.0, min(1.0, salience)), 4), sig))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        selected: list[CognitiveSignal] = []
        suppressed: list[CognitiveSignal] = []
        for idx, (salience, sig) in enumerate(scored):
            if idx < self.top_k_focus and salience >= 0.18:
                sig.activation_strength = max(sig.activation_strength, salience)
                selected.append(sig)
            else:
                suppressed.append(sig)
                self.suppressed_signals_count += 1

        self.current_focus = []
        for sig in selected:
            for c in sig.associated_concepts:
                if c.lower() not in self.current_focus:
                    self.current_focus.append(c.lower())
        self.current_focus = self.current_focus[:8]

        mean_novelty = round(sum(novelties) / max(1, len(novelties)), 4)
        self._allocate_resources(task_type=task_type, novelty=mean_novelty)
        self.record_activation(min(1.0, 0.35 + 0.12 * len(selected)))
        return selected, suppressed, mean_novelty

    def _allocate_resources(self, *, task_type: str, novelty: float) -> None:
        gains = {name: 0.70 for name in SUBSYSTEM_IDS}
        gains["comm"] = 0.85
        gains["language"] = 0.85
        gains["attention"] = 0.90
        gains["executive"] = 0.95
        gains["memory"] = 0.85
        gains["reflect"] = 0.85

        if task_type in ("logic", "math", "constraints"):
            gains["logic"] = 1.25
            gains["reason"] = 0.95
            gains["social"] = 0.35
        elif task_type in ("reasoning", "analogy", "causal"):
            gains["reason"] = 1.25
            gains["memory"] = 1.05
            gains["imagine"] = 0.95
            gains["social"] = 0.40
        elif task_type in ("planning", "skill", "world"):
            gains["executive"] = 1.20
            gains["imagine"] = 1.15
            gains["skill"] = 1.15
            gains["world"] = 1.10
        elif task_type == "social":
            gains["social"] = 1.30
            gains["reason"] = 1.05
            gains["comm"] = 1.05
        else:
            gains["reason"] = 1.05
            gains["logic"] = 1.00
            gains["imagine"] = 0.95
            gains["skill"] = 0.95
            gains["world"] = 0.90

        if novelty >= 0.6:
            gains["imagine"] = min(1.35, gains["imagine"] + 0.2)
            gains["learn"] = 1.15
        if self.consecutive_failures >= 1:
            gains["reflect"] = 1.30
            gains["imagine"] = 1.20

        self.subsystem_gains = {k: round(v, 4) for k, v in gains.items()}

    def normalized_shares(self) -> dict[str, float]:
        total = sum(self.subsystem_gains.values()) or 1.0
        return {k: round(v / total, 4) for k, v in self.subsystem_gains.items()}

    def on_outcome(self, succeeded: bool, failed_strategy_or_cue: str | None = None) -> dict:
        """Shift attention away from repeatedly failing cues/strategies."""
        shifted = False
        if succeeded:
            self.consecutive_failures = 0
            # Decay temporary cue suppressions
            self.suppressed_cues = {
                k: round(v * 0.6, 4) for k, v in self.suppressed_cues.items() if v * 0.6 >= 0.05
            }
        else:
            self.consecutive_failures += 1
            if failed_strategy_or_cue:
                key = failed_strategy_or_cue.lower()
                self.suppressed_cues[key] = min(0.9, self.suppressed_cues.get(key, 0.0) + 0.35)
            if self.consecutive_failures >= 2:
                self.attention_shifts += 1
                shifted = True
        return {"shifted": shifted, "consecutive_failures": self.consecutive_failures}

    def snapshot(self) -> dict:
        return {
            **super().snapshot(),
            "current_focus": list(self.current_focus),
            "suppressed_cues": dict(self.suppressed_cues),
            "consecutive_failures": self.consecutive_failures,
            "attention_shifts": self.attention_shifts,
            "suppressed_signals_count": self.suppressed_signals_count,
            "subsystem_gains": dict(self.subsystem_gains),
        }

    def saved_state(self) -> dict:
        return {
            **super().saved_state(),
            "current_focus": list(self.current_focus),
            "suppressed_cues": dict(self.suppressed_cues),
            "concept_familiarity": dict(list(self.concept_familiarity.items())[-256:]),
            "consecutive_failures": self.consecutive_failures,
            "attention_shifts": self.attention_shifts,
            "suppressed_signals_count": self.suppressed_signals_count,
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        self.current_focus = list(state.get("current_focus", []))
        self.suppressed_cues = {str(k): float(v) for k, v in state.get("suppressed_cues", {}).items()}
        self.concept_familiarity = {str(k): int(v) for k, v in state.get("concept_familiarity", {}).items()}
        self.consecutive_failures = int(state.get("consecutive_failures", 0))
        self.attention_shifts = int(state.get("attention_shifts", 0))
        self.suppressed_signals_count = int(state.get("suppressed_signals_count", 0))


class BrainExecutive(CognitiveSubsystem):
    """Goal formation, DAG decomposition, scheduling, conflict resolution, and replanning."""

    subsystem_id = "executive"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.goal_seq = 0
        self.replans_triggered = 0
        self.conflicts_resolved = 0
        self.completed_goals = 0
        self.capabilities_manifest = {
            "goal_formation_and_dag": "programmed",
            "priority_scheduling": "programmed",
            "conflict_arbitration": "programmed",
            "dynamic_replanning": "programmed",
            "learned_utility_weighting": "learned",
        }
        self.strategy_utility_bonus: dict[str, float] = {}

    def _next_goal_id(self) -> str:
        self.goal_seq += 1
        return f"goal-{self.goal_seq}"

    def form_and_decompose_goals(
        self,
        semantic_frame: dict,
        state: GlobalCognitiveState,
        *,
        tick: int = 0,
    ) -> list[GoalRecord]:
        """Form top-level goal and decompose multi-step targets into ordered subgoals."""
        explicit_goal = semantic_frame.get("goal")
        raw_text = semantic_frame.get("raw_text") or ""
        intent = semantic_frame.get("intent", "process")
        task_type = semantic_frame.get("task_type", "general")

        desc = (
            explicit_goal.get("description")
            if isinstance(explicit_goal, dict) and explicit_goal.get("description")
            else (str(explicit_goal) if isinstance(explicit_goal, str) else raw_text or f"{task_type}:{intent}")
        )[:160]

        target_pred = (
            copy.deepcopy(explicit_goal)
            if isinstance(explicit_goal, dict)
            else {"intent": intent, "task_type": task_type, "query": copy.deepcopy(semantic_frame.get("query"))}
        )

        root = GoalRecord(
            goal_id=self._next_goal_id(),
            description=desc,
            goal_type=task_type,
            target_predicate=target_pred,
            priority=float(target_pred.get("priority", 0.85)),
            status="active",
            created_tick=tick,
        )
        created = [root]

        # Decompose compound / multi-step subgoals if target specifies multiple subtargets or steps.
        subtargets = target_pred.get("subgoals") or target_pred.get("required_states") or []
        prev_sub_id: str | None = None
        for idx, sub in enumerate(subtargets[:8]):
            sub_id = self._next_goal_id()
            sub_desc = sub.get("description", f"subgoal-{idx + 1}") if isinstance(sub, dict) else str(sub)
            sub_rec = GoalRecord(
                goal_id=sub_id,
                description=sub_desc,
                goal_type=task_type,
                target_predicate=sub if isinstance(sub, dict) else {"target": sub},
                parent_id=root.goal_id,
                requires=[prev_sub_id] if prev_sub_id else [],
                priority=round(max(0.4, root.priority - 0.03 * idx), 4),
                status="active",
                created_tick=tick,
            )
            root.subgoals.append(sub_id)
            prev_sub_id = sub_id
            created.append(sub_rec)

        # Keep active goals bounded and prioritized.
        state.active_goals = [g for g in state.active_goals if g.status == "active"][-16:] + created
        state.active_goals.sort(key=lambda g: g.priority, reverse=True)
        self.record_activation(0.80)
        return created

    def ready_goals(self, state: GlobalCognitiveState) -> list[GoalRecord]:
        completed_ids = {g.goal_id for g in state.active_goals if g.status == "completed"}
        ready = []
        for g in state.active_goals:
            if g.status != "active":
                continue
            if all(req in completed_ids for req in g.requires):
                ready.append(g)
        ready.sort(key=lambda g: g.priority, reverse=True)
        return ready

    def arbitrate_and_select(
        self,
        candidates: list[CandidateSolution],
        *,
        suppressed_strategies: dict[str, float] | None = None,
        uncertainty_ceiling: float = 0.82,
    ) -> dict:
        """Resolve competing candidate solutions and select winning action or abstain."""
        if not candidates:
            return {
                "decision": "abstain",
                "selected": None,
                "reason": "no_candidates",
                "conflict_detected": False,
            }

        suppressed = suppressed_strategies or {}
        scored: list[tuple[float, CandidateSolution]] = []
        for cand in candidates:
            strat_bonus = self.strategy_utility_bonus.get(cand.strategy, 0.0)
            penalty = suppressed.get(cand.strategy.lower(), 0.0)
            ver_bonus = 0.22 if cand.verified else 0.0
            sim_bonus = (
                0.12 * float(cand.simulation_outcome.get("net_value", 0.0))
                if isinstance(cand.simulation_outcome, dict)
                else 0.0
            )
            total_score = (
                0.42 * cand.utility
                + 0.35 * cand.confidence
                - 0.20 * cand.uncertainty
                + ver_bonus
                + sim_bonus
                + strat_bonus
                - 0.45 * penalty
            )
            scored.append((round(total_score, 4), cand))

        scored.sort(key=lambda pair: pair[0], reverse=True)

        # Detect close conflict between distinct answers from top 2 candidates.
        conflict = False
        if len(scored) >= 2:
            s1, c1 = scored[0]
            s2, c2 = scored[1]
            if abs(s1 - s2) < 0.08 and str(c1.answer) != str(c2.answer):
                conflict = True
                self.conflicts_resolved += 1
                # Prefer verified over unverified, or observed/learned over pure guess.
                if c2.verified and not c1.verified:
                    scored[0], scored[1] = scored[1], scored[0]

        best_score, winner = scored[0]
        if winner.uncertainty > uncertainty_ceiling and not winner.verified:
            return {
                "decision": "request_information",
                "selected": winner,
                "score": best_score,
                "reason": "excessive_uncertainty",
                "conflict_detected": conflict,
            }

        return {
            "decision": "execute",
            "selected": winner,
            "score": best_score,
            "reason": "utility_winner",
            "conflict_detected": conflict,
        }

    def replan(
        self,
        state: GlobalCognitiveState,
        *,
        failed_action: str | None = None,
        blocked_step: str | None = None,
    ) -> dict:
        """Invalidate blocked path/action and generate updated goal constraints for next cycle."""
        self.replans_triggered += 1
        updated_goals = 0
        for g in state.active_goals:
            if g.status == "active":
                g.attempts += 1
                avoid_list = g.target_predicate.setdefault("avoid_actions", [])
                if failed_action and failed_action not in avoid_list:
                    avoid_list.append(failed_action)
                if blocked_step and blocked_step not in avoid_list:
                    avoid_list.append(blocked_step)
                updated_goals += 1
        return {
            "replanned": True,
            "replans_triggered": self.replans_triggered,
            "updated_goals": updated_goals,
        }

    def update_completion(self, state: GlobalCognitiveState, succeeded: bool, strategy: str | None = None) -> None:
        if strategy:
            cur = self.strategy_utility_bonus.get(strategy, 0.0)
            delta = 0.04 if succeeded else -0.05
            self.strategy_utility_bonus[strategy] = round(max(-0.25, min(0.25, cur + delta)), 4)
        for g in state.active_goals:
            if g.status == "active":
                if succeeded:
                    g.status = "completed"
                    g.progress = 1.0
                    self.completed_goals += 1
                elif g.attempts >= 3:
                    g.status = "failed"

    def snapshot(self) -> dict:
        return {
            **super().snapshot(),
            "replans_triggered": self.replans_triggered,
            "conflicts_resolved": self.conflicts_resolved,
            "completed_goals": self.completed_goals,
            "strategy_utility_bonus": dict(self.strategy_utility_bonus),
        }

    def saved_state(self) -> dict:
        return {
            **super().saved_state(),
            "goal_seq": self.goal_seq,
            "replans_triggered": self.replans_triggered,
            "conflicts_resolved": self.conflicts_resolved,
            "completed_goals": self.completed_goals,
            "strategy_utility_bonus": dict(self.strategy_utility_bonus),
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        self.goal_seq = int(state.get("goal_seq", 0))
        self.replans_triggered = int(state.get("replans_triggered", 0))
        self.conflicts_resolved = int(state.get("conflicts_resolved", 0))
        self.completed_goals = int(state.get("completed_goals", 0))
        self.strategy_utility_bonus = {str(k): float(v) for k, v in state.get("strategy_utility_bonus", {}).items()}

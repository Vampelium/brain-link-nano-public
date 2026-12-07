"""BrainLearn, BrainReflect, and BrainSkill subsystems.

BrainLearn drives incremental learning across NeuralFabric plasticity, CSP pathway
weights, contextual strategy reinforcement, and concept associations.
BrainReflect provides metacognitive contradiction detection, uncertainty calibration,
assumption checking, and repeated-failure strategy correction.
BrainSkill consolidates successful operation sequences into reusable, precondition-gated,
composable skills while preserving existing SkillRuntime compatibility.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from backend.cpe.subsystems.base import CognitiveSubsystem


class BrainLearn(CognitiveSubsystem):
    """Multi-level incremental adaptive learning coordinator."""

    subsystem_id = "learn"

    STRATEGIES: tuple[str, ...] = (
        "deductive",
        "inductive",
        "analogical",
        "mathematical",
        "constraint_solver",
        "state_space_plan",
        "skill_reuse",
        "social_perspective",
        "creative_blend",
        "associative_memory",
    )

    def __init__(self, seed: int = 0, learning_enabled: bool = True) -> None:
        super().__init__(seed)
        self.learning_enabled = bool(learning_enabled)
        self.strategy_weights: dict[str, float] = {name: 0.50 for name in self.STRATEGIES}
        # Contextual cue -> {action/answer: {"value": float, "count": int}}
        self.contextual_policies: dict[str, dict[str, dict]] = {}
        self.learning_events: int = 0
        self.synapses_modified: int = 0
        self.capabilities_manifest = {
            "neural_fabric_hebbian_eligibility_coupling": "programmed",
            "csp_pathway_reinforcement": "learned",
            "contextual_strategy_bandit": "learned",
            "cue_action_contingency_adaptation": "learned",
        }

    def predict_from_cues(self, cues: list[str], available_options: list[str] | None = None) -> dict:
        """Predict highest-value learned response from observed contextual cues (supports reversal adaptation)."""
        scores: dict[str, list[tuple[float, int]]] = {}
        for cue in cues:
            c_key = str(cue).lower()
            for opt, stats in self.contextual_policies.get(c_key, {}).items():
                if available_options is not None and opt not in available_options:
                    continue
                scores.setdefault(opt, []).append((stats["value"], stats["count"]))
        if not scores:
            return {"predicted": None, "value": 0.0, "confidence": 0.0, "provenance": "learned"}

        aggregated: list[tuple[float, float, str]] = []
        for opt, pairs in scores.items():
            total_w = sum(min(8, cnt) for _, cnt in pairs)
            mean_val = sum(val * min(8, cnt) for val, cnt in pairs) / max(1, total_w)
            conf = 1.0 - math.exp(-total_w / 3.0)
            aggregated.append((mean_val, conf, opt))
        aggregated.sort(reverse=True)
        best_val, best_conf, best_opt = aggregated[0]
        return {
            "predicted": best_opt,
            "value": round(best_val, 4),
            "confidence": round(best_conf, 4),
            "all_scores": {opt: round(v, 4) for v, _, opt in aggregated},
            "provenance": "learned",
        }

    def update_from_experience(
        self,
        *,
        cues: list[str],
        strategy: str,
        chosen_action_or_answer: str,
        reward: float,
        prediction_error: float,
        fabric=None,
        sensory_encoder=None,
        router=None,
    ) -> dict:
        """Apply incremental local learning across contextual policy, strategies, CSP, and NeuralFabric."""
        if not self.learning_enabled:
            return {
                "learning_enabled": False,
                "strategy_delta": 0.0,
                "fabric_plasticity": {"strengthened": 0, "weakened": 0},
                "pathway_plasticity": {"strengthened": 0, "weakened": 0},
            }

        self.learning_events += 1
        r = float(np.clip(reward, -1.0, 1.0))

        # 1. Contextual cue -> action/outcome learning (high responsiveness to prediction error for adaptation).
        alpha = min(0.65, 0.28 + 0.25 * min(1.0, abs(prediction_error)))
        policy_updates = 0
        act_key = str(chosen_action_or_answer)
        for cue in cues[:16]:
            c_key = str(cue).lower()
            bucket = self.contextual_policies.setdefault(c_key, {})
            rec = bucket.setdefault(act_key, {"value": 0.0, "count": 0})
            rec["value"] = round(rec["value"] + alpha * (r - rec["value"]), 4)
            rec["count"] += 1
            policy_updates += 1
            if len(bucket) > 24:
                weakest = min(bucket, key=lambda k: bucket[k]["count"])
                if weakest != act_key:
                    bucket.pop(weakest, None)
        if len(self.contextual_policies) > 512:
            oldest_key = next(iter(self.contextual_policies))
            self.contextual_policies.pop(oldest_key, None)

        # 2. Reinforce or weaken cognitive strategy weight.
        before_s = self.strategy_weights.get(strategy, 0.50)
        target_s = 0.90 if r > 0.05 else (0.15 if r < -0.05 else before_s)
        after_s = round(max(0.05, min(0.98, before_s + 0.14 * (target_s - before_s))), 4)
        self.strategy_weights[strategy] = after_s

        # 3. Reinforce CSP inter-subsystem routing pathways.
        pathway_res = {"strengthened": 0, "weakened": 0}
        if router is not None:
            pathway_res = router.reinforce_pathways(r, learning_rate=0.08)

        # 4. Update NeuralFabric neuromodulators, sensory/reward prediction, and synaptic weights.
        fabric_res = {"strengthened": 0, "weakened": 0}
        if fabric is not None:
            fabric.set_modulators(
                reward=r,
                novelty=min(1.0, abs(prediction_error)),
                confidence=max(0.1, min(1.0, 1.0 - 0.5 * abs(prediction_error))),
            )
            if sensory_encoder is not None and cues:
                sig = sensory_encoder.encode(" ".join(str(c) for c in cues[:12]))
                fabric.observe_outcome(sig, r)
            fabric_res = fabric.learn(reward_error=float(np.clip(prediction_error if r >= 0 else -abs(prediction_error), -2.0, 2.0)))
            self.synapses_modified += fabric_res["strengthened"] + fabric_res["weakened"]

        self.record_activation(0.80)
        return {
            "learning_enabled": True,
            "policy_updates": policy_updates,
            "strategy": strategy,
            "strategy_delta": round(after_s - before_s, 4),
            "fabric_plasticity": fabric_res,
            "pathway_plasticity": pathway_res,
        }

    def snapshot(self) -> dict:
        return {
            **super().snapshot(),
            "learning_enabled": self.learning_enabled,
            "learning_events": self.learning_events,
            "synapses_modified": self.synapses_modified,
            "contextual_cues_learned": len(self.contextual_policies),
            "strategy_weights": dict(self.strategy_weights),
        }

    def saved_state(self) -> dict:
        return {
            **super().saved_state(),
            "learning_enabled": self.learning_enabled,
            "strategy_weights": dict(self.strategy_weights),
            "contextual_policies": copy.deepcopy(self.contextual_policies),
            "learning_events": self.learning_events,
            "synapses_modified": self.synapses_modified,
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        self.learning_enabled = bool(state.get("learning_enabled", self.learning_enabled))
        self.strategy_weights = {str(k): float(v) for k, v in state.get("strategy_weights", self.strategy_weights).items()}
        self.contextual_policies = copy.deepcopy(state.get("contextual_policies", {}))
        self.learning_events = int(state.get("learning_events", 0))
        self.synapses_modified = int(state.get("synapses_modified", 0))


class BrainReflect(CognitiveSubsystem):
    """Metacognitive process monitor, contradiction detector, and strategy corrector."""

    subsystem_id = "reflect"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.contradictions_detected: int = 0
        self.corrections_triggered: int = 0
        self.info_requests_triggered: int = 0
        self.failure_signatures: dict[str, int] = {}
        self.capabilities_manifest = {
            "contradiction_and_consistency_check": "programmed",
            "epistemic_uncertainty_estimation": "programmed",
            "repeated_failure_loop_breaker": "learned",
            "pre_execution_verification_gate": "programmed",
        }

    def inspect_and_evaluate(
        self,
        *,
        candidates: list,
        facts: list[dict],
        context_signature: str,
        current_cycle: int,
        max_cycles: int,
    ) -> dict:
        """Evaluate candidate solutions, detect contradictions/assumptions, and decide if recurrence is needed."""
        contradictions = self._detect_fact_contradictions(facts)
        if contradictions:
            self.contradictions_detected += len(contradictions)

        # Check for conflicting high-confidence candidates.
        verified_answers = {str(c.answer) for c in candidates if c.verified and c.answer is not None}
        if len(verified_answers) > 1:
            contradictions.append(f"conflicting verified candidates: {sorted(verified_answers)}")
            self.contradictions_detected += 1

        # Filter out candidates matching known repeated failure signatures in this context.
        viable = []
        rejected_failures = []
        for cand in candidates:
            fail_key = f"{context_signature}|{cand.strategy}|{cand.answer}"
            if self.failure_signatures.get(fail_key, 0) >= 1:
                cand.utility = round(cand.utility - 0.55, 4)
                cand.uncertainty = min(1.0, round(cand.uncertainty + 0.30, 4))
                rejected_failures.append(cand.candidate_id)
            else:
                viable.append(cand)

        best = max(viable or candidates, key=lambda c: (c.verified, c.utility, c.confidence), default=None)
        uncertainty = best.uncertainty if best is not None else 0.92
        needs_more_info = best is None or (best.answer is None and uncertainty >= 0.75)

        if contradictions:
            status = "contradiction"
        elif needs_more_info:
            status = "insufficient_information"
        else:
            status = "ready"

        # Trigger another internal deliberation cycle prior to execution only when all viable
        # candidates were invalidated by failure signatures and replanning can surface alternatives.
        should_recur = (
            current_cycle < max_cycles
            and status != "contradiction"
            and bool(rejected_failures)
            and not viable
        )
        if should_recur or rejected_failures:
            self.corrections_triggered += 1
        if status == "insufficient_information" and not should_recur:
            self.info_requests_triggered += 1

        self.record_activation(0.85 if (contradictions or should_recur or needs_more_info) else 0.45)
        return {
            "status": status,
            "contradictions": contradictions,
            "uncertainty": round(float(uncertainty), 4),
            "should_recur": should_recur,
            "rejected_failed_candidates": rejected_failures,
            "needs_additional_info": status == "insufficient_information",
        }

    def record_failure(self, context_signature: str, strategy: str, answer: object) -> None:
        key = f"{context_signature}|{strategy}|{answer}"
        self.failure_signatures[key] = self.failure_signatures.get(key, 0) + 1
        # If multiple distinct answers in the same context have now failed, detect environmental
        # non-stationarity (reversal) and decay older failure locks so alternatives can be re-tested.
        prefix = f"{context_signature}|{strategy}|"
        ctx_keys = [k for k in self.failure_signatures if k.startswith(prefix)]
        if len(ctx_keys) >= 2:
            for k in ctx_keys:
                if k != key:
                    self.failure_signatures[k] = max(0, self.failure_signatures[k] - 1)
                    if self.failure_signatures[k] == 0:
                        del self.failure_signatures[k]
        if len(self.failure_signatures) > 256:
            oldest = next(iter(self.failure_signatures))
            self.failure_signatures.pop(oldest, None)

    def clear_failure(self, context_signature: str, strategy: str, answer: object) -> None:
        key = f"{context_signature}|{strategy}|{answer}"
        self.failure_signatures.pop(key, None)

    @staticmethod
    def _detect_fact_contradictions(facts: list[dict]) -> list[str]:
        seen: dict[tuple[str, str, str], bool] = {}
        functional: dict[tuple[str, str], tuple[str, str]] = {}
        found: list[str] = []
        for f in facts:
            s = str(f.get("subject", "")).lower()
            r = str(f.get("relation", "")).lower()
            o = str(f.get("object", "")).lower()
            origin = str(f.get("origin", "observed"))
            if not (s and r and o):
                continue
            if r.startswith("not_"):
                base_r = r[4:]
                if seen.get((s, base_r, o)) is True:
                    found.append(f"{s} {base_r} {o} vs {s} {r} {o}")
                seen[(s, base_r, o)] = False
            else:
                if seen.get((s, r, o)) is False:
                    found.append(f"{s} {r} {o} vs {s} not_{r} {o}")
                seen[(s, r, o)] = True
                if r in ("equals", "value") and origin == "observed":
                    prev = functional.get((s, r))
                    if prev is not None and prev[0] != o and prev[1] == "observed":
                        found.append(f"{s} {r} has conflicting values {prev[0]} and {o}")
                    functional[(s, r)] = (o, origin)
        return found

    def snapshot(self) -> dict:
        return {
            **super().snapshot(),
            "contradictions_detected": self.contradictions_detected,
            "corrections_triggered": self.corrections_triggered,
            "info_requests_triggered": self.info_requests_triggered,
            "known_failure_signatures": len(self.failure_signatures),
        }

    def saved_state(self) -> dict:
        return {
            **super().saved_state(),
            "contradictions_detected": self.contradictions_detected,
            "corrections_triggered": self.corrections_triggered,
            "info_requests_triggered": self.info_requests_triggered,
            "failure_signatures": dict(self.failure_signatures),
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        self.contradictions_detected = int(state.get("contradictions_detected", 0))
        self.corrections_triggered = int(state.get("corrections_triggered", 0))
        self.info_requests_triggered = int(state.get("info_requests_triggered", 0))
        self.failure_signatures = {str(k): int(v) for k, v in state.get("failure_signatures", {}).items()}


class BrainSkill(CognitiveSubsystem):
    """Reusable parameterized skill compilation, applicability gating, composition, and transfer.

    Preserves compatibility with `backend.learning.skills.SkillRuntime` for world macros
    while extending skill acquisition to general multi-step cognitive/action operations.
    Clearly separates `programmed` capabilities from `acquired_skill` procedures.
    """

    subsystem_id = "skill"

    def __init__(self, seed: int = 0, min_support: int = 2, applicability_threshold: float = 0.62,
                 world_skill_runtime=None) -> None:
        super().__init__(seed)
        self.min_support = max(2, int(min_support))
        self.applicability_threshold = float(applicability_threshold)
        self.world_skill_runtime = world_skill_runtime  # Preserves existing SkillRuntime if attached
        self.programmed_procedures: dict[str, dict] = {}
        self.acquired_skills: dict[str, dict] = {}
        self.pattern_buffer: dict[str, dict] = {}
        self.activations: int = 0
        self.transfers: int = 0
        self.capabilities_manifest = {
            "trajectory_pattern_extraction": "programmed",
            "discriminative_applicability_gate": "learned",
            "acquired_reusable_skills": "acquired_skill",
            "hierarchical_skill_composition": "acquired_skill",
        }

    @staticmethod
    def _abstract_cues(cues: list[str]) -> tuple[list[str], dict[str, str]]:
        """Abstract entity-specific tokens (`entity=foo`) into structural roles (`entity=$0`) for transfer."""
        structural: list[str] = []
        bindings: dict[str, str] = {}
        slot_idx = 0
        for cue in sorted({str(c).lower() for c in cues if str(c).strip()}):
            if cue.startswith(("entity=", "id=", "name=", "item=")):
                prefix, val = cue.split("=", 1)
                slot = f"${slot_idx}"
                slot_idx += 1
                bindings[slot] = val
                structural.append(f"{prefix}=*any*")
            else:
                structural.append(cue)
        return sorted(set(structural)), bindings

    def observe_successful_sequence(
        self,
        operations: list[str],
        cues: list[str],
        reward: float,
        tick: int = 0,
        *,
        verified: bool = True,
        provenance: str | None = "observed",
    ) -> dict | None:
        """Record an executed multi-step sequence and consolidate into an acquired skill when supported.

        Requires trusted verification (`verified=True`) and valid non-empty provenance;
        legacy or ungraded observations never promote skills.
        """
        if len(operations) < 2:
            return None
        prov = str(provenance or "").strip()
        if not verified or not prov or prov in ("unknown", "ungraded", "ungraded_legacy", "simulated"):
            return None
        abs_cues, _ = self._abstract_cues(cues)
        key = "cskill_" + "_".join(str(op) for op in operations[:8])
        succeeded = bool(verified and reward > 0.05)

        if key in self.acquired_skills:
            if self.acquired_skills[key].get("origin") == "ungraded_legacy":
                return None
            self.update_skill_feedback(key, cues, succeeded=succeeded, reward=reward, tick=tick)
            return copy.deepcopy(self.acquired_skills[key])

        buf = self.pattern_buffer.setdefault(key, {
            "id": key,
            "operations": [str(op) for op in operations[:8]],
            "successes": 0,
            "failures": 0,
            "total_reward": 0.0,
            "pos_cues": {},
            "neg_cues": {},
            "provenance": prov,
            "created_tick": tick,
        })
        if not buf.get("provenance") or buf.get("provenance") == "ungraded_legacy":
            return None
        if succeeded:
            buf["successes"] += 1
            for c in abs_cues:
                buf["pos_cues"][c] = buf["pos_cues"].get(c, 0) + 1
        else:
            buf["failures"] += 1
            for c in abs_cues:
                buf["neg_cues"][c] = buf["neg_cues"].get(c, 0) + 1
        buf["total_reward"] = round(buf["total_reward"] + float(reward), 4)

        if buf["successes"] >= self.min_support:
            return self._promote(key, buf, tick)
        return None

    def _promote(self, key: str, buf: dict, tick: int) -> dict:
        pos = max(1, buf["successes"])
        invariants = sorted(c for c, cnt in buf["pos_cues"].items() if cnt / pos >= 0.80)
        skill = {
            "id": key,
            "operations": list(buf["operations"]),
            "invariant_cues": invariants,
            "pos_cues": dict(buf["pos_cues"]),
            "neg_cues": dict(buf["neg_cues"]),
            "successes": buf["successes"],
            "failures": buf["failures"],
            "mean_reward": round(buf["total_reward"] / max(1, buf["successes"] + buf["failures"]), 4),
            "origin": "acquired_skill",
            "composed_from": [],
            "created_tick": buf["created_tick"],
            "updated_tick": tick,
        }
        self.acquired_skills[key] = skill
        self.record_activation(0.85)
        return copy.deepcopy(skill)

    def compose_skills(self, skill_id_a: str, skill_id_b: str, new_id: str | None = None, tick: int = 0) -> dict:
        """Combine two acquired skills into a higher-order composite skill."""
        if skill_id_a not in self.acquired_skills or skill_id_b not in self.acquired_skills:
            raise ValueError("both component skills must exist in acquired_skills")
        sa = self.acquired_skills[skill_id_a]
        sb = self.acquired_skills[skill_id_b]
        combined_ops = sa["operations"] + sb["operations"]
        cid = new_id or ("cskill_comp_" + "_".join(combined_ops[:8]))
        comp = {
            "id": cid,
            "operations": combined_ops[:12],
            "invariant_cues": list(sa["invariant_cues"]),
            "pos_cues": copy.deepcopy(sa["pos_cues"]),
            "neg_cues": copy.deepcopy(sa["neg_cues"]),
            "successes": min(sa["successes"], sb["successes"]),
            "failures": 0,
            "mean_reward": round(sa["mean_reward"] + sb["mean_reward"], 4),
            "origin": "acquired_skill",
            "composed_from": [skill_id_a, skill_id_b],
            "created_tick": tick,
            "updated_tick": tick,
        }
        self.acquired_skills[cid] = comp
        return copy.deepcopy(comp)

    def evaluate_applicability(self, skill: dict, cues: list[str]) -> dict:
        """ApplicabilityGate-inspired discriminative cue lift evaluation."""
        abs_cues, bindings = self._abstract_cues(cues)
        cue_set = set(abs_cues)
        invariants = skill.get("invariant_cues", [])
        pos_total = max(1, int(skill.get("successes", 1)))
        neg_total = int(skill.get("failures", 0))
        pos_counts = skill.get("pos_cues", {})
        neg_counts = skill.get("neg_cues", {})

        hits = [c for c in invariants if c in cue_set]
        missing = [c for c in invariants if c not in cue_set]
        coverage = (len(hits) / len(invariants)) if invariants else 0.5
        if missing:
            coverage *= 0.65 ** len(missing)

        contradiction = 0.0
        contradicting = []
        if neg_total > 0:
            neg_scale = neg_total / (neg_total + 1.0)
            for c in cue_set:
                p_pos = pos_counts.get(c, 0) / pos_total
                p_neg = neg_counts.get(c, 0) / neg_total
                if p_pos <= 0.15 and (p_neg - p_pos) * neg_scale >= 0.25:
                    contradiction += (p_neg - p_pos) * neg_scale
                    contradicting.append(c)

        sample_conf = 1.0 - math.exp(-pos_total / 2.0)
        score = round(max(0.0, min(1.0, coverage * sample_conf - 0.65 * contradiction)), 4)
        applicable = score >= self.applicability_threshold
        return {
            "skill_id": skill["id"],
            "applicable": applicable,
            "score": score,
            "threshold": self.applicability_threshold,
            "supporting_cues": hits,
            "missing_cues": missing,
            "contradicting_cues": contradicting,
            "role_bindings": bindings,
            "origin": skill["origin"],
        }

    def match_skills(self, cues: list[str]) -> list[dict]:
        matches = []
        for skill in self.acquired_skills.values():
            if not skill.get("origin") or skill.get("origin") == "ungraded_legacy":
                continue
            ev = self.evaluate_applicability(skill, cues)
            if ev["applicable"]:
                self.activations += 1
                if ev["role_bindings"]:
                    self.transfers += 1
                matches.append({"skill": copy.deepcopy(skill), "evaluation": ev})
        matches.sort(key=lambda item: (item["evaluation"]["score"], len(item["skill"]["operations"])), reverse=True)
        if matches:
            self.record_activation(0.85)
        return matches

    def update_skill_feedback(self, skill_id: str, cues: list[str], *, succeeded: bool, reward: float, tick: int = 0) -> None:
        skill = self.acquired_skills.get(skill_id)
        if skill is None:
            return
        abs_cues, _ = self._abstract_cues(cues)
        if succeeded:
            skill["successes"] += 1
            for c in abs_cues:
                skill["pos_cues"][c] = skill["pos_cues"].get(c, 0) + 1
        else:
            skill["failures"] += 1
            for c in abs_cues:
                skill["neg_cues"][c] = skill["neg_cues"].get(c, 0) + 1
        pos = max(1, skill["successes"])
        skill["invariant_cues"] = sorted(c for c, cnt in skill["pos_cues"].items() if cnt / pos >= 0.80)
        total = max(1, skill["successes"] + skill["failures"])
        skill["mean_reward"] = round(((total - 1) * skill["mean_reward"] + float(reward)) / total, 4)
        skill["updated_tick"] = tick

    def snapshot(self) -> dict:
        out = {
            **super().snapshot(),
            "programmed_procedures": len(self.programmed_procedures),
            "acquired_skills_count": len(self.acquired_skills),
            "acquired_skills": [
                {
                    "id": s["id"],
                    "operations": s["operations"],
                    "invariant_cues": s["invariant_cues"],
                    "successes": s["successes"],
                    "failures": s["failures"],
                    "composed_from": s["composed_from"],
                    "origin": s["origin"],
                }
                for s in self.acquired_skills.values()
            ],
            "buffered_patterns": len(self.pattern_buffer),
            "activations": self.activations,
            "transfers": self.transfers,
        }
        if self.world_skill_runtime is not None:
            out["world_skill_runtime"] = self.world_skill_runtime.snapshot()
        return out

    def saved_state(self) -> dict:
        return {
            **super().saved_state(),
            "acquired_skills": copy.deepcopy(self.acquired_skills),
            "pattern_buffer": copy.deepcopy(self.pattern_buffer),
            "activations": self.activations,
            "transfers": self.transfers,
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        raw_skills = copy.deepcopy(state.get("acquired_skills", {}))
        for sk in raw_skills.values():
            if not sk.get("origin"):
                sk["origin"] = "ungraded_legacy"
        self.acquired_skills = raw_skills
        raw_buf = copy.deepcopy(state.get("pattern_buffer", {}))
        for buf in raw_buf.values():
            if not buf.get("provenance"):
                buf["provenance"] = "ungraded_legacy"
        self.pattern_buffer = raw_buf
        self.activations = int(state.get("activations", 0))
        self.transfers = int(state.get("transfers", 0))

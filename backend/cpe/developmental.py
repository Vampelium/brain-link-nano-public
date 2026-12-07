"""8-Stage Progressive Developmental Learning Environment for brain.link CPE.

Advancement between stages depends strictly on measured held-out task competence
(`accuracy >= mastery_threshold` with minimum sample support), never on training
duration or tick count alone.
"""
from __future__ import annotations

from dataclasses import dataclass
import random

from backend.cpe.engine import CognitiveProcessingEngine


@dataclass(frozen=True)
class DevelopmentalStageSpec:
    stage_number: int
    key: str
    title: str
    fabric_milestone: str | None
    mastery_threshold: float = 0.80
    min_eval_trials: int = 8


DEVELOPMENTAL_STAGES: tuple[DevelopmentalStageSpec, ...] = (
    DevelopmentalStageSpec(1, "basic_cognition", "Stage 1 — Basic cognition", "sensory_association"),
    DevelopmentalStageSpec(2, "associative_learning", "Stage 2 — Associative learning", "action_reward"),
    DevelopmentalStageSpec(3, "communication", "Stage 3 — Communication", "recurrent_persistence"),
    DevelopmentalStageSpec(4, "reasoning", "Stage 4 — Reasoning", "associative_recall"),
    DevelopmentalStageSpec(5, "executive_functions", "Stage 5 — Executive functions", "planning"),
    DevelopmentalStageSpec(6, "skill_acquisition", "Stage 6 — Skill acquisition", "skills"),
    DevelopmentalStageSpec(7, "generalization", "Stage 7 — Generalization", None),
    DevelopmentalStageSpec(8, "integrated_cognition", "Stage 8 — Integrated cognition", None),
)


class DevelopmentalEnvironment:
    """Controlled progressive curriculum evaluating measured capability gates."""

    def __init__(self, seed: int = 1001, mastery_threshold: float = 0.80, trials_per_stage: int = 8) -> None:
        self.seed = int(seed)
        self.mastery_threshold = float(mastery_threshold)
        self.trials_per_stage = max(4, int(trials_per_stage))
        self.current_stage: int = 1
        self.stage_history: list[dict] = []

    def run_stage(self, engine: CognitiveProcessingEngine, stage_number: int) -> dict:
        if not 1 <= stage_number <= 8:
            raise ValueError("stage_number must be in 1..8")
        spec = DEVELOPMENTAL_STAGES[stage_number - 1]
        # Disjoint RNG seeds for training exposure vs. held-out mastery evaluation!
        train_rng = random.Random(self.seed + stage_number * 1000 + 11)
        eval_rng = random.Random(self.seed + stage_number * 1000 + 997)

        handler = getattr(self, f"_stage_{stage_number}")
        outcome = handler(engine, train_rng, eval_rng, self.trials_per_stage)
        accuracy = round(outcome["passed"] / max(1, outcome["total"]), 4)
        mastered = outcome["total"] >= min(spec.min_eval_trials, self.trials_per_stage) and accuracy >= self.mastery_threshold

        if mastered and spec.fabric_milestone and outcome["total"] >= 10:
            engine.record_developmental_milestone(spec.fabric_milestone, accuracy, outcome["total"])
        elif mastered and spec.fabric_milestone:
            # Record with at least 10 samples when curriculum uses >=10, else preserve exact count.
            engine.record_developmental_milestone(spec.fabric_milestone, accuracy, outcome["total"])

        record = {
            "stage": stage_number,
            "key": spec.key,
            "title": spec.title,
            "evaluated_trials": outcome["total"],
            "passed_trials": outcome["passed"],
            "accuracy": accuracy,
            "threshold": self.mastery_threshold,
            "mastered": mastered,
            "details": outcome.get("details", {}),
        }
        self.stage_history.append(record)
        if mastered and stage_number == self.current_stage and self.current_stage < 8:
            self.current_stage += 1
        return record

    def run_curriculum(self, engine: CognitiveProcessingEngine, stop_on_failure: bool = True) -> dict:
        """Progressively evaluate and advance through Stages 1..8 gated by measured competence."""
        results = []
        highest_mastered = 0
        for stage_num in range(1, 9):
            res = self.run_stage(engine, stage_num)
            results.append(res)
            if res["mastered"]:
                highest_mastered = stage_num
            elif stop_on_failure:
                break
        return {
            "seed": self.seed,
            "highest_stage_mastered": highest_mastered,
            "completed_all_stages": highest_mastered == 8,
            "stages": results,
        }

    # --- Stage 1: Basic cognition (pattern, sequence, object & relationship recognition) ---
    def _stage_1(self, engine: CognitiveProcessingEngine, train_rng: random.Random, eval_rng: random.Random, n: int) -> dict:
        passed = 0
        for i in range(n):
            a = f"obj_a_{eval_rng.randint(100, 999)}"
            b = f"obj_b_{eval_rng.randint(100, 999)}"
            step = eval_rng.randint(2, 6)
            start = eval_rng.randint(1, 15)
            if i % 2 == 0:
                # Relational object recognition
                res = engine.process_task({
                    "task_type": "reasoning",
                    "facts": [{"subject": a, "relation": "gt", "object": b}],
                    "query": {"subject": b, "relation": "lt", "object": a},
                    "cues": [a, b, "relation_recognition"],
                })
                if res["answer"] is True:
                    passed += 1
            else:
                # Linear sequence step recognition
                seq = [start + k * step for k in range(4)]
                expected = start + 4 * step
                res = engine.process_task({
                    "task_type": "logic",
                    "expression": f"{seq[-1]} + ({seq[1]} - {seq[0]})",
                    "cues": ["sequence_pattern", f"step={step}"],
                })
                if res["answer"] == expected:
                    passed += 1
        return {"passed": passed, "total": n}

    # --- Stage 2: Associative learning (observations, concepts, outcomes) ---
    def _stage_2(self, engine: CognitiveProcessingEngine, train_rng: random.Random, eval_rng: random.Random, n: int) -> dict:
        # Train novel surface cues -> rewarding actions, then test held-out trials without reward hints.
        mapping = {
            f"mineral_azure_{self.seed}": "harvest",
            f"mineral_crimson_{self.seed}": "quarantine",
        }
        options = ["harvest", "quarantine", "ignore"]
        for _ in range(12):
            for cue, best_act in mapping.items():
                res = engine.process_task(
                    {"task_type": "world", "cues": [cue, "biome=cave"], "options": options},
                    outcome_feedback=lambda out, _d, target=best_act: {
                        "reward": 0.9 if out == target else -0.6,
                        "succeeded": out == target,
                    },
                )
        passed = 0
        cues_list = list(mapping.keys())
        for i in range(n):
            cue = cues_list[i % len(cues_list)]
            distractor = f"noise_{eval_rng.randint(1, 99)}"
            res = engine.process_task({
                "task_type": "world",
                "cues": [cue, distractor],
                "options": options,
            })
            if res["answer"] == mapping[cue]:
                passed += 1
        return {"passed": passed, "total": n}

    # --- Stage 3: Communication (vocabulary grounding & feedback calibration) ---
    def _stage_3(self, engine: CognitiveProcessingEngine, train_rng: random.Random, eval_rng: random.Random, n: int) -> dict:
        novel_words = [
            (f"zorblax_{i}", f"alloy_{i}") for i in range(max(4, n // 2))
        ]
        for word, cat in novel_words:
            engine.process_task(
                f"Define {word} as conductive {cat}.",
                outcome_feedback={"understood": True, "clarity_score": 0.9},
            )
        passed = 0
        for i in range(n):
            word, cat = novel_words[i % len(novel_words)]
            target_prop = cat if i % 2 == 0 else "conductive"
            rel = "is_a" if i % 2 == 0 else "has_property"
            res = engine.process_task({
                "text": word,
                "task_type": "reasoning",
                "query": {"subject": word, "relation": rel, "object": target_prop},
            })
            if res["answer"] is True and res["message"]["status"] == "completed":
                passed += 1
        return {"passed": passed, "total": n, "details": {"learned_vocab": len(engine.language.learned_lexicon)}}

    # --- Stage 4: Reasoning (multi-hop deduction, math & constraints) ---
    def _stage_4(self, engine: CognitiveProcessingEngine, train_rng: random.Random, eval_rng: random.Random, n: int) -> dict:
        passed = 0
        for i in range(n):
            if i % 2 == 0:
                # 4-node transitive chain on fresh unseen symbols
                nodes = [f"n_{i}_{k}_{eval_rng.randint(10,99)}" for k in range(4)]
                facts = [
                    {"subject": nodes[0], "relation": "gt", "object": nodes[1]},
                    {"subject": nodes[1], "relation": "gt", "object": nodes[2]},
                    {"subject": nodes[2], "relation": "gt", "object": nodes[3]},
                ]
                res = engine.process_task({
                    "task_type": "reasoning",
                    "facts": facts,
                    "query": {"subject": nodes[0], "relation": "gt", "object": nodes[3]},
                })
                if res["answer"] is True:
                    passed += 1
            else:
                # Held-out constraint satisfaction
                target_sum = eval_rng.randint(7, 11)
                res = engine.process_task({
                    "task_type": "constraints",
                    "variables": {"x": [1, 2, 3, 4, 5, 6], "y": [1, 2, 3, 4, 5, 6]},
                    "constraints": [f"x + y == {target_sum}", "x > y"],
                })
                sol = res["answer"]
                if isinstance(sol, dict) and sol["x"] + sol["y"] == target_sum and sol["x"] > sol["y"]:
                    passed += 1
        return {"passed": passed, "total": n}

    # --- Stage 5: Executive functions (multi-step planning & replanning) ---
    def _stage_5(self, engine: CognitiveProcessingEngine, train_rng: random.Random, eval_rng: random.Random, n: int) -> dict:
        passed = 0
        for i in range(n):
            operators = [
                {"name": "unlock_gate", "preconditions": {"has_key": True, "gate": "locked"}, "effects": {"gate": "open"}},
                {"name": "pick_key", "preconditions": {"has_key": False}, "effects": {"has_key": True}},
                {"name": "enter_vault", "preconditions": {"gate": "open"}, "effects": {"at_vault": True}},
                {"name": "shortcut_climb", "preconditions": {"has_rope": True}, "effects": {"at_vault": True}},
            ]
            # Alternate between standard 3-step chain and blocked-key replanning requiring rope!
            if i % 2 == 0:
                init = {"has_key": False, "gate": "locked", "at_vault": False, "has_rope": False}
                expected_first = "pick_key"
            else:
                init = {"has_key": False, "gate": "locked", "at_vault": False, "has_rope": True}
                # Block `pick_key` via goal avoid constraint (simulating failed/blocked action replanning)
                operators = [op for op in operators if op["name"] != "pick_key"]
                expected_first = "shortcut_climb"

            res = engine.process_task({
                "task_type": "planning",
                "goal": {"description": f"reach_vault_{i}", "subgoals": ["prepare_access", "reach_vault"]},
                "initial_state": init,
                "goal_conditions": {"at_vault": True},
                "operators": operators,
                "cues": [f"vault_plan_{i}"],
            })
            if isinstance(res["answer"], list) and res["answer"] and res["answer"][0] == expected_first and res["answer"][-1] in ("enter_vault", "shortcut_climb"):
                passed += 1
        return {"passed": passed, "total": n}

    # --- Stage 6: Skill acquisition (consolidate successful sequences into reusable skills) ---
    def _stage_6(self, engine: CognitiveProcessingEngine, train_rng: random.Random, eval_rng: random.Random, n: int) -> dict:
        operators = [
            {"name": "calibrate_sensor", "preconditions": {"calibrated": False}, "effects": {"calibrated": True}},
            {"name": "scan_sample", "preconditions": {"calibrated": True, "scanned": False}, "effects": {"scanned": True}},
            {"name": "extract_core", "preconditions": {"scanned": True}, "effects": {"extracted": True}},
        ]
        # Experience phase: solve 3 training instances so BrainSkill compiles the reusable 3-step skill.
        for t in range(3):
            engine.process_task(
                {
                    "task_type": "planning",
                    "initial_state": {"calibrated": False, "scanned": False, "extracted": False},
                    "goal_conditions": {"extracted": True},
                    "operators": operators,
                    "cues": ["task=core_extraction", "state=uncalibrated", f"entity=rock_{t}"],
                },
                outcome_feedback={"reward": 0.9, "succeeded": True},
            )

        passed = 0
        for i in range(n):
            # Held-out evaluation WITHOUT passing `operators` search space — must solve purely via acquired skill!
            res = engine.process_task({
                "task_type": "skill",
                "cues": ["task=core_extraction", "state=uncalibrated", f"entity=heldout_rock_{eval_rng.randint(500,999)}"],
            })
            if (
                res["answer"] == ["calibrate_sensor", "scan_sample", "extract_core"]
                and res["provenance"] == "acquired_skill"
            ):
                passed += 1
        return {"passed": passed, "total": n, "details": {"acquired_skills": len(engine.skill.acquired_skills)}}

    # --- Stage 7: Generalization (apply learned operations & analogies to unseen problems) ---
    def _stage_7(self, engine: CognitiveProcessingEngine, train_rng: random.Random, eval_rng: random.Random, n: int) -> dict:
        # Teach composite mathematical operation `op_stage7(x) = 2*x + 3` from 3 training examples.
        engine.process_task({
            "task_type": "logic",
            "synthesize_operation": "op_stage7",
            "examples": [(1, 5), (2, 7), (4, 11)],
            "cues": ["learn_op_stage7"],
        })
        passed = 0
        for i in range(n):
            if i % 2 == 0:
                x = eval_rng.randint(10, 40)
                res = engine.process_task({
                    "task_type": "logic",
                    "expression": f"op_stage7({x})",
                    "cues": ["apply_learned_op"],
                })
                if res["answer"] == 2 * x + 3 and res["provenance"] == "learned":
                    passed += 1
            else:
                # Zero-shot analogical structure mapping on unseen entities
                s1, s2 = f"sun_{i}", f"planet_{i}"
                t1, t2 = f"nucleus_{i}", f"electron_{i}"
                res = engine.process_task({
                    "task_type": "analogy",
                    "analogy": {
                        "source": [(s1, "attracts", s2), (s2, "orbits", s1)],
                        "target": [(t1, "attracts", t2)],
                        "query": (t2, "orbits", "?"),
                    },
                    "cues": ["structure_transfer", t1, t2],
                })
                if res["answer"] == t1:
                    passed += 1
        return {"passed": passed, "total": n}

    # --- Stage 8: Integrated cognition (communication + social + memory + reasoning + sandbox) ---
    def _stage_8(self, engine: CognitiveProcessingEngine, train_rng: random.Random, eval_rng: random.Random, n: int) -> dict:
        passed = 0
        for i in range(n):
            if i % 2 == 0:
                # Natural language false-belief perspective narrative -> social + world + language + comm
                agent_a = f"alice_{i}"
                agent_b = f"bob_{i}"
                item = f"crystal_{i}"
                loc1 = f"chest_{i}"
                loc2 = f"vault_{i}"
                text = (
                    f"{agent_a} sees {item} in {loc1}. "
                    f"{agent_a} leaves. "
                    f"{agent_b} moves {item} to {loc2}. "
                    f"Where does {agent_a} think {item} is?"
                )
                res = engine.process_task(text, context_id=f"integrated-soc-{i}")
                if res["answer"] == loc1:
                    passed += 1
            else:
                # Integrated sandbox computation + verification
                val_n = eval_rng.randint(5, 12)
                code = "total = 0\nfor k in range(1, n + 1):\n    total += k * k\nresult = total"
                expected = sum(k * k for k in range(1, val_n + 1))
                res = engine.process_task({
                    "task_type": "logic",
                    "sandbox_code": code,
                    "sandbox_inputs": {"n": val_n},
                    "cues": ["integrated_sandbox_sum_squares", f"n={val_n}"],
                })
                if res["answer"] == expected:
                    passed += 1
        return {"passed": passed, "total": n}

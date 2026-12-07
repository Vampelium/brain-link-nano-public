"""Runnable CPU demonstration of the brain.link Cognitive Processing Engine (CPE).

Demonstrates end-to-end communication, vocabulary learning, multi-hop deduction,
compositional operator synthesis, multi-step planning with simulation, metacognitive
contradiction/uncertainty reflection, skill acquisition & transfer, social perspective
modeling, isolated sandbox execution, checkpoint persistence, and observability.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from backend.cpe.engine import CPEConfig, CognitiveProcessingEngine
from backend.cpe.observability import CognitiveObservability


def run_demo(seed: int = 42) -> dict:
    print("=" * 78)
    print("brain.link Nano — Cognitive Processing Engine (CPE) CPU Demonstration")
    print("=" * 78)

    engine = CognitiveProcessingEngine(
        CPEConfig(neurons=256, populations=16, outgoing=16, max_outgoing=32),
        seed=seed,
    )

    # 1. Vocabulary Acquisition & Grounded Deductive Reasoning
    engine.process_task("Define mithril as superconductive alloy.")
    r1 = engine.process_task("All alloys are solids. Is mithril a solid?")
    print(f"[1. Language + Deduction] 'Is mithril a solid?' -> {r1['answer']} ({r1['message']['response']})")

    # 2. Compositional Mathematical Learning
    engine.process_task({
        "task_type": "logic",
        "synthesize_operation": "triple_minus_two",
        "examples": [(2, 4), (4, 10), (6, 16)],
    })
    r2 = engine.process_task({"task_type": "logic", "expression": "triple_minus_two(15)"})
    print(f"[2. Learned Math Composition] triple_minus_two(15) -> {r2['answer']} (provenance={r2['provenance']})")

    # 3. Multi-Step Planning + Internal Simulation
    ops = [
        {"name": "depressurize_airlock", "preconditions": {"sealed": True, "pressurized": True}, "effects": {"pressurized": False}},
        {"name": "open_outer_hatch", "preconditions": {"pressurized": False, "hatch": "closed"}, "effects": {"hatch": "open"}},
        {"name": "deploy_rover", "preconditions": {"hatch": "open"}, "effects": {"rover_deployed": True}},
    ]
    for idx in range(2):
        r3 = engine.process_task(
            {
                "task_type": "planning",
                "initial_state": {"sealed": True, "pressurized": True, "hatch": "closed", "rover_deployed": False},
                "goal_conditions": {"rover_deployed": True},
                "operators": ops,
                "cues": ["mission=eva_deploy", "airlock=pressurized", f"entity=bay_{idx}"],
            },
            outcome_feedback={"reward": 0.95, "succeeded": True},
        )
    print(f"[3. Planning + Simulation] Plan -> {r3['answer']} (cycles={r3['cycles_used']})")

    # 4. Zero-Shot Skill Transfer to Unfamiliar Bay (without providing operator search definitions!)
    r4 = engine.process_task({
        "task_type": "skill",
        "cues": ["mission=eva_deploy", "airlock=pressurized", "entity=unseen_lunar_bay_9"],
    })
    print(f"[4. Acquired Skill Transfer] Unseen bay -> {r4['answer']} (provenance={r4['provenance']})")

    # 5. Creative Conceptual Blending in BrainImagine (Explicitly Simulated!)
    r5 = engine.process_task({
        "task_type": "creativity",
        "concept_catalog": {
            "aerogel": {"properties": ["ultralight", "thermal_insulator"]},
            "graphene_mesh": {"properties": ["conductive", "flexible"]},
            "mercury_core": {"properties": ["conductive", "toxic"]},
        },
        "required_properties": ["thermal_insulator", "conductive"],
        "forbidden_properties": ["toxic"],
        "cues": ["habitat_skin_design"],
    })
    print(f"[5. Imagination Blending] {r5['message']['response']} (provenance={r5['provenance']})")

    # 6. Metacognitive Reflection: Contradiction & Multi-Cycle Self-Correction
    r6_contra = engine.process_task({
        "task_type": "reasoning",
        "facts": [
            {"subject": "reactor_1", "relation": "is_a", "object": "critical"},
            {"subject": "reactor_1", "relation": "not_is_a", "object": "critical"},
        ],
        "query": {"subject": "reactor_1", "relation": "is_a", "object": "critical"},
    })
    r6_retry = engine.process_task(
        {"task_type": "world", "cues": ["valve_jammed"], "options": ["force_lever", "release_bypass"]},
        outcome_feedback=lambda out, _d: {
            "reward": 1.0 if out == "release_bypass" else -0.7,
            "succeeded": out == "release_bypass",
            "allow_retry": True,
        },
        max_cycles=4,
    )
    print(
        f"[6. Metacognition] Contradiction status={r6_contra['status']} | "
        f"Multi-cycle self-correction -> {r6_retry['answer']} in {r6_retry['cycles_used']} cycles"
    )

    # 7. Social False-Belief Perspective Modeling vs World Reality
    r7 = engine.process_task(
        "Elena sees samples in fridge. Elena leaves. Marcus moves samples to incubator. "
        "Where does Elena think samples is?",
        context_id="demo-social-clean",
    )
    r7_truth = engine.process_task({
        "task_type": "reasoning",
        "query": {"subject": "samples", "relation": "located_in", "object": "?"},
        "context_id": "demo-social-clean",
    })
    print(f"[7. Social Perspective] Elena believes='{r7['answer']}' vs Observed Reality='{r7_truth['answer']}'")

    # 8. Guardian-Supervised Sandbox Execution (ungraded vs authoritatively graded)
    r8_ungraded = engine.process_task({
        "task_type": "logic",
        "sandbox_code": "fib = [0, 1]\nfor _ in range(8):\n    fib.append(fib[-1] + fib[-2])\nresult = fib[-1]",
        "cues": ["compute_fibonacci"],
    })
    r8 = engine.process_task(
        {
            "task_type": "logic",
            "sandbox_code": "fib = [0, 1]\nfor _ in range(8):\n    fib.append(fib[-1] + fib[-2])\nresult = fib[-1]",
            "cues": ["compute_fibonacci"],
        },
        outcome_feedback={"expected": 34},
    )
    print(
        f"[8. Guardian Sandbox] 10th Fibonacci -> {r8['answer']} "
        f"(ungraded: eval={r8_ungraded['evaluation_state']}/r={r8_ungraded['correctness_reward']}, "
        f"graded: eval={r8['evaluation_state']}/verified={r8['verified']})"
    )

    # 9. Checkpoint Save & Restore Verification
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "demo_state"
        engine.save_checkpoint(ckpt)
        reloaded = CognitiveProcessingEngine.load_checkpoint(ckpt)
        r9 = reloaded.process_task({"task_type": "logic", "expression": "triple_minus_two(10)"})
    print(f"[9. Checkpoint Persistence] Reloaded learned op triple_minus_two(10) -> {r9['answer']}")

    print("-" * 78)
    obs = CognitiveObservability(engine)
    for line in obs.format_terminal(width=78):
        print(line)
    print("=" * 78)
    return obs.structured_report()


if __name__ == "__main__":
    run_demo()

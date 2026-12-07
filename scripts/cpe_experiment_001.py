"""brain.link Nano — Cognitive Integration Experiment 001 runner.

Executes multi-seed evaluation across all 12 capabilities, 8-stage developmental
progression, learning-disabled / memory-disabled / single-cycle / rule-based
baselines, subsystem ablations, and native NeuralFabric emergence probes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys

from backend.cpe.benchmark import CPEBenchmarkSuite, run_native_fabric_emergence_probe
from backend.cpe.developmental import DevelopmentalEnvironment
from backend.cpe.engine import CPEConfig, CognitiveProcessingEngine
from backend.cpe.observability import CognitiveObservability


def run_experiment(seeds: list[int] | None = None, trials: int = 8) -> dict:
    seeds = seeds or [101, 202, 303]

    # 1. Multi-seed Full CPE vs Baselines
    full_runs = []
    learning_disabled_runs = []
    memory_disabled_runs = []
    single_cycle_runs = []
    rule_runs = []
    developmental_runs = []

    for seed in seeds:
        suite = CPEBenchmarkSuite(seed=seed, trials_per_capability=trials)
        full_runs.append(suite.evaluate_engine(
            CPEConfig(neurons=256, populations=16, outgoing=16, max_outgoing=32),
            label="full_cpe",
        ))
        learning_disabled_runs.append(suite.evaluate_engine(
            CPEConfig(neurons=256, populations=16, outgoing=16, max_outgoing=32, learning_enabled=False),
            label="learning_disabled",
        ))
        memory_disabled_runs.append(suite.evaluate_engine(
            CPEConfig(neurons=256, populations=16, outgoing=16, max_outgoing=32, memory_enabled=False),
            label="memory_disabled",
        ))
        single_cycle_runs.append(suite.evaluate_engine(
            CPEConfig(neurons=256, populations=16, outgoing=16, max_outgoing=32, max_cycles_per_task=1),
            label="single_cycle_budget",
        ))
        rule_runs.append(suite.evaluate_rule_baseline())

        dev_eng = CognitiveProcessingEngine(
            CPEConfig(neurons=256, populations=16, outgoing=16, max_outgoing=32),
            seed=seed,
        )
        dev_env = DevelopmentalEnvironment(seed=seed + 1000, trials_per_stage=trials)
        developmental_runs.append(dev_env.run_curriculum(dev_eng, stop_on_failure=False))

    # 2. Cognitive Subsystem Ablations (on primary seed)
    ablation_suite = CPEBenchmarkSuite(seed=seeds[0], trials_per_capability=trials)
    ablations = {}
    for sub in ("reflect", "imagine", "skill", "social", "reason", "logic"):
        ablations[f"without_{sub}"] = ablation_suite.evaluate_engine(
            CPEConfig(
                neurons=256,
                populations=16,
                outgoing=16,
                max_outgoing=32,
                disabled_subsystems=[sub],
            ),
            label=f"without_{sub}",
        )

    # 3. Native NeuralFabric Emergence Probe
    emergence_probe = run_native_fabric_emergence_probe(seeds=seeds)

    def summarize_arm(runs: list[dict]) -> dict:
        caps = CPEBenchmarkSuite.CAPABILITIES
        cap_means = {
            c: round(sum(r["capabilities"][c]["accuracy"] for r in runs) / len(runs), 4)
            for c in caps
        }
        overall = round(sum(r["mean_accuracy"] for r in runs) / len(runs), 4)
        res_summary = {}
        if "resources" in runs[0]:
            res_summary = {
                "mean_elapsed_ms": round(sum(r["resources"]["elapsed_ms"] for r in runs) / len(runs), 2),
                "max_peak_traced_bytes": max(r["resources"]["peak_traced_bytes"] for r in runs),
                "mean_cycles_per_task": round(sum(r["resources"]["mean_cycles_per_task"] for r in runs) / len(runs), 3),
                "mean_csp_sparsity": round(sum(r["resources"]["csp_sparsity_ratio"] for r in runs) / len(runs), 4),
            }
        return {"mean_accuracy": overall, "per_capability": cap_means, "resources": res_summary}

    return {
        "experiment": "brain.link Nano — Cognitive Integration Experiment 001",
        "platform": {
            "python": sys.version.split()[0],
            "os": platform.system(),
            "cpu_only": True,
            "external_llm_used": False,
        },
        "seeds": seeds,
        "trials_per_capability": trials,
        "comparison_summary": {
            "full_cpe": summarize_arm(full_runs),
            "learning_disabled": summarize_arm(learning_disabled_runs),
            "memory_disabled": summarize_arm(memory_disabled_runs),
            "single_cycle_budget": summarize_arm(single_cycle_runs),
            "rule_based_baseline": summarize_arm(rule_runs),
        },
        "subsystem_ablations": {
            name: {
                "mean_accuracy": run["mean_accuracy"],
                "per_capability": {k: v["accuracy"] for k, v in run["capabilities"].items()},
            }
            for name, run in ablations.items()
        },
        "developmental_curriculum": developmental_runs,
        "native_fabric_emergence_probe": emergence_probe,
        "per_seed_full_runs": full_runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run brain.link Nano CPE Experiment 001")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--output", type=str, default="docs/cpe-experiment-001-results.json")
    parser.add_argument("--html-monitor", type=str, default="docs/cpe-observability-snapshot.html")
    args = parser.parse_args()

    report = run_experiment(seeds=args.seeds, trials=args.trials)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    # Export visual observability snapshot from an active developmental engine run.
    demo_engine = CognitiveProcessingEngine(seed=args.seeds[0])
    DevelopmentalEnvironment(seed=args.seeds[0] + 1000, trials_per_stage=6).run_curriculum(demo_engine, stop_on_failure=False)
    CognitiveObservability(demo_engine).export_html(args.html_monitor)

    print(json.dumps(report["comparison_summary"], indent=2))
    print(f"Saved full Experiment 001 report to {out_path}")
    print(f"Saved HTML observability snapshot to {args.html_monitor}")


if __name__ == "__main__":
    main()

"""Reproducible End-to-End Verification, Demo, and Capture Generator for Virtual Learning Room.

Runs in isolated seeded temporary directories without modifying local runs.
Produces:
- Machine-readable experiment report (`docs/vlr-experiment-report.json`)
- Wide (`132x38`) and narrow (`80x24`) terminal captures of Simulation & Companion Body TUI (`docs/captures/`)

Usage (Windows PowerShell):
  .\\.venv\\Scripts\\python.exe -m scripts.vlr_demo --output docs\\vlr-experiment-report.json
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from backend.body_cli import BodyAnalyzerCLI
from backend.cpe.engine import CPEConfig, CognitiveProcessingEngine
from backend.guardian import GuardianSupervisor
from backend.simcore import SimCore
from backend.simcore.experiments import (
    run_controlled_learning_comparison,
    run_cross_language_transfer_experiment,
    run_thirty_day_clock_experiment,
    run_virtual_horizon_comparison,
)
from backend.simcore.library import ReferenceLibrary
from backend.simcore.terminal_sim import SimulationTerminalViewer

ROOT = Path(__file__).resolve().parents[1]


def run_full_demo(
    *,
    seeds: tuple[int, ...] = (101, 202, 303),
    output_json: Path | None = None,
    captures_dir: Path | None = None,
) -> dict:
    t_all0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        gdir = tmp / "guardian"
        rdir = tmp / "runs_showcase"
        rdir_conf = tmp / "runs_conformance"
        rdir_bench = tmp / "runs_benchmarks"

        sup = GuardianSupervisor(gdir)
        g_init = sup.status()

        # 1. Wrong-output bug regression & ungraded execution reward guard
        cpe = CognitiveProcessingEngine(
            CPEConfig(neurons=128, populations=16, outgoing=12, max_outgoing=24, sandbox_mode="guardian"),
            seed=101,
            guardian=sup,
        )
        bug_check = cpe.process_task(
            {"task_type": "logic", "sandbox_code": "result = 2 + 3", "cues": ["bug_4af48d3"]},
            outcome_feedback={"expected": 6},
        )
        ungraded_check = cpe.process_task(
            {"task_type": "logic", "sandbox_code": "result = 42", "cues": ["ungraded_check"]}
        )

        # 2. End-to-end Python repair -> independent eval -> room reset -> unseen task + empty stub
        sim = SimCore(runs_root=rdir, guardian=sup, max_active_rooms=3)
        repair_room = sim.create_room(lesson="python-repair-window", seed=101, virtual_days=30, world_label="World A")
        repair_snap = repair_room.run_to_completion()
        initial_failure_ev = next(
            (
                json.loads(ln)
                for ln in repair_room.events_path.read_text(encoding="utf-8").splitlines()
                if '"TESTS"' in ln and "Initial starter check" in ln
            ),
            {},
        )
        repair_diff = (repair_snap["code_lab"]["last_edit"] or {}).get("diff", "")
        repair_cand_sha = repair_snap["code_lab"]["active_sha256"]

        # Reset room and evaluate on unseen held-out Python repair task
        reset_meta = repair_room.reset_room(
            new_lesson="python-heldout-repair",
            new_seed=102,
            virtual_days=7,
            keep_verified_memory=True,
        )
        unseen_snap = repair_room.run_to_completion()
        unseen_diff = (unseen_snap["code_lab"]["last_edit"] or {}).get("diff", "")

        # Empty stub generation
        stub_room = sim.create_room(lesson="python-stub", seed=103, virtual_days=1, world_label="World A")
        stub_snap = stub_room.run_to_completion()
        stub_diff = (stub_snap["code_lab"]["last_edit"] or {}).get("diff", "")

        # 3. Concurrent polyglot rooms (World A/Py, World B/Rust, World C/JS), adapter conformance, cross-language transfer
        sim_conf = SimCore(runs_root=rdir_conf, guardian=sup, max_active_rooms=1)
        conformance = sim_conf.run_adapter_conformance()
        parallel_polyglot = sim.run_parallel_rooms([
            {"lesson": "python-repair", "seed": 201, "virtual_days": 1, "world_label": "World A"},
            {"lesson": "rust-repair", "seed": 202, "virtual_days": 1, "world_label": "World B"},
            {"lesson": "js-repair", "seed": 203, "virtual_days": 1, "world_label": "World C"},
        ])
        polyglot_transfer = run_cross_language_transfer_experiment(guardian=sup, runs_root=rdir_bench, seed=404)

        # 4. Controlled 30d/3s clock, 1/7/30d horizons, and multi-seed 3-arm learning comparison
        clock_30d = run_thirty_day_clock_experiment(guardian=sup, runs_root=rdir_bench, seed=101)
        horizons_1_7_30 = run_virtual_horizon_comparison(guardian=sup, runs_root=rdir_bench, seed=101)
        comparison = run_controlled_learning_comparison(guardian=sup, runs_root=rdir_bench, seeds=seeds)

        # 5. Documentation importer demonstration with controlled HTTPS fixture
        doc_gdir = tmp / "guardian_docs"
        doc_sup = GuardianSupervisor(
            doc_gdir,
            doc_transport=lambda url, _hosts, **_kw: (
                url,
                b"<html><script>bad()</script><body><h1>Python Sequence Guards</h1><p>Check if not seq: return 0.0 before dividing.</p></body></html>",
            ),
            doc_resolver=lambda _h, _p: ["151.101.1.193"],
            allow_test_doc_transport=True,
        )
        disabled_blocked = False
        try:
            doc_sup.import_documentation("python-stdtypes-seq")
        except PermissionError:
            disabled_blocked = True
        doc_sup.set_doc_importer_enabled(True, reason="demo_controlled_fixture")
        imported_snap = doc_sup.import_documentation("python-stdtypes-seq")
        imported_read = ReferenceLibrary(guardian=doc_sup).read_document(imported_snap["snapshot_id"])

        # 6. Capture Companion Body & Simulation dashboards at wide (`132x38`) and narrow (`80x24`) sizes
        cap_files: dict[str, str] = {}
        if captures_dir is not None:
            captures_dir.mkdir(parents=True, exist_ok=True)
            body_cli = BodyAnalyzerCLI(
                run_id=unseen_snap["run_id"],
                runs_root=str(rdir),
                guardian_dir=str(gdir),
                output=io.StringIO(),
                no_color=True,
            )
            body_wide = body_cli.render(width=132, height=38)
            body_narrow = body_cli.render(width=80, height=24)

            sim_viewer = SimulationTerminalViewer(
                run_id=unseen_snap["run_id"],
                runs_root=str(rdir),
                guardian=sup,
                output=io.StringIO(),
                no_color=True,
            )
            sim_wide = sim_viewer.render(width=132, height=38)
            sim_narrow = sim_viewer.render(width=80, height=24)

            for fname, text in (
                ("body_wide_132x38.txt", body_wide),
                ("body_narrow_80x24.txt", body_narrow),
                ("simulation_wide_132x38.txt", sim_wide),
                ("simulation_narrow_80x24.txt", sim_narrow),
            ):
                dest = captures_dir / fname
                dest.write_text(text + "\n", encoding="utf-8")
                cap_files[fname] = str(dest.relative_to(ROOT))

        # 7. Operator-controlled emergency-stop path with UI closed (`guardian stop --all` + `guardian rearm`)
        estop_dir = tmp / "guardian_estop"
        estop_runs = tmp / "runs_estop"
        p_bg = subprocess.run(
            [
                sys.executable, "-m", "backend.main", "room", "start",
                "--lesson", "python-repair", "--seed", "505", "--run-id", "run-headless-505",
                "--paused", "--json", "--runs-dir", str(estop_runs), "--guardian-dir", str(estop_dir),
            ],
            cwd=ROOT, capture_output=True, text=True, timeout=15, check=True,
        )
        p_stop = subprocess.run(
            [
                sys.executable, "-m", "backend.main", "guardian", "stop", "--all",
                "--reason", "operator_headless_estop_demo", "--guardian-dir", str(estop_dir),
            ],
            cwd=ROOT, capture_output=True, text=True, timeout=10, check=True,
        )
        estop_res = json.loads(p_stop.stdout)
        p_stat_latched = subprocess.run(
            [sys.executable, "-m", "backend.main", "guardian", "status", "--json", "--guardian-dir", str(estop_dir)],
            cwd=ROOT, capture_output=True, text=True, timeout=10, check=True,
        )
        latched_state = json.loads(p_stat_latched.stdout)
        p_rearm = subprocess.run(
            [
                sys.executable, "-m", "backend.main", "guardian", "rearm",
                "--reason", "demo_rearm_complete", "--guardian-dir", str(estop_dir),
            ],
            cwd=ROOT, capture_output=True, text=True, timeout=10, check=True,
        )
        rearm_res = json.loads(p_rearm.stdout)

        report = {
            "report_schema": "vlr-experiment-report-v1.0",
            "guardian_runtime": {
                "backend": g_init["backend"],
                "kernel_driver": g_init["isolation_detail"].get("kernel_driver"),
                "daemon_required": g_init["isolation_detail"].get("daemon_required", False),
                "idle_ram_mb": g_init["isolation_detail"].get("idle_ram_mb", 0),
                "isolation_health": g_init["isolation_health"],
                "vm_kernel": g_init["isolation_detail"].get("vm_kernel"),
                "worker_image_id": g_init["isolation_detail"].get("worker_image_id"),
                "pinned_toolchains": g_init["isolation_detail"].get("pinned_toolchains"),
                "policy_revision": g_init["policy_revision"],
                "readiness": "verified_on_vampshell_zero_daemon_nt_kernel",
            },
            "section_1_grading_fix": {
                "wrong_output_5_vs_6": {
                    "answer": bug_check["answer"],
                    "execution_state": bug_check["execution_state"],
                    "evaluation_state": bug_check["evaluation_state"],
                    "status": bug_check["status"],
                    "verified": bug_check["verified"],
                    "correctness_reward": bug_check["correctness_reward"],
                },
                "ungraded_execution": {
                    "answer": ungraded_check["answer"],
                    "execution_state": ungraded_check["execution_state"],
                    "evaluation_state": ungraded_check["evaluation_state"],
                    "status": ungraded_check["status"],
                    "verified": ungraded_check["verified"],
                    "correctness_reward": ungraded_check["correctness_reward"],
                },
            },
            "section_2_and_6_3_python_e2e": {
                "repair_initial_failure_summary": initial_failure_ev.get("summary"),
                "repair_task": {
                    "lesson_id": repair_snap["lesson"]["lesson_id"],
                    "attempts_used": repair_snap["budgets"]["attempts_used"],
                    "author_provenance": repair_snap["cpe_summary"]["author_provenance"],
                    "candidate_sha256": repair_cand_sha,
                    "public_tests": repair_snap["code_lab"]["last_public_tests"],
                    "hidden_evaluation": repair_snap["evaluation"],
                    "diff": repair_diff,
                },
                "room_reset": reset_meta,
                "post_reset_unseen_task": {
                    "lesson_id": unseen_snap["lesson"]["lesson_id"],
                    "attempts_used": unseen_snap["budgets"]["attempts_used"],
                    "author_provenance": unseen_snap["cpe_summary"]["author_provenance"],
                    "candidate_sha256": unseen_snap["code_lab"]["active_sha256"],
                    "public_tests": unseen_snap["code_lab"]["last_public_tests"],
                    "hidden_evaluation": unseen_snap["evaluation"],
                    "diff": unseen_diff,
                },
                "empty_stub_generation": {
                    "lesson_id": stub_snap["lesson"]["lesson_id"],
                    "attempts_used": stub_snap["budgets"]["attempts_used"],
                    "author_provenance": stub_snap["cpe_summary"]["author_provenance"],
                    "candidate_sha256": stub_snap["code_lab"]["active_sha256"],
                    "public_tests": stub_snap["code_lab"]["last_public_tests"],
                    "hidden_evaluation": stub_snap["evaluation"],
                    "diff": stub_diff,
                },
            },
            "section_2_clock_30d_experiment": clock_30d,
            "section_4_horizons_1_7_30d": horizons_1_7_30,
            "section_4_adapter_conformance": conformance,
            "section_4_parallel_polyglot_rooms": {
                "shared_knowledge_version": parallel_polyglot["shared_knowledge"]["version"],
                "rooms": {
                    rid: {
                        "world": s["world_label"],
                        "language": s["language"],
                        "verified": s["verified"],
                        "attempts": s["budgets"]["attempts_used"],
                        "evaluation_state": s["evaluation_state"],
                    }
                    for rid, s in parallel_polyglot["rooms"].items()
                },
            },
            "section_4_cross_language_transfer": polyglot_transfer,
            "section_4_controlled_comparison": comparison,
            "section_3_doc_importer_demo": {
                "disabled_by_default_enforced": disabled_blocked,
                "snapshot_id": imported_snap["snapshot_id"],
                "sha256": imported_snap["sha256"],
                "provenance": imported_read["provenance"],
                "script_tags_stripped": "<script>" not in imported_read["content"],
                "normalized_excerpt": imported_read["content"][:160],
            },
            "section_3_headless_emergency_stop_demo": {
                "started_background_run": json.loads(p_bg.stdout)["run_id"],
                "estop_triggered_with_ui_closed": estop_res["emergency_stop"],
                "latched_across_cli_process": latched_state["emergency_stop"],
                "rearmed_cleanly": not rearm_res["emergency_stop"],
            },
            "captures": cap_files,
            "total_demo_elapsed_s": round(time.monotonic() - t_all0, 2),
        }

        if output_json is not None:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible Virtual Learning Room demo & experiments")
    parser.add_argument("--output", default="docs/vlr-experiment-report.json", help="Output JSON report path")
    parser.add_argument("--captures-dir", default="docs/captures", help="Directory for wide/narrow TUI captures")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303], help="Seeds for 3-arm comparison")
    args = parser.parse_args()

    out_path = (ROOT / args.output).resolve() if args.output else None
    cap_dir = (ROOT / args.captures_dir).resolve() if args.captures_dir else None
    rep = run_full_demo(seeds=tuple(args.seeds), output_json=out_path, captures_dir=cap_dir)
    print(
        f"Demo complete in {rep['total_demo_elapsed_s']}s | "
        f"30d clock={rep['section_2_clock_30d_experiment']['virtual_clock_and_cpe_ms']:.1f}ms (e2e {rep['section_2_clock_30d_experiment']['end_to_end_wall_ms']:.0f}ms) | "
        f"Comparison pass_rates: learning={rep['section_4_controlled_comparison']['aggregates']['learning_enabled']['pass_rate']}, "
        f"disabled={rep['section_4_controlled_comparison']['aggregates']['learning_disabled']['pass_rate']}, "
        f"scripted={rep['section_4_controlled_comparison']['aggregates']['scripted_baseline']['pass_rate']} | "
        f"Report -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

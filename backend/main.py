"""brain.link Nano (Public Research Edition) — Code Simulation, Guardian, VampShell & CPE CLI."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

EPILOG = """Examples (Windows PowerShell):
  .\\.venv\\Scripts\\python.exe -m backend.main room start --lesson python-repair --seed 101 --virtual-days 30
  .\\.venv\\Scripts\\python.exe -m backend.main room start --lesson web-chat-app --seed 101 --forever --detach
  .\\.venv\\Scripts\\python.exe -m backend.main room status --run-id <run-id> --json
  .\\.venv\\Scripts\\python.exe -m backend.main terminal --view simulation --run-id <run-id>
  .\\.venv\\Scripts\\python.exe -m backend.main terminal --view mind --run-id <run-id>
  .\\.venv\\Scripts\\python.exe -m backend.main terminal --view body --run-id <run-id>
  .\\.venv\\Scripts\\python.exe -m backend.main terminal --view bodymind --run-id <run-id>
  .\\.venv\\Scripts\\python.exe -m backend.main guardian status
  .\\.venv\\Scripts\\python.exe -m backend.main guardian stop --all
  .\\.venv\\Scripts\\python.exe -m backend.main vampshell status
  .\\.venv\\Scripts\\python.exe -m backend.main cpe demo
"""


def _handle_room_cli(args, parser: argparse.ArgumentParser) -> None:
    from backend.guardian.supervisor import GuardianSupervisor
    from backend.simcore.experiments import (
        run_controlled_learning_comparison,
        run_cross_language_transfer_experiment,
        run_thirty_day_clock_experiment,
        run_virtual_horizon_comparison,
    )
    from backend.simcore.room import MicroWorld, default_runs_root
    from backend.simcore.scheduler import RoomInspectionClient, SimCore

    sub = args.arguments[0] if args.arguments else "status"
    sup = GuardianSupervisor(args.guardian_dir) if args.guardian_dir else GuardianSupervisor()
    runs_root = Path(args.runs_dir).resolve() if args.runs_dir else default_runs_root()

    if sub == "start":
        lesson = args.lesson or "python-repair"
        seed = args.seed if args.seed is not None else 101
        vdays = args.virtual_days if args.virtual_days is not None else 1
        rid = args.run_id or f"run-{lesson[:2]}-{seed}-{secrets.token_hex(3)}"

        if args.detach or args.paused:
            delay_ms = int(round(args.step_delay * 1000)) if args.step_delay is not None else 150
            cmd = [
                sys.executable,
                "-m",
                "backend.simcore.runner_daemon",
                "--lesson", lesson,
                "--seed", str(seed),
                "--virtual-days", str(vdays),
                "--run-id", rid,
                "--runs-dir", str(runs_root),
                "--guardian-dir", str(sup.guardian_dir),
                "--step-delay-ms", str(max(0, delay_ms)),
            ]
            if args.max_attempts is not None:
                cmd.extend(["--max-attempts", str(args.max_attempts)])
            if args.paused:
                cmd.append("--paused")
            if args.forever:
                cmd.append("--forever")
            if args.internet_read:
                cmd.append("--internet-read")
            if getattr(args, "resume", False):
                cmd.append("--resume")
            rdir_log = runs_root / rid
            rdir_log.mkdir(parents=True, exist_ok=True)
            err_log = open(rdir_log / "runner_daemon.log", "a", encoding="utf-8")
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=err_log,
                    creationflags=creationflags,
                )
            finally:
                err_log.close()
            client = RoomInspectionClient(runs_root=runs_root, guardian=sup)
            deadline = time.monotonic() + 8.0
            snap = None
            while time.monotonic() < deadline:
                snap = client.read_snapshot(rid)
                if snap is not None and (not args.paused or snap.get("lifecycle_state") == "paused"):
                    break
                time.sleep(0.05)
            out = {
                "ok": True,
                "detached": True,
                "pid": proc.pid,
                "run_id": rid,
                "lesson": lesson,
                "seed": seed,
                "virtual_days": vdays,
                "lifecycle_state": snap["lifecycle_state"] if snap else ("paused" if args.paused else "starting"),
                "runs_dir": str(runs_root),
            }
            if args.json:
                print(json.dumps(out, indent=2, allow_nan=False))
            else:
                print(
                    f"Started background room {rid} (pid={proc.pid}, lesson={lesson}, seed={seed}, "
                    f"virtual_days={vdays}, state={out['lifecycle_state']})"
                )
            return

        sim = SimCore(runs_root=runs_root, guardian=sup, max_active_rooms=1)
        room = sim.create_room(
            lesson=lesson,
            seed=seed,
            virtual_days=vdays,
            run_id=rid,
            max_attempts=args.max_attempts,
            wall_deadline_s=90.0,
            forever=args.forever,
            allow_internet_read=args.internet_read,
        )
        if args.forever:
            print(
                f"Running room {room.run_id} in continuous --forever mode at Desk & Workstation PC "
                f"(Ctrl+C or 'guardian stop --room {room.run_id}' to stop)...",
                flush=True,
            )
            delay_s = max(0.0, float(args.step_delay)) if args.step_delay is not None else 0.25
            try:
                while True:
                    sup.heartbeat()
                    res = room.step_once()
                    if res.get("done"):
                        break
                    if delay_s > 0:
                        time.sleep(delay_s)
            except KeyboardInterrupt:
                room.pause()
                print(f"\nPaused room {room.run_id} at attempt {room.attempts_used}.", flush=True)
            snap = room.snapshot()
        else:
            snap = room.run_to_completion()
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            clk = snap["clock"]
            ev = snap["evaluation"]
            print(
                f"Room {snap['run_id']} | lesson={lesson} | lang={snap['language']} | "
                f"state={snap['lifecycle_state']} | exec={snap['execution_state']} | "
                f"eval={snap['evaluation_state']} | verified={snap['verified']}"
            )
            print(
                f"Clock: virtual={clk['virtual_days_elapsed']:.2f}d ({clk['virtual_time_s']:.0f}s) | "
                f"wall={clk['real_wall_ms']:.1f}ms | attempts={snap['budgets']['attempts_used']}/{snap['budgets']['max_attempts']} | "
                f"feedback={ev.get('bounded_feedback', '-')}"
            )
        return

    if sub in ("status", "list"):
        client = RoomInspectionClient(runs_root=args.runs_dir, guardian=sup)
        if sub == "list":
            payload = {"runs": client.list_runs(), "shared_knowledge": client.read_shared_knowledge()}
            print(json.dumps(payload, indent=2, allow_nan=False))
            return
        snap = client.read_snapshot(args.run_id)
        if snap is None:
            out = {"status": "empty", "run_id": args.run_id, "guardian": sup.status()}
            if args.json:
                print(json.dumps(out, indent=2, allow_nan=False))
            else:
                print("No matching room run found (read-only idle). Guardian isolation:", out["guardian"]["isolation_health"])
            return
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            print(
                f"Run {snap['run_id']} ({snap.get('world_label')}) | {snap['language']} | "
                f"state={snap['lifecycle_state']} stage={snap['stage']} | "
                f"exec={snap['execution_state']} eval={snap['evaluation_state']} verified={snap['verified']} | "
                f"data_age={snap.get('data_age_s', 0):.1f}s"
            )
        return

    if sub in ("pause", "resume", "step"):
        if not args.run_id:
            parser.error(f"'room {sub}' requires --run-id <run-id>")
        client = RoomInspectionClient(runs_root=args.runs_dir, guardian=sup)
        ack = client.send_room_command(args.run_id, sub)
        rdir = runs_root / str(args.run_id)
        if (
            sub == "resume"
            and args.detach
            and not ack.get("ok")
            and (rdir / "checkpoint.json").exists()
            and "No active runner acknowledged" in str(ack.get("message", ""))
        ):
            delay_ms = int(round(args.step_delay * 1000)) if args.step_delay is not None else 250
            cmd = [
                sys.executable,
                "-m",
                "backend.simcore.runner_daemon",
                "--run-id", str(args.run_id),
                "--runs-dir", str(runs_root),
                "--guardian-dir", str(sup.guardian_dir),
                "--step-delay-ms", str(max(0, delay_ms)),
                "--resume",
            ]
            if args.forever:
                cmd.append("--forever")
            if args.internet_read:
                cmd.append("--internet-read")
            err_log = open(rdir / "runner_daemon.log", "a", encoding="utf-8")
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=err_log,
                    creationflags=creationflags,
                )
            finally:
                err_log.close()
            time.sleep(0.4)
            snap = client.read_snapshot(args.run_id)
            ack = {
                "ok": True,
                "revived_detached_runner": True,
                "pid": proc.pid,
                "run_id": args.run_id,
                "lifecycle_state": snap.get("lifecycle_state") if snap else "running",
                "attempts_used": snap.get("budgets", {}).get("attempts_used") if snap else None,
            }
        print(json.dumps(ack, indent=2, allow_nan=False))
        return

    if sub == "reset":
        if not args.run_id:
            parser.error("'room reset' requires --run-id <run-id>")
        rdir = runs_root / args.run_id
        room, _ = MicroWorld.recover_from_checkpoint(rdir, guardian=sup)
        res = room.reset_room(
            new_lesson=args.lesson,
            new_seed=args.seed,
            virtual_days=args.virtual_days,
            keep_verified_memory=not args.fresh_memory,
        )
        print(json.dumps({"run_id": room.run_id, **res}, indent=2, allow_nan=False))
        return

    if sub == "archive":
        if not args.run_id:
            parser.error("'room archive' requires --run-id <run-id>")
        rdir = runs_root / args.run_id
        room, _ = MicroWorld.recover_from_checkpoint(rdir, guardian=sup)
        res = room.archive_run()
        print(json.dumps(res, indent=2, allow_nan=False))
        return

    if sub == "parallel":
        preset = args.preset or "polyglot"
        seed_base = args.seed if args.seed is not None else 301
        if preset == "two-python":
            specs = [
                {"lesson": "python-repair", "seed": seed_base, "world_label": "World A"},
                {"lesson": "python-stub", "seed": seed_base + 1, "world_label": "World B"},
            ]
        else:
            specs = [
                {"lesson": "python-repair", "seed": seed_base, "world_label": "World A"},
                {"lesson": "rust-repair", "seed": seed_base + 1, "world_label": "World B"},
                {"lesson": "js-repair", "seed": seed_base + 2, "world_label": "World C"},
            ]
        sim = SimCore(runs_root=runs_root, guardian=sup, max_active_rooms=len(specs))
        rep = sim.run_parallel_rooms(specs)
        print(json.dumps(rep, indent=2, allow_nan=False))
        return

    if sub == "experiment":
        suite = args.suite or "all"
        seed = args.seed if args.seed is not None else 101
        if suite == "clock30":
            rep = run_thirty_day_clock_experiment(guardian=sup, runs_root=runs_root, seed=seed)
        elif suite == "comparison":
            rep = run_controlled_learning_comparison(guardian=sup, runs_root=runs_root, seeds=(seed, seed + 101, seed + 202))
        elif suite == "horizons":
            rep = run_virtual_horizon_comparison(guardian=sup, runs_root=runs_root, seed=seed)
        elif suite == "polyglot":
            rep = run_cross_language_transfer_experiment(guardian=sup, runs_root=runs_root, seed=seed)
        elif suite == "conformance":
            sim = SimCore(runs_root=runs_root, guardian=sup, max_active_rooms=3)
            rep = sim.run_adapter_conformance()
        elif suite == "all":
            sim = SimCore(runs_root=runs_root, guardian=sup, max_active_rooms=3)
            rep = {
                "clock_30d": run_thirty_day_clock_experiment(guardian=sup, runs_root=runs_root, seed=seed),
                "horizons_1_7_30d": run_virtual_horizon_comparison(guardian=sup, runs_root=runs_root, seed=seed),
                "adapter_conformance": sim.run_adapter_conformance(),
                "polyglot_transfer": run_cross_language_transfer_experiment(guardian=sup, runs_root=runs_root, seed=seed + 300),
                "learning_comparison": run_controlled_learning_comparison(
                    guardian=sup, runs_root=runs_root, seeds=(seed, seed + 101, seed + 202)
                ),
            }
        else:
            parser.error(f"unknown room experiment suite {suite!r}")
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(rep, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(rep, indent=2, allow_nan=False))
        return

    if sub == "serve-app":
        if not args.run_id:
            parser.error("'room serve-app' requires --run-id <run-id>")
        client = RoomInspectionClient(runs_root=runs_root, guardian=sup)
        snap = client.read_snapshot(args.run_id)
        if snap is None:
            parser.error(f"run {args.run_id!r} not found under {runs_root}")
        if not snap.get("verified"):
            parser.error(f"run {args.run_id!r} is not verified (evaluation_state={snap.get('evaluation_state')!r}); refusing to serve unverified room app")
        ws_dir = runs_root / str(args.run_id) / "workspace"
        server_py = ws_dir / "app" / "server.py"
        if not server_py.exists():
            parser.error(f"run {args.run_id!r} does not contain a web server at {server_py}")
        import importlib.util

        sys.path.insert(0, str(ws_dir))
        mod_spec = importlib.util.spec_from_file_location("room_web_server", str(server_py))
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        serve_port = args.port if args.port != 8000 else 8090
        mod.serve_http(host=args.host, port=serve_port)
        return

    parser.error(
        f"unknown room subcommand {sub!r}; choose start, status, list, pause, resume, step, reset, archive, parallel, experiment, or serve-app"
    )


def _handle_guardian_cli(args, parser: argparse.ArgumentParser) -> None:
    from backend.guardian.supervisor import GuardianSupervisor
    from backend.simcore.memory_store import SharedKnowledgeCoordinator
    from backend.simcore.room import default_runs_root

    sub = args.arguments[0] if args.arguments else "status"
    sup = GuardianSupervisor(args.guardian_dir) if args.guardian_dir else GuardianSupervisor()

    if sub == "status":
        st = sup.status()
        if args.json:
            print(json.dumps(st, indent=2, allow_nan=False))
        else:
            estop = f"LATCHED ({st['emergency_stop_reason']})" if st["emergency_stop"] else "ARMED (clear)"
            print(
                f"Guardian Status | isolation={st['isolation_health']} (ok={st['isolation_ok']}) | "
                f"policy={st['policy_revision']} | backend={st['backend']}"
            )
            print(
                f"Emergency Stop  : {estop} | active_jobs={st['active_jobs_count']}/{st['capacity']['max_concurrent_jobs']} | "
                f"queued={st['queued_jobs_count']}/{st['capacity']['max_queued_jobs']} | quarantined={st['quarantined_count']}"
            )
            gw = st["doc_gateway"]
            print(
                f"Doc Gateway     : {'ENABLED' if gw['enabled'] else 'DISABLED (offline default)'} | "
                f"cached_snapshots={gw['cached_snapshots']} | heartbeat_age={st['heartbeat_age_s']}s"
            )
        return

    if sub == "stop":
        reason = args.reason or "cli_operator_stop"
        if args.all:
            res = sup.emergency_stop_all(reason=reason)
        elif args.room or args.run_id:
            target = args.room or args.run_id
            res = sup.stop_room(target, reason=reason)
        else:
            parser.error("'guardian stop' requires --all or --room <run-id>")
        print(json.dumps(res, indent=2, allow_nan=False))
        return

    if sub == "rearm":
        res = sup.rearm(reason=args.reason or "cli_operator_rearm")
        print(json.dumps(res, indent=2, allow_nan=False))
        return

    if sub == "reconcile":
        res = sup.reconcile_orphans()
        print(json.dumps(res, indent=2, allow_nan=False))
        return

    if sub == "docs":
        doc_act = args.arguments[1] if len(args.arguments) > 1 else "status"
        if doc_act in ("status", "list"):
            payload = {
                "enabled": sup.status()["doc_gateway"]["enabled"],
                "configured_resources": sup.policy.trusted_doc_resources,
                "cached_snapshots": sup.doc_importer.list_snapshots(),
            }
            print(json.dumps(payload, indent=2, allow_nan=False))
        elif doc_act == "enable":
            print(json.dumps(sup.set_doc_importer_enabled(True, reason=args.reason or "cli_enable_docs"), indent=2))
        elif doc_act == "disable":
            print(json.dumps(sup.set_doc_importer_enabled(False, reason=args.reason or "cli_disable_docs"), indent=2))
        elif doc_act == "import":
            if not args.resource_id:
                parser.error("'guardian docs import' requires --resource-id <id>")
            meta = sup.import_documentation(args.resource_id)
            print(json.dumps(meta, indent=2, allow_nan=False))
        else:
            parser.error("guardian docs action must be status, list, enable, disable, or import")
        return

    if sub == "knowledge":
        if not args.action or not args.concept_id:
            parser.error("'guardian knowledge' requires --action <approve|quarantine|prune> and --concept-id <id>")
        runs_root = Path(args.runs_dir).resolve() if args.runs_dir else default_runs_root()
        coord = SharedKnowledgeCoordinator(runs_root / "shared_knowledge.json")
        res = coord.operator_maintain(action=args.action, concept_id=args.concept_id, reason=args.reason or "cli_knowledge_maintain")
        print(json.dumps(res, indent=2, allow_nan=False))
        return

    parser.error(f"unknown guardian subcommand {sub!r}; choose status, stop, rearm, reconcile, docs, or knowledge")


def cli() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "vampshell":
        from backend.vampshell.cli import run_vampshell_cli

        raise SystemExit(run_vampshell_cli(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "mind":
        from backend.mind_cli import main as mind_main

        raise SystemExit(mind_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "body":
        from backend.body_cli import main as body_main

        raise SystemExit(body_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "bodymind":
        from backend.bodymind_cli import main as bodymind_main

        raise SystemExit(bodymind_main(sys.argv[2:]))

    parser = argparse.ArgumentParser(
        prog="brainlink",
        description="brain.link Nano (Active Research) — Headless Code Simulation, Embodied Mind/Body Analyzers, Guardian, VampShell, and CPE CLI",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="terminal",
        choices=["terminal", "room", "guardian", "vampshell", "cpe", "mind", "body", "bodymind"],
    )
    parser.add_argument(
        "arguments",
        nargs="*",
        help="subcommands for room, guardian, or cpe",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--ticks", type=int, help="Stop terminal mode after this many frames")
    parser.add_argument(
        "--view",
        choices=["simulation", "mind", "body", "bodymind"],
        default="simulation",
        help="Terminal dashboard view (default: simulation)",
    )
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color codes in terminal output")

    # Room, Simulation & Guardian flags
    parser.add_argument("--run-id", help="Target Virtual Learning Room run ID")
    parser.add_argument("--room", help="Target room run ID for 'guardian stop --room'")
    parser.add_argument("--all", action="store_true", help="Emergency stop all active rooms and guests ('guardian stop --all')")
    parser.add_argument("--lesson", help="Lesson ID for 'room start' or 'room reset' (default: python-repair)")
    parser.add_argument("--virtual-days", type=int, help="Virtual clock horizon in days (e.g., 1, 7, or 30)")
    parser.add_argument("--max-attempts", type=int, help="Maximum authoring attempts for 'room start'")
    parser.add_argument("--forever", action="store_true", help="Run simulation continuously without attempt/time caps")
    parser.add_argument("--internet-read", action="store_true", help="Enable Guardian-supervised read-only public documentation access for 'room start'")
    parser.add_argument("--step-delay", type=float, help="Delay in seconds between background room steps for live TUI watching (e.g., 1.5)")
    parser.add_argument("--detach", action="store_true", help="Run started room in a background Guardian-supervised process")
    parser.add_argument("--resume", action="store_true", help="Resume existing room checkpoint in 'room start --resume'")
    parser.add_argument("--paused", action="store_true", help="Start background room in paused state")
    parser.add_argument("--fresh-memory", action="store_true", help="Clear verified lessons during 'room reset'")
    parser.add_argument("--preset", choices=["polyglot", "two-python"], help="Parallel room preset")
    parser.add_argument("--suite", help="Experiment suite name for 'room experiment'")
    parser.add_argument("--output", help="Write JSON output report to path")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    parser.add_argument("--reason", help="Audit reason for Guardian stop/rearm/docs/knowledge actions")
    parser.add_argument("--resource-id", help="Configured trusted doc resource ID for 'guardian docs import'")
    parser.add_argument("--action", choices=["approve", "quarantine", "prune"], help="Coordinator knowledge maintenance action")
    parser.add_argument("--concept-id", help="Concept ID for 'guardian knowledge'")
    parser.add_argument("--runs-dir", help="Override SimCore runs directory")
    parser.add_argument("--guardian-dir", help="Override Guardian state directory")

    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help="Deterministic seed")
    seeds.add_argument("--random-seed", action="store_true", help="Generate and print a new seed")
    args = parser.parse_args()

    if args.arguments and args.command not in ("cpe", "room", "guardian"):
        parser.error("unexpected command arguments")
    chosen_seed = secrets.randbelow(2**31) if args.random_seed else args.seed
    if args.random_seed:
        print(f"Seed: {chosen_seed}", flush=True)
    if chosen_seed is not None and args.command not in ("terminal", "cpe", "room"):
        parser.error("--seed and --random-seed require terminal, cpe, or room mode")
    if args.ticks is not None and (args.command != "terminal" or args.ticks < 1):
        parser.error("--ticks requires terminal mode and a positive count")
    args.seed = chosen_seed

    if args.command == "room":
        _handle_room_cli(args, parser)
        return
    if args.command == "guardian":
        _handle_guardian_cli(args, parser)
        return
    if args.command == "terminal":
        from backend.terminal import run_terminal

        raise SystemExit(
            run_terminal(
                view=args.view,
                ticks=args.ticks,
                run_id=args.run_id,
                runs_dir=args.runs_dir,
                guardian_dir=args.guardian_dir,
                no_color=args.no_color,
            )
        )
    if args.command == "cpe":
        sub = args.arguments[0] if args.arguments else "demo"
        if sub == "demo":
            from scripts.cpe_demo import run_demo

            run_demo()
        elif sub == "eval":
            from scripts.cpe_experiment_001 import run_experiment

            print(json.dumps(run_experiment(seeds=[101, 202, 303]), indent=2, allow_nan=False))
        elif sub == "dev":
            from backend.cpe.developmental import DevelopmentalEnvironment
            from backend.cpe.engine import CognitiveProcessingEngine

            eng = CognitiveProcessingEngine(seed=args.seed or 42)
            print(json.dumps(DevelopmentalEnvironment(seed=args.seed or 1001).run_curriculum(eng), indent=2, allow_nan=False))
        elif sub == "status":
            from backend.cpe.engine import CognitiveProcessingEngine
            from backend.cpe.observability import CognitiveObservability

            eng = CognitiveProcessingEngine(seed=args.seed or 42)
            print(json.dumps(CognitiveObservability(eng).structured_report(), indent=2, allow_nan=False))
        else:
            parser.error("cpe subcommand must be one of: demo, dev, eval, status")
        return


if __name__ == "__main__":
    cli()

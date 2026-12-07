"""OpenShell-Compatible CLI for VampShell (`vampshell` / `python -m backend.vampshell`).

Commands modeled on NVIDIA OpenShell CLI, running natively with zero daemons:
  vampshell status [--json]
  vampshell policy lint <policy.yaml> [--json]
  vampshell policy get <sandbox>
  vampshell policy update <sandbox> --rule-name <id> --binary <bin> --add-endpoint <host:port:access:proto:mode>
  vampshell sandbox create --name <name> [--policy <policy.yaml>]
  vampshell sandbox list [--json]
  vampshell sandbox get <name> [--policy-only]
  vampshell sandbox exec <name> -- <command...>
  vampshell sandbox destroy <name>
  vampshell logs [<sandbox>] [--since <duration>] [--denials-only] [--limit <n>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import yaml

from backend.vampshell.policy import VampShellPolicy, lint_policy_file
from backend.vampshell.runtime import VampShellGateway


def _parse_duration_seconds(spec: str | None) -> float | None:
    if not spec:
        return None
    s = spec.strip().lower()
    if s.endswith("m"):
        return float(s[:-1]) * 60.0
    if s.endswith("h"):
        return float(s[:-1]) * 3600.0
    if s.endswith("d"):
        return float(s[:-1]) * 86400.0
    if s.endswith("s"):
        return float(s[:-1])
    return float(s)


def run_vampshell_cli(argv: list[str] | None = None, *, home_dir: str | Path | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Extract `--` passthrough command for `sandbox exec <name> -- <cmd...>`
    passthrough_cmd: list[str] = []
    if "--" in raw_argv:
        sep_idx = raw_argv.index("--")
        passthrough_cmd = raw_argv[sep_idx + 1 :]
        raw_argv = raw_argv[:sep_idx]

    parser = argparse.ArgumentParser(
        prog="vampshell",
        description="VampShell — Zero-Daemon OpenShell-Compatible Native OS Kernel Sandbox",
    )
    parser.add_argument("--home", help="Override VampShell home directory")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    subparsers = parser.add_subparsers(dest="group")

    # 1. status
    p_stat = subparsers.add_parser("status", help="Show zero-daemon kernel driver & toolchain status")
    p_stat.add_argument("--json", action="store_true")

    # 2. policy
    p_pol = subparsers.add_parser("policy", help="Lint, inspect, or dynamically update sandbox policies")
    pol_sub = p_pol.add_subparsers(dest="policy_cmd")

    p_lint = pol_sub.add_parser("lint", help="Validate YAML schema and run formal safety prover offline")
    p_lint.add_argument("file", help="Path to policy YAML file")
    p_lint.add_argument("--json", action="store_true")

    p_pget = pol_sub.add_parser("get", help="Export active YAML policy from a sandbox")
    p_pget.add_argument("sandbox", help="Sandbox name")
    p_pget.add_argument("--json", action="store_true")

    p_pupd = pol_sub.add_parser("update", help="Dynamically update a network rule on an active sandbox")
    p_pupd.add_argument("sandbox", help="Sandbox name")
    p_pupd.add_argument("--rule-name", required=True, help="Distinct rule identifier")
    p_pupd.add_argument("--binary", required=True, help="Pinned binary path allowed for rule")
    p_pupd.add_argument("--add-endpoint", required=True, help="host:port[:access[:protocol[:enforcement]]]")
    p_pupd.add_argument("--wait", action="store_true", help="OpenShell compatibility flag (immediate in VampShell)")

    # 3. sandbox
    p_sbx = subparsers.add_parser("sandbox", help="Create, inspect, execute in, or destroy sandboxes")
    sbx_sub = p_sbx.add_subparsers(dest="sandbox_cmd")

    p_scrt = sbx_sub.add_parser("create", help="Create an isolated kernel sandbox")
    p_scrt.add_argument("--name", required=True, help="Sandbox name")
    p_scrt.add_argument("--policy", help="Optional policy YAML path (or VAMPSHELL_SANDBOX_POLICY)")
    p_scrt.add_argument("--json", action="store_true")

    p_slst = sbx_sub.add_parser("list", help="List configured sandboxes")
    p_slst.add_argument("--json", action="store_true")

    p_sget = sbx_sub.add_parser("get", help="Inspect sandbox state or policy")
    p_sget.add_argument("name", help="Sandbox name")
    p_sget.add_argument("--policy-only", action="store_true")
    p_sget.add_argument("--json", action="store_true")

    p_sexc = sbx_sub.add_parser("exec", help="Execute a command inside a named kernel sandbox")
    p_sexc.add_argument("name", help="Sandbox name")
    p_sexc.add_argument("cmd", nargs="*", help="Command and arguments (or pass after --)")
    p_sexc.add_argument("--json", action="store_true")

    p_sdel = sbx_sub.add_parser("destroy", help="Destroy sandbox, scratch storage, and AppContainer profile")
    p_sdel.add_argument("name", help="Sandbox name")

    # 4. logs (OCSF v1.8.0)
    p_logs = subparsers.add_parser("logs", help="Query hash-chained OCSF v1.8.0 security & denial telemetry")
    p_logs.add_argument("sandbox", nargs="?", help="Optional sandbox name filter")
    p_logs.add_argument("--since", help="Relative window such as 5m, 1h, 30s")
    p_logs.add_argument("--denials-only", action="store_true", help="Filter for Blocked/Quarantined events")
    p_logs.add_argument("--source", default="sandbox", help="OpenShell compatibility source filter")
    p_logs.add_argument("--limit", type=int, default=50)
    p_logs.add_argument("--json", action="store_true")

    args = parser.parse_args(raw_argv)
    gw = VampShellGateway(home_dir or args.home)

    if args.group in (None, "status"):
        st = gw.status()
        if getattr(args, "json", False):
            print(json.dumps(st, indent=2, allow_nan=False))
        else:
            kp = st["kernel_probe"]
            rt = st["runtime"]
            print(f"VampShell       : ZERO-DAEMON NATIVE KERNEL SANDBOX (idle_ram=0 MB, no Docker)")
            print(f"Kernel Driver   : {rt['driver']} ({rt['kernel_version']}) [ok={kp.get('ok')}]")
            print(f"Runtime Digest  : {rt['runtime_digest']}")
            print(f"Toolchains      : {rt['toolchains']}")
            print(f"OCSF Audit Log  : {st['ocsf_events_count']} events (chain_valid={st['ocsf_chain_valid']})")
            print(f"Named Sandboxes : {st['active_named_sandboxes']}")
        return 0

    if args.group == "policy":
        if args.policy_cmd == "lint":
            res = lint_policy_file(args.file)
            if args.json:
                print(json.dumps(res.to_dict(), indent=2))
            else:
                status_str = "VALID" if res.valid else "INVALID"
                print(f"Policy Lint [{status_str}]: {args.file}")
                for k, ok_val in res.formal_proofs.items():
                    print(f"  proof.{k}: {'PASS' if ok_val else 'FAIL'}")
                for w in res.warnings:
                    print(f"  WARNING: {w}")
                for e in res.errors:
                    print(f"  ERROR: {e}")
            return 0 if res.valid else 1

        if args.policy_cmd == "get":
            sbx = gw.get_sandbox(args.sandbox)
            if args.json:
                print(json.dumps(sbx.policy, indent=2))
            else:
                print(yaml.safe_dump(sbx.policy, sort_keys=False), end="")
            return 0

        if args.policy_cmd == "update":
            try:
                pol = gw.update_network_policy(
                    args.sandbox,
                    rule_name=args.rule_name,
                    binary_path=args.binary,
                    endpoint_spec=args.add_endpoint,
                )
            except Exception as exc:
                print(f"Policy update rejected: {exc}", file=sys.stderr)
                return 1
            print(yaml.safe_dump(pol.to_dict(), sort_keys=False), end="")
            return 0

        p_pol.print_help()
        return 1

    if args.group == "sandbox":
        if args.sandbox_cmd == "create":
            import os
            pol_path = args.policy or os.environ.get("VAMPSHELL_SANDBOX_POLICY") or os.environ.get("OPENSHELL_SANDBOX_POLICY")
            pol_obj = None
            if pol_path:
                pol_obj = VampShellPolicy.from_yaml(Path(pol_path).read_text(encoding="utf-8"))
            try:
                sbx = gw.create_sandbox(args.name, policy=pol_obj)
            except Exception as exc:
                print(f"Sandbox create failed: {exc}", file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps(sbx.to_dict(), indent=2))
            else:
                print(f"Created sandbox {sbx.name!r} (driver={gw.status()['runtime']['driver']}, sid={sbx.appcontainer_sid[:22]}...)")
            return 0

        if args.sandbox_cmd == "list":
            items = [s.to_dict() for s in gw.list_sandboxes()]
            if args.json:
                print(json.dumps(items, indent=2))
            else:
                if not items:
                    print("No active named sandboxes.")
                for it in items:
                    print(f"{it['name']:18} | status={it['status']:8} | created={it['created_at_utc']} | root={it['sandbox_root']}")
            return 0

        if args.sandbox_cmd == "get":
            sbx = gw.get_sandbox(args.name)
            if args.policy_only:
                if args.json:
                    print(json.dumps(sbx.policy, indent=2))
                else:
                    print(yaml.safe_dump(sbx.policy, sort_keys=False), end="")
            else:
                print(json.dumps(sbx.to_dict(), indent=2))
            return 0

        if args.sandbox_cmd == "exec":
            exec_cmd = passthrough_cmd or list(args.cmd or [])
            if not exec_cmd:
                print("sandbox exec requires a command after '--'", file=sys.stderr)
                return 2
            res = gw.exec_in_sandbox(args.name, exec_cmd)
            if args.json:
                print(json.dumps(res.to_dict(), indent=2))
            else:
                if res.stdout:
                    sys.stdout.write(res.stdout)
                if res.stderr:
                    sys.stderr.write(res.stderr)
            return 0 if res.ok else (res.returncode or 1)

        if args.sandbox_cmd == "destroy":
            res = gw.destroy_sandbox(args.name)
            print(json.dumps(res, indent=2))
            return 0

        p_sbx.print_help()
        return 1

    if args.group == "logs":
        since_s = _parse_duration_seconds(args.since)
        events = gw.ocsf.query(
            sandbox_name=args.sandbox,
            denials_only=args.denials_only,
            since_seconds=since_s,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(events, indent=2))
        else:
            for ev in events:
                meta = ev.get("metadata", {})
                print(
                    f"{ev['time_dt']} | [{ev['disposition']:11}] {ev['class_name']}::{ev['activity_name']} | "
                    f"sbx={meta.get('sandbox_name') or '-'} | {ev.get('message', '')}"
                )
        return 0

    parser.print_help()
    return 1


def main() -> None:
    raise SystemExit(run_vampshell_cli())

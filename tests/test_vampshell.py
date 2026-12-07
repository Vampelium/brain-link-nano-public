"""Dedicated Tests for VampShell Policy YAML, Cedar Safety Prover, OCSF Logs & CLI."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from backend.vampshell import (
    VampShellGateway,
    VampShellPolicy,
    evaluate_cedar_access,
    lint_policy_yaml,
    prove_policy_safety,
)

ROOT = Path(__file__).resolve().parents[1]


class TestVampShell(unittest.TestCase):
    def test_openshell_yaml_schema_and_cedar_formal_safety_prover(self):
        valid_yaml = """
version: 1
name: safe-agent-policy
filesystem_policy:
  include_workdir: false
  read_only:
    - /usr
  read_write:
    - /scratch
landlock:
  compatibility: strict
process:
  run_as_user: appcontainer
  run_as_group: appcontainer
  no_new_privileges: true
  memory_mb: 128
  pids_limit: 8
network_policies:
  python_docs:
    name: python-docs-readonly
    endpoints:
      - host: docs.python.org
        port: 443
        protocol: rest
        tls: verify
    access: read-only
    enforcement: enforce
    binaries:
      - path: /usr/bin/python3
credential_providers:
  gh_token:
    source_env: GITHUB_TOKEN_HOST_REF
    allowed_host: docs.python.org
"""
        lint_ok = lint_policy_yaml(valid_yaml)
        self.assertTrue(lint_ok.valid, lint_ok.errors)
        self.assertTrue(all(lint_ok.formal_proofs.values()))

        pol = VampShellPolicy.from_yaml(valid_yaml)
        # Permit GET on docs.python.org:443 for python3, deny POST (read-only), deny curl (wrong binary)
        self.assertTrue(
            evaluate_cedar_access(pol, action="net:connect", resource="docs.python.org", binary="/usr/bin/python3", method="GET").allowed
        )
        self.assertFalse(
            evaluate_cedar_access(pol, action="net:connect", resource="docs.python.org", binary="/usr/bin/python3", method="POST").allowed
        )
        self.assertFalse(
            evaluate_cedar_access(pol, action="net:connect", resource="docs.python.org", binary="/usr/bin/curl", method="GET").allowed
        )

        # Explicit `deny` rule must strictly override `permit` (Cedar core invariant)
        pol_deny = VampShellPolicy.from_yaml(valid_yaml)
        from backend.vampshell.policy import EndpointRule, NetworkPolicyRule
        pol_deny.network_policies["explicit_block"] = NetworkPolicyRule(
            rule_id="explicit_block",
            name="emergency-block-docs",
            endpoints=(EndpointRule(host="docs.python.org", port=443),),
            access="deny",
        )
        dec = evaluate_cedar_access(pol_deny, action="net:connect", resource="docs.python.org", binary="/usr/bin/python3", method="GET")
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.effect, "forbid")

        # Unsafe policy (root user, .ssh + .db write, loopback egress, raw secret leak) must fail formal proofs
        unsafe_yaml = """
version: 1
filesystem_policy:
  read_write:
    - /home/user/.ssh
    - C:/Users/operator/data/brain.db
process:
  run_as_user: root
  no_new_privileges: false
network_policies:
  bad_net:
    endpoints:
      - host: 127.0.0.1
        port: 80
        protocol: http
    access: full
    binaries: []
credential_providers:
  leaked:
    secret: raw-token-12345
"""
        lint_bad = lint_policy_yaml(unsafe_yaml)
        self.assertFalse(lint_bad.valid)
        self.assertFalse(lint_bad.formal_proofs["no_privilege_escalation"])
        self.assertFalse(lint_bad.formal_proofs["no_sensitive_write_exposure"])
        self.assertFalse(lint_bad.formal_proofs["no_unscoped_egress"])
        self.assertFalse(lint_bad.formal_proofs["no_raw_credential_leak"])

    def test_named_sandbox_peer_sid_isolation_and_cli_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            vhome = Path(tmp) / "vampshell_home"
            gw = VampShellGateway(vhome)

            sbx_a = gw.create_sandbox("peer-alpha")
            sbx_b = gw.create_sandbox("peer-beta")
            try:
                secret_file = Path(sbx_a.scratch_dir) / "work" / "alpha_only.txt"
                secret_file.write_text("TOP_SECRET_ALPHA", encoding="utf-8")

                # Peer sandbox B must be kernel-blocked by protected NTFS DACL from reading Peer A's scratch!
                if os.name == "nt":
                    res_peer = gw.exec_in_sandbox(
                        "peer-beta",
                        ["python", "-c", f"open({str(secret_file)!r}).read()"],
                    )
                    self.assertFalse(res_peer.ok)
                    self.assertIn("PermissionError", res_peer.stderr)

                # CLI `vampshell` workflow: lint -> sandbox list -> sandbox exec -> policy update -> logs -> destroy
                pol_file = Path(tmp) / "demo_policy.yaml"
                pol_file.write_text(VampShellPolicy(name="cli-demo").to_yaml(), encoding="utf-8")

                p_lint = subprocess.run(
                    [sys.executable, "-m", "backend.main", "vampshell", "--home", str(vhome), "policy", "lint", str(pol_file), "--json"],
                    cwd=ROOT, capture_output=True, text=True, timeout=15, check=True,
                )
                self.assertTrue(json.loads(p_lint.stdout)["valid"])

                p_exec = subprocess.run(
                    [
                        sys.executable, "-m", "backend.main", "vampshell", "--home", str(vhome),
                        "sandbox", "exec", "peer-alpha", "--", "python", "-c", "print('VAMPSHELL_CLI_OK', 7 * 6)",
                    ],
                    cwd=ROOT, capture_output=True, text=True, timeout=15, check=True,
                )
                self.assertIn("VAMPSHELL_CLI_OK 42", p_exec.stdout)

                # Dynamic policy update (`vampshell policy update`) rejects private IP and accepts valid HTTPS
                p_bad_upd = subprocess.run(
                    [
                        sys.executable, "-m", "backend.main", "vampshell", "--home", str(vhome),
                        "policy", "update", "peer-alpha",
                        "--rule-name", "bad", "--binary", "python", "--add-endpoint", "127.0.0.1:443:read-only:https:enforce",
                    ],
                    cwd=ROOT, capture_output=True, text=True, timeout=15,
                )
                self.assertNotEqual(p_bad_upd.returncode, 0)

                p_ok_upd = subprocess.run(
                    [
                        sys.executable, "-m", "backend.main", "vampshell", "--home", str(vhome),
                        "policy", "update", "peer-alpha",
                        "--rule-name", "py_docs", "--binary", "python", "--add-endpoint", "docs.python.org:443:read-only:https:enforce",
                    ],
                    cwd=ROOT, capture_output=True, text=True, timeout=15, check=True,
                )
                self.assertIn("docs.python.org", p_ok_upd.stdout)

                p_logs = subprocess.run(
                    [
                        sys.executable, "-m", "backend.main", "vampshell", "--home", str(vhome),
                        "logs", "peer-alpha", "--denials-only", "--json",
                    ],
                    cwd=ROOT, capture_output=True, text=True, timeout=15, check=True,
                )
                denials = json.loads(p_logs.stdout)
                self.assertGreaterEqual(len(denials), 1)
                self.assertEqual(denials[0]["disposition"], "Blocked")
            finally:
                for name in ("peer-alpha", "peer-beta"):
                    try:
                        gw.destroy_sandbox(name)
                    except KeyError:
                        pass


if __name__ == "__main__":
    unittest.main()

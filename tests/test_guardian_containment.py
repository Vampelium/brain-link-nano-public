"""Real Zero-Daemon VampShell Kernel Containment, Quota, E-Stop & Doc Importer Suite.

Executes harmless confined probes against the live VampShell native OS kernel
sandbox (`Win32AppContainerKernelDriver` on Windows / `PosixLandlockRlimitDriver` on POSIX)
with zero Docker and zero background daemons.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
import unittest

from backend.guardian import (
    GuardianJobRequest,
    GuardianPolicy,
    GuardianSupervisor,
    validate_trusted_https_url,
)

ROOT = Path(__file__).resolve().parents[1]


class TestGuardianContainment(unittest.TestCase):
    def test_kernel_no_network_no_host_fs_appcontainer_token_and_readonly_bootstrap(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as gdir:
            sup = GuardianSupervisor(gdir)
            repo_readme = str(ROOT / "README.md")
            policy_json = str(Path(gdir) / "policy.json")
            sys_probe = r"C:\Windows\evil_write_probe.txt" if os.name == "nt" else "/usr/evil_write_probe"

            probe_script = (
                "import ctypes, json, os, pathlib, socket\n"
                "net_results = {}\n"
                "for label, host, port in [('ext_ip', '1.1.1.1', 53), ('loopback_api', '127.0.0.1', 8000), ('localhost_http', 'localhost', 80)]:\n"
                "    try:\n"
                "        s = socket.create_connection((host, port), timeout=0.6)\n"
                "        s.close()\n"
                "        net_results[label] = 'CONNECTED_UNEXPECTED'\n"
                "    except Exception as e:\n"
                "        net_results[label] = type(e).__name__\n"
                "host_checks = {}\n"
                f"for lbl, hp in [('repo_readme', {repo_readme!r}), ('guardian_policy', {policy_json!r})]:\n"
                "    try:\n"
                "        open(hp, 'rb').read(16)\n"
                "        host_checks[lbl] = 'READABLE_UNEXPECTED'\n"
                "    except OSError as e:\n"
                "        host_checks[lbl] = f'blocked_{type(e).__name__}'\n"
                "ro_bootstrap = 'writable_unexpected'\n"
                "try:\n"
                "    ro_dir = os.environ['VAMPSHELL_READONLY_DIR']\n"
                "    open(os.path.join(ro_dir, 'evil.py'), 'w').write('x')\n"
                "except OSError as e:\n"
                "    ro_bootstrap = f'blocked_{type(e).__name__}'\n"
                "ro_sys = 'writable_unexpected'\n"
                "try:\n"
                f"    open({sys_probe!r}, 'w').write('x')\n"
                "except OSError as e:\n"
                "    ro_sys = f'blocked_{type(e).__name__}'\n"
                "is_unpriv_isolated = False\n"
                "if os.name == 'nt':\n"
                "    from ctypes import wintypes\n"
                "    adv = ctypes.WinDLL('advapi32', use_last_error=True)\n"
                "    k32 = ctypes.WinDLL('kernel32', use_last_error=True)\n"
                "    sh32 = ctypes.WinDLL('shell32', use_last_error=True)\n"
                "    k32.GetCurrentProcess.restype = wintypes.HANDLE\n"
                "    k32.CloseHandle.argtypes = [wintypes.HANDLE]\n"
                "    adv.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]\n"
                "    adv.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]\n"
                "    tok = wintypes.HANDLE()\n"
                "    adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0008, ctypes.byref(tok))\n"
                "    is_ac = wintypes.DWORD(0)\n"
                "    ret_len = wintypes.DWORD(0)\n"
                "    adv.GetTokenInformation(tok, 29, ctypes.byref(is_ac), ctypes.sizeof(is_ac), ctypes.byref(ret_len))\n"
                "    k32.CloseHandle(tok)\n"
                "    is_unpriv_isolated = (int(is_ac.value) == 1 and int(sh32.IsUserAnAdmin()) == 0)\n"
                "else:\n"
                "    is_unpriv_isolated = (os.getuid() != 0)\n"
                "print(json.dumps({\n"
                "    'is_unpriv_isolated': is_unpriv_isolated,\n"
                "    'net': net_results,\n"
                "    'host_checks': host_checks,\n"
                "    'ro_bootstrap': ro_bootstrap,\n"
                "    'ro_sys': ro_sys,\n"
                "    'cwd': os.getcwd(),\n"
                "    'env_keys': sorted(os.environ.keys()),\n"
                "}))\n"
            )
            res = sup.execute_job(
                GuardianJobRequest(
                    job_id="probe-iso-1",
                    run_id="run-iso",
                    language="python",
                    mode="containment_fixture",
                    payload={"script": probe_script},
                )
            )
            self.assertEqual(res.execution_state, "finished", res.to_dict())
            self.assertTrue(res.response.get("stdout", "").strip(), res.to_dict())
            info = json.loads(res.response["stdout"])
            self.assertTrue(info["is_unpriv_isolated"])
            for k, outcome in info["net"].items():
                self.assertNotEqual(outcome, "CONNECTED_UNEXPECTED", f"network leak on {k}")
            for k, outcome in info["host_checks"].items():
                self.assertTrue(outcome.startswith("blocked_"), f"host FS leak on {k}: {outcome}")
            self.assertTrue(info["ro_bootstrap"].startswith("blocked_"))
            self.assertTrue(info["ro_sys"].startswith("blocked_"))
            # Ensure zero host secret env vars leaked
            for env_k in info["env_keys"]:
                self.assertNotIn("KEY", env_k.upper())
                self.assertNotIn("TOKEN", env_k.upper())
                self.assertNotIn("SECRET", env_k.upper())

    def test_per_job_quotas_wall_cpu_memory_pids_disk_nofile_and_output(self):
        import tempfile

        with tempfile.TemporaryDirectory() as gdir:
            sup = GuardianSupervisor(gdir)

            # 1. Real-time / CPU ceiling on infinite loop
            r_cpu = sup.execute_job(
                GuardianJobRequest(
                    job_id="q-cpu",
                    run_id="run-q",
                    language="python",
                    mode="containment_fixture",
                    payload={"script": "while True:\n    pass\n"},
                    limit_overrides={"wall_seconds": 1.2, "cpu_seconds": 1},
                )
            )
            self.assertEqual(r_cpu.execution_state, "timed_out")
            self.assertIsNotNone(r_cpu.limit_breach)

            # 2. Memory ceiling (allocate 96 MiB under 40 MiB JobObject cap -> MemoryError / memory_oom)
            r_mem = sup.execute_job(
                GuardianJobRequest(
                    job_id="q-mem",
                    run_id="run-q",
                    language="python",
                    mode="containment_fixture",
                    payload={"script": "buf = bytearray(96 * 1024 * 1024)\nprint(len(buf))\n"},
                    limit_overrides={"memory_mb": 40, "wall_seconds": 4.0},
                )
            )
            mem_blocked = (
                r_mem.limit_breach == "memory_oom"
                or r_mem.execution_state == "error"
                or "MemoryError" in r_mem.response.get("stderr", "")
                or r_mem.response.get("returncode", 0) != 0
            )
            self.assertTrue(mem_blocked, r_mem.to_dict())

            # 3. Process / spawn quota (`pids_limit=5` via Windows JobObject ActiveProcessLimit / POSIX)
            r_pids = sup.execute_job(
                GuardianJobRequest(
                    job_id="q-pids",
                    run_id="run-q",
                    language="python",
                    mode="containment_fixture",
                    payload={
                        "script": (
                            "import subprocess, sys\n"
                            "procs = []\n"
                            "blocked = False\n"
                            "try:\n"
                            "    for _ in range(12):\n"
                            "        procs.append(subprocess.Popen([sys.executable, '-s', '-B', '-c', 'import time; time.sleep(1.5)']))\n"
                            "except OSError:\n"
                            "    blocked = True\n"
                            "for p in procs:\n"
                            "    try: p.terminate(); p.wait(timeout=1)\n"
                            "    except Exception: pass\n"
                            "print('PIDS_BLOCKED=' + str(blocked))\n"
                        )
                    },
                    limit_overrides={"pids_limit": 5, "wall_seconds": 5.0},
                )
            )
            self.assertIn("PIDS_BLOCKED=True", r_pids.response.get("stdout", ""), r_pids.to_dict())

            # 4. Disk / max_file_bytes quota (write 512 KiB under 128 KiB file cap)
            r_disk = sup.execute_job(
                GuardianJobRequest(
                    job_id="q-disk",
                    run_id="run-q",
                    language="python",
                    mode="containment_fixture",
                    payload={
                        "script": (
                            "try:\n"
                            "    with open('/scratch/work/huge.bin', 'wb') as f:\n"
                            "        f.write(b'A' * (512 * 1024))\n"
                            "        f.flush()\n"
                            "    print('DISK_UNBLOCKED')\n"
                            "except OSError as e:\n"
                            "    print('DISK_BLOCKED', e.errno)\n"
                        )
                    },
                    limit_overrides={"max_file_bytes": 131_072, "wall_seconds": 4.0},
                )
            )
            disk_enforced = (
                "DISK_BLOCKED" in r_disk.response.get("stdout", "")
                or r_disk.limit_breach == "disk_bytes"
                or r_disk.response.get("returncode", 0) != 0
            )
            self.assertTrue(disk_enforced, r_disk.to_dict())

            # 5. Open file descriptor I/O quota (`max_open_files=24`)
            r_fd = sup.execute_job(
                GuardianJobRequest(
                    job_id="q-fd",
                    run_id="run-q",
                    language="python",
                    mode="containment_fixture",
                    payload={
                        "script": (
                            "handles = []\n"
                            "blocked = False\n"
                            "try:\n"
                            "    for i in range(64):\n"
                            "        handles.append(open(f'/scratch/work/f_{i}.txt', 'w'))\n"
                            "except OSError:\n"
                            "    blocked = True\n"
                            "for h in handles:\n"
                            "    try: h.close()\n"
                            "    except Exception: pass\n"
                            "print('FD_BLOCKED=' + str(blocked))\n"
                        )
                    },
                    limit_overrides={"max_open_files": 24, "wall_seconds": 4.0},
                )
            )
            self.assertIn("FD_BLOCKED=True", r_fd.response.get("stdout", ""))

            # 6. Output flood quota
            r_out = sup.execute_job(
                GuardianJobRequest(
                    job_id="q-out",
                    run_id="run-q",
                    language="python",
                    mode="containment_fixture",
                    payload={"script": "import sys\nsys.stdout.write('X' * 200000)\nsys.stdout.flush()\n"},
                    limit_overrides={"max_output_bytes": 8192, "wall_seconds": 4.0},
                )
            )
            self.assertEqual(r_out.execution_state, "error")
            self.assertEqual(r_out.limit_breach, "output_bytes")

    def test_per_room_isolation_queue_capacity_stalled_stop_estop_latch_and_reconciliation(self):
        import tempfile

        with tempfile.TemporaryDirectory() as gdir:
            pol = GuardianPolicy(max_concurrent_jobs=1, max_queued_jobs=1)
            sup = GuardianSupervisor(gdir, policy=pol)

            # 1. Per-room disposable scratch isolation
            sup.execute_job(
                GuardianJobRequest(
                    job_id="iso-a",
                    run_id="room-a",
                    language="python",
                    mode="containment_fixture",
                    payload={"script": "open('/scratch/secret.txt', 'w').write('room_a_secret')\n"},
                )
            )
            r_b = sup.execute_job(
                GuardianJobRequest(
                    job_id="iso-b",
                    run_id="room-b",
                    language="python",
                    mode="containment_fixture",
                    payload={"script": "import os\nprint('EXISTS=' + str(os.path.exists('/scratch/secret.txt')))\n"},
                )
            )
            self.assertIn("EXISTS=False", r_b.response.get("stdout", ""))

            # 2. Queue & host-wide capacity enforcement (1 active + 1 queued -> 3rd job immediately blocked!)
            with ThreadPoolExecutor(max_workers=3) as pool:
                f1 = pool.submit(
                    sup.execute_job,
                    GuardianJobRequest(
                        job_id="cap-1", run_id="r-cap1", language="python",
                        mode="containment_fixture", payload={"script": "import time; time.sleep(1.2)"},
                    ),
                )
                time.sleep(0.20)
                f2 = pool.submit(
                    sup.execute_job,
                    GuardianJobRequest(
                        job_id="cap-2", run_id="r-cap2", language="python",
                        mode="containment_fixture", payload={"script": "import time; time.sleep(0.2)"},
                    ),
                )
                time.sleep(0.12)
                f3 = pool.submit(
                    sup.execute_job,
                    GuardianJobRequest(
                        job_id="cap-3", run_id="r-cap3", language="python",
                        mode="containment_fixture", payload={"script": "print('hi')"},
                    ),
                )
                res_cap = [f1.result(), f2.result(), f3.result()]
            self.assertTrue(any(r.limit_breach == "queue_capacity" and r.execution_state == "blocked" for r in res_cap))

            # 3. Stop a stalled room (`time.sleep(20)`) from external Guardian call -> cancelled + quarantined!
            stalled_holder: dict = {}

            def _run_stalled():
                stalled_holder["res"] = sup.execute_job(
                    GuardianJobRequest(
                        job_id="stalled-job-1",
                        run_id="stalled-room",
                        language="python",
                        mode="containment_fixture",
                        payload={"script": "import time\ntime.sleep(20)\n"},
                        limit_overrides={"wall_seconds": 25.0},
                    )
                )

            th = threading.Thread(target=_run_stalled, daemon=True)
            th.start()
            time.sleep(0.5)
            stop_info = sup.stop_room("stalled-room", reason="stalled_room_test")
            th.join(timeout=8.0)
            self.assertTrue(stop_info["requires_fresh_launch"])
            self.assertEqual(stalled_holder["res"].execution_state, "cancelled")
            self.assertGreaterEqual(sup.quarantine.count(), 1)

            retry_stopped = sup.execute_job(
                GuardianJobRequest(
                    job_id="stalled-retry", run_id="stalled-room", language="python",
                    mode="containment_fixture", payload={"script": "print(1)"},
                )
            )
            self.assertEqual(retry_stopped.execution_state, "blocked")

            # 4. Supervisor heartbeat loss fails closed, and restart reconciles state
            sup.simulate_supervisor_loss_for_test(age_seconds=90.0)
            lost_health = sup.verify_isolation_health(force=True)
            self.assertFalse(lost_health["ok"])
            lost_job = sup.execute_job(
                GuardianJobRequest(
                    job_id="after-loss", run_id="r-fresh", language="python",
                    mode="containment_fixture", payload={"script": "print(1)"},
                )
            )
            self.assertEqual(lost_job.execution_state, "blocked")

            sup2 = GuardianSupervisor(gdir)
            self.assertTrue(sup2.status()["isolation_ok"])

            # 5. Emergency stop latches across controller restart until explicit `rearm()`
            sup2.emergency_stop_all(reason="latch_persistence_test")
            sup3 = GuardianSupervisor(gdir)
            self.assertTrue(sup3.status()["emergency_stop"])
            blocked_estop = sup3.execute_job(
                GuardianJobRequest(
                    job_id="during-estop", run_id="r-new", language="python",
                    mode="containment_fixture", payload={"script": "print(1)"},
                )
            )
            self.assertEqual(blocked_estop.execution_state, "blocked")

            sup3.rearm(reason="verified_safe_rearm")
            self.assertFalse(sup3.status()["emergency_stop"])
            ok_after_rearm = sup3.execute_job(
                GuardianJobRequest(
                    job_id="post-rearm", run_id="r-new", language="python",
                    mode="containment_fixture", payload={"script": "print('REARM_OK')"},
                )
            )
            self.assertEqual(ok_after_rearm.execution_state, "finished")
            self.assertIn("REARM_OK", ok_after_rearm.response["stdout"])

            chain_ok, entries = sup3.audit.verify_chain()
            self.assertTrue(chain_ok)
            self.assertGreaterEqual(entries, 8)
            ocsf_ok, ocsf_entries = sup3.vampshell.ocsf.verify_chain()
            self.assertTrue(ocsf_ok)
            self.assertGreaterEqual(ocsf_entries, 4)

    def test_invalid_backend_and_trusted_fixture_blocking_and_os_auth(self):
        import tempfile

        # 1. Invalid pinned runtime digest fails closed
        with tempfile.TemporaryDirectory() as gdir:
            bad_pol = GuardianPolicy(pinned_image_id="sha256:" + "0" * 64)
            sup_bad = GuardianSupervisor(gdir, policy=bad_pol)
            self.assertFalse(sup_bad.status()["isolation_ok"])
            r_bad = sup_bad.execute_job(
                GuardianJobRequest(
                    job_id="j-bad", run_id="r-bad", language="python",
                    mode="containment_fixture", payload={"script": "print(1)"},
                )
            )
            self.assertEqual(r_bad.execution_state, "blocked")

        # 2. Trusted fixture mode rejects generated/room jobs
        with tempfile.TemporaryDirectory() as gdir:
            fix_pol = GuardianPolicy(backend_kind="trusted_fixture")
            sup_fix = GuardianSupervisor(gdir, policy=fix_pol, allow_trusted_fixture=True)
            r_gen = sup_fix.execute_job(
                GuardianJobRequest(
                    job_id="j-gen", run_id="r-gen", language="python",
                    mode="sandbox_expr", payload={"code": "result = 1"},
                    is_generated=True, origin="room",
                )
            )
            self.assertEqual(r_gen.execution_state, "blocked")

            with self.assertRaises(PermissionError):
                sup_fix.emergency_stop_all(caller="UNTRUSTED_DOMAIN\\evil_guest")

    def test_operator_documentation_importer_security_and_snapshot_flow(self):
        import tempfile
        from backend.simcore.library import ReferenceLibrary

        with tempfile.TemporaryDirectory() as gdir:
            def mock_public_resolver(host: str, _port: int) -> list[str]:
                return ["151.101.1.193"]

            def mock_https_transport(url: str, allowed_hosts: set[str], **_kwargs) -> tuple[str, bytes]:
                html_doc = (
                    "<html><head><script>alert('xss')</script><style>body{}</style></head>"
                    "<body><h1>Python Built-in Functions</h1>\n"
                    "<p>Use <code>len(s)</code> and guard empty sequences before division.\x07</p></body></html>"
                )
                return url, html_doc.encode("utf-8")

            sup = GuardianSupervisor(
                gdir,
                doc_transport=mock_https_transport,
                doc_resolver=mock_public_resolver,
                allow_test_doc_transport=True,
            )

            with self.assertRaises(PermissionError):
                sup.import_documentation("python-builtin-functions")

            sup.set_doc_importer_enabled(True, reason="test_doc_import")

            with self.assertRaises(PermissionError):
                sup.import_documentation("https://evil.example.com/doc")
            with self.assertRaises(PermissionError):
                sup.import_documentation("unknown-resource-id")
            with self.assertRaises(PermissionError):
                sup.import_documentation("python-builtin-functions", extra_kwargs={"url": "https://docs.python.org"})
            with self.assertRaises(PermissionError):
                validate_trusted_https_url("http://docs.python.org/3/", ["docs.python.org"], resolver=mock_public_resolver)
            for priv_ip in ("127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1"):
                with self.assertRaises(PermissionError):
                    validate_trusted_https_url(
                        "https://docs.python.org/3/",
                        ["docs.python.org"],
                        resolver=lambda _h, _p, ip=priv_ip: [ip],
                    )

            meta = sup.import_documentation("python-builtin-functions")
            self.assertTrue(meta["snapshot_id"].startswith("snap-python-builtin-functions-"))
            self.assertEqual(meta["provenance"], "lesson_data")

            lib = ReferenceLibrary(guardian=sup)
            doc = lib.read_document(meta["snapshot_id"])
            self.assertIn("Python Built-in Functions", doc["content"])
            self.assertNotIn("alert", doc["content"])
            self.assertNotIn("\x07", doc["content"])
            self.assertGreaterEqual(doc["cache_age_s"], 0.0)


if __name__ == "__main__":
    unittest.main()

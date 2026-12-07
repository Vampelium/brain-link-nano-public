"""Tests for Workstation Room (Desk, PC, VS Code, Browser, Terminal) & --forever Mode."""
from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from backend.guardian import GuardianSupervisor
from backend.simcore import MicroWorld, SimCore
from backend.simcore.terminal_sim import SimulationTerminalViewer

ROOT = Path(__file__).resolve().parents[1]


class TestWorkstationForeverAndUnassistedBenchmark(unittest.TestCase):
    def test_guardian_public_doc_search_and_anti_exfiltration(self):
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "guardian"
            sup = GuardianSupervisor(gdir)

            with self.assertRaises(PermissionError):
                sup.search_public_web_docs("wsgiref", run_id="r0", session_internet_read=False)
            with self.assertRaises(PermissionError):
                sup.read_public_web_doc("https://docs.python.org/3/library/wsgiref.html", run_id="r0", session_internet_read=False)

            with self.assertRaises(PermissionError):
                sup.search_public_web_docs("one two three four five", run_id="r1", session_internet_read=True)
            with self.assertRaises(PermissionError):
                sup.search_public_web_docs("secret=token&leak=1", run_id="r1", session_internet_read=True)
            with self.assertRaises(PermissionError):
                sup.read_public_web_doc("https://evil.example.com/doc", run_id="r1", session_internet_read=True)
            with self.assertRaises(PermissionError):
                sup.read_public_web_doc("https://docs.python.org/3/library/wsgiref.html?leak=1", run_id="r1", session_internet_read=True)

            hits = sup.search_public_web_docs("wsgiref", run_id="r1", session_internet_read=True)
            self.assertGreaterEqual(len(hits), 1)
            self.assertTrue(any("wsgiref.html" in h["url"] for h in hits), hits)

    def test_workstation_desk_pc_vscode_browser_terminal_and_forever_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "guardian"
            rdir = Path(tmp) / "runs"
            sup = GuardianSupervisor(gdir)
            sim = SimCore(runs_root=rdir, guardian=sup)

            room = sim.create_room(
                lesson="web-chat-app",
                seed=101,
                virtual_days=7,
                run_id="run-forever-pc",
                forever=True,
                allow_internet_read=True,
            )

            # Advance 11 steps (inspect + baseline + 9 continuous attempts at Desk/PC + 1 Sleep Mat cycle!)
            for _ in range(11):
                res = room.step_once()
                self.assertFalse(res.get("done"), res)

            snap = room.snapshot()
            self.assertEqual(snap["lifecycle_state"], "running")
            self.assertTrue(snap["forever_mode"])
            self.assertEqual(snap["budgets"]["attempts_used"], 9)
            self.assertFalse(snap["verified"])  # Honest unrigged grading!

            # Verify Workstation PC apps (`VS Code`, `Browser`, `Terminal`) & Sleep Mat consolidation
            ws = snap["workstation"]
            self.assertGreaterEqual(ws["vscode"]["edits_made"], 9)
            self.assertEqual(len(ws["vscode"]["open_tabs"]), 6)
            self.assertGreaterEqual(ws["browser"]["searches_count"], 4)
            # Technical curiosity must search real technical terms (`wsgi`, `json`, `dict`), NOT stopwords like `build` or `across`!
            self.assertNotIn("build", room.searched_queries)
            self.assertNotIn("across", room.searched_queries)
            self.assertTrue(
                any(k in room.searched_queries for k in ("wsgi", "json", "dict", "html", "http")),
                room.searched_queries,
            )
            self.assertGreaterEqual(ws["sleep_cycles"], 1)
            self.assertGreaterEqual(ws["terminal"]["commands_run"], 8)

            # Verify VS Code open-ended AST explorer eliminated the initial NotImplementedError / TypeError crashes!
            self.assertGreaterEqual(room._open_explorer.best_fitness[1], 5)

            # Verify Simulation TUI renders `RUNNING:FOREVER`, Panel `7` (`Desk & Workstation PC`), and 2D Room Map
            viewer = SimulationTerminalViewer(
                run_id="run-forever-pc",
                runs_root=str(rdir),
                guardian=sup,
                output=io.StringIO(),
                no_color=True,
            )
            viewer.handle_key("7")
            frame7 = viewer.render(width=132, height=38)
            self.assertIn("RUNNING:FOREVER", frame7)
            self.assertIn("Desk & Workstation PC", frame7)
            self.assertIn("#B..DP.K#", frame7)
            self.assertIn("#R.....Z#", frame7)
            self.assertIn("VSCode:", frame7)
            self.assertIn("Browzr:", frame7)
            self.assertIn("Termnl:", frame7)
            self.assertIn("[OK:HEALTHY]", frame7)

            # Verify Guardian stop cleanly halts the `--forever` room
            sup.stop_room("run-forever-pc", reason="test_stop_forever_room")
            stop_step = room.step_once()
            self.assertTrue(stop_step["done"])
            self.assertEqual(room.lifecycle_state, "stopped")

    def test_finite_unassisted_web_chat_benchmark_honest_outcome_and_serve_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "guardian"
            rdir = Path(tmp) / "runs"
            sup = GuardianSupervisor(gdir)

            room = MicroWorld(
                lesson="web-chat-app",
                seed=101,
                run_id="run-finite-webchat",
                runs_root=rdir,
                max_attempts=3,
                forever=False,
                allow_internet_read=False,
                guardian=sup,
            )
            snap = room.run_to_completion()
            self.assertFalse(snap["verified"])
            self.assertEqual(snap["lifecycle_state"], "failed")
            self.assertEqual(snap["stop_reason"], "attempt_budget_exhausted")

            p_refuse = subprocess.run(
                [
                    sys.executable, "-m", "backend.main", "room", "serve-app",
                    "--run-id", "run-finite-webchat",
                    "--runs-dir", str(rdir), "--guardian-dir", str(gdir),
                ],
                cwd=ROOT, capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(p_refuse.returncode, 0)
            self.assertIn("not verified", p_refuse.stderr)

    def test_forever_virtual_days_advance_past_30_days_and_checkpoint_unlock(self):
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "guardian"
            rdir = Path(tmp) / "runs"
            sup = GuardianSupervisor(gdir)

            # 1. Start a room with preset=30d and forever=True; advance past 30 virtual days
            room = MicroWorld(
                lesson="web-chat-app",
                seed=101,
                virtual_days=30,
                run_id="run-forever-30plus",
                runs_root=rdir,
                forever=True,
                allow_internet_read=False,
                guardian=sup,
            )
            # Advance clock directly across 35 virtual days to verify no 30-day clamp
            for _ in range(35):
                room.clock.advance_action_cost(86_400.0, "authoring")
            room.step_once()
            snap = room.snapshot()
            self.assertTrue(snap["forever_mode"])
            self.assertTrue(snap["clock"]["forever"])
            self.assertFalse(room.clock.horizon_reached)
            self.assertGreater(snap["clock"]["virtual_days_elapsed"], 35.0)

            # Verify simulation dashboard renders `/ forever` instead of `/ 30d`
            viewer = SimulationTerminalViewer(
                run_id="run-forever-30plus",
                runs_root=str(rdir),
                guardian=sup,
                output=io.StringIO(),
                no_color=True,
            )
            viewer.handle_key("1")
            frame1 = viewer.render(width=132, height=38)
            self.assertIn("/ forever", frame1)

            # 2. Simulate legacy checkpoint stuck at 30.0d (`forever` missing inside clock state)
            legacy_room = MicroWorld(
                lesson="web-chat-app",
                seed=101,
                virtual_days=30,
                run_id="run-legacy-stuck30",
                runs_root=rdir,
                forever=False,
                guardian=sup,
            )
            legacy_room.clock.advance_action_cost(35 * 86_400.0, "authoring")
            self.assertEqual(legacy_room.clock.snapshot()["virtual_days_elapsed"], 30.0)
            ckpt = legacy_room.save_checkpoint()
            ckpt["forever"] = True
            ckpt["clock"].pop("forever", None)
            (legacy_room.run_dir / "checkpoint.json").write_text(json.dumps(ckpt), encoding="utf-8")

            recovered, _ = MicroWorld.recover_from_checkpoint(legacy_room.run_dir, guardian=sup)
            self.assertTrue(recovered.forever)
            self.assertTrue(recovered.clock.forever)
            recovered.clock.advance_action_cost(43_200.0, "authoring")
            self.assertAlmostEqual(recovered.clock.snapshot()["virtual_days_elapsed"], 30.5, places=3)


if __name__ == "__main__":
    unittest.main()

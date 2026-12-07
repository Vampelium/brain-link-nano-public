"""Tests for Simulation & Companion CLI dashboards, concurrent attachment, and CLI commands."""
from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from backend.body_cli import BodyAnalyzerCLI
from backend.embodiment.terminal_body import visible_len
from backend.guardian import GuardianSupervisor
from backend.mind_cli import MindAnalyzerCLI
from backend.simcore.scheduler import SimCore
from backend.simcore.terminal_sim import SIM_PANELS, SimulationTerminalViewer

ROOT = Path(__file__).resolve().parents[1]


class TestDashboardsAndCLI(unittest.TestCase):
    def test_simulation_readonly_empty_state_wide_and_narrow_80x24(self):
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "guardian"
            rdir = Path(tmp) / "runs"
            sup = GuardianSupervisor(gdir)

            buf = io.StringIO()
            viewer = SimulationTerminalViewer(runs_root=str(rdir), guardian=sup, output=buf, no_color=True)

            # 1. Wide 132x38 read-only idle render without starting any lesson
            wide = viewer.render(width=132, height=38)
            self.assertIn("brain.link — Virtual Learning Room", wide)
            self.assertIn("CONTAINMENT BOUNDARY", wide)
            self.assertIn("Knowledge Library", wide)
            self.assertIn("Internet Gateway", wide)
            self.assertIn("brain.link Core", wide)
            self.assertIn("Memory Storage", wide)
            self.assertIn("Code Laboratory", wide)
            self.assertIn("OPERATOR STRIP", wide)
            self.assertIn("EMPTY", wide)
            self.assertLessEqual(len(wide.splitlines()), 37)
            self.assertLessEqual(max(visible_len(ln) for ln in wide.splitlines()), 131)

            # 2. Narrow 80x24 stacked layout fits cleanly
            narrow = viewer.render(width=80, height=24)
            self.assertIn("brain.link — Virtual Learning Room", narrow)
            self.assertIn("CONTAINMENT BOUNDARY", narrow)
            self.assertIn("Knowledge Library", narrow)
            self.assertIn("brain.link Core", narrow)
            self.assertIn("! E-STOP", narrow)
            self.assertLessEqual(len(narrow.splitlines()), 23)
            self.assertLessEqual(max(visible_len(ln) for ln in narrow.splitlines()), 79)

    def test_all_simcore_panels_filters_control_escaping_and_concurrent_analyzers(self):
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "guardian"
            rdir = Path(tmp) / "runs"

            sup = GuardianSupervisor(gdir)
            sim = SimCore(runs_root=rdir, guardian=sup)
            room = sim.create_room(lesson="python-repair", seed=101, virtual_days=7)
            room.run_to_completion()

            # Inject an event containing raw ANSI escape & C0 control chars from guest text
            room._emit_event("TESTS", "Malicious guest \x1b[31mFAKE_GREEN\x1b[0m\x07\x00output")

            # Attach Simulation, Body, and Mind dashboards concurrently to the same room!
            body_cli = BodyAnalyzerCLI(
                run_id=room.run_id,
                runs_root=str(rdir),
                guardian_dir=str(gdir),
                output=io.StringIO(),
                no_color=True,
            )
            mind_cli = MindAnalyzerCLI(
                run_id=room.run_id,
                runs_root=str(rdir),
                guardian_dir=str(gdir),
                output=io.StringIO(),
                no_color=True,
            )
            sim_viewer = SimulationTerminalViewer(
                run_id=room.run_id,
                runs_root=str(rdir),
                guardian=sup,
                output=io.StringIO(),
                no_color=False,
            )
            sim_viewer.color = True  # Test ANSI purple/green/red styling + escaping

            body_frame = body_cli.render(width=120, height=34)
            self.assertIn(room.run_id, body_frame)
            mind_frame = mind_cli.render(width=120, height=34)
            self.assertIn(room.run_id, mind_frame)

            # Cycle through all SimCore panels
            for idx, (_, panel_title) in enumerate(SIM_PANELS):
                sim_viewer.handle_key(str(idx + 1))
                frame = sim_viewer.render(width=132, height=38)
                self.assertIn(panel_title, frame)
                # Raw ESC from malicious guest text must be escaped (`\x1b`), never rendered raw
                self.assertIn("\\x1b[31mFAKE_GREEN", frame)
                self.assertNotIn("\x07", frame)
                self.assertNotIn("\x00", frame)
                self.assertLessEqual(len(frame.splitlines()), 37)
                self.assertLessEqual(max(visible_len(ln) for ln in frame.splitlines()), 131)

            # Source & diff inspector (`i` key) and help (`?` key)
            sim_viewer.handle_key("i")
            src_frame = sim_viewer.render(width=132, height=38)
            self.assertIn("SOURCE & PROVENANCE", src_frame)
            sim_viewer.handle_key("i")

            sim_viewer.handle_key("?")
            help_frame = sim_viewer.render(width=120, height=30)
            self.assertIn("OPERATOR KEY BINDINGS", help_frame)
            sim_viewer.handle_key("escape")

    def test_detached_background_room_viewer_pause_step_reattach_and_cli_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "guardian"
            rdir = Path(tmp) / "runs"

            # 1. Start background paused room via CLI
            p_start = subprocess.run(
                [
                    sys.executable, "-m", "backend.main", "room", "start",
                    "--lesson", "python-repair", "--seed", "101", "--virtual-days", "30",
                    "--run-id", "run-live-101", "--paused", "--json",
                    "--runs-dir", str(rdir), "--guardian-dir", str(gdir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(p_start.returncode, 0, p_start.stderr)
            started_info = json.loads(p_start.stdout)
            self.assertEqual(started_info["run_id"], "run-live-101")

            # 2. Attach first Simulation viewer, step once while paused, scroll/select panel, close viewer
            sup = GuardianSupervisor(gdir)
            v1 = SimulationTerminalViewer(
                run_id="run-live-101",
                runs_root=str(rdir),
                guardian=sup,
                output=io.StringIO(),
                no_color=True,
            )
            v1.handle_key("4")  # Problem Solving panel
            v1.handle_key("space")  # Step 1 action while paused -> ACK!
            self.assertIn("ACK:", v1.operator_banner)
            v1.handle_key("up")
            v1.handle_key("q")  # Close viewer; background room remains alive under Guardian supervision!

            # 3. Reopen second viewer -> reattaches to same run, panel_index=3, scroll_offset=1!
            v2 = SimulationTerminalViewer(
                run_id="run-live-101",
                runs_root=str(rdir),
                guardian=sup,
                output=io.StringIO(),
                no_color=True,
            )
            self.assertEqual(v2.panel_index, 3)
            self.assertEqual(v2.scroll_offset, 1)

            # 4. Verify `room status --run-id run-live-101 --json`
            p_stat = subprocess.run(
                [
                    sys.executable, "-m", "backend.main", "room", "status",
                    "--run-id", "run-live-101", "--json",
                    "--runs-dir", str(rdir), "--guardian-dir", str(gdir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(p_stat.returncode, 0, p_stat.stderr)
            stat_json = json.loads(p_stat.stdout)
            self.assertEqual(stat_json["run_id"], "run-live-101")
            self.assertEqual(stat_json["lifecycle_state"], "paused")

            # 5. Operator emergency stop via CLI while UI is closed!
            p_estop = subprocess.run(
                [
                    sys.executable, "-m", "backend.main", "guardian", "stop", "--all",
                    "--reason", "cli_closed_ui_test", "--guardian-dir", str(gdir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(p_estop.returncode, 0, p_estop.stderr)

            # Wait briefly for background daemon to observe emergency stop and exit cleanly
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                snap = v2.client.read_snapshot("run-live-101")
                if snap and snap["lifecycle_state"] == "stopped":
                    break
                time.sleep(0.1)
            snap_after = v2.client.read_snapshot("run-live-101")
            self.assertEqual(snap_after["lifecycle_state"], "stopped")

            # 6. Check `guardian status` shows latched emergency stop across fresh process
            p_gstat = subprocess.run(
                [sys.executable, "-m", "backend.main", "guardian", "status", "--json", "--guardian-dir", str(gdir)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(p_gstat.returncode, 0)
            gstat = json.loads(p_gstat.stdout)
            self.assertTrue(gstat["emergency_stop"])

            # 7. Check `terminal --view simulation --ticks 1 --no-color` CLI entry point
            p_sim_cli = subprocess.run(
                [
                    sys.executable, "-m", "backend.main", "terminal",
                    "--view", "simulation", "--run-id", "run-live-101",
                    "--ticks", "1", "--no-color",
                    "--runs-dir", str(rdir), "--guardian-dir", str(gdir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(p_sim_cli.returncode, 0, p_sim_cli.stderr)
            self.assertIn("EMERGENCY STOP LATCHED", p_sim_cli.stdout)


if __name__ == "__main__":
    unittest.main()

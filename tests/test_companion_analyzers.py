"""Tests for Standalone Mind, Body, and Body+Mind Companion Analyzer CLIs.

Verifies that `brain-mind`, `brain-body`, and `brain-bodymind` connect to a live
running Virtual Learning Room concurrently alongside the untouched `Simulation`
dashboard, rendering real CPE, NeuralFabric, Hypothalamus, Amygdala, FemalePhysiology,
and EmbodiedSystem telemetry without interfering with the room or personal DBs.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from backend.body_cli import BodyAnalyzerCLI
from backend.bodymind_cli import BodyMindAnalyzerCLI
from backend.embodiment.terminal_body import OVERLAYS, visible_len
from backend.guardian import GuardianSupervisor
from backend.mind_cli import MIND_TABS, MindAnalyzerCLI
from backend.simcore import SimCore
from backend.simcore.terminal_sim import SimulationTerminalViewer

ROOT = Path(__file__).resolve().parents[1]


class TestCompanionAnalyzers(unittest.TestCase):
    def test_concurrent_mind_body_bodymind_and_simulation_clis_on_live_building_room(self):
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "guardian"
            rdir = Path(tmp) / "runs"
            sup = GuardianSupervisor(gdir)
            sim = SimCore(runs_root=rdir, guardian=sup)

            room = sim.create_room(
                lesson="web-chat-app",
                seed=101,
                virtual_days=7,
                run_id="run-live-analyzers",
                forever=True,
                allow_internet_read=False,
            )

            # Advance room across 8 steps (inspect + baseline + 6 VS Code edits + 1 Sleep Mat consolidation)
            for _ in range(8):
                room.step_once()

            # 1. Existing Simulation CLI remains untouched and works concurrently
            sim_v = SimulationTerminalViewer(
                run_id="run-live-analyzers",
                runs_root=str(rdir),
                guardian=sup,
                output=io.StringIO(),
                no_color=True,
            )
            sim_frame = sim_v.render(width=132, height=38)
            self.assertIn("RUNNING:FOREVER", sim_frame)

            # 2. Standalone Mind, Stats & Learning Analyzer (`MindAnalyzerCLI`)
            mind_cli = MindAnalyzerCLI(
                run_id="run-live-analyzers",
                runs_root=str(rdir),
                guardian_dir=str(gdir),
                output=io.StringIO(),
                no_color=False,
            )
            mind_cli.color = True
            for idx, (_, tab_title) in enumerate(MIND_TABS):
                mind_cli.handle_key(str(idx + 1))
                m_frame = mind_cli.render(width=132, height=38)
                self.assertIn("MIND, STATS & LEARNING ANALYZER", m_frame)
                self.assertIn(tab_title, m_frame)
                self.assertLessEqual(len(m_frame.splitlines()), 37)
                self.assertLessEqual(max(visible_len(ln) for ln in m_frame.splitlines()), 131)

            # 3. Standalone Live Body, Anatomy & Physiology Analyzer (`BodyAnalyzerCLI`)
            body_cli = BodyAnalyzerCLI(
                run_id="run-live-analyzers",
                runs_root=str(rdir),
                guardian_dir=str(gdir),
                output=io.StringIO(),
                no_color=False,
            )
            body_cli.color = True
            for ov in OVERLAYS:
                body_cli.overlay = ov
                b_frame = body_cli.render(width=132, height=38)
                self.assertIn("LIVE BODY, ANATOMY & PHYSIOLOGY ANALYZER", b_frame)
                self.assertIn(ov.upper(), b_frame)
                self.assertLessEqual(len(b_frame.splitlines()), 37)
                self.assertLessEqual(max(visible_len(ln) for ln in b_frame.splitlines()), 131)

            # Toggle neural signal stream (`s`) and navigate organs (`down` / `right`)
            body_cli.handle_key("down")
            body_cli.handle_key("s")
            sig_frame = body_cli.render(width=132, height=38)
            self.assertIn("Peripheral -> Spinal -> Brainstem -> Thalamus Signals", sig_frame)

            # 4. Standalone Coupled Body x Mind Analyzer (`BodyMindAnalyzerCLI`)
            bm_cli = BodyMindAnalyzerCLI(
                run_id="run-live-analyzers",
                runs_root=str(rdir),
                guardian_dir=str(gdir),
                output=io.StringIO(),
                no_color=False,
            )
            bm_cli.color = True
            bm_frame = bm_cli.render(width=132, height=38)
            self.assertIn("COUPLED BODY × MIND ANALYZER", bm_frame)
            self.assertIn("Hypothalamus", bm_frame)
            self.assertIn("Amygdala", bm_frame)
            self.assertIn("Live Brain <-> Body Causal Coupling Stream", bm_frame)
            self.assertLessEqual(len(bm_frame.splitlines()), 37)
            self.assertLessEqual(max(visible_len(ln) for ln in bm_frame.splitlines()), 131)

            # 5. Verify CLI subprocess `--once` and `--json` modes work cleanly
            for mod_name, expected_banner in (
                ("backend.mind_cli", "MIND, STATS & LEARNING ANALYZER"),
                ("backend.body_cli", "LIVE BODY, ANATOMY & PHYSIOLOGY ANALYZER"),
                ("backend.bodymind_cli", "COUPLED BODY × MIND ANALYZER"),
            ):
                p_once = subprocess.run(
                    [
                        sys.executable, "-m", mod_name,
                        "--run-id", "run-live-analyzers",
                        "--runs-dir", str(rdir),
                        "--guardian-dir", str(gdir),
                        "--once", "--no-color",
                    ],
                    cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=15,
                )
                self.assertEqual(p_once.returncode, 0, p_once.stderr)
                self.assertIn(expected_banner, p_once.stdout)

            p_json = subprocess.run(
                [
                    sys.executable, "-m", "backend.bodymind_cli",
                    "--run-id", "run-live-analyzers",
                    "--runs-dir", str(rdir),
                    "--guardian-dir", str(gdir),
                    "--json",
                ],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=15,
            )
            self.assertEqual(p_json.returncode, 0, p_json.stderr)
            parsed = json.loads(p_json.stdout)
            self.assertEqual(parsed["mind"]["run_id"], "run-live-analyzers")
            self.assertGreater(parsed["body"]["body"]["vitals"]["heart_rate"], 50.0)

    def test_live_attach_to_legacy_running_room_without_telemetry_files(self):
        """Attach live to a pre-existing running room lacking `mind_telemetry.json` / `body_telemetry.json`."""
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "guardian"
            rdir = Path(tmp) / "runs"
            sup = GuardianSupervisor(gdir)
            sim = SimCore(runs_root=rdir, guardian=sup)

            # Create an older finished run first, then an active `--forever` run
            old_room = sim.create_room(
                lesson="python-repair",
                seed=77,
                run_id="run-old-finished",
                max_attempts=1,
            )
            old_room.run_to_completion()

            live_room = sim.create_room(
                lesson="web-chat-app",
                seed=101,
                virtual_days=30,
                run_id="run-legacy-forever",
                forever=True,
            )
            for _ in range(5):
                live_room.step_once()

            # Simulate a pre-existing run started before telemetry files existed: delete all 3 telemetry files!
            run_folder = rdir / "run-legacy-forever"
            for fname in ("mind_telemetry.json", "body_telemetry.json", "telemetry_series.jsonl"):
                p = run_folder / fname
                if p.exists():
                    p.unlink()

            # Attach with default run selection (`run_id=None`) — must auto-select active `run-legacy-forever`
            bm_cli = BodyMindAnalyzerCLI(
                run_id=None,
                runs_root=str(rdir),
                guardian_dir=str(gdir),
                output=io.StringIO(),
                no_color=True,
            )
            frame1 = bm_cli.render(width=132, height=38)
            self.assertNotIn("Awaiting Active Room Telemetry", frame1)
            self.assertIn("run-legacy-forever", frame1)
            self.assertIn("RUNNING:FOREVER", frame1)
            self.assertIn("Live Brain <-> Body Causal Coupling Stream", frame1)

            mind_cli = MindAnalyzerCLI(run_id=None, runs_root=str(rdir), guardian_dir=str(gdir), output=io.StringIO(), no_color=True)
            m_frame = mind_cli.render(width=132, height=38)
            self.assertNotIn("Awaiting Active Room Telemetry", m_frame)
            self.assertIn("run-legacy-forever", m_frame)

            body_cli = BodyAnalyzerCLI(run_id=None, runs_root=str(rdir), guardian_dir=str(gdir), output=io.StringIO(), no_color=True)
            b_frame = body_cli.render(width=132, height=38)
            self.assertNotIn("Awaiting Active Room Telemetry", b_frame)
            self.assertIn("run-legacy-forever", b_frame)

            # Verify fallback reader remained 100% read-only on disk (never wrote telemetry files into run_folder)
            self.assertFalse((run_folder / "mind_telemetry.json").exists())
            self.assertFalse((run_folder / "body_telemetry.json").exists())
            self.assertFalse((run_folder / "telemetry_series.jsonl").exists())

            # Advance room 1 more step, delete newly written telemetry files again, and verify incremental advance!
            seq_before = len(bm_cli.client.read_telemetry_series("run-legacy-forever", limit=80))
            live_room.step_once()
            for fname in ("mind_telemetry.json", "body_telemetry.json", "telemetry_series.jsonl"):
                p = run_folder / fname
                if p.exists():
                    p.unlink()
            frame2 = bm_cli.render(width=132, height=38)
            seq_after = len(bm_cli.client.read_telemetry_series("run-legacy-forever", limit=80))
            self.assertIn("COUPLED BODY × MIND ANALYZER", frame2)
            self.assertGreaterEqual(seq_after, seq_before + 1)

    def test_closed_loop_artificial_human_needs_neurochemistry_and_checkpoint(self):
        """Verify full bidirectional Artificial Human & Brain loop: water, meals, restroom, self-care, neurochemistry, WM modulation & body checkpointing."""
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "guardian"
            rdir = Path(tmp) / "runs"
            sup = GuardianSupervisor(gdir)
            sim = SimCore(runs_root=rdir, guardian=sup)

            room = sim.create_room(
                lesson="web-chat-app",
                seed=101,
                virtual_days=30,
                run_id="run-artificial-human",
                forever=True,
                allow_internet_read=False,
            )

            # Prime bladder near threshold once and step 16 attempts to observe full autonomous life cycle
            room.embodiment_bridge.body.bladder = 0.58
            for _ in range(16):
                room.step_once()

            ws = room.workstation
            self.assertGreaterEqual(ws.water_drinks, 1)
            self.assertGreaterEqual(ws.meals_eaten, 1)
            self.assertGreaterEqual(ws.restroom_visits, 1)
            self.assertGreaterEqual(ws.sleep_cycles, 1)

            # Verify RewardPleasureSystem neurochemistry actively moved off static 0.20 baseline
            rew = room.embodiment_bridge.physiology.reward
            self.assertNotAlmostEqual(rew.dopamine, 0.20, places=3)
            self.assertGreater(len(room.cpe.memory.episodic), 0)
            self.assertIn(room.cpe.memory.wm_limit, (4, 5, 6, 7))

            # Advance cycle day and verify checkpoint round-trip preserves exact human body & cycle day
            room.embodiment_bridge.physiology.reproductive.set_day(14)
            saved_tick = room.embodiment_bridge.body.tick
            room.save_checkpoint()

            from backend.simcore.room import MicroWorld
            recovered, _ = MicroWorld.recover_from_checkpoint(room.run_dir, guardian=sup)
            self.assertEqual(recovered.embodiment_bridge.body.tick, saved_tick)
            self.assertGreaterEqual(recovered.embodiment_bridge.physiology.clock.day, 14.0)
            self.assertEqual(recovered.workstation.meals_eaten, ws.meals_eaten)
            self.assertEqual(recovered.workstation.water_drinks, ws.water_drinks)
            self.assertEqual(recovered.workstation.restroom_visits, ws.restroom_visits)

            body_cli = BodyAnalyzerCLI(
                run_id="run-artificial-human",
                runs_root=str(rdir),
                guardian_dir=str(gdir),
                output=io.StringIO(),
                no_color=True,
            )
            b_frame = body_cli.render(width=136, height=38)
            self.assertIn("Cycle Day 14.", b_frame)
            self.assertIn("WM Cap", b_frame)
            self.assertIn("Meals", b_frame)


if __name__ == "__main__":
    unittest.main()

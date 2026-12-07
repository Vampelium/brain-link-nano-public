"""Standalone Coupled Body x Mind Psychophysiology Analyzer CLI (`brain-bodymind`).

Dedicated read-only companion CLI for analyzing how `brain.link`'s Embodied Body
(vitals, HPA stress, hormones, dopamine, fatigue, muscle strain) and Cognitive Mind
(14 CPE subsystems, Hypothalamus drives, Amygdala affect, NeuralFabric synapses, and
learning progress) co-evolve in real time while `brain.link` is working at the Desk & PC.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

from backend.embodiment.anatomy import PARENTS
from backend.embodiment.terminal_body import OVERLAYS, ansi_pad, ansi_trim, diagram, meter
from backend.guardian.supervisor import GuardianSupervisor
from backend.mind_cli import _box, _p, sparkline
from backend.simcore.room import default_runs_root
from backend.simcore.scheduler import RoomInspectionClient
from backend.terminal import enable_ansi, read_key

C_CYAN = "1;96"
C_PURPLE = "1;38;5;141"
C_GREEN = "1;38;5;83"
C_AMBER = "1;38;5;221"
C_GRAY = "38;5;247"
C_DIM = "38;5;241"
C_WHITE = "1;97"


def render_bodymind_analyzer(
    *,
    mind: dict | None,
    body_payload: dict | None,
    series: list[dict],
    runs: list[dict],
    selected_region: str = "brain",
    overlay: str = "neural",
    width: int = 120,
    height: int = 36,
    color: bool = False,
) -> str:
    w = max(72, int(width) - 1)
    h = max(24, int(height) - 1)
    footer = _p(
        ansi_trim("Keys: o/1-0 body overlay | [/] organ | w/Tab switch run | q quit (Body x Mind Analyzer)", w),
        C_WHITE,
        color,
    )

    if mind is None or body_payload is None or "body" not in body_payload:
        rows = [
            _p("brain.link — COUPLED BODY × MIND PSYCHOPHYSIOLOGY ANALYZER", C_PURPLE, color),
            *_box(
                "Awaiting Active Room Telemetry",
                [
                    "No coupled telemetry found yet. Start a room in another terminal:",
                    "  .\\.venv\\Scripts\\python.exe -m backend.main room start --lesson web-chat-app --forever --internet-read --detach --run-id run-webchat-forever",
                    f"Known runs in directory: {len(runs)}",
                ],
                w,
                border=C_CYAN,
                color=color,
            ),
        ]
        while len(rows) < h - 1:
            rows.append("")
        rows.append(footer)
        return "\n".join(ansi_trim(ln, w) for ln in rows[:h])

    body = body_payload["body"]
    v = body["vitals"]
    st = body["stress"]
    met = body["metabolism"]
    auto = body["autonomic"]
    neuro = body_payload.get("neurochemistry", {})
    drives = mind.get("drives", {})
    emos = mind.get("emotions", {})
    obs = mind.get("cpe_observability", {})
    ws = mind.get("workstation", {})

    rid = mind.get("run_id", "?")
    st_raw = str(mind.get("lifecycle_state", "?")).upper()
    if mind.get("forever_mode") and st_raw == "RUNNING":
        st_raw = "RUNNING:FOREVER"

    hdr1 = (
        _p("brain.link — COUPLED BODY × MIND ANALYZER", C_PURPLE, color)
        + _p(
            f"  |  Run: {rid}  state={st_raw}  overlay={overlay.upper()}  organ={selected_region}  age={mind.get('data_age_s', 0.0):.1f}s",
            C_GRAY,
            color,
        )
    )
    sp_hr = sparkline([p.get("hr", 72.0) for p in series], width=14, color=color)
    sp_da = sparkline([p.get("dopamine", 0.2) for p in series], width=14, color=color)
    sp_fa = sparkline([p.get("fabric_act", 0.0) for p in series], width=14, color=color)
    hdr2 = (
        f"HR {v['heart_rate']:.1f}bpm {sp_hr} | Dopamine {neuro.get('dopamine', 0):.2f} {sp_da} | "
        f"Fabric {obs.get('1_activation_levels', {}).get('fabric_average_activity', 0):.3f} {sp_fa}"
    )

    lines = [ansi_trim(hdr1, w), ansi_trim(hdr2, w)]
    avail_h = max(14, h - len(lines) - 1)
    top_h = min(avail_h - 6, 22)

    left_w = max(36, int(w * 0.44))
    right_w = max(34, w - left_w - 2)

    sil = diagram(body, overlay=overlay, selected=selected_region, color=color, expanded=False)
    rep = body.get("reproductive", {})
    c_day = float(rep.get("cycle_day", rep.get("day", 1.0)) or 1.0)
    mods = mind.get("cognitive_modifiers") or body_payload.get("cognitive_modifiers") or {}
    body_col_rows = []
    side_stats = [
        f"HR   : {v['heart_rate']:.1f} bpm",
        f"BP   : {v['systolic']:.0f}/{v['diastolic']:.0f}",
        f"SpO2 : {v['oxygenation']:.0%}",
        f"Temp : {v['temperature']:.1f} C",
        f"Cort : {st['cortisol']:.3f}",
        f"Dopa : {neuro.get('dopamine', 0):.2f}",
        f"5-HT : {neuro.get('serotonin', 0.45):.2f}",
        f"Oxyt : {neuro.get('oxytocin', 0):.2f}",
        f"Endo : {neuro.get('endorphins', 0):.2f}",
        f"Enrg : {met['energy']:.0%}",
        f"Hung : {met.get('hunger', 0):.0%}",
        f"Thrs : {met.get('thirst', 0):.0%}",
        f"Blad : {body['sensory']['bladder_fullness']:.0%}",
        f"Fatg : {met['fatigue']:.0%}",
        f"Pain : {body['pain']['intensity']:.0%}",
        f"CycD : {c_day:.1f} ({rep.get('phase', 'act')[:4]})",
        f"Slps : {ws.get('sleep_cycles', 0)} M:{ws.get('meals_eaten', 0)} W:{ws.get('water_drinks', 0)}",
    ]
    for idx_s, s_row in enumerate(sil):
        extra = side_stats[idx_s] if idx_s < len(side_stats) else ""
        body_col_rows.append(f"{ansi_pad(s_row, 31)} {extra}")
    while len(body_col_rows) < top_h - 2:
        body_col_rows.append("")

    subs = obs.get("1_activation_levels", {}).get("subsystems", {})
    conn = obs.get("9_connection_strength_changes", {})
    fab_ev = conn.get("neural_fabric_events", {})
    learn_ev = obs.get("8_learning_events", {})
    mind_rows = [
        f"Hypothalamus : Energy={drives.get('energy', 0):.2f} Curiosity={drives.get('curiosity', 0):.2f} Novelty={drives.get('novelty', 0):.2f} Safety={drives.get('safety', 0):.2f}",
        f"Amygdala     : Reward={emos.get('reward', 0):.2f} Stress={emos.get('stress', 0):.2f} Fear={emos.get('fear', 0):.2f} Cur={emos.get('curiosity', 0):.2f}",
        f"Body->Brain  : WM={mods.get('working_memory_capacity', 7)}/7 Attn={mods.get('attention_stability', 0.9):.2f} RewSens={mods.get('reward_sensitivity', 0.85):.2f} | Vocab={learn_ev.get('learned_vocabulary_count', 0)}",
        "--- 14 CPE Cognitive Subsystems ---",
    ]
    s_items = sorted(subs.items())
    for i in range(0, len(s_items), 2):
        k1, v1 = s_items[i]
        c1 = f"{k1[:9]:9} {meter(float(v1), 7, color)} {float(v1):.2f}"
        if i + 1 < len(s_items):
            k2, v2 = s_items[i + 1]
            c2 = f"{k2[:9]:9} {meter(float(v2), 7, color)} {float(v2):.2f}"
        else:
            c2 = ""
        mind_rows.append(f"{c1}   {c2}")
    rmap = ws.get("ascii_map") or []
    if rmap:
        mind_rows.append(f"Room Pos {tuple(ws.get('agent_pos', [4, 2]))}: {'  '.join(rmap)}")
    while len(mind_rows) < top_h - 2:
        mind_rows.append("")

    b_left = _box(f"Embodied Body ({overlay.upper()})", body_col_rows[: top_h - 2], left_w, border=C_CYAN, color=color)
    b_right = _box("Cognitive Mind, Drives & Affect", mind_rows[: top_h - 2], right_w, border=C_PURPLE, color=color)
    for lr, rr in zip(b_left, b_right):
        lines.append(ansi_pad(lr, left_w) + "  " + ansi_pad(rr, right_w))

    rem_h = max(4, h - len(lines) - 1)
    coup = mind.get("coupling_events", [])
    c_rows = [
        f"#{c.get('seq', 0):03d} {c.get('trigger', '')[:28]:28} | MIND: {c.get('mind_effect', '')[:34]:34} | BODY: {c.get('body_effect', '')}"
        for c in reversed(coup)
    ] or ["Awaiting live Mind <-> Body coupling events..."]
    lines.extend(_box("Live Brain <-> Body Causal Coupling Stream", c_rows[: rem_h - 2], w, border=C_DIM, color=color))

    lines = lines[: h - 1]
    while len(lines) < h - 1:
        lines.append("")
    lines.append(footer)
    return "\n".join(ansi_trim(ln, w) for ln in lines)


class BodyMindAnalyzerCLI:
    """Interactive read-only Coupled Body x Mind TUI."""

    def __init__(
        self,
        *,
        run_id: str | None = None,
        runs_root: str | None = None,
        guardian_dir: str | None = None,
        output=sys.stdout,
        no_color: bool = False,
    ) -> None:
        self.guardian = GuardianSupervisor(guardian_dir) if guardian_dir else GuardianSupervisor()
        self.client = RoomInspectionClient(runs_root=runs_root, guardian=self.guardian)
        self.selected_run_id = run_id
        self.output = output
        self.selected_region = "brain"
        self.overlay = "neural"
        self.quit_requested = False
        self.color = bool(not no_color and output.isatty() and enable_ansi())
        if self.color and hasattr(self.output, "reconfigure"):
            try:
                self.output.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    def handle_key(self, key: str) -> bool:
        if key == "q":
            self.quit_requested = True
            return False
        if key == "o":
            self.overlay = OVERLAYS[(OVERLAYS.index(self.overlay) + 1) % len(OVERLAYS)]
            return True
        if key in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "0"):
            idx = 9 if key == "0" else (int(key) - 1)
            self.overlay = OVERLAYS[idx % len(OVERLAYS)]
            return True
        regions = list(PARENTS)
        if key in ("[", "up"):
            self.selected_region = regions[(regions.index(self.selected_region) - 1) % len(regions)]
            return True
        if key in ("]", "down"):
            self.selected_region = regions[(regions.index(self.selected_region) + 1) % len(regions)]
            return True
        if key in ("w", "tab", "\t"):
            runs = self.client.list_runs()
            if runs:
                ids = [r["run_id"] for r in runs]
                cur = ids.index(self.selected_run_id) if self.selected_run_id in ids else -1
                self.selected_run_id = ids[(cur + 1) % len(ids)]
            return True
        return True

    def render(self, *, width: int = 120, height: int = 36) -> str:
        runs = self.client.list_runs()
        if self.selected_run_id is None and runs:
            self.selected_run_id = runs[0]["run_id"]
        mind = self.client.read_mind_telemetry(self.selected_run_id)
        body_p = self.client.read_body_telemetry(self.selected_run_id)
        series = self.client.read_telemetry_series(self.selected_run_id, limit=32)
        return render_bodymind_analyzer(
            mind=mind,
            body_payload=body_p,
            series=series,
            runs=runs,
            selected_region=self.selected_region,
            overlay=self.overlay,
            width=width,
            height=height,
            color=self.color,
        )

    def run(self, *, once: bool = False) -> int:
        if once or not self.output.isatty():
            sz = shutil.get_terminal_size((120, 36))
            self.output.write(self.render(width=sz.columns, height=sz.lines) + "\n")
            self.output.flush()
            return 0
        if self.color:
            self.output.write("\x1b[?1049h\x1b[?25l")
            self.output.flush()
        try:
            while not self.quit_requested:
                sz = shutil.get_terminal_size((120, 36))
                frame = self.render(width=sz.columns, height=sz.lines)
                self.output.write("\x1b[H" + "\x1b[K\n".join(frame.splitlines()) + "\x1b[K\x1b[J")
                self.output.flush()
                deadline = time.monotonic() + 0.25
                while time.monotonic() < deadline:
                    k = read_key()
                    if k is not None:
                        if not self.handle_key(k):
                            return 0
                        break
                    time.sleep(0.03)
        except KeyboardInterrupt:
            pass
        finally:
            if self.color:
                self.output.write("\x1b[?25h\x1b[?1049l")
                self.output.flush()
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="brain-bodymind",
        description="Read-only Coupled Body x Mind Psychophysiology Analyzer CLI for live Virtual Learning Rooms",
    )
    parser.add_argument("--run-id", help="Attach to specific room run ID (defaults to latest active run)")
    parser.add_argument("--runs-dir", help="Override SimCore runs directory")
    parser.add_argument("--guardian-dir", help="Override Guardian directory")
    parser.add_argument("--overlay", choices=list(OVERLAYS), default="neural", help="Initial body overlay")
    parser.add_argument("--once", action="store_true", help="Render a single snapshot frame and exit")
    parser.add_argument("--json", action="store_true", help="Output combined JSON mind+body telemetry and exit")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color codes")
    args = parser.parse_args(argv)

    app = BodyMindAnalyzerCLI(
        run_id=args.run_id,
        runs_root=args.runs_dir,
        guardian_dir=args.guardian_dir,
        no_color=args.no_color,
    )
    app.overlay = args.overlay
    if args.json:
        payload = {
            "mind": app.client.read_mind_telemetry(app.selected_run_id),
            "body": app.client.read_body_telemetry(app.selected_run_id),
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0
    return app.run(once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())

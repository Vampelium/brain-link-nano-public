"""Standalone Live Body, Anatomy & Physiology Analyzer CLI (`brain-body` / `python -m backend.body_cli`).

Dedicated read-only companion CLI for analyzing `brain.link`'s embodied anatomy (28+
organs/tissues), 10 clinical overlays, cardiovascular vitals, autonomic balance, HPA
stress, neurochemistry, reproductive/endocrine hormones, desk/typing muscle strain, and
neural signal pathways while `brain.link` works in a Virtual Learning Room—without
modifying or replacing the existing `terminal` CLI.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

from backend.embodiment.anatomy import GROUPS, PARENTS
from backend.embodiment.terminal_body import OVERLAYS, ansi_pad, ansi_trim, diagram, meter, summarize_injuries
from backend.guardian.supervisor import GuardianSupervisor
from backend.mind_cli import _box, _p, sparkline
from backend.simcore.room import default_runs_root
from backend.simcore.scheduler import RoomInspectionClient
from backend.terminal import enable_ansi, read_key

C_CYAN = "1;96"
C_PURPLE = "1;38;5;141"
C_GREEN = "1;38;5;83"
C_RED = "1;38;5;203"
C_GRAY = "38;5;247"
C_DIM = "38;5;241"
C_WHITE = "1;97"


def render_body_analyzer(
    *,
    payload: dict | None,
    series: list[dict],
    runs: list[dict],
    selected_region: str = "heart",
    overlay: str = "anatomy",
    show_signals: bool = False,
    width: int = 120,
    height: int = 36,
    color: bool = False,
) -> str:
    w = max(68, int(width) - 1)
    h = max(22, int(height) - 1)
    footer = _p(
        ansi_trim("Keys: o/1-0 overlay | Up/Dn/[/] organ | s neural signals | w/Tab switch run | q quit (Body Analyzer)", w),
        C_WHITE,
        color,
    )

    if payload is None or "body" not in payload:
        rows = [
            _p("brain.link — LIVE BODY, ANATOMY & PHYSIOLOGY ANALYZER", C_CYAN, color),
            *_box(
                "Awaiting Active Room Body Telemetry",
                [
                    "No body_telemetry.json found yet. Start a room in another terminal:",
                    "  .\\.venv\\Scripts\\python.exe -m backend.main room start --lesson web-chat-app --forever --internet-read --detach --run-id run-webchat-forever",
                    f"Known runs in directory: {len(runs)}",
                ],
                w,
                border=C_PURPLE,
                color=color,
            ),
        ]
        while len(rows) < h - 1:
            rows.append("")
        rows.append(footer)
        return "\n".join(ansi_trim(ln, w) for ln in rows[:h])

    body = payload["body"]
    vitals = body["vitals"]
    auto = body["autonomic"]
    stress = body["stress"]
    met = body["metabolism"]
    rep = body["reproductive"]
    endo = body["endocrine"]
    neuro = payload.get("neurochemistry", {})
    ws = payload.get("workstation", {})
    regions = body["regions"]
    sel = selected_region if selected_region in regions else "heart"
    tissue = regions[sel]

    rid = payload.get("run_id", "?")
    st_raw = str(payload.get("lifecycle_state", "?")).upper()
    if payload.get("forever_mode") and st_raw == "RUNNING":
        st_raw = "RUNNING:FOREVER"

    hdr1 = (
        _p("brain.link — LIVE BODY, ANATOMY & PHYSIOLOGY ANALYZER", C_CYAN, color)
        + _p(
            f"  |  Run: {rid}  tick={body.get('tick', 0)}  state={st_raw}  age={payload.get('data_age_s', 0.0):.1f}s",
            C_GRAY,
            color,
        )
    )
    ov_strip = "Overlay: " + " ".join(
        _p(f"[{i+1 if i < 9 else 0}:{ov}]", C_PURPLE if ov == overlay else C_DIM, color)
        for i, ov in enumerate(OVERLAYS)
    )

    lines = [ansi_trim(hdr1, w), ansi_trim(ov_strip, w)]
    avail_h = max(14, h - len(lines) - 1)

    sil_lines = diagram(body, overlay=overlay, selected=sel, color=color, expanded=(avail_h >= 26))
    left_w = 35
    right_w = max(32, w - left_w - 2)

    sil_rows = list(sil_lines) + [
        f"Focus : {sel}",
        f"Integ : {tissue['integrity']:.0%}  Perf: {tissue['perfusion']:.0%}",
        f"O2    : {tissue['oxygenation']:.0%}  Pain: {tissue['pain']:.0%}",
        f"Nerve : {tissue['nerve_activity']:.0%}  Temp: {tissue['temperature']:.1f}C",
    ]
    top_h = min(avail_h - 6, len(sil_rows) + 2)
    b_sil = _box(f"Anatomy ({overlay.upper()})", sil_rows[: top_h - 2], left_w, border=C_CYAN, color=color)

    sp_hr = sparkline([p.get("hr", 72.0) for p in series], width=16, color=color)
    sp_cort = sparkline([p.get("cortisol", 0.0) for p in series], width=16, color=color)
    sp_da = sparkline([p.get("dopamine", 0.2) for p in series], width=16, color=color)
    sp_fat = sparkline([p.get("fatigue", 0.1) for p in series], width=16, color=color)

    horm = rep.get("hormones", endo.get("hormones", {}))
    joints = body.get("muscles", {}).get("activation", {})
    inj_str = summarize_injuries(body.get("injuries", []))

    if show_signals:
        delivered = body.get("nervous", {}).get("delivered", [])
        ev_list = body.get("events", [])
        phys_rows = [
            f"Neural Cycle: {body.get('nervous', {}).get('cycle', 0)} | Queued: {len(body.get('nervous', {}).get('queue', []))} | Delivered: {len(delivered)}",
            "--- Peripheral -> Spinal -> Brainstem -> Thalamus Signals ---",
        ]
        for sig in reversed(delivered[-8:]):
            phys_rows.append(
                f"  {sig.get('origin', '?'):16} [{sig.get('modality', '?'):12}] str={sig.get('strength', 0):.2f} lat={sig.get('latency_cycles', 0)}cyc"
            )
        phys_rows.append("--- Recent Physiological Causal Events ---")
        for bev in reversed(ev_list[-6:]):
            phys_rows.append(
                f"  [{bev.get('id', '?')}] {bev.get('kind', '?'):16} {bev.get('region', '?'):14} ({bev.get('explanation', '')[:26]})"
            )
    else:
        c_day = float(rep.get("cycle_day", rep.get("day", 1.0)) or 1.0)
        c_len = int(rep.get("cycle_length", 28) or 28)
        mods = payload.get("cognitive_modifiers") or {}
        phys_rows = [
            f"Vitals     : HR {vitals['heart_rate']:.1f} bpm {sp_hr} | BP {vitals['systolic']:.0f}/{vitals['diastolic']:.0f} | Resp {vitals['respiratory_rate']:.1f}/m | O2 {vitals['oxygenation']:.0%} | {vitals['temperature']:.2f}C",
            f"Autonomic  : Symp {meter(auto['sympathetic'], 8, color)} {auto['sympathetic']:.2f}  |  Parasymp {meter(auto['parasympathetic'], 8, color, invert=True)} {auto['parasympathetic']:.2f}  |  Arousal {auto['arousal']:.2f}",
            f"HPA Stress : Cortisol {sp_cort} ({stress['cortisol']:.3f}) | Adrenaline {stress['adrenaline']:.3f} | Threat {stress['threat']:.2f}",
            f"Neurochem  : Dopamine {sp_da} ({neuro.get('dopamine', 0):.2f}) | 5-HT {neuro.get('serotonin', 0.45):.2f} | Oxytocin {neuro.get('oxytocin', 0):.2f} | Endorphins {neuro.get('endorphins', 0):.2f}",
            f"Metabolism : Energy {meter(met['energy'], 7, color, invert=True)} {met['energy']:.0%} | Hunger {met.get('hunger', 0):.0%} | Thirst {met.get('thirst', 0):.0%} | Fatigue {sp_fat} ({met['fatigue']:.0%})",
            f"Homeostasis: Bladder {body['sensory']['bladder_fullness']:.0%} | Hydration {met['hydration']:.0%} | Meals {ws.get('meals_eaten', 0)} | Drinks {ws.get('water_drinks', 0)} | Restroom {ws.get('restroom_visits', 0)} | Sleeps {ws.get('sleep_cycles', 0)}",
            f"Endocrine  : Cycle Day {c_day:.1f}/{c_len} ({rep.get('phase', 'active')}) | E2 {horm.get('estradiol', 0):.2f} P4 {horm.get('progesterone', 0):.2f} LH {horm.get('lh', 0):.2f} FSH {horm.get('fsh', 0):.2f}",
            f"Desk Motor : {ws.get('posture', 'seated @ Desk & PC')} | R-Hand {joints.get('right_hand', 0):.2f} L-Hand {joints.get('left_hand', 0):.2f} Torso {joints.get('torso', 0):.2f}",
            f"Strain/Inj : Pain {body['pain']['intensity']:.0%} ({','.join(body['pain']['locations']) or 'none'}) | Care {ws.get('self_care_sessions', 0)} | Injuries: {inj_str}",
            f"Brain Link : WM Cap {mods.get('working_memory_capacity', 7)}/7 | AttnStab {mods.get('attention_stability', 0.9):.2f} | RewSens {mods.get('reward_sensitivity', 0.85):.2f} | Immune {body['immune']['activity']:.2f} (rec {body['immune']['recovery']:.2f})",
        ]

    while len(phys_rows) < top_h - 2:
        phys_rows.append("")
    b_phys = _box(
        "Neural Pathways & Causal Events [s: vitals]" if show_signals else "Clinical Vitals, Hormones, Neurochemistry & Desk Motor Load [s: signals]",
        phys_rows[: top_h - 2],
        right_w,
        border=C_PURPLE,
        color=color,
    )

    for idx_r in range(len(b_sil)):
        lr = b_sil[idx_r] if idx_r < len(b_sil) else ""
        rr = b_phys[idx_r] if idx_r < len(b_phys) else ""
        lines.append(ansi_pad(lr, left_w) + "  " + ansi_pad(rr, right_w))

    rem_h = max(4, h - len(lines) - 1)
    coup = payload.get("coupling_events", [])
    c_rows = [
        f"#{c.get('seq', 0):03d} [t={c.get('body_tick', 0):<3}] {c.get('trigger', '')[:36]:36} -> {c.get('body_effect', '')}"
        for c in reversed(coup)
    ] or ["Awaiting work/study physiological responses..."]
    lines.extend(_box("Live Workstation -> Body Physiological Responses", c_rows[: rem_h - 2], w, border=C_DIM, color=color))

    lines = lines[: h - 1]
    while len(lines) < h - 1:
        lines.append("")
    lines.append(footer)
    return "\n".join(ansi_trim(ln, w) for ln in lines)


class BodyAnalyzerCLI:
    """Interactive read-only Body, Anatomy & Physiology TUI."""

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
        self.selected_region = "heart"
        self.overlay = "anatomy"
        self.show_signals = False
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
        if key in tuple(f"f{i}" for i in range(1, 11)):
            self.overlay = OVERLAYS[int(key[1:]) - 1]
            return True
        if key == "s":
            self.show_signals = not self.show_signals
            return True
        regions = list(PARENTS)
        if key in ("up", "["):
            self.selected_region = regions[(regions.index(self.selected_region) - 1) % len(regions)]
            return True
        if key in ("down", "]"):
            self.selected_region = regions[(regions.index(self.selected_region) + 1) % len(regions)]
            return True
        if key == "left":
            self.selected_region = PARENTS.get(self.selected_region) or "body"
            return True
        if key == "right":
            ch = GROUPS.get(self.selected_region, ())
            if ch:
                self.selected_region = ch[0]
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
        payload = self.client.read_body_telemetry(self.selected_run_id)
        series = self.client.read_telemetry_series(self.selected_run_id, limit=32)
        return render_body_analyzer(
            payload=payload,
            series=series,
            runs=runs,
            selected_region=self.selected_region,
            overlay=self.overlay,
            show_signals=self.show_signals,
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
        prog="brain-body",
        description="Read-only Body, Anatomy & Physiology Analyzer CLI for live Virtual Learning Rooms",
    )
    parser.add_argument("--run-id", help="Attach to specific room run ID (defaults to latest active run)")
    parser.add_argument("--runs-dir", help="Override SimCore runs directory")
    parser.add_argument("--guardian-dir", help="Override Guardian directory")
    parser.add_argument("--overlay", choices=list(OVERLAYS), default="anatomy", help="Initial clinical overlay")
    parser.add_argument("--region", default="heart", help="Initial focused anatomical organ/region")
    parser.add_argument("--once", action="store_true", help="Render a single snapshot frame and exit")
    parser.add_argument("--json", action="store_true", help="Output raw JSON body telemetry and exit")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color codes")
    args = parser.parse_args(argv)

    app = BodyAnalyzerCLI(
        run_id=args.run_id,
        runs_root=args.runs_dir,
        guardian_dir=args.guardian_dir,
        no_color=args.no_color,
    )
    app.overlay = args.overlay
    if args.region in PARENTS:
        app.selected_region = args.region
    if args.json:
        payload = app.client.read_body_telemetry(app.selected_run_id)
        print(json.dumps(payload or {"status": "empty"}, indent=2, allow_nan=False))
        return 0
    return app.run(once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())

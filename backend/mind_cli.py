"""Standalone Mind, Stats & Learning Analyzer CLI (`brain-mind` / `python -m backend.mind_cli`).

Dedicated read-only companion CLI for analyzing `brain.link`'s live cognitive engine,
learning statistics, 14 CPE subsystems, CSP signal routing, 7 memory stores, vocabulary
acquisition, and NeuralFabric synaptic plasticity while `brain.link` is working in a
Virtual Learning Room—without modifying or replacing the existing `terminal` CLI.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

from backend.embodiment.terminal_body import ansi_pad, ansi_trim, meter, visible_len
from backend.guardian.supervisor import GuardianSupervisor
from backend.simcore.room import default_runs_root
from backend.simcore.scheduler import RoomInspectionClient
from backend.simcore.workspace import sanitize_guest_text
from backend.terminal import enable_ansi, read_key

MIND_TABS: tuple[tuple[str, str], ...] = (
    ("overview", "Overview & Sparklines"),
    ("subsystems", "14 Subsystems & CSP"),
    ("memory", "7 Memory Stores & Lexicon"),
    ("learning", "Learning Curves & Bandit"),
    ("traces", "Deliberation Cycle Traces"),
)

SPARK_CHARS = "▁▂▃▄▅▆▇█"
SPARK_ASCII = "_.-~*+#@"

C_RESET = "\x1b[0m"
C_BOLD_WHITE = "1;97"
C_CYAN = "1;96"
C_PURPLE = "1;38;5;141"
C_GREEN = "1;38;5;83"
C_AMBER = "1;38;5;221"
C_RED = "1;38;5;203"
C_GRAY = "38;5;247"
C_DIM = "38;5;241"


def _p(text: str, code: str, color: bool) -> str:
    return f"\x1b[{code}m{text}{C_RESET}" if color else text


def sparkline(values: list[float], *, width: int = 24, color: bool = False) -> str:
    if not values:
        return ("─" if color else "-") * width
    tail = [float(v) for v in values[-width:]]
    lo, hi = min(tail), max(tail)
    chars = SPARK_CHARS if color else SPARK_ASCII
    span = (hi - lo) if hi > lo + 1e-9 else 1.0
    out = "".join(
        chars[min(len(chars) - 1, max(0, int(round(((v - lo) / span) * (len(chars) - 1)))))]
        for v in tail
    )
    if len(out) < width:
        out = (("·" if color else ".") * (width - len(out))) + out
    return out


def _box(title: str, rows: list[str], width: int, *, border: str = C_DIM, color: bool = False) -> list[str]:
    w = max(20, int(width))
    inner = w - 4
    tl, tr, bl, br, hz, vt = ("╭", "╮", "╰", "╯", "─", "│") if color else ("+", "+", "+", "+", "-", "|")
    head = f" {title} "
    rem = max(0, w - 2 - len(head))
    out = [
        _p(tl + hz, border, color)
        + _p(head[: w - 3], C_BOLD_WHITE, color)
        + _p(hz * max(0, rem - 1) + tr, border, color)
    ]
    for r in rows:
        out.append(_p(vt + " ", border, color) + ansi_pad(ansi_trim(r, inner), inner) + _p(" " + vt, border, color))
    out.append(_p(bl + (hz * (w - 2)) + br, border, color))
    return out


def render_mind_analyzer(
    *,
    mind: dict | None,
    series: list[dict],
    runs: list[dict],
    tab_index: int = 0,
    scroll_offset: int = 0,
    width: int = 120,
    height: int = 36,
    color: bool = False,
) -> str:
    w = max(64, int(width) - 1)
    h = max(20, int(height) - 1)
    t_key, t_title = MIND_TABS[tab_index % len(MIND_TABS)]

    tab_bar = " ".join(
        _p(f"[{i+1}:{title.split()[0]}]", C_PURPLE if i == (tab_index % len(MIND_TABS)) else C_DIM, color)
        for i, (_, title) in enumerate(MIND_TABS)
    )
    footer = _p(
        ansi_trim("Keys: 1-5 tabs | [/] prev/next | w/Tab switch run | Up/Dn scroll | q quit (read-only Mind Analyzer)", w),
        C_BOLD_WHITE,
        color,
    )

    if mind is None:
        empty_rows = [
            _p("brain.link — MIND, STATS & LEARNING ANALYZER", C_CYAN, color),
            tab_bar,
            *_box(
                "Awaiting Active Room Telemetry",
                [
                    "No mind_telemetry.json found yet. Start a room in another terminal:",
                    "  .\\.venv\\Scripts\\python.exe -m backend.main room start --lesson web-chat-app --forever --internet-read --detach --run-id run-webchat-forever",
                    f"Known runs in directory: {len(runs)}",
                ],
                w,
                border=C_PURPLE,
                color=color,
            ),
        ]
        while len(empty_rows) < h - 1:
            empty_rows.append("")
        empty_rows.append(footer)
        return "\n".join(ansi_trim(ln, w) for ln in empty_rows[:h])

    rid = mind.get("run_id", "?")
    state_str = str(mind.get("lifecycle_state", "?")).upper()
    if mind.get("forever_mode") and state_str == "RUNNING":
        state_str = "RUNNING:FOREVER"
    age_s = float(mind.get("data_age_s", 0.0))
    clk = mind.get("clock", {})
    bud = mind.get("budgets", {})
    obs = mind.get("cpe_observability", {})
    drives = mind.get("drives", {})
    emos = mind.get("emotions", {})
    neuro = mind.get("neurochemistry", {})
    ws = mind.get("workstation", {})

    hdr1 = (
        _p("brain.link — MIND, STATS & LEARNING ANALYZER", C_CYAN, color)
        + _p(
            f"  |  Run: {rid}  lesson={mind.get('lesson', {}).get('lesson_id', '?')}  state={state_str}  age={age_s:.1f}s",
            C_GRAY,
            color,
        )
    )
    hdr2 = (
        f"Virtual: {clk.get('virtual_days_elapsed', 0.0):.2f}d ({clk.get('virtual_time_s', 0):.0f}s) | "
        f"Attempts: {bud.get('attempts_used', 0)} | Verified: {mind.get('verified', False)} | "
        f"Drives E:{drives.get('energy', 0):.2f} C:{drives.get('curiosity', 0):.2f} N:{drives.get('novelty', 0):.2f} | "
        f"DA:{neuro.get('dopamine', 0):.2f}"
    )

    lines = [ansi_trim(hdr1, w), ansi_trim(hdr2, w), ansi_trim(tab_bar, w)]
    avail_h = max(8, h - len(lines) - 1)

    if t_key == "overview":
        act_info = obs.get("1_activation_levels", {})
        conn_info = obs.get("9_connection_strength_changes", {})
        learn_info = obs.get("8_learning_events", {})
        res_info = obs.get("11_resource_consumption", {})
        rates = obs.get("12_task_rates", {})
        fab_ev = conn_info.get("neural_fabric_events", {})

        sp_fab = sparkline([p.get("fabric_act", 0.0) for p in series], width=22, color=color)
        sp_syn = sparkline([p.get("syn_plus", 0) for p in series], width=22, color=color)
        sp_voc = sparkline([p.get("vocab", 0) for p in series], width=22, color=color)
        sp_cur = sparkline([p.get("curiosity", 0.0) for p in series], width=22, color=color)

        left_w = max(32, w // 2 - 1)
        right_w = max(30, w - left_w - 2)

        stats_rows = [
            f"Fabric Activity : {sp_fab} ({act_info.get('fabric_average_activity', 0.0):.4f})",
            f"Synapses (+str) : {sp_syn} (+{fab_ev.get('strengthened', 0)} / -{fab_ev.get('weakened', 0)})",
            f"Lexicon Growth  : {sp_voc} ({learn_info.get('learned_vocabulary_count', 0)} words)",
            f"Curiosity Drive : {sp_cur} ({drives.get('curiosity', 0.0):.2f})",
            f"CPE Tasks/Cycles: tasks={rates.get('total_tasks', 0)}  verified={rates.get('successes', 0)}  fail={rates.get('failures', 0)}",
            f"Memory Footprint: fabric={res_info.get('neural_array_bytes', 0)//1024}KB  cpe_state={res_info.get('serialized_cpe_state_bytes', 0)//1024}KB",
            f"PC Workstation  : VSCode edits={ws.get('vscode', {}).get('edits_made', 0)} | Browser searches={ws.get('browser', {}).get('searches_count', 0)} | Sleeps={ws.get('sleep_cycles', 0)}",
            f"Discovered Mods : {', '.join(ws.get('browser', {}).get('discovered_modules', [])) or 'none yet'}",
        ]
        pops = act_info.get("neural_populations", [])
        pop_rows = []
        if isinstance(pops, dict):
            pop_items = list(pops.items())
        else:
            pop_items = [(f"pop_{p.get('id', idx)}", p) for idx, p in enumerate(pops)]
        for idx_p in range(0, min(16, len(pop_items)), 2):
            n1, v1 = pop_items[idx_p]
            a1 = float(v1.get("activity", 0.0)) if isinstance(v1, dict) else float(v1)
            cell1 = f"{n1[:10]:10} {meter(a1, 6, color)} {a1:.2f}"
            if idx_p + 1 < len(pop_items):
                n2, v2 = pop_items[idx_p + 1]
                a2 = float(v2.get("activity", 0.0)) if isinstance(v2, dict) else float(v2)
                cell2 = f"{n2[:10]:10} {meter(a2, 6, color)} {a2:.2f}"
            else:
                cell2 = ""
            pop_rows.append(f"{cell1}  {cell2}")

        top_h = min(11, max(6, avail_h // 2))
        b_left = _box(f"Mind — {t_title}", stats_rows[: top_h - 2], left_w, border=C_CYAN, color=color)
        b_right = _box("NeuralFabric 16 Populations", pop_rows[: top_h - 2], right_w, border=C_PURPLE, color=color)
        for lr, rr in zip(b_left, b_right):
            lines.append(ansi_pad(lr, left_w) + "  " + ansi_pad(rr, right_w))

        rem_h = max(4, h - len(lines) - 1)
        att_list = mind.get("attempt_metrics", [])
        att_rows = [
            f"Att #{a['attempt']:<3} op={a['operator']:<28} pass={a['passed']}/{a['total']} no_exc={a['exception_free']}/{a['total']} val={a['valence']:+.2f} DA={a['dopamine']:.2f}"
            for a in reversed(att_list)
        ] or ["No test attempts completed yet."]
        lines.extend(_box("Recent Learning Attempts (Newest First)", att_rows[: rem_h - 2], w, border=C_DIM, color=color))

    elif t_key == "subsystems":
        subs = obs.get("1_activation_levels", {}).get("subsystems", {})
        router = obs.get("2_signal_propagation", {})
        conn = obs.get("9_connection_strength_changes", {})
        sub_rows = []
        sub_items = sorted(subs.items())
        for i in range(0, len(sub_items), 2):
            k1, v1 = sub_items[i]
            c1 = f"{k1:11} {meter(float(v1), 10, color)} {float(v1):.2f}"
            if i + 1 < len(sub_items):
                k2, v2 = sub_items[i + 1]
                c2 = f"{k2:11} {meter(float(v2), 10, color)} {float(v2):.2f}"
            else:
                c2 = ""
            sub_rows.append(f"{c1}    {c2}")

        rmet = router.get("metrics", {})
        sub_rows.append("")
        sub_rows.append(
            f"CSP Signal Router: routed={rmet.get('routed', 0)} suppressed={rmet.get('suppressed', 0)} "
            f"sparsity={router.get('sparsity_ratio', 0.0)*100:.1f}% "
            f"pathways(+{conn.get('csp_pathway_metrics', {}).get('strengthened', 0)}/-{conn.get('csp_pathway_metrics', {}).get('weakened', 0)})"
        )
        for pw in conn.get("top_csp_pathways", [])[:6]:
            sub_rows.append(f"  Pathway {pw.get('source', '?'):>10} -> {pw.get('destination', '?'):<10} weight={pw.get('weight', 0.0):.3f}")
        lines.extend(_box(f"Mind — {t_title}", sub_rows[: avail_h - 2], w, border=C_PURPLE, color=color))

    elif t_key == "memory":
        mem4 = obs.get("4_memory_retrieval", {})
        mcnts = mem4.get("counts", {})
        rmem = mind.get("room_memory", {})
        words = mind.get("learned_words_sample", [])
        sigs = ws.get("browser", {}).get("sample_signatures", [])
        m_rows = [
            f"CPE 7-Store Counts : WM={mcnts.get('working', 0)}  STM={mcnts.get('short_term', 0)}  LTM={mcnts.get('long_term', 0)}  Episodic={mcnts.get('episodic', 0)}  Semantic={mcnts.get('semantic', 0)}  Procedural={mcnts.get('procedural', 0)}  AssocNodes={mcnts.get('associative_nodes', 0)}",
            f"Room Memory Counts : Observations={rmem.get('observations_count', 0)}  Candidates={rmem.get('candidate_memories_count', 0)}  VerifiedLessons={rmem.get('verified_lessons_count', 0)}  Quarantined={rmem.get('quarantined_count', 0)}",
            f"Acquired Lexicon   : ({len(words)} recent) -> {', '.join(words[-14:]) or 'none yet'}",
            f"Browser Signatures : {', '.join(sigs) or 'none extracted yet'}",
            "--- Discovered Web API & Doc Facts ---",
        ]
        for cap, fmeta in list((rmem.get("learned_api_facts") or {}).items())[-10:]:
            m_rows.append(
                f"  [{cap:16}] src={str(fmeta.get('source_url', '')).replace('https://', '')[:48]} syms={','.join(fmeta.get('symbols', [])[:2])}"
            )
        start = max(0, min(scroll_offset, max(0, len(m_rows) - (avail_h - 2))))
        lines.extend(_box(f"Mind — {t_title}", m_rows[start : start + avail_h - 2], w, border=C_CYAN, color=color))

    elif t_key == "learning":
        lsub = obs.get("8_learning_events", {}).get("learn_subsystem", {})
        sweights = lsub.get("strategy_weights", {})
        sk = obs.get("10_skill_development", {})
        pe_list = obs.get("7_prediction_errors", [])
        l_rows = [
            f"Learning Events: {lsub.get('learning_events', 0)}  |  Contextual Policies: {lsub.get('contextual_policies_count', 0)}  |  Acquired Skills: {sk.get('acquired_skills_count', 0)}",
            f"Affect & Drives: Curiosity={drives.get('curiosity', 0):.2f}  Novelty={drives.get('novelty', 0):.2f}  Safety={drives.get('safety', 0):.2f}  Amygdala(Stress={emos.get('stress', 0):.2f}, Rew={emos.get('reward', 0):.2f})",
            "--- Strategy Bandit Weights ---",
        ]
        for sname, sw in sorted(sweights.items(), key=lambda kv: kv[1], reverse=True):
            l_rows.append(f"  {sname:24} {meter(min(1.0, float(sw) / 2.0), 14, color)} {float(sw):.3f}")
        l_rows.append("--- Recent Prediction Errors ---")
        for pe in pe_list[-6:]:
            l_rows.append(f"  {sanitize_guest_text(str(pe), max_chars=w - 8)}")
        lines.extend(_box(f"Mind — {t_title}", l_rows[: avail_h - 2], w, border=C_PURPLE, color=color))

    else:  # traces
        traces = mind.get("cycle_traces", [])
        concepts = obs.get("3_active_concepts", {})
        c_sorted = sorted(concepts.items(), key=lambda kv: kv[1].get("activation", 0.0), reverse=True)[:8]
        t_rows = [
            "Active Workspace Concepts: " + (", ".join(f"{k}({v.get('activation', 0):.2f})" for k, v in c_sorted) or "none"),
            "--- Recent 16-Step CPE Deliberation Traces ---",
        ]
        for tr in reversed(traces):
            t_rows.append(
                f"Tick #{tr.get('tick', 0):<4} cyc={tr.get('cycles_used', 0)} strat={tr.get('strategy', '?'):<18} "
                f"status={tr.get('status', '?'):<10} conf={tr.get('confidence', 0.0):.2f} subs={len(tr.get('active_subsystems', []))}"
            )
        lines.extend(_box(f"Mind — {t_title}", t_rows[: avail_h - 2], w, border=C_CYAN, color=color))

    lines = lines[: h - 1]
    while len(lines) < h - 1:
        lines.append("")
    lines.append(footer)
    return "\n".join(ansi_trim(ln, w) for ln in lines)


class MindAnalyzerCLI:
    """Interactive read-only Mind, Stats & Learning TUI."""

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
        self.tab_index = 0
        self.scroll_offset = 0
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
        if key in ("1", "2", "3", "4", "5"):
            self.tab_index = int(key) - 1
            self.scroll_offset = 0
            return True
        if key in ("[", "]"):
            self.tab_index = (self.tab_index + (-1 if key == "[" else 1)) % len(MIND_TABS)
            return True
        if key in ("up", "k"):
            self.scroll_offset += 1
            return True
        if key in ("down", "j"):
            self.scroll_offset = max(0, self.scroll_offset - 1)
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
        series = self.client.read_telemetry_series(self.selected_run_id, limit=32)
        return render_mind_analyzer(
            mind=mind,
            series=series,
            runs=runs,
            tab_index=self.tab_index,
            scroll_offset=self.scroll_offset,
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
        prog="brain-mind",
        description="Read-only Mind, Stats & Learning Analyzer CLI for live Virtual Learning Rooms",
    )
    parser.add_argument("--run-id", help="Attach to specific room run ID (defaults to latest active run)")
    parser.add_argument("--runs-dir", help="Override SimCore runs directory")
    parser.add_argument("--guardian-dir", help="Override Guardian directory")
    parser.add_argument("--tab", type=int, choices=[1, 2, 3, 4, 5], default=1, help="Initial analyzer tab (1..5)")
    parser.add_argument("--once", action="store_true", help="Render a single snapshot frame and exit")
    parser.add_argument("--json", action="store_true", help="Output raw JSON mind telemetry and exit")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color codes")
    args = parser.parse_args(argv)

    app = MindAnalyzerCLI(
        run_id=args.run_id,
        runs_root=args.runs_dir,
        guardian_dir=args.guardian_dir,
        no_color=args.no_color,
    )
    app.tab_index = args.tab - 1
    if args.json:
        payload = app.client.read_mind_telemetry(app.selected_run_id)
        print(json.dumps(payload or {"status": "empty"}, indent=2, allow_nan=False))
        return 0
    return app.run(once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())

"""Simulation Operator Terminal Dashboard (`terminal --view simulation`).

Pure read-only TUI consumer of authoritative MicroWorld snapshots, append-only
event traces, SharedKnowledgeCoordinator state, and GuardianSupervisor status.
Never opens a Brain database, never instantiates a second MicroWorld, and routes
stop / emergency-stop commands through the same OS-authenticated Guardian transport
as the host CLI.
"""
from __future__ import annotations

import os
import shutil
import sys
import time

from backend.embodiment.terminal_body import ansi_pad, ansi_trim, visible_len
from backend.guardian.supervisor import GuardianSupervisor, get_default_guardian
from backend.simcore.scheduler import RoomInspectionClient
from backend.simcore.workspace import sanitize_guest_text

SIM_PANELS: tuple[tuple[str, str], ...] = (
    ("clock", "Virtual Clock"),
    ("learning", "Learning Engine"),
    ("codelab", "Code Laboratory"),
    ("solving", "Problem Solving"),
    ("memory", "Memory System"),
    ("evaluation", "Evaluation Engine"),
    ("workstation", "Desk & Workstation PC"),
)

LOG_FILTERS: tuple[str, ...] = ("ALL", "CPE", "DIFF", "TESTS", "EVAL", "MEMORY", "GUARDIAN", "CLOCK")

# Palette: near-black/charcoal cards, white headings, soft gray text, purple accents, green healthy, red blocked/e-stop
C_RESET = "\x1b[0m"
C_BG_NEAR_BLACK = "48;5;233"
C_BG_CHARCOAL = "48;5;235"
C_WHITE_BOLD = "1;97"
C_SOFT_GRAY = "38;5;247"
C_DIM_GRAY = "38;5;242"
C_PURPLE = "38;5;141"
C_PURPLE_BOLD = "1;38;5;141"
C_GREEN = "1;38;5;83"
C_RED = "1;38;5;203"
C_RED_BANNER = "1;97;48;5;52"
C_AMBER = "1;38;5;221"


def _paint(text: str, code: str, color: bool) -> str:
    return f"\x1b[{code}m{text}{C_RESET}" if color else text


def _fmt_vtime(seconds: float) -> str:
    days = seconds / 86400.0
    if days >= 1.0:
        return f"{days:.2f}d ({int(seconds)}s)"
    hrs = seconds / 3600.0
    return f"{hrs:.1f}h ({int(seconds)}s)"


def _grade_badge(eval_state: str, verified: bool, color: bool) -> str:
    st = str(eval_state or "ungraded").lower()
    if verified and st == "passed":
        return _paint("[VERIFIED:PASSED]", C_GREEN, color)
    if st == "failed":
        return _paint("[GRADE:FAILED]", C_RED, color)
    if st in ("error", "unavailable"):
        return _paint(f"[GRADE:{st.upper()}]", C_RED, color)
    return _paint("[GRADE:UNGRADED]", C_SOFT_GRAY, color)


def _exec_badge(exec_state: str, color: bool) -> str:
    st = str(exec_state or "queued").lower()
    if st == "finished":
        return _paint("[EXEC:FINISHED]", C_GREEN, color)
    if st in ("blocked", "error", "timed_out", "cancelled"):
        return _paint(f"[EXEC:{st.upper()}]", C_RED, color)
    return _paint(f"[EXEC:{st.upper()}]", C_PURPLE, color)


def _freshness_label(snap: dict | None, g_status: dict | None) -> tuple[str, str]:
    if g_status is None:
        return "DISCONNECTED (guardian unavailable)", C_RED
    if snap is None:
        return "EMPTY (0s · read-only idle)", C_SOFT_GRAY
    age = float(snap.get("data_age_s", 0.0))
    life = str(snap.get("lifecycle_state", "unknown")).lower()
    if life in ("running", "ready") and age > 15.0:
        return f"STALE ({age:.1f}s)", C_AMBER
    if life in ("completed", "failed", "stopped", "blocked", "archived"):
        return f"SEALED/{life.upper()} (age {age:.1f}s)", C_SOFT_GRAY
    return f"LIVE (age {age:.1f}s)", C_GREEN


def _card_box(title: str, body_lines: list[str], width: int, *, border_code: str = C_DIM_GRAY, color: bool = False) -> list[str]:
    w = max(16, int(width))
    inner = w - 4
    tl, tr, bl, br, hz, vt = ("╭", "╮", "╰", "╯", "─", "│") if color else ("+", "+", "+", "+", "-", "|")
    head_txt = f" {title} "
    dash_rem = max(0, w - 2 - len(head_txt))
    top = _paint(tl + hz, border_code, color) + _paint(head_txt[: w - 3], C_WHITE_BOLD, color) + _paint(hz * max(0, dash_rem - 1) + tr, border_code, color)
    rows = [ansi_trim(top, w)]
    for raw in body_lines:
        cell = ansi_pad(ansi_trim(raw, inner), inner)
        if color:
            cell = f"\x1b[{C_BG_CHARCOAL}m{cell}{C_RESET}"
        rows.append(_paint(vt + " ", border_code, color) + cell + _paint(" " + vt, border_code, color))
    bot = _paint(bl + (hz * (w - 2)) + br, border_code, color)
    rows.append(bot)
    return rows


def _dashed_containment_box(snap: dict | None, g_status: dict, width: int, *, compact: bool = False, color: bool = False) -> list[str]:
    """Render the dashed purple containment boundary around the MicroWorld components."""
    w = max(36, int(width))
    inner = w - 4
    dash_top_char = "┄" if color else "-"
    side_char = "┆" if color else ":"
    tl, tr, bl, br = ("╭", "╮", "╰", "╯") if color else ("+", "+", "+", "+")

    b_title = " CONTAINMENT BOUNDARY (VAMPSHELL KERNEL · NO NETWORK · NO HOST FS) "
    if w < len(b_title) + 6:
        b_title = " CONTAINMENT BOUNDARY (VAMPSHELL ISOLATED) "
    rem = max(0, w - 2 - len(b_title))
    left_d = rem // 2
    right_d = rem - left_d
    top = _paint(tl + (dash_top_char * left_d) + b_title + (dash_top_char * right_d) + tr, C_PURPLE_BOLD, color)

    doc_gw = g_status.get("doc_gateway", {})
    sess_web = bool(snap and snap.get("internet_read_enabled"))
    gw_mode = "ADMIN-ENABLED" if doc_gw.get("enabled") else ("READ-ONLY LIVE" if sess_web else "DISABLED (OFFLINE)")
    gw_snaps = doc_gw.get("snapshots", [])
    gw_age = f"{gw_snaps[0]['cache_age_s']:.0f}s src={gw_snaps[0]['resource_id'][:18]}" if gw_snaps else "none"

    if snap is None:
        lib_rev = "ref-lib-v1.0"
        lib_docs = "4 pinned"
        core_goal = "Idle (no active lesson started)"
        core_phase = "standby"
        core_act = "none"
        core_stop = "awaiting operator"
        mem_summary = "obs=0 cand=0 ver=0 quar=0"
        lab_summary = "no scratch workspace mounted"
    else:
        lib = snap.get("library", {})
        lib_rev = lib.get("revision", "ref-lib-v1.0")
        lib_docs = f"{lib.get('docs_available', 0)} avail ({len(lib.get('docs_read', []))} read)"
        core_goal = sanitize_guest_text(snap.get("current_goal", "?"), max_chars=64)
        core_phase = f"{snap.get('stage', '?')} / clk:{snap.get('clock', {}).get('phase', '?')}"
        core_act = sanitize_guest_text(snap.get("last_action", "none"), max_chars=44)
        core_stop = sanitize_guest_text(
            snap.get("stop_reason") or ("continuous (--forever)" if snap.get("forever_mode") else "active"),
            max_chars=30,
        )
        ws_info = snap.get("workstation") or {}
        ws_app = str(ws_info.get("active_app", "vscode")).upper()
        ws_posture = sanitize_guest_text(ws_info.get("posture", "seated @ Desk & PC"), max_chars=24)
        ws_vsc_tab = sanitize_guest_text((ws_info.get("vscode") or {}).get("active_tab", "-"), max_chars=18)
        core_stop = f"{core_stop} | {ws_posture} [{ws_app}:{ws_vsc_tab}]"
        m = snap.get("memory", {})
        api_cnt = int(m.get("learned_api_facts_count", 0))
        api_tail = f" api={api_cnt}" if api_cnt > 0 else ""
        mem_summary = (
            f"obs={m.get('observations_count', 0)} cand={m.get('candidate_memories_count', 0)} "
            f"ver={m.get('verified_lessons_count', 0)}{api_tail} quar={m.get('quarantined_count', 0)}"
        )
        lab = snap.get("code_lab", {})
        pub = lab.get("last_public_tests") or {}
        pub_txt = f"{pub.get('passed_count', 0)}/{pub.get('total_count', 0)}" if pub else "not-run"
        fcnt = int(lab.get("files_count", len(lab.get("files", {})) or 1))
        file_tag = f"{lab.get('active_file', '-')}@v{lab.get('active_version', 0)}" + (f" (+{fcnt - 1}f)" if fcnt > 1 else "")
        lab_summary = f"{file_tag} pub={pub_txt} edits={lab.get('edits_count', 0)}"

    if compact:
        interior = [
            _paint("Knowledge Library: ", C_WHITE_BOLD, color) + _paint(f"{lib_rev} ({lib_docs})", C_SOFT_GRAY, color)
            + " | " + _paint("Internet Gateway: ", C_WHITE_BOLD, color) + _paint(f"{gw_mode} cached={doc_gw.get('cached_snapshots', 0)}", C_SOFT_GRAY, color),
            _paint("brain.link Core  : ", C_PURPLE_BOLD, color) + _paint(f"goal={core_goal} | phase={core_phase}", C_WHITE_BOLD, color),
            _paint("                 : ", C_PURPLE_BOLD, color) + _paint(f"last={core_act} | stop={core_stop}", C_SOFT_GRAY, color),
            _paint("Memory Storage   : ", C_WHITE_BOLD, color) + _paint(mem_summary, C_SOFT_GRAY, color)
            + " | " + _paint("Code Lab: ", C_WHITE_BOLD, color) + _paint(lab_summary, C_SOFT_GRAY, color),
        ]
    else:
        half = max(14, (inner - 3) // 2)
        right_w = max(14, inner - 3 - half)
        top_left = _card_box(
            "Knowledge Library",
            [f"Manifest: {lib_rev}", f"Docs: {lib_docs}"],
            half,
            border_code=C_PURPLE,
            color=color,
        )
        top_right = _card_box(
            "Internet Gateway",
            [f"Importer: {gw_mode}", f"Snapshots: {doc_gw.get('cached_snapshots', 0)} ({gw_age})"],
            right_w,
            border_code=C_PURPLE,
            color=color,
        )
        core_card = _card_box(
            "brain.link Core",
            [
                f"Goal : {core_goal}",
                f"Phase: {core_phase}  |  Last Action: {core_act}",
                f"Stop : {core_stop}",
            ],
            inner,
            border_code=C_PURPLE_BOLD,
            color=color,
        )
        bot_left = _card_box(
            "Memory Storage",
            [mem_summary, f"Shared v{snap.get('shared_knowledge', {}).get('attached_version', 0) if snap else 0}"],
            half,
            border_code=C_PURPLE,
            color=color,
        )
        bot_right = _card_box(
            "Code Laboratory",
            [
                lab_summary,
                f"SHA256: {(snap.get('code_lab', {}).get('active_sha256', '-')[:16] if snap else '-')}",
            ],
            right_w,
            border_code=C_PURPLE,
            color=color,
        )
        interior = []
        for l_row, r_row in zip(top_left, top_right):
            interior.append(ansi_pad(l_row, half) + "   " + ansi_pad(r_row, right_w))
        interior.extend(core_card)
        for l_row, r_row in zip(bot_left, bot_right):
            interior.append(ansi_pad(l_row, half) + "   " + ansi_pad(r_row, right_w))

    lines = [top]
    for line in interior:
        padded = ansi_pad(ansi_trim(line, inner), inner)
        if color:
            padded = f"\x1b[{C_BG_NEAR_BLACK}m{padded}{C_RESET}"
        lines.append(_paint(side_char + " ", C_PURPLE_BOLD, color) + padded + _paint(" " + side_char, C_PURPLE_BOLD, color))
    bot = _paint(bl + (dash_top_char * (w - 2)) + br, C_PURPLE_BOLD, color)
    lines.append(bot)
    return lines


def _render_simcore_detail_panel(snap: dict | None, panel_idx: int, width: int, max_rows: int, *, color: bool = False) -> list[str]:
    pkey, ptitle = SIM_PANELS[panel_idx % len(SIM_PANELS)]
    tabs = " ".join(
        _paint(f"[{i+1}:{name.split()[0]}]", C_PURPLE_BOLD if i == panel_idx else C_DIM_GRAY, color)
        for i, (_, name) in enumerate(SIM_PANELS)
    )
    body: list[str] = [tabs]

    if snap is None:
        body.append(_paint(f"{ptitle}: EMPTY — start a room or pass --run-id to inspect.", C_SOFT_GRAY, color))
        while len(body) < max(2, max_rows - 2):
            body.append("")
        return _card_box(f"SimCore Detail — {ptitle}", body[: max(2, max_rows - 2)], width, border_code=C_PURPLE, color=color)

    clk = snap.get("clock", {})
    pt = clk.get("phase_timings_ms", {})
    bud = snap.get("budgets", {})
    lab = snap.get("code_lab", {})
    mem = snap.get("memory", {})
    ev = snap.get("evaluation", {})
    cpe = snap.get("cpe_summary", {})

    if pkey == "clock":
        horizon_lbl = "forever" if (snap.get("forever_mode") or clk.get("forever")) else f"{clk.get('virtual_days_preset', 1)}d"
        body.extend([
            f"Virtual: {_fmt_vtime(clk.get('virtual_time_s', 0))} / {horizon_lbl}  |  Wall: {clk.get('real_wall_ms', 0):.1f} ms",
            f"Phase  : {clk.get('phase', '?')}  |  Paused: {clk.get('paused', False)}  |  Speedup: {clk.get('effective_virtual_speedup_x', 0):.0f}x",
            f"Steps  : {clk.get('steps_advanced', 0)}  |  Idle Skips: {clk.get('idle_skips', 0)} ({clk.get('idle_skipped_virtual_s', 0):.0f}s)",
            f"CPE+Clk: {pt.get('cpe_ms', 0) + pt.get('clock_overhead_ms', 0):.1f}ms  |  Setup: {pt.get('setup_ms', 0):.1f}ms  |  Consol: {pt.get('consolidation_ms', 0):.1f}ms",
            f"Sandbox: compile={pt.get('compile_ms', 0):.1f}ms  pub_test={pt.get('public_test_ms', 0):.1f}ms  eval={pt.get('hidden_eval_ms', 0):.1f}ms",
        ])
    elif pkey == "learning":
        body.extend([
            f"Author : {cpe.get('author_provenance', 'none')}  |  Last Op: {cpe.get('last_operator') or 'none'}",
            f"CPE    : tick={cpe.get('tick', 0)} cycles={cpe.get('total_cycles', 0)} learn_events={cpe.get('learning_events', 0)}",
            f"Skills : {cpe.get('acquired_skills', 0)} acquired  |  Learning Enabled: {mem.get('learning_enabled', False)}",
            f"Failed : {', '.join(cpe.get('failed_operators', [])) or 'none'}",
            "Weights: " + " ".join(f"{k[:6]}={v:.2f}" for k, v in list(cpe.get("strategy_weights", {}).items())[:4]),
        ])
    elif pkey == "codelab":
        pub = lab.get("last_public_tests") or {}
        last_ed = lab.get("last_edit") or {}
        diff_lines = [ln for ln in (last_ed.get("diff") or "").splitlines() if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))]
        body.extend([
            f"File   : {lab.get('active_file', '-')} @ v{lab.get('active_version', 0)} ({lab.get('active_bytes', 0)}B / 16384B)",
            f"SHA256 : {lab.get('active_sha256', '-')[:32]}",
            f"Public : {pub.get('passed_count', 0)}/{pub.get('total_count', 0)} passed (exec={pub.get('execution_state', 'unrun')})",
            f"Edits  : {lab.get('edits_count', 0)}  |  Last: {last_ed.get('strategy', 'none')} ({last_ed.get('author', '-')})",
            "Diff   : " + (sanitize_guest_text(diff_lines[0], max_chars=60) if diff_lines else "no edits yet"),
        ])
    elif pkey == "solving":
        pub_diags = ((lab.get("last_public_tests") or {}).get("diagnostics") or [])
        body.extend([
            f"Lesson : {snap.get('lesson', {}).get('lesson_id')} ({snap.get('lesson', {}).get('form')}) [{snap.get('lesson', {}).get('split')}]",
            f"Stage  : {snap.get('stage')}  |  Lifecycle: {snap.get('lifecycle_state')}  |  Stop: {snap.get('stop_reason') or 'none'}",
            f"Budget : attempts {bud.get('attempts_used', 0)}/{bud.get('max_attempts', 0)}  |  pub_runs={bud.get('public_test_runs', 0)}  |  peak_mem={bud.get('peak_memory_bytes', 0)//1024}KB",
            f"Running: {snap.get('running_attempt_id') or 'none (safe boundary)'}",
            "Failure: " + (sanitize_guest_text(pub_diags[0], max_chars=62) if pub_diags else "none observed"),
        ])
    elif pkey == "memory":
        v_list = mem.get("verified_lessons", [])
        top_v = v_list[0] if v_list else None
        ev_id = top_v["supporting_verdicts"][0]["verdict_id"] if (top_v and top_v.get("supporting_verdicts")) else "none"
        body.extend([
            f"Counts : obs={mem.get('observations_count', 0)}  cand={mem.get('candidate_memories_count', 0)}  verified={mem.get('verified_lessons_count', 0)}  quar={mem.get('quarantined_count', 0)}",
            f"Lesson1: {top_v['concept_id'] if top_v else 'none'} (unc={top_v['uncertainty']:.2f})" if top_v else "Lesson1: no verified lessons promoted yet",
            f"Verdict: {ev_id}  |  Langs: {','.join(top_v['verified_languages']) if top_v else '-'}",
            f"Runtime: {snap.get('runtime_version', '?')}  |  EvalRev: eval-v1.0",
            f"Shared : attached snapshot v{snap.get('shared_knowledge', {}).get('attached_version', 0)}",
        ])
    elif pkey == "evaluation":
        v_meta = ev.get("verdict") or {}
        body.extend([
            f"States : {_exec_badge(snap.get('execution_state', 'queued'), color)}  {_grade_badge(snap.get('evaluation_state', 'ungraded'), bool(snap.get('verified')), color)}",
            f"Hidden : {v_meta.get('passed_cases', 0)}/{v_meta.get('total_cases', 0)} cases  |  Reward: {v_meta.get('correctness_reward', 0.0):+.2f}",
            f"Oracle : submissions {ev.get('submissions_used', 0)}/{ev.get('max_submissions', 2)} (gated={ev.get('oracle_gated', False)})",
            f"Verdict: {v_meta.get('verdict_id', 'none')} ({v_meta.get('evaluator_version', 'eval-v1.0')})",
            "Summary: " + sanitize_guest_text(ev.get("bounded_feedback", "awaiting candidate submission"), max_chars=62),
        ])
    else:  # workstation ("Desk & Workstation PC")
        ws = snap.get("workstation") or {}
        rmap = ws.get("ascii_map") or ["#########", "#B..DP.K#", "#...@...#", "#R.....Z#", "#########"]
        vsc = ws.get("vscode") or {}
        brw = ws.get("browser") or {}
        trm = ws.get("terminal") or {}
        short_u = sanitize_guest_text(str(brw.get("current_url", "about:blank")).replace("https://", ""), max_chars=36)
        mods_s = ",".join((brw.get("discovered_modules") or [])[:3]) or "none"
        right_info = [
            f"{ws.get('posture', 'seated @ Desk & PC')} | App:{str(ws.get('active_app', 'vscode')).upper()} | Fatg:{ws.get('fatigue', 0.0):.2f}",
            f"VSCode: {vsc.get('active_tab', '-')} ({vsc.get('cursor', 'Ln 1')}) | Prob:{vsc.get('error_count', 0)}E/{vsc.get('warning_count', 0)}W",
            f"Browzr: {short_u} (mods:{mods_s})",
            f"Termnl: {sanitize_guest_text(trm.get('last_command', 'idle'), max_chars=30)} -> {sanitize_guest_text(trm.get('last_output', 'ready'), max_chars=18)}",
            f"Human : Sleeps={ws.get('sleep_cycles', 0)} Meals={ws.get('meals_eaten', 0)} Water={ws.get('water_drinks', 0)} Restrm={ws.get('restroom_visits', 0)} Care={ws.get('self_care_sessions', 0)}",
        ]
        for idx_r in range(5):
            m_row = rmap[idx_r] if idx_r < len(rmap) else "         "
            r_txt = right_info[idx_r] if idx_r < len(right_info) else ""
            body.append(f"{m_row}  {r_txt}")

    target_inner_rows = max(2, max_rows - 2)
    while len(body) < target_inner_rows:
        body.append("")
    return _card_box(f"SimCore — {ptitle}", body[:target_inner_rows], width, border_code=C_PURPLE, color=color)


def _render_parallel_card(runs: list[dict], shared_know: dict, selected_run_id: str | None, width: int, max_rows: int, *, color: bool = False) -> list[str]:
    v_num = shared_know.get("version", 0)
    prom_cnt = len(shared_know.get("promotion_log", []))
    rej_cnt = len(shared_know.get("rejected_proposals", []))
    lines = [
        _paint(f"Shared Knowledge v{v_num}", C_PURPLE_BOLD, color)
        + _paint(f" | promoted={prom_cnt} pending=0 rejected={rej_cnt}", C_SOFT_GRAY, color)
    ]
    if not runs:
        lines.append(_paint("No configured rooms yet (default: 1 offline Python room; supports World A/Py, B/Rust, C/JS).", C_SOFT_GRAY, color))
    else:
        lang_short = {"python": "py", "rust": "rust", "javascript": "js"}
        for r in runs[: max(1, max_rows - 3)]:
            marker = ">" if r["run_id"] == selected_run_id else " "
            grade = "PASS" if r.get("verified") else str(r.get("evaluation_state", "ungraded")).upper()
            g_col = C_GREEN if r.get("verified") else (C_RED if grade in ("FAILED", "ERROR") else C_SOFT_GRAY)
            raw_lang = str(r.get("language", "python")).lower()
            l_tag = lang_short.get(raw_lang, raw_lang[:4])
            v_s = float(r.get("virtual_time_s", 0.0))
            v_tag = f"{v_s / 86400.0:.1f}d" if v_s >= 86400.0 else f"{v_s / 3600.0:.1f}h"
            w_tag = f"{float(r.get('wall_ms', 0.0)) / 1000.0:.1f}s"
            st_pair = f"{str(r.get('stage', '?'))[:8]}/{str(r.get('lifecycle_state', '?'))[:5]}"
            t_runs = int(r.get("public_test_runs", 0)) + int(r.get("hidden_submissions", 0))
            row = (
                f"{marker}{r.get('world_label', 'World A'):7} {l_tag:4} "
                f"{st_pair:14} {v_tag}/{w_tag:4} "
                f"t={t_runs:<2} Q:{r.get('queue_position', 0)} "
                + _paint(grade, g_col, color)
            )
            lines.append(row)
    while len(lines) < max(2, max_rows - 2):
        lines.append("")
    return _card_box("Parallel Rooms (World A/Python · World B/Rust · World C/JS)", lines[: max(2, max_rows - 2)], width, border_code=C_DIM_GRAY, color=color)


def _render_inspection_card(
    events: list[dict],
    snap: dict | None,
    *,
    log_filter: str,
    scroll_offset: int,
    inspect_source: bool,
    width: int,
    max_rows: int,
    color: bool = False,
) -> list[str]:
    inner_rows = max(2, max_rows - 2)
    if inspect_source and snap is not None:
        lab = snap.get("code_lab", {})
        last_ed = lab.get("last_edit") or {}
        header = (
            f"SOURCE & PROVENANCE | file={lab.get('active_file')}@v{lab.get('active_version')} "
            f"sha256={lab.get('active_sha256', '')[:16]} author={snap.get('cpe_summary', {}).get('author_provenance')}"
        )
        src_lines = [header]
        all_files_meta = lab.get("files") or {}
        if len(all_files_meta) > 1:
            manifest_str = "FILES (" + str(len(all_files_meta)) + "): " + ", ".join(
                f"{fp}@v{fm.get('version', 1)}" for fp, fm in all_files_meta.items()
            )
            src_lines.append(manifest_str)
        if last_ed.get("diff"):
            src_lines.append("--- Latest Authored Unified Diff ---")
            diff_preview = sanitize_guest_text(last_ed["diff"], max_chars=2000).splitlines()
            src_lines.extend(diff_preview[:8])
            if len(diff_preview) > 8:
                src_lines.append(f"... ({len(diff_preview) - 8} more diff lines)")
        src_lines.append("--- Active Workspace Source ---")
        all_srcs = lab.get("all_sources") or {}
        if len(all_srcs) > 1:
            for fp, fcontent in all_srcs.items():
                fmeta = (lab.get("files") or {}).get(fp, {})
                src_lines.append(f"=== {fp} @ v{fmeta.get('version', 1)} ({fmeta.get('byte_length', 0)}B) ===")
                src_lines.extend(sanitize_guest_text(fcontent, max_chars=4096).splitlines())
        else:
            src_lines.extend(sanitize_guest_text(lab.get("active_source", ""), max_chars=2000).splitlines())
        start = max(0, min(scroll_offset, max(0, len(src_lines) - inner_rows)))
        sliced = src_lines[start : start + inner_rows]
        while len(sliced) < inner_rows:
            sliced.append("")
        return _card_box("Inspection — Source, Diff & Provenance [i: timeline]", sliced, width, border_code=C_DIM_GRAY, color=color)

    filtered = [
        ev for ev in events
        if log_filter == "ALL" or str(ev.get("category", "")).upper() == log_filter
    ]
    head = f"Filter [{log_filter}] ({len(filtered)}/{len(events)} events) | scroll={scroll_offset} | [i] inspect source/diff"
    rows = [_paint(head, C_SOFT_GRAY, color)]
    avail = max(1, inner_rows - 1)
    if not filtered:
        rows.append(_paint("No timeline events matching current filter.", C_DIM_GRAY, color))
    else:
        max_off = max(0, len(filtered) - avail)
        off = max(0, min(scroll_offset, max_off))
        window = filtered[max(0, len(filtered) - avail - off) : len(filtered) - off]
        cat_colors = {
            "CPE": C_PURPLE,
            "DIFF": C_PURPLE_BOLD,
            "TESTS": C_AMBER,
            "EVAL": C_GREEN,
            "MEMORY": C_GREEN,
            "GUARDIAN": C_RED,
            "CLOCK": C_SOFT_GRAY,
        }
        for ev in window:
            cat = str(ev.get("category", "INFO")).upper()
            c_code = cat_colors.get(cat, C_SOFT_GRAY)
            summary = sanitize_guest_text(ev.get("summary", ""), max_chars=160)
            rows.append(
                _paint(f"#{ev.get('seq', 0):03d} [{cat:8}] ", c_code, color) + summary
            )
    while len(rows) < inner_rows:
        rows.append("")
    return _card_box("Inspection Timeline", rows[:inner_rows], width, border_code=C_DIM_GRAY, color=color)


def render_simulation_dashboard(
    *,
    snap: dict | None,
    events: list[dict],
    runs: list[dict],
    shared_know: dict,
    g_status: dict | None,
    panel_index: int = 0,
    log_filter: str = "ALL",
    scroll_offset: int = 0,
    inspect_source: bool = False,
    show_help: bool = False,
    operator_banner: str = "",
    width: int = 120,
    height: int = 36,
    color: bool = False,
) -> str:
    """Render the complete Simulation command center at wide or narrow (`80x24`) sizes."""
    w = max(60, int(width) - 1)
    h = max(20, int(height) - 1)
    g = g_status or {
        "policy_revision": "unavailable",
        "isolation_health": "unavailable",
        "isolation_ok": False,
        "emergency_stop": False,
        "heartbeat_age_s": None,
        "doc_gateway": {"enabled": False, "cached_snapshots": 0, "snapshots": []},
    }

    run_id = snap["run_id"] if snap else "none"
    world_lbl = snap.get("world_label", "-") if snap else "-"
    seed_val = snap.get("seed", "-") if snap else "-"
    lang_val = snap.get("language", "python") if snap else "python"
    life_raw = str(snap.get("lifecycle_state", "idle-readonly")).upper() if snap else "IDLE-READONLY"
    life_val = f"{life_raw}:FOREVER" if (snap and snap.get("forever_mode") and life_raw == "RUNNING") else life_raw
    hb_str = f"{g['heartbeat_age_s']:.1f}s [OK]" if g.get("heartbeat_age_s") is not None else "N/A [UNAVAILABLE]"
    iso_ok = bool(g.get("isolation_ok"))
    iso_str = _paint(f"[OK:{g.get('isolation_health', 'healthy').upper()}]", C_GREEN, color) if iso_ok else _paint(f"[BLOCKED:{g.get('isolation_health', 'blocked').upper()}]", C_RED, color)
    gw = g.get("doc_gateway", {})
    sess_web_hdr = bool(snap and snap.get("internet_read_enabled"))
    gw_tag = "ADMIN-ON" if gw.get("enabled") else ("READ-ONLY" if sess_web_hdr else "OFFLINE")
    gw_str = f"{gw_tag}({gw.get('cached_snapshots', 0)} snap)"
    fresh_txt, fresh_col = _freshness_label(snap, g_status)

    # 1. Header & Persistent Operator Guardian Strip (outside containment boundary)
    header_1 = (
        _paint("brain.link — Virtual Learning Room", C_WHITE_BOLD, color)
        + _paint(f"  |  Run: {run_id} ({world_lbl})  seed={seed_val}  lang={lang_val}  state={life_val}", C_SOFT_GRAY, color)
    )
    header_2 = (
        f"Guardian HB: {hb_str} | Policy: {g.get('policy_revision', '?')} | Isolation: {iso_str} | GW: {gw_str} | "
        + _paint(fresh_txt, fresh_col, color)
    )
    if g.get("emergency_stop"):
        estop_strip = _paint(
            f" OPERATOR EMERGENCY STRIP | [!] EMERGENCY STOP LATCHED ({g.get('emergency_stop_reason') or 'active'}) — run 'guardian rearm' [BLOCKED] ",
            C_RED_BANNER,
            color,
        )
    else:
        ack_tail = f"  |  {sanitize_guest_text(operator_banner, max_chars=52)}" if operator_banner else ""
        estop_strip = (
            _paint("OPERATOR STRIP | ", C_WHITE_BOLD, color)
            + _paint("[!] EMERGENCY-STOP: ARMED (READY)", C_GREEN, color)
            + _paint("  [x] Stop-Room  [p] Pause/Resume  [SPC] Step", C_SOFT_GRAY, color)
            + _paint(ack_tail, C_AMBER, color)
        )

    footer_str = (
        "Keys: w/Tab room | 1-7 panel | f filter | Up/Dn scroll | i source | p pause | SPC step | x stop | ! E-STOP | ? help | q close"
        if w >= 120
        else "w/Tab rm | 1-7 pnl | f flt | Up/Dn | i src | p pse | SPC stp | x stop | ! E-STOP | ? | q"
        if w >= 88
        else "w/Tab 1-7 f Up/Dn i p SPC x ! E-STOP ? q"
    )
    footer = _paint(ansi_trim(footer_str, w), C_WHITE_BOLD, color)

    if show_help:
        help_lines = [
            ansi_trim(header_1, w),
            ansi_trim(estop_strip, w),
            _paint("SIMULATION COMMAND CENTER — OPERATOR KEY BINDINGS", C_PURPLE_BOLD, color),
            "  w / Tab       Cycle attached room run (World A / World B / World C)",
            "  1 .. 6        Select SimCore panel (Clock, Learning, CodeLab, Solving, Memory, Evaluation)",
            "  [ / ]         Previous / next SimCore panel",
            "  f             Cycle timeline filter (ALL, CPE, DIFF, TESTS, EVAL, MEMORY, GUARDIAN, CLOCK)",
            "  Up / Down     Scroll timeline or source/diff inspector",
            "  i             Toggle active source, unified diff, and provenance inspector",
            "  p             Pause / resume admitting room actions (identifies running attempt)",
            "  Space / .     Step 1 room action while paused",
            "  x             Stop selected room via Guardian (quarantines in-flight job)",
            "  ! / F12       TRIGGER GUARDIAN EMERGENCY STOP ALL (latches across restarts until 'guardian rearm')",
            "  ? / Esc       Toggle this help screen",
            "  q             Close read-only viewer (leaves active background run under Guardian supervision)",
        ]
        while len(help_lines) < h - 1:
            help_lines.append("")
        help_lines = help_lines[: h - 1] + [footer]
        return "\n".join(ansi_trim(ln, w) for ln in help_lines)

    # Compact stacked layout for 80x24 or narrow/short terminals!
    if w < 106 or h < 30:
        lines = [
            ansi_trim(header_1, w),
            ansi_trim(header_2, w),
            ansi_trim(estop_strip, w),
        ]
        containment = _dashed_containment_box(snap, g, w, compact=True, color=color)
        lines.extend(containment)

        rem_rows = max(6, h - len(lines) - 1)
        detail_h = max(4, min(7, rem_rows // 2))
        detail_card = _render_simcore_detail_panel(snap, panel_index, w, detail_h, color=color)
        lines.extend(detail_card)

        rem_after = max(3, h - len(lines) - 1)
        # Include 1-line compact parallel summary + remaining timeline rows
        v_num = shared_know.get("version", 0)
        par_summary = f"PARALLEL ({len(runs)} runs) | SharedKnowledge v{v_num} | " + (
            ", ".join(f"{r.get('world_label')}:{r.get('language')[:2]}={('PASS' if r.get('verified') else r.get('lifecycle_state'))}" for r in runs[:3])
            if runs else "World A/Python default"
        )
        lines.append(_paint(ansi_trim(par_summary, w), C_PURPLE, color))
        rem_tl = max(3, h - len(lines) - 1)
        tl_card = _render_inspection_card(
            events,
            snap,
            log_filter=log_filter,
            scroll_offset=scroll_offset,
            inspect_source=inspect_source,
            width=w,
            max_rows=rem_tl,
            color=color,
        )
        lines.extend(tl_card)
        lines = lines[: h - 1]
        while len(lines) < h - 1:
            lines.append("")
        lines.append(footer)
        return "\n".join(ansi_trim(ln, w) for ln in lines)

    # Wide multi-column operator layout (`width >= 106` and `height >= 30`)
    lines = [
        ansi_trim(header_1, w),
        ansi_trim(header_2, w),
        ansi_trim(estop_strip, w),
    ]
    left_w = max(54, int(w * 0.54))
    right_w = max(44, w - left_w - 2)

    containment_box = _dashed_containment_box(snap, g, left_w, compact=False, color=color)
    top_h = len(containment_box)
    detail_box = _render_simcore_detail_panel(snap, panel_index, right_w, top_h, color=color)

    for idx in range(top_h):
        l_line = containment_box[idx] if idx < len(containment_box) else ""
        r_line = detail_box[idx] if idx < len(detail_box) else ""
        lines.append(ansi_pad(l_line, left_w) + "  " + ansi_pad(r_line, right_w))

    bottom_avail = max(6, h - len(lines) - 1)
    par_w = max(54, int(w * 0.48))
    insp_w = max(48, w - par_w - 2)
    par_box = _render_parallel_card(runs, shared_know, snap["run_id"] if snap else None, par_w, bottom_avail, color=color)
    insp_box = _render_inspection_card(
        events,
        snap,
        log_filter=log_filter,
        scroll_offset=scroll_offset,
        inspect_source=inspect_source,
        width=insp_w,
        max_rows=bottom_avail,
        color=color,
    )
    for idx in range(bottom_avail):
        p_line = par_box[idx] if idx < len(par_box) else ""
        i_line = insp_box[idx] if idx < len(insp_box) else ""
        lines.append(ansi_pad(p_line, par_w) + "  " + ansi_pad(i_line, insp_w))

    lines = lines[: h - 1]
    while len(lines) < h - 1:
        lines.append("")
    lines.append(footer)
    return "\n".join(ansi_trim(ln, w) for ln in lines)


class SimulationTerminalViewer:
    """Interactive read-only operator terminal viewer for `terminal --view simulation`."""

    def __init__(
        self,
        *,
        run_id: str | None = None,
        runs_root: str | None = None,
        guardian: GuardianSupervisor | None = None,
        output=sys.stdout,
        no_color: bool = False,
    ) -> None:
        from backend.terminal import enable_ansi

        self.guardian = guardian or get_default_guardian()
        self.client = RoomInspectionClient(runs_root=runs_root, guardian=self.guardian)
        self.output = output
        self.selected_run_id: str | None = run_id
        self.quit_requested: bool = False
        self.panel_index: int = 0
        self.filter_index: int = 0
        self.scroll_offset: int = 0
        self.inspect_source: bool = False
        self.show_help: bool = False
        self.operator_banner: str = ""
        self.last_seen_seq: int = 0

        self.color = bool(not no_color and output.isatty() and enable_ansi())
        if self.color and hasattr(self.output, "reconfigure"):
            try:
                self.output.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

        if self.selected_run_id is None:
            runs = self.client.list_runs()
            if runs:
                self.selected_run_id = runs[0]["run_id"]
        if self.selected_run_id:
            self._restore_cursor(self.selected_run_id)

    def _restore_cursor(self, run_id: str) -> None:
        cur = self.client.load_viewer_cursor(run_id)
        self.scroll_offset = int(cur.get("scroll_offset", 0))
        self.last_seen_seq = int(cur.get("last_seen_seq", 0))
        self.panel_index = int(cur.get("panel_index", 0)) % len(SIM_PANELS)
        filt = str(cur.get("filter", "ALL")).upper()
        if filt in LOG_FILTERS:
            self.filter_index = LOG_FILTERS.index(filt)

    def _persist_cursor(self) -> None:
        if self.selected_run_id:
            self.client.save_viewer_cursor(
                self.selected_run_id,
                {
                    "scroll_offset": self.scroll_offset,
                    "last_seen_seq": self.last_seen_seq,
                    "panel_index": self.panel_index,
                    "filter": LOG_FILTERS[self.filter_index],
                },
            )

    def handle_key(self, key: str) -> bool:
        if key == "q":
            self._persist_cursor()
            self.quit_requested = True
            return False
        if key in ("?", "h"):
            self.show_help = not self.show_help
            return True
        if key == "escape":
            self.show_help = False
            self.inspect_source = False
            return True
        if key in ("1", "2", "3", "4", "5", "6", "7"):
            self.panel_index = int(key) - 1
            self._persist_cursor()
            return True
        if key in ("[", "]"):
            self.panel_index = (self.panel_index + (-1 if key == "[" else 1)) % len(SIM_PANELS)
            self._persist_cursor()
            return True
        if key == "f":
            self.filter_index = (self.filter_index + 1) % len(LOG_FILTERS)
            self.scroll_offset = 0
            self._persist_cursor()
            return True
        if key == "i":
            self.inspect_source = not self.inspect_source
            self.scroll_offset = 0
            return True
        if key in ("up", "k"):
            self.scroll_offset += 1
            self._persist_cursor()
            return True
        if key in ("down", "j"):
            self.scroll_offset = max(0, self.scroll_offset - 1)
            self._persist_cursor()
            return True
        if key in ("w", "\t", "tab"):
            runs = self.client.list_runs()
            if runs:
                self._persist_cursor()
                ids = [r["run_id"] for r in runs]
                cur_idx = ids.index(self.selected_run_id) if self.selected_run_id in ids else -1
                self.selected_run_id = ids[(cur_idx + 1) % len(ids)]
                self._restore_cursor(self.selected_run_id)
                self.operator_banner = f"Switched view to {self.selected_run_id}"
            return True
        if key == "p":
            if not self.selected_run_id:
                self.operator_banner = "FAILED: No run selected to pause/resume"
                return True
            snap = self.client.read_snapshot(self.selected_run_id)
            target_act = "resume" if (snap and snap.get("lifecycle_state") == "paused") else "pause"
            ack = self.client.send_room_command(self.selected_run_id, target_act, wait_ack_s=3.0)
            prefix = "ACK" if ack.get("ok") else "FAILED"
            self.operator_banner = f"{prefix}: {ack.get('message', target_act)}"
            return True
        if key in ("space", "."):
            if not self.selected_run_id:
                self.operator_banner = "FAILED: No run selected to step"
                return True
            ack = self.client.send_room_command(self.selected_run_id, "step", wait_ack_s=8.0)
            prefix = "ACK" if ack.get("ok") else "FAILED"
            self.operator_banner = f"{prefix}: {ack.get('message', 'step')}"
            return True
        if key == "x":
            if not self.selected_run_id:
                self.operator_banner = "FAILED: No run selected to stop"
                return True
            try:
                res = self.guardian.stop_room(self.selected_run_id, reason="simulation_dashboard_stop")
                self.operator_banner = f"ACK: Guardian stopped {res['run_id']} (quarantined={len(res['interrupted_jobs'])})"
            except Exception as exc:
                self.operator_banner = f"FAILED: Guardian stop rejected: {exc}"
            return True
        if key in ("!", "f12"):
            try:
                res = self.guardian.emergency_stop_all(reason="simulation_dashboard_emergency_stop")
                self.operator_banner = f"ACK: EMERGENCY STOP LATCHED (killed={len(res['killed_containers'])})"
            except Exception as exc:
                self.operator_banner = f"FAILED: Emergency stop error: {exc}"
            return True
        return True

    def render(self, *, width: int = 120, height: int = 36) -> str:
        try:
            if not getattr(self.guardian, "_heartbeat_frozen_for_test", False):
                self.guardian.heartbeat()
            g_status = self.guardian.status()
        except Exception:
            g_status = None
        runs = self.client.list_runs()
        if self.selected_run_id is None and runs:
            self.selected_run_id = runs[0]["run_id"]
            self._restore_cursor(self.selected_run_id)
        snap = self.client.read_snapshot(self.selected_run_id) if self.selected_run_id else None
        events = self.client.read_events(self.selected_run_id, limit=250) if self.selected_run_id else []
        if events:
            self.last_seen_seq = max(self.last_seen_seq, int(events[-1].get("seq", 0)))
        shared_know = self.client.read_shared_knowledge()
        return render_simulation_dashboard(
            snap=snap,
            events=events,
            runs=runs,
            shared_know=shared_know,
            g_status=g_status,
            panel_index=self.panel_index,
            log_filter=LOG_FILTERS[self.filter_index],
            scroll_offset=self.scroll_offset,
            inspect_source=self.inspect_source,
            show_help=self.show_help,
            operator_banner=self.operator_banner,
            width=width,
            height=height,
            color=self.color,
        )

    def _write_frame(self, text: str) -> None:
        rows = text.splitlines()
        payload = "\x1b[H" + "\x1b[K\n".join(rows) + "\x1b[K\x1b[J"
        self.output.write(payload)
        self.output.flush()

    def run(self, *, max_frames: int | None = None) -> None:
        from backend.terminal import read_key

        frames = 0
        last_draw = 0.0
        if self.color:
            self.output.write("\x1b[?1049h\x1b[?25l")
            self.output.flush()
        try:
            while not self.quit_requested:
                now = time.monotonic()
                key_pressed = False
                if max_frames is None and sys.stdin.isatty():
                    while True:
                        key = read_key()
                        if not key:
                            break
                        self.handle_key(key)
                        key_pressed = True
                        if self.quit_requested:
                            break
                if key_pressed or frames == 0 or (now - last_draw) >= 0.25:
                    size = shutil.get_terminal_size((120, 36))
                    rendered = self.render(width=size.columns, height=size.lines)
                    if self.color:
                        self._write_frame(rendered)
                    else:
                        self.output.write(rendered + "\n")
                        self.output.flush()
                    frames += 1
                    last_draw = now
                if max_frames is not None and frames >= max_frames:
                    break
                time.sleep(0.04)
        except KeyboardInterrupt:
            pass
        finally:
            self._persist_cursor()
            if self.color:
                self.output.write("\x1b[?25h\x1b[?1049l")
                self.output.flush()

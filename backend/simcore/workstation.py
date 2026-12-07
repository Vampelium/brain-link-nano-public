"""Embodied Study Room, Desk & Workstation PC (VS Code, Browser, Terminal).

Situates `brain.link` inside a physical 9x5 room inside the VampShell containment
boundary with:
- `B` (1,1): Offline Reference Bookshelf
- `D` (4,1) & `P` (5,1): Desk & Dual-Monitor Workstation PC
- `C` (4,2): Desk Chair (`brain.link` sits here to operate the PC)
- `Z` (7,3): Rest / Sleep Mat (for fatigue recovery & CPE memory consolidation)

The Workstation PC runs three confined developer applications (zero host escape,
zero Docker, zero raw guest sockets):
1. `VSCodeApp`: File Explorer, multi-tab buffers, cursor tracking, workspace grep,
   and real static Problems diagnostics (`ast.parse`, `symtable` undefined-symbol
   analysis, `NotImplementedError` stub detection, HTML/JS bracket checks).
2. `BrowserApp`: Address bar, tabs, search history, and general-purpose Python/JS
   signature & code-snippet extraction over Guardian's read-only HTTPS doc gateway.
3. `TerminalApp`: Integrated sandboxed terminal history backed by VampShell & `pydoc`.
"""
from __future__ import annotations

import ast
import builtins
import copy
import pydoc
import re
import symtable

from backend.simcore.workspace import RoomWorkspace, sanitize_guest_text

PYTHON_BUILTINS: frozenset[str] = frozenset(dir(builtins)) | {"__name__", "__file__", "__doc__", "annotations"}

SAFE_STDLIB_PYDOC_MODULES: frozenset[str] = frozenset({
    "json",
    "html",
    "re",
    "math",
    "collections",
    "itertools",
    "functools",
    "datetime",
    "urllib.parse",
    "wsgiref.simple_server",
    "wsgiref.util",
    "http",
    "io",
    "string",
    "statistics",
})

CALL_SIG_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_.]*)\s*\(([^()\n]{0,72})\)")
IMPORT_RE = re.compile(r"^(?:from\s+([a-zA-Z_][a-zA-Z0-9_.]*)\s+import\s+([a-zA-Z0-9_, *]+)|import\s+([a-zA-Z_][a-zA-Z0-9_.]*))", re.MULTILINE)


def lint_workspace_file(path: str, content: str) -> list[dict]:
    """Compute real VS Code 'Problems' diagnostics for `.py`, `.html`, `.css`, or `.js`."""
    problems: list[dict] = []
    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""

    if ext == "py":
        try:
            tree = ast.parse(content, filename=path)
        except SyntaxError as err:
            problems.append({
                "severity": "error",
                "line": int(err.lineno or 1),
                "col": int(err.offset or 1),
                "message": f"SyntaxError: {err.msg}",
            })
            return problems

        for node in ast.walk(tree):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                fn = node.exc.func
                if isinstance(fn, ast.Name) and fn.id == "NotImplementedError":
                    problems.append({
                        "severity": "warning",
                        "line": int(getattr(node, "lineno", 1)),
                        "col": 1,
                        "message": "Unimplemented stub raises NotImplementedError",
                    })

        # Check undefined global symbols via symtable
        try:
            top_st = symtable.symtable(content, path, "exec")
            top_defined = {
                sym.get_name()
                for sym in top_st.get_symbols()
                if sym.is_local() or sym.is_imported() or sym.is_parameter()
            }

            def _walk_st(tbl: symtable.SymbolTable, enclosing_defs: set[str]) -> None:
                local_defs = enclosing_defs | {
                    s.get_name()
                    for s in tbl.get_symbols()
                    if s.is_local() or s.is_imported() or s.is_parameter()
                }
                for s in tbl.get_symbols():
                    name = s.get_name()
                    if s.is_referenced() and not (s.is_local() or s.is_imported() or s.is_parameter()):
                        if name not in local_defs and name not in PYTHON_BUILTINS:
                            problems.append({
                                "severity": "error",
                                "line": 1,
                                "col": 1,
                                "message": f"Undefined name {name!r} (missing import or definition)",
                            })
                for child in tbl.get_children():
                    _walk_st(child, local_defs)

            _walk_st(top_st, top_defined)
        except Exception:
            pass
        return problems[:8]

    if ext == "html":
        low = content.lower()
        if "<html" not in low or "<body" not in low:
            problems.append({"severity": "warning", "line": 1, "col": 1, "message": "HTML document missing <html> or <body> root"})
        if "todo" in low:
            problems.append({"severity": "warning", "line": 1, "col": 1, "message": "Placeholder TODO still present in HTML"})
        return problems[:6]

    if ext == "js":
        if content.count("{") != content.count("}") or content.count("(") != content.count(")"):
            problems.append({"severity": "error", "line": 1, "col": 1, "message": "Unbalanced braces or parentheses in JavaScript"})
        if "TODO" in content:
            problems.append({"severity": "warning", "line": 1, "col": 1, "message": "Placeholder TODO still present in JS"})
        return problems[:6]

    return problems


class VSCodeApp:
    """Confined VS Code IDE running on the room's Workstation PC."""

    def __init__(self) -> None:
        self.open_tabs: list[str] = []
        self.active_tab: str = ""
        self.cursor_line: int = 1
        self.cursor_col: int = 1
        self.problems: dict[str, list[dict]] = {}
        self.edits_made: int = 0
        self.last_search: str = ""

    def sync_workspace(self, workspace: RoomWorkspace, focus_file: str | None = None) -> dict:
        files = workspace.list_files()
        for fp in files:
            if fp not in self.open_tabs and len(self.open_tabs) < 8:
                self.open_tabs.append(fp)
            src = workspace.read_file(fp)["content"]
            self.problems[fp] = lint_workspace_file(fp, src)
        if focus_file and focus_file in files:
            self.active_tab = focus_file
            lines = workspace.read_file(focus_file)["content"].splitlines()
            self.cursor_line = max(1, len(lines))
            self.cursor_col = 1
        elif not self.active_tab and self.open_tabs:
            self.active_tab = self.open_tabs[0]
        return self.summary()

    def search_workspace(self, workspace: RoomWorkspace, query: str) -> list[dict]:
        self.last_search = str(query)[:48]
        q = self.last_search.lower()
        hits: list[dict] = []
        if not q:
            return hits
        for fp in workspace.list_files():
            for idx, ln in enumerate(workspace.read_file(fp)["content"].splitlines(), start=1):
                if q in ln.lower():
                    hits.append({"path": fp, "line": idx, "preview": sanitize_guest_text(ln.strip(), max_chars=80)})
                    if len(hits) >= 12:
                        return hits
        return hits

    def total_counts(self) -> tuple[int, int]:
        errs = sum(1 for plist in self.problems.values() for p in plist if p["severity"] == "error")
        warns = sum(1 for plist in self.problems.values() for p in plist if p["severity"] == "warning")
        return errs, warns

    def summary(self) -> dict:
        errs, warns = self.total_counts()
        flat_probs = [
            f"{fp}:{p['line']} [{p['severity'].upper()}] {p['message']}"
            for fp, plist in self.problems.items()
            for p in plist
        ]
        return {
            "open_tabs": list(self.open_tabs),
            "active_tab": self.active_tab or "-",
            "cursor": f"Ln {self.cursor_line}, Col {self.cursor_col}",
            "error_count": errs,
            "warning_count": warns,
            "edits_made": self.edits_made,
            "top_problems": flat_probs[:5],
        }


class BrowserApp:
    """Sandboxed Read-Only Developer Browser running on the Workstation PC."""

    def __init__(self) -> None:
        self.current_url: str = "about:blank"
        self.current_title: str = "New Tab"
        self.open_tabs: list[dict] = []
        self.search_history: list[str] = []
        self.discovered_modules: set[str] = set()
        self.discovered_signatures: list[str] = []
        self.discovered_snippets: list[str] = []

    def record_search(self, query: str) -> None:
        q = str(query).strip()
        if q and (not self.search_history or self.search_history[-1] != q):
            self.search_history.append(q)
            if len(self.search_history) > 32:
                self.search_history = self.search_history[-32:]

    def open_doc_snapshot(self, doc_snap: dict) -> dict:
        """Load an inert Guardian doc snapshot in the browser and extract real code patterns."""
        url = str(doc_snap.get("source_url", "about:blank"))
        title = str(doc_snap.get("title", url))[:80]
        content = str(doc_snap.get("content", ""))
        self.current_url = url
        self.current_title = title
        if not any(t["url"] == url for t in self.open_tabs):
            self.open_tabs.append({"url": url, "title": title})
            if len(self.open_tabs) > 8:
                self.open_tabs = self.open_tabs[-8:]

        new_mods: list[str] = []
        new_sigs: list[str] = []

        # 1. Extract stdlib module names mentioned in `docs.python.org/3/library/<mod>.html` URL or imports
        m_py_lib = re.search(r"docs\.python\.org/3/library/([a-zA-Z0-9_.]+)\.html", url)
        if m_py_lib:
            mod_name = m_py_lib.group(1)
            if mod_name in SAFE_STDLIB_PYDOC_MODULES and mod_name not in self.discovered_modules:
                self.discovered_modules.add(mod_name)
                new_mods.append(mod_name)

        for m_from, _, m_imp in IMPORT_RE.findall(content):
            cand_mod = m_from or m_imp
            if cand_mod in SAFE_STDLIB_PYDOC_MODULES and cand_mod not in self.discovered_modules:
                self.discovered_modules.add(cand_mod)
                new_mods.append(cand_mod)

        # 2. Extract callable signatures (`func(arg1, arg2)`) from documentation text
        for fn_name, sig_args in CALL_SIG_RE.findall(content[:16000]):
            if len(fn_name) < 3 or fn_name[0].isupper() and "." not in fn_name:
                continue
            sig_str = f"{fn_name}({sig_args.strip()})"
            if len(sig_str) <= 64 and sig_str not in self.discovered_signatures:
                self.discovered_signatures.append(sig_str)
                new_sigs.append(sig_str)
                if len(self.discovered_signatures) >= 48:
                    break

        # 3. Extract syntactically valid 1-line Python expressions/statements from examples
        for raw_ln in content[:12000].splitlines():
            ln = raw_ln.strip().lstrip(">").strip()
            if 6 <= len(ln) <= 90 and any(tok in ln for tok in ("=", "return ", "import ", ".")):
                try:
                    ast.parse(ln)
                    if ln not in self.discovered_snippets and len(self.discovered_snippets) < 32:
                        self.discovered_snippets.append(ln)
                except Exception:
                    continue

        return {
            "url": url,
            "title": title,
            "new_modules": new_mods,
            "new_signatures": new_sigs[:6],
        }

    def summary(self) -> dict:
        return {
            "current_url": self.current_url,
            "current_title": self.current_title,
            "tabs_count": len(self.open_tabs),
            "searches_count": len(self.search_history),
            "last_search": self.search_history[-1] if self.search_history else "none",
            "discovered_modules": sorted(self.discovered_modules),
            "signatures_learned": len(self.discovered_signatures),
            "sample_signatures": self.discovered_signatures[-4:],
        }


class TerminalApp:
    """Integrated Workstation Terminal backed by VampShell & safe stdlib `pydoc`."""

    def __init__(self) -> None:
        self.commands_run: int = 0
        self.last_command: str = "idle"
        self.last_output_summary: str = "ready"
        self.history: list[dict] = []
        self.inspected_pydocs: set[str] = set()

    def record_command(self, cmd: str, status: str, summary: str) -> None:
        self.commands_run += 1
        self.last_command = sanitize_guest_text(cmd, max_chars=72)
        self.last_output_summary = sanitize_guest_text(summary, max_chars=96)
        self.history.append({
            "seq": self.commands_run,
            "cmd": self.last_command,
            "status": status,
            "summary": self.last_output_summary,
        })
        if len(self.history) > 24:
            self.history = self.history[-24:]

    def run_pydoc_summary(self, module_name: str) -> dict:
        """Inspect an allowlisted Python stdlib module via `pydoc` (just like typing `python -m pydoc` in VS Code)."""
        mod = str(module_name).strip()
        if mod not in SAFE_STDLIB_PYDOC_MODULES:
            self.record_command(f"python -m pydoc {mod}", "denied", "module not in stdlib pydoc allowlist")
            return {"ok": False, "module": mod, "functions": []}
        try:
            raw_doc = pydoc.render_doc(mod, renderer=pydoc.plaintext)
        except Exception as exc:
            self.record_command(f"python -m pydoc {mod}", "error", str(exc)[:60])
            return {"ok": False, "module": mod, "functions": []}

        self.inspected_pydocs.add(mod)
        funcs = []
        for fn_name, args_s in CALL_SIG_RE.findall(raw_doc[:12000]):
            if not fn_name.startswith("_"):
                sig = f"{mod}.{fn_name}({args_s.strip()[:36]})"
                if sig not in funcs:
                    funcs.append(sig)
                if len(funcs) >= 10:
                    break
        self.record_command(f"python -m pydoc {mod}", "ok", f"discovered {len(funcs)} stdlib callables")
        return {"ok": True, "module": mod, "functions": funcs, "excerpt": raw_doc[:800]}

    def summary(self) -> dict:
        return {
            "commands_run": self.commands_run,
            "last_command": self.last_command,
            "last_output": self.last_output_summary,
            "pydocs_inspected": sorted(self.inspected_pydocs),
        }


class WorkstationRoom:
    """Physical 9x5 studio room with Desk (`D`), Workstation PC (`P`), Bookshelf (`B`), Kitchenette (`K`), Restroom/Care (`R`) & Sleep Bed (`Z`)."""

    WIDTH = 9
    HEIGHT = 5
    STATIONS: dict[str, tuple[int, int, str]] = {
        "bookshelf": (1, 2, "standing @ Bookshelf"),
        "desk_pc": (4, 2, "seated @ Desk & PC"),
        "kitchenette": (7, 2, "standing @ Kitchenette"),
        "restroom_care": (2, 3, "at Restroom & Self-Care"),
        "rest_bed": (7, 3, "resting @ Sleep Mat"),
    }

    def __init__(self) -> None:
        self.agent_pos: list[int] = [4, 2]  # Seated in chair facing Desk (4,1) & PC (5,1)
        self.posture: str = "seated @ Desk & PC"
        self.active_app: str = "vscode"  # "vscode" | "browser" | "terminal"
        self.fatigue: float = 0.08
        self.sleep_cycles: int = 0
        self.meals_eaten: int = 0
        self.water_drinks: int = 0
        self.restroom_visits: int = 0
        self.self_care_sessions: int = 0
        self.vscode = VSCodeApp()
        self.browser = BrowserApp()
        self.terminal = TerminalApp()

    def walk_to(self, station: str, *, active_app: str | None = None) -> None:
        if station in self.STATIONS:
            x, y, label = self.STATIONS[station]
            self.agent_pos = [x, y]
            self.posture = label
        if active_app in ("vscode", "browser", "terminal"):
            self.active_app = active_app

    def add_work_fatigue(self, delta: float = 0.11) -> float:
        self.fatigue = round(min(1.0, max(0.0, self.fatigue + float(delta))), 3)
        return self.fatigue

    def rest_and_recover(self) -> None:
        self.walk_to("rest_bed")
        self.sleep_cycles += 1
        self.fatigue = 0.06

    def render_ascii_map(self) -> list[str]:
        grid = [["." for _ in range(self.WIDTH)] for _ in range(self.HEIGHT)]
        for x in range(self.WIDTH):
            grid[0][x] = "#"
            grid[self.HEIGHT - 1][x] = "#"
        for y in range(self.HEIGHT):
            grid[y][0] = "#"
            grid[y][self.WIDTH - 1] = "#"

        grid[1][1] = "B"  # Bookshelf
        grid[1][4] = "D"  # Desk
        grid[1][5] = "P"  # Workstation PC
        grid[1][7] = "K"  # Kitchenette (Food & Water)
        grid[3][1] = "R"  # Restroom & Self-Care
        grid[3][7] = "Z"  # Rest / Sleep Mat

        ax, ay = self.agent_pos
        if 0 < ax < self.WIDTH - 1 and 0 < ay < self.HEIGHT - 1:
            grid[ay][ax] = "@"
        return ["".join(row) for row in grid]

    def snapshot(self) -> dict:
        return {
            "agent_pos": list(self.agent_pos),
            "posture": self.posture,
            "active_app": self.active_app,
            "fatigue": self.fatigue,
            "sleep_cycles": self.sleep_cycles,
            "meals_eaten": self.meals_eaten,
            "water_drinks": self.water_drinks,
            "restroom_visits": self.restroom_visits,
            "self_care_sessions": self.self_care_sessions,
            "ascii_map": self.render_ascii_map(),
            "vscode": self.vscode.summary(),
            "browser": self.browser.summary(),
            "terminal": self.terminal.summary(),
        }

    def saved_state(self) -> dict:
        return {
            "agent_pos": list(self.agent_pos),
            "posture": self.posture,
            "active_app": self.active_app,
            "fatigue": self.fatigue,
            "sleep_cycles": self.sleep_cycles,
            "meals_eaten": self.meals_eaten,
            "water_drinks": self.water_drinks,
            "restroom_visits": self.restroom_visits,
            "self_care_sessions": self.self_care_sessions,
            "browser_searches": list(self.browser.search_history),
            "browser_modules": sorted(self.browser.discovered_modules),
            "browser_sigs": list(self.browser.discovered_signatures),
            "terminal_cmds": self.terminal.commands_run,
            "vscode_edits": self.vscode.edits_made,
        }

    def restore_state(self, state: dict) -> None:
        if not isinstance(state, dict):
            return
        self.agent_pos = list(state.get("agent_pos", [4, 2]))
        self.posture = str(state.get("posture", "seated @ Desk & PC"))
        self.active_app = str(state.get("active_app", "vscode"))
        self.fatigue = float(state.get("fatigue", 0.08))
        self.sleep_cycles = int(state.get("sleep_cycles", 0))
        self.meals_eaten = int(state.get("meals_eaten", 0))
        self.water_drinks = int(state.get("water_drinks", 0))
        self.restroom_visits = int(state.get("restroom_visits", 0))
        self.self_care_sessions = int(state.get("self_care_sessions", 0))
        self.browser.search_history = list(state.get("browser_searches", []))
        self.browser.discovered_modules = set(state.get("browser_modules", []))
        self.browser.discovered_signatures = list(state.get("browser_sigs", []))
        self.terminal.commands_run = int(state.get("terminal_cmds", 0))
        self.vscode.edits_made = int(state.get("vscode_edits", 0))

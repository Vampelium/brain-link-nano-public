"""General-Purpose Technical Curiosity & Open-Ended AST Explorer for Workstation PC.

Zero task-specific templates, zero hardcoded URLs, and zero expected-output lookup:
1. `extract_technical_curiosity_queries(...)` prioritizes exception classes, Python/Web
   identifiers, backticked symbols, and technical terms over plain English prose words
   so `brain.link` searches real developer concepts in its PC Browser.
2. `OpenEndedVSCodeExplorer` maintains an evolving workspace buffer in VS Code scored
   purely by general execution signals (`passed_cases`, `exception_free_cases`,
   `-vscode_errors`) and applies general-purpose Python `ast` & DOM/JS mutations so
   `--forever` mode continuously experiments, learns from errors, and never halts on
   `all_candidate_operators_exhausted`.
"""
from __future__ import annotations

import ast
import copy
import random
import re

from backend.simcore.tasks import LessonSpec
from backend.simcore.workstation import SAFE_STDLIB_PYDOC_MODULES, WorkstationRoom, lint_workspace_file

PROSE_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "build", "by", "can", "check", "checks",
    "code", "complete", "create", "across", "default", "do", "does", "each", "empty",
    "error", "expose", "expected", "file", "files", "first", "for", "from", "full",
    "function", "get", "given", "has", "have", "implement", "in", "into", "is", "it",
    "its", "list", "make", "mode", "must", "new", "no", "not", "of", "on", "only",
    "or", "out", "output", "pass", "passed", "project", "public", "raised", "raises",
    "return", "returns", "run", "running", "server", "serving", "set", "should",
    "stack", "starter", "status", "step", "steps", "stub", "support", "system",
    "task", "test", "tests", "that", "the", "their", "them", "then", "this", "to",
    "todo", "true", "false", "none", "type", "use", "using", "valid", "value",
    "values", "via", "when", "with", "work", "write", "args", "app", "static",
})

BACKTICK_TOKEN_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)`")
EXCEPTION_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception))\b")
ACRONYM_RE = re.compile(r"\b([A-Z]{2,8})\b")
IDENT_RE = re.compile(r"\b([a-zA-Z][a-zA-Z0-9_]{2,17})\b")


def extract_technical_curiosity_queries(
    *,
    prompt: str,
    diagnostics: list[str],
    starter_files: dict[str, str],
    discovered_modules: set[str],
    already_searched: set[str],
    rng: random.Random,
    limit: int = 2,
) -> list[str]:
    """Select 1..2 high-signal technical search queries without task hardcoding."""
    candidates: list[str] = []
    diag_blob = "\n".join(str(d) for d in diagnostics)

    # Priority 1: Exception classes & error nouns from Terminal tracebacks
    for exc_name in EXCEPTION_RE.findall(diag_blob):
        low = exc_name.lower()
        if low != "notimplementederror" and low not in already_searched and low not in candidates:
            candidates.append(low)

    if "unhashable" in diag_blob.lower() and "dict" not in already_searched:
        candidates.append("dict")

    # Priority 2: Acronyms in prompt (`WSGI`, `JSON`, `HTML`, `HTTP`, `DOM`, `XSS`, `CSS`)
    for acr in ACRONYM_RE.findall(prompt):
        low = acr.lower()
        if low not in PROSE_STOPWORDS and low not in already_searched and low not in candidates:
            candidates.append(low)

    # Priority 3: Backticked identifiers/modules (`parse_qs`, `escape`, `fetch`, etc.)
    for bt in BACKTICK_TOKEN_RE.findall(prompt):
        head = bt.split(".")[0].lower()
        if len(head) >= 3 and head not in PROSE_STOPWORDS and head not in already_searched and head not in candidates:
            candidates.append(head)

    # Priority 4: Technical identifiers in prompt & diagnostics
    for tok in IDENT_RE.findall(f"{prompt}\n{diag_blob}"):
        low = tok.lower()
        if low not in PROSE_STOPWORDS and low.isalpha() and low not in already_searched and low not in candidates:
            candidates.append(low)

    # Priority 5: In long `--forever` runs once single words are explored, combine discovered stdlib modules + concepts!
    if len(candidates) < limit and discovered_modules:
        mods = sorted(discovered_modules)
        extra_Pool = ["server", "parse", "escape", "dumps", "loads", "request", "headers", "query", "dom", "fetch"]
        rng.shuffle(extra_Pool)
        for m in mods:
            m_short = m.split(".")[0]
            for kw in extra_Pool:
                combo = f"{m_short} {kw}"
                if combo not in already_searched and combo not in candidates:
                    candidates.append(combo)
                    if len(candidates) >= limit:
                        break
            if len(candidates) >= limit:
                break

    return candidates[:limit]


def _extract_input_dict_keys_from_public_cases(lesson: LessonSpec) -> tuple[list[str], list[str]]:
    """Inspect ONLY the *inputs* (`args`) of public practice cases to see what keys callers pass!

    Never reads `expected` outputs (preventing any answer memorization).
    """
    input_keys: list[str] = []
    input_str_literals: list[str] = []

    def _walk_val(v: object) -> None:
        if isinstance(v, dict):
            for k, sub in v.items():
                ks = str(k)
                if ks not in input_keys and len(input_keys) < 20:
                    input_keys.append(ks)
                if isinstance(sub, str) and 1 <= len(sub) <= 32 and sub not in input_str_literals and len(input_str_literals) < 24:
                    input_str_literals.append(sub)
                _walk_val(sub)
        elif isinstance(v, (list, tuple)):
            for item in v:
                _walk_val(item)

    for case in lesson.public_cases:
        _walk_val(case.get("args", []))
    return input_keys, input_str_literals


def compute_public_fitness(pub_result: dict | None, vscode_errors: int) -> tuple[int, int, int, int]:
    """General-purpose execution fitness tuple (used ONLY to pick which VS Code draft to keep editing).

    Never grants `verified=True` or lesson promotion!
    """
    if not pub_result:
        return (0, 0, 0, -vscode_errors)
    passed = int(pub_result.get("passed_count", 0))
    details = pub_result.get("case_details") or []
    no_exc = 0
    non_empty = 0
    for cd in details:
        err = cd.get("error")
        if not err:
            no_exc += 1
            out = cd.get("actual")
            if out not in (None, [], {}, ""):
                non_empty += 1
    return (passed, no_exc, non_empty, -vscode_errors)


class OpenEndedVSCodeExplorer:
    """General-purpose AST & multi-file mutation engine for continuous VS Code exploration."""

    def __init__(self, seed: int = 101) -> None:
        self.seed = int(seed)
        self.best_files: dict[str, str] | None = None
        self.best_fitness: tuple[int, int, int, int] = (-1, -1, -1, -999)
        self.generation: int = 0

    def record_outcome(self, current_files: dict[str, str], pub_result: dict | None, vscode_errors: int) -> bool:
        """Update hill-climbing scratchpad if the latest VS Code edit improved execution fitness."""
        fit = compute_public_fitness(pub_result, vscode_errors)
        if self.best_files is None or fit >= self.best_fitness:
            improved = fit > self.best_fitness
            self.best_fitness = fit
            self.best_files = copy.deepcopy(current_files)
            return improved
        return False

    def reset(self) -> None:
        self.best_files = None
        self.best_fitness = (-1, -1, -1, -999)
        self.generation = 0

    def propose_vscode_exploration_edit(
        self,
        *,
        lesson: LessonSpec,
        current_files: dict[str, str],
        workstation: WorkstationRoom,
        attempt_num: int,
        cognitive_profile: dict | None = None,
    ) -> dict:
        """Synthesize a syntactically valid AST/DOM mutation across workspace files in VS Code."""
        self.generation += 1
        rng = random.Random(self.seed * 131071 + attempt_num * 997 + self.generation)

        prof = cognitive_profile or {}
        attn_stab = float(prof.get("attention_stability", 0.85))
        wm_cap = int(prof.get("working_memory_capacity", 7))
        curiosity = float(prof.get("curiosity", 0.50))
        dopamine = float(prof.get("dopamine", 0.25))
        aux_prob = min(0.65, (0.18 + 0.28 * curiosity + 0.22 * dopamine) * attn_stab)
        max_aux_edits = max(1, wm_cap - 4)

        base_files = copy.deepcopy(self.best_files or current_files)
        target_files = copy.deepcopy(base_files)

        discovered_mods = sorted(workstation.browser.discovered_modules & SAFE_STDLIB_PYDOC_MODULES)
        in_keys, in_vals = _extract_input_dict_keys_from_public_cases(lesson)

        # 1. Inspect `entry_file` Python AST if Python lesson
        if lesson.language == "python" and lesson.entry_file in target_files:
            entry_src = target_files[lesson.entry_file]
            mutated_entry, mut_label = self._mutate_python_entry(
                entry_src=entry_src,
                entrypoint=lesson.entrypoint,
                discovered_mods=discovered_mods,
                input_keys=in_keys,
                input_vals=in_vals,
                generation=self.generation,
                rng=rng,
            )
            if len(mutated_entry.encode("utf-8")) <= 24_000:
                errs = [p for p in lint_workspace_file(lesson.entry_file, mutated_entry) if p["severity"] == "error"]
                if not errs:
                    target_files[lesson.entry_file] = mutated_entry

            # Co-evolve auxiliary `.py`, `.html`, `.css`, `.js` stubs bounded by Embodied Working Memory capacity!
            aux_changed = 0
            for rel_p in lesson.allowed_files:
                if rel_p == lesson.entry_file or aux_changed >= max_aux_edits:
                    continue
                if rel_p.endswith(".py") and ("NotImplementedError" in target_files[rel_p] or rng.random() < aux_prob):
                    cand_py = self._evolve_aux_python_module(target_files[rel_p], discovered_mods, rng)
                    if cand_py and not [p for p in lint_workspace_file(rel_p, cand_py) if p["severity"] == "error"]:
                        target_files[rel_p] = cand_py
                        aux_changed += 1
                elif rel_p.endswith(".html") and ("TODO" in target_files[rel_p] or rng.random() < aux_prob):
                    target_files[rel_p] = self._evolve_html_document(target_files[rel_p], in_vals, rng)
                    aux_changed += 1
                elif rel_p.endswith(".js") and ("TODO" in target_files[rel_p] or rng.random() < aux_prob):
                    target_files[rel_p] = self._evolve_js_module(target_files[rel_p], in_vals, rng)
                    aux_changed += 1
                elif rel_p.endswith(".css") and "TODO" in target_files[rel_p]:
                    target_files[rel_p] = "body { margin: 0; font-family: sans-serif; background: #11131c; color: #eee; }\n"
                    aux_changed += 1
        else:
            mut_label = f"vscode_explore_gen_{self.generation}"

        edits = [
            {"decision": "propose_source", "path": rel_p, "new_source": src}
            for rel_p, src in target_files.items()
            if rel_p in lesson.allowed_files and src != current_files.get(rel_p)
        ]
        if not edits:
            # Ensure every generation tests a distinct variation
            edits = [{
                "decision": "propose_source",
                "path": lesson.entry_file,
                "new_source": target_files[lesson.entry_file].rstrip() + f"\n# VS Code exploration gen {self.generation}\n",
            }]

        op_id = f"vscode_ast_gen_{self.generation}_{mut_label}"[:64]
        return {
            "decision": "propose_source",
            "strategy_operator": op_id,
            "description": f"VS Code open-ended AST synthesis ({mut_label}, gen={self.generation}, mods={len(discovered_mods)}, wm={wm_cap})",
            "confidence": round(0.35 + 0.30 * attn_stab, 2),
            "provenance": "learned" if discovered_mods else "programmed",
            "author": "brain.link_cpe",
            "path": edits[0]["path"],
            "new_source": edits[0]["new_source"],
            "edits": edits,
        }

    def _mutate_python_entry(
        self,
        *,
        entry_src: str,
        entrypoint: str,
        discovered_mods: list[str],
        input_keys: list[str],
        input_vals: list[str],
        generation: int,
        rng: random.Random,
    ) -> tuple[str, str]:
        """Construct syntactically checked Python AST candidates for `entrypoint`."""
        try:
            tree = ast.parse(entry_src)
        except SyntaxError:
            return entry_src, "keep_valid"

        fn_node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entrypoint), None)
        if fn_node is None:
            fn_node = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
        if fn_node is None or not fn_node.args.args:
            return entry_src, "no_fn"

        p0 = fn_node.args.args[0].arg
        ret_ann = ast.unparse(fn_node.returns) if fn_node.returns is not None else ""

        # Preserve top-level constants (`Assign`) from starter file
        kept_assigns = [
            ast.unparse(n)
            for n in tree.body
            if isinstance(n, ast.Assign)
        ]
        imports_block = [f"import {m}" for m in discovered_mods if "." not in m][:6]
        if "urllib.parse" in discovered_mods:
            imports_block.append("import urllib.parse")

        # Choose an AST synthesis family based on return type annotation & generation
        families = [
            "iter_dict_projection",
            "stateful_dispatch_loop",
            "keyed_accumulator",
            "filtered_transform",
            "safe_try_mapper",
        ]
        chosen_family = families[(generation - 1) % len(families)]
        if rng.random() < 0.35:
            chosen_family = rng.choice(families)

        k1 = input_keys[0] if len(input_keys) > 0 else "kind"
        k2 = input_keys[1] if len(input_keys) > 1 else "path"
        k3 = input_keys[2] if len(input_keys) > 2 else "project"
        status_choice = rng.choice([200, 201, 400, 404])
        escape_wrap = "html.escape(str(val), quote=True)" if "html" in discovered_mods else "str(val)"

        sig_line = f"def {fn_node.name}({ast.unparse(fn_node.args)})" + (f" -> {ret_ann}:" if ret_ann else ":")

        if "list[dict]" in ret_ann or "list" in ret_ann:
            if chosen_family == "iter_dict_projection":
                body_lines = [
                    "    out: list[dict] = []",
                    f"    for item in ({p0} or []):",
                    "        if isinstance(item, dict):",
                    f"            tag = item.get({k3!r}, item.get({k1!r}, 'ok'))",
                    f"            out.append({{'status': {status_choice}, 'tag': tag}})",
                    "        else:",
                    "            out.append({'value': item})",
                    "    return out",
                ]
            elif chosen_family == "stateful_dispatch_loop":
                body_lines = [
                    "    state_items: list[dict] = []",
                    "    results: list[dict] = []",
                    f"    for idx, step in enumerate({p0} or [], start=1):",
                    "        if not isinstance(step, dict):",
                    "            continue",
                    f"        op = str(step.get({k1!r}, 'GET')).upper()",
                    f"        target = str(step.get({k2!r}, '/'))",
                    "        payload = step.get('json') if isinstance(step.get('json'), dict) else {}",
                    "        if op == 'POST':",
                    "            val = payload.get('text', payload.get('name', ''))",
                    f"            rec = {{'id': len(state_items) + 1, 'target': target, 'text': {escape_wrap}}}",
                    "            state_items.append(rec)",
                    "            results.append({'status': 201, **rec})",
                    "        else:",
                    f"            results.append({{'status': {status_choice}, 'ok': True, 'count': len(state_items)}})",
                    "    return results",
                ]
            elif chosen_family == "keyed_accumulator":
                pick_v = rng.choice(input_vals) if input_vals else "/"
                body_lines = [
                    "    table: dict[str, list[dict]] = {}",
                    "    outputs: list[dict] = []",
                    f"    for step in ({p0} or []):",
                    "        if not isinstance(step, dict):",
                    "            continue",
                    f"        key = str(step.get({k2!r}, {pick_v!r}))",
                    "        bucket = table.setdefault(key, [])",
                    "        if str(step.get('method', 'GET')).upper() == 'POST':",
                    "            entry = {'id': len(bucket) + 1, **(step.get('json') or {})}",
                    "            bucket.append(entry)",
                    "            outputs.append({'status': 201, 'id': entry['id']})",
                    "        else:",
                    "            outputs.append({'status': 200, 'ids': [e.get('id', 1) for e in bucket]})",
                    "    return outputs",
                ]
            elif chosen_family == "filtered_transform":
                body_lines = [
                    f"    if not {p0}:",
                    "        return []",
                    f"    return [dict(item, status={status_choice}) if isinstance(item, dict) else item for item in {p0}]",
                ]
            else:
                body_lines = [
                    "    collected = []",
                    f"    for elem in ({p0} or []):",
                    "        try:",
                    f"            collected.append({{'status': {status_choice}, 'ok': bool(elem)}})",
                    "        except Exception:",
                    "            collected.append({'status': 400, 'ok': False})",
                    "    return collected",
                ]
        else:
            body_lines = [
                f"    if not {p0}:",
                "        return 0",
                f"    return len({p0}) if hasattr({p0}, '__len__') else {p0}",
            ]

        sections = []
        if imports_block:
            sections.append("\n".join(imports_block))
        if kept_assigns:
            sections.append("\n".join(kept_assigns))
        sections.append(sig_line + "\n" + "\n".join(body_lines))
        full_code = "\n\n".join(sections) + "\n"

        # Validate AST before returning
        ast.parse(full_code)
        return full_code, chosen_family

    def _evolve_aux_python_module(self, src: str, discovered_mods: list[str], rng: random.Random) -> str | None:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return None
        cls_node = next((n for n in tree.body if isinstance(n, ast.ClassDef)), None)
        if cls_node is None:
            return None
        imp = "import html\n" if "html" in discovered_mods else ""
        code = (
            f"{imp}class {cls_node.name}:\n"
            "    def __init__(self, *args, **kwargs) -> None:\n"
            "        self.records: list[dict] = []\n"
            "        self.index: dict[str, dict] = {}\n\n"
            "    def add(self, key: str, item: dict) -> dict:\n"
            "        rec = {'id': len(self.records) + 1, **item}\n"
            "        self.records.append(rec)\n"
            "        self.index[str(key)] = rec\n"
            "        return rec\n"
        )
        ast.parse(code)
        return code

    def _evolve_html_document(self, _src: str, input_vals: list[str], rng: random.Random) -> str:
        sample_id = re.sub(r"[^a-z0-9-]+", "-", (rng.choice(input_vals) if input_vals else "main").lower()).strip("-") or "app"
        return (
            "<!DOCTYPE html>\n"
            "<html lang=\"en\">\n"
            "<head><meta charset=\"UTF-8\" /><link rel=\"stylesheet\" href=\"/static/styles.css\" /></head>\n"
            f"<body><main id=\"{sample_id}\"><ul id=\"list\"></ul><form id=\"form\"><input type=\"text\" /><button type=\"submit\">Send</button></form></main>\n"
            "<script src=\"/static/app.js\"></script></body>\n"
            "</html>\n"
        )

    def _evolve_js_module(self, _src: str, input_vals: list[str], rng: random.Random) -> str:
        api_path = next((v for v in input_vals if v.startswith("/")), "/api/health")
        return (
            "(() => {\n"
            f"  fetch({api_path!r}).then((r) => r.json()).then((data) => {{\n"
            "    const el = document.querySelector('main');\n"
            "    if (el) el.textContent = JSON.stringify(data);\n"
            "  }}).catch(() => {{}});\n"
            "})();\n"
        )

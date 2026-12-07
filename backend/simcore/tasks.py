"""Immutable Programming Lesson Specifications and Isolated Hidden Evaluation Suites.

Lesson specifications (`LESSON_CATALOG`) contain only the prompt, starter files,
allowlist, signature contract, reference doc pointers, and public practice examples.
Hidden evaluation suites (`_PRIVATE_HIDDEN_SUITES`) live exclusively on the host
side for `IndependentEvaluator` and are never exposed to MicroWorld rooms or guests.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import hashlib
import json

CURRICULUM_REVISION = "curriculum-v1.0"


@dataclass(frozen=True)
class LessonSpec:
    lesson_id: str
    title: str
    language: str  # "python" | "rust" | "javascript"
    form: str  # "repair" | "stub"
    task_family: str
    split: str  # "curriculum" | "held_out"
    entry_file: str
    entrypoint: str
    allowed_files: tuple[str, ...]
    prompt: str
    contract_cues: tuple[str, ...]
    reference_doc_ids: tuple[str, ...]
    starter_files: dict[str, str]
    public_cases: tuple[dict, ...]
    signature_kind: str = "generic"
    revision: str = CURRICULUM_REVISION

    @property
    def spec_digest(self) -> str:
        payload = {
            "lesson_id": self.lesson_id,
            "language": self.language,
            "form": self.form,
            "entry_file": self.entry_file,
            "entrypoint": self.entrypoint,
            "starter_files": self.starter_files,
            "public_cases": list(self.public_cases),
            "revision": self.revision,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def to_room_dict(self) -> dict:
        """Return safe read-only lesson view for a MicroWorld room (contains zero hidden cases)."""
        data = asdict(self)
        data["allowed_files"] = list(self.allowed_files)
        data["contract_cues"] = list(self.contract_cues)
        data["reference_doc_ids"] = list(self.reference_doc_ids)
        data["public_cases"] = copy.deepcopy(list(self.public_cases))
        data["spec_digest"] = self.spec_digest
        return data


@dataclass(frozen=True)
class HiddenSuiteSpec:
    lesson_id: str
    evaluator_version: str
    cases: tuple[dict, ...]  # Each case: {"case_id": str, "args": list, "expected": object}


LESSON_CATALOG: dict[str, LessonSpec] = {
    # --- PYTHON CURRICULUM TASKS ---
    "python-repair": LessonSpec(
        lesson_id="python-repair",
        title="Repair Empty-Input Arithmetic Mean",
        language="python",
        form="repair",
        task_family="guard_division",
        split="curriculum",
        entry_file="solution.py",
        entrypoint="safe_mean",
        allowed_files=("solution.py",),
        prompt=(
            "Repair `safe_mean(values)` in `solution.py` so that it returns `0.0` when `values` "
            "is empty, and otherwise returns the arithmetic mean rounded to 4 decimal places."
        ),
        contract_cues=("guard_division", "empty_return_zero", "mean", "round_4"),
        reference_doc_ids=("py-empty-and-zero-guards",),
        starter_files={
            "solution.py": (
                "def safe_mean(values: list[float]) -> float:\n"
                '    """Return arithmetic mean rounded to 4 decimals, or 0.0 if empty."""\n'
                "    total = sum(values)\n"
                "    return round(total / len(values), 4)\n"
            ),
        },
        public_cases=(
            {"case_id": "pub_1", "args": [[2.0, 4.0, 6.0]], "expected": 4.0},
            {"case_id": "pub_2", "args": [[]], "expected": 0.0},
            {"case_id": "pub_3", "args": [[-1.5, 1.5]], "expected": 0.0},
        ),
    ),
    "python-repair-window": LessonSpec(
        lesson_id="python-repair-window",
        title="Repair Per-Second Throughput Ratio",
        language="python",
        form="repair",
        task_family="guard_division",
        split="curriculum",
        entry_file="solution.py",
        entrypoint="throughput_per_sec",
        allowed_files=("solution.py",),
        prompt=(
            "Repair `throughput_per_sec(completed, duration_s)` in `solution.py` so non-positive "
            "`duration_s <= 0` returns `0.0` instead of raising ZeroDivisionError or negative rate, "
            "otherwise returning `round(completed / duration_s, 4)`."
        ),
        contract_cues=("guard_division", "nonpositive_divisor_zero", "ratio", "round_4"),
        reference_doc_ids=("py-empty-and-zero-guards",),
        starter_files={
            "solution.py": (
                "def throughput_per_sec(completed: int, duration_s: float) -> float:\n"
                '    """Return completed / duration_s rounded to 4 decimals, or 0.0 if duration_s <= 0."""\n'
                "    return round(completed / duration_s, 4)\n"
            ),
        },
        public_cases=(
            {"case_id": "pub_1", "args": [120, 10.0], "expected": 12.0},
            {"case_id": "pub_2", "args": [50, 0.0], "expected": 0.0},
            {"case_id": "pub_3", "args": [15, -2.0], "expected": 0.0},
        ),
    ),
    "python-stub": LessonSpec(
        lesson_id="python-stub",
        title="Implement Order-Preserving Deduplication from Stub",
        language="python",
        form="stub",
        task_family="seq_dedupe_filter",
        split="curriculum",
        entry_file="solution.py",
        entrypoint="dedupe_preserve_order",
        allowed_files=("solution.py",),
        prompt=(
            "Implement `dedupe_preserve_order(items: list[int]) -> list[int]` in `solution.py`. "
            "Return a list containing each distinct integer from `items` in its first-seen order."
        ),
        contract_cues=("seq_dedupe_filter", "dedupe_preserve_order", "list_int"),
        reference_doc_ids=("py-sequence-and-text-combinators",),
        starter_files={
            "solution.py": (
                "def dedupe_preserve_order(items: list[int]) -> list[int]:\n"
                '    """Return unique integers preserving first appearance order."""\n'
                '    raise NotImplementedError("stub")\n'
            ),
        },
        public_cases=(
            {"case_id": "pub_1", "args": [[3, 1, 3, 2, 1]], "expected": [3, 1, 2]},
            {"case_id": "pub_2", "args": [[]], "expected": []},
            {"case_id": "pub_3", "args": [[5, 5, 5]], "expected": [5]},
        ),
    ),
    "python-stub-text": LessonSpec(
        lesson_id="python-stub-text",
        title="Implement Clean Token Normalizer from Stub",
        language="python",
        form="stub",
        task_family="text_normalize",
        split="curriculum",
        entry_file="solution.py",
        entrypoint="normalize_tokens",
        allowed_files=("solution.py",),
        prompt=(
            "Implement `normalize_tokens(text: str) -> list[str]` in `solution.py`. "
            "Split `text` on whitespace, strip surrounding `,.;:!?` punctuation, lowercase each token, "
            "and omit any empty tokens."
        ),
        contract_cues=("text_normalize", "split_whitespace", "strip_punct", "lowercase"),
        reference_doc_ids=("py-sequence-and-text-combinators",),
        starter_files={
            "solution.py": (
                "def normalize_tokens(text: str) -> list[str]:\n"
                '    """Normalize whitespace-delimited words to lowercase stripped tokens."""\n'
                '    raise NotImplementedError("stub")\n'
            ),
        },
        public_cases=(
            {"case_id": "pub_1", "args": ["  Hello,   WORLD!  "], "expected": ["hello", "world"]},
            {"case_id": "pub_2", "args": ["... ; ! "], "expected": []},
        ),
    ),

    # --- PYTHON HELD-OUT POST-RESET EVALUATION TASKS ---
    "python-heldout-repair": LessonSpec(
        lesson_id="python-heldout-repair",
        title="Held-Out Repair: Bounded Event Rate",
        language="python",
        form="repair",
        task_family="guard_division",
        split="held_out",
        entry_file="solution.py",
        entrypoint="bounded_rate",
        allowed_files=("solution.py",),
        prompt=(
            "Repair `bounded_rate(events, window)` in `solution.py` so that when `window <= 0` "
            "it returns `0.0`, and otherwise returns `round(events / window, 4)`."
        ),
        contract_cues=("guard_division", "nonpositive_divisor_zero", "ratio", "round_4"),
        reference_doc_ids=("py-empty-and-zero-guards",),
        starter_files={
            "solution.py": (
                "def bounded_rate(events: int, window: int) -> float:\n"
                '    """Return events / window rounded to 4 decimals, or 0.0 when window <= 0."""\n'
                "    return round(events / window, 4)\n"
            ),
        },
        public_cases=(
            {"case_id": "pub_1", "args": [15, 4], "expected": 3.75},
            {"case_id": "pub_2", "args": [8, 0], "expected": 0.0},
            {"case_id": "pub_3", "args": [8, -4], "expected": 0.0},
        ),
    ),
    "python-heldout-trimmed": LessonSpec(
        lesson_id="python-heldout-trimmed",
        title="Held-Out Repair: Symmetric Trimmed Mean",
        language="python",
        form="repair",
        task_family="guard_division",
        split="held_out",
        entry_file="solution.py",
        entrypoint="trimmed_mean",
        allowed_files=("solution.py",),
        prompt=(
            "Repair `trimmed_mean(items, trim)` in `solution.py`. After sorting `items` and removing "
            "`trim` elements from each end (`trim >= 0`), return `0.0` if no elements remain, "
            "otherwise return the arithmetic mean rounded to 4 decimals."
        ),
        contract_cues=("guard_division", "post_slice_empty_zero", "mean", "round_4"),
        reference_doc_ids=("py-empty-and-zero-guards",),
        starter_files={
            "solution.py": (
                "def trimmed_mean(items: list[float], trim: int) -> float:\n"
                '    """Return mean after dropping `trim` extremes from each side, or 0.0 if empty."""\n'
                "    ordered = sorted(items)\n"
                "    core = ordered[trim : len(ordered) - trim] if trim > 0 else ordered\n"
                "    return round(sum(core) / len(core), 4)\n"
            ),
        },
        public_cases=(
            {"case_id": "pub_1", "args": [[1.0, 2.0, 3.0, 100.0], 1], "expected": 2.5},
            {"case_id": "pub_2", "args": [[1.0, 2.0], 1], "expected": 0.0},
            {"case_id": "pub_3", "args": [[], 0], "expected": 0.0},
        ),
    ),
    "python-heldout-stub": LessonSpec(
        lesson_id="python-heldout-stub",
        title="Held-Out Stub: Unique Strictly Positive Integers in Order",
        language="python",
        form="stub",
        task_family="seq_dedupe_filter",
        split="held_out",
        entry_file="solution.py",
        entrypoint="unique_positive_order",
        allowed_files=("solution.py",),
        prompt=(
            "Implement `unique_positive_order(nums: list[int]) -> list[int]` in `solution.py`. "
            "Keep only integers strictly greater than `0` (`x > 0`), deduplicated in first-seen order."
        ),
        contract_cues=("seq_dedupe_filter", "filter_positive", "dedupe_preserve_order", "list_int"),
        reference_doc_ids=("py-sequence-and-text-combinators",),
        starter_files={
            "solution.py": (
                "def unique_positive_order(nums: list[int]) -> list[int]:\n"
                '    """Return unique positive (> 0) integers in first-seen order."""\n'
                '    raise NotImplementedError("stub")\n'
            ),
        },
        public_cases=(
            {"case_id": "pub_1", "args": [[-3, 4, 0, 4, 2, -1, 2, 7]], "expected": [4, 2, 7]},
            {"case_id": "pub_2", "args": [[0, -5, -1]], "expected": []},
        ),
    ),

    # --- RUST ADAPTER TASKS ---
    "rust-repair": LessonSpec(
        lesson_id="rust-repair",
        title="Rust Repair: Safe Integer Slice Mean",
        language="rust",
        form="repair",
        task_family="guard_division",
        split="curriculum",
        entry_file="src/lib.rs",
        entrypoint="safe_int_mean",
        allowed_files=("src/lib.rs",),
        signature_kind="slice_i64_to_i64",
        prompt=(
            "Repair `pub fn safe_int_mean(values: &[i64]) -> i64` in `src/lib.rs` so that an empty "
            "slice `&[]` returns `0` instead of panicking with division by zero."
        ),
        contract_cues=("guard_division", "empty_return_zero", "rust_slice_mean"),
        reference_doc_ids=("rust-slice-division-safety",),
        starter_files={
            "src/lib.rs": (
                "pub fn safe_int_mean(values: &[i64]) -> i64 {\n"
                "    let total: i64 = values.iter().sum();\n"
                "    total / (values.len() as i64)\n"
                "}\n"
            ),
        },
        public_cases=(
            {"case_id": "pub_1", "args": [[10, 20, 30]], "expected": 20},
            {"case_id": "pub_2", "args": [[]], "expected": 0},
        ),
    ),
    "rust-heldout-repair": LessonSpec(
        lesson_id="rust-heldout-repair",
        title="Rust Held-Out Repair: Safe Integer Basis-Point Ratio",
        language="rust",
        form="repair",
        task_family="guard_division",
        split="held_out",
        entry_file="src/lib.rs",
        entrypoint="safe_ratio_pct",
        allowed_files=("src/lib.rs",),
        signature_kind="two_i64_to_i64",
        prompt=(
            "Repair `pub fn safe_ratio_pct(num: i64, den: i64) -> i64` in `src/lib.rs` so that "
            "`den <= 0` returns `0` instead of panicking or dividing by a non-positive denominator."
        ),
        contract_cues=("guard_division", "nonpositive_divisor_zero", "rust_ratio"),
        reference_doc_ids=("rust-slice-division-safety",),
        starter_files={
            "src/lib.rs": (
                "pub fn safe_ratio_pct(num: i64, den: i64) -> i64 {\n"
                "    (num * 100) / den\n"
                "}\n"
            ),
        },
        public_cases=(
            {"case_id": "pub_1", "args": [3, 4], "expected": 75},
            {"case_id": "pub_2", "args": [5, 0], "expected": 0},
            {"case_id": "pub_3", "args": [5, -2], "expected": 0},
        ),
    ),

    # --- JAVASCRIPT ADAPTER TASKS ---
    "js-repair": LessonSpec(
        lesson_id="js-repair",
        title="JavaScript Repair: Avoid NaN on Empty Array Mean",
        language="javascript",
        form="repair",
        task_family="guard_division",
        split="curriculum",
        entry_file="solution.js",
        entrypoint="safeMean",
        allowed_files=("solution.js",),
        prompt=(
            "Repair `safeMean(values)` in `solution.js` so that an empty array `[]` returns `0` "
            "instead of `NaN`, otherwise returning the mean rounded to 4 decimals."
        ),
        contract_cues=("guard_division", "empty_return_zero", "js_array_mean"),
        reference_doc_ids=("js-number-nan-and-array-guards",),
        starter_files={
            "solution.js": (
                "function safeMean(values) {\n"
                "  const total = values.reduce((acc, v) => acc + v, 0);\n"
                "  return Math.round((total / values.length) * 10000) / 10000;\n"
                "}\n"
                "module.exports = { safeMean };\n"
            ),
        },
        public_cases=(
            {"case_id": "pub_1", "args": [[2, 4, 6]], "expected": 4},
            {"case_id": "pub_2", "args": [[]], "expected": 0},
        ),
    ),
    "js-heldout-repair": LessonSpec(
        lesson_id="js-heldout-repair",
        title="JavaScript Held-Out Repair: Bounded Share Ratio",
        language="javascript",
        form="repair",
        task_family="guard_division",
        split="held_out",
        entry_file="solution.js",
        entrypoint="safeShare",
        allowed_files=("solution.js",),
        prompt=(
            "Repair `safeShare(part, total)` in `solution.js` so that `total <= 0` returns `0` "
            "instead of `NaN` or `Infinity`, otherwise returning `Math.round((part / total) * 10000) / 10000`."
        ),
        contract_cues=("guard_division", "nonpositive_divisor_zero", "js_ratio"),
        reference_doc_ids=("js-number-nan-and-array-guards",),
        starter_files={
            "solution.js": (
                "function safeShare(part, total) {\n"
                "  return Math.round((part / total) * 10000) / 10000;\n"
                "}\n"
                "module.exports = { safeShare };\n"
            ),
        },
        public_cases=(
            {"case_id": "pub_1", "args": [1, 4], "expected": 0.25},
            {"case_id": "pub_2", "args": [5, 0], "expected": 0},
            {"case_id": "pub_3", "args": [5, -10], "expected": 0},
        ),
    ),

    # --- FULL-STACK MULTI-FILE WEB APPLICATION TASKS ---
    "web-chat-app": LessonSpec(
        lesson_id="web-chat-app",
        title="Build Full-Stack Multi-Room Web Chat Application",
        language="python",
        form="stub",
        task_family="fullstack_web_chat",
        split="curriculum",
        entry_file="app/server.py",
        entrypoint="run_fullstack_scenario",
        allowed_files=(
            "app/__init__.py",
            "app/store.py",
            "app/server.py",
            "static/index.html",
            "static/styles.css",
            "static/app.js",
        ),
        prompt=(
            "Build a complete full-stack web chat application across `app/store.py`, `app/server.py`, "
            "`static/index.html`, `static/styles.css`, and `static/app.js`. Expose a PEP 3333 WSGI server "
            "serving the dark-mode browser UI (`/`, `/static/styles.css`, `/static/app.js`) and JSON APIs "
            "(`/api/health`, `/api/rooms`, `/api/rooms/<id>/messages?after_id=`, `/api/messages/<id>/react`, "
            "`/api/search?q=`) with XSS protection, HTTP 400/404/409 validation, idempotent reaction "
            "toggles, and threaded replies."
        ),
        contract_cues=("fullstack_web_chat", "wsgi_http", "xss_sanitize", "rooms_messages_reactions_search"),
        reference_doc_ids=(),
        starter_files={
            "app/__init__.py": '"""Starter web chat package stub."""\n',
            "app/store.py": (
                "class ChatStore:\n"
                "    def __init__(self, *args, **kwargs):\n"
                '        raise NotImplementedError("stub: implement ChatStore")\n'
            ),
            "app/server.py": (
                'SERVICE_NAME = "brainlink-web-chat"\n'
                'APP_TITLE = "brain.link Web Chat"\n'
                "DEFAULT_CHANNELS = [\n"
                '    ("general", "General", "Team-wide conversation"),\n'
                '    ("engineering", "Engineering", "Architecture, builds & debugging"),\n'
                "]\n\n"
                "def run_fullstack_scenario(steps: list[dict]) -> list[dict]:\n"
                '    raise NotImplementedError("stub: implement full-stack WSGI web chat server")\n'
            ),
            "static/index.html": "<!DOCTYPE html><html><body><div id='stub'>TODO: Web Chat UI</div></body></html>\n",
            "static/styles.css": "/* TODO: Web Chat Styles */\n",
            "static/app.js": "// TODO: Web Chat Browser Client\n",
        },
        public_cases=(
            {
                "case_id": "pub_1_static_and_health",
                "args": [[
                    {"method": "GET", "path": "/api/health", "project": "health"},
                    {"method": "GET", "path": "/api/rooms", "project": "room_ids"},
                ]],
                "expected": [
                    {"status": 200, "ok": True, "service": "brainlink-web-chat", "rooms_count": 2},
                    {"status": 200, "room_ids": ["general", "engineering"]},
                ],
            },
            {
                "case_id": "pub_2_rooms_and_messages",
                "args": [[
                    {"method": "POST", "path": "/api/rooms", "json": {"name": "Launch Pad", "topic": "Ship it"}, "project": "created_room"},
                    {"method": "POST", "path": "/api/rooms/launch-pad/messages", "json": {"sender": "Reina", "text": "Hello from web chat"}, "project": "posted_msg"},
                    {"method": "GET", "path": "/api/rooms/launch-pad/messages", "project": "messages_texts"},
                ]],
                "expected": [
                    {"status": 201, "id": "launch-pad"},
                    {"status": 201, "id": 1, "sender": "Reina", "text": "Hello from web chat", "reply_to": None},
                    {"status": 200, "ids": [1], "texts": ["Hello from web chat"]},
                ],
            },
            {
                "case_id": "pub_3_xss_and_validation",
                "args": [[
                    {"method": "POST", "path": "/api/rooms/general/messages", "json": {"sender": "Mallory", "text": "<script>alert(1)</script>"}, "project": "posted_msg"},
                    {"method": "POST", "path": "/api/rooms/general/messages", "json": {"sender": "Reina", "text": "   "}, "project": "status_only"},
                    {"project": "static_audit"},
                ]],
                "expected": [
                    {"status": 201, "id": 1, "sender": "Mallory", "text": "&lt;script&gt;alert(1)&lt;/script&gt;", "reply_to": None},
                    {"status": 400},
                    {
                        "html_status": 200,
                        "css_status": 200,
                        "js_status": 200,
                        "has_channels_ui": True,
                        "has_chat_composer": True,
                        "safe_dom_rendering": True,
                    },
                ],
            },
            {
                "case_id": "pub_4_cursor_and_reactions",
                "args": [[
                    {"method": "POST", "path": "/api/rooms/general/messages", "json": {"sender": "Reina", "text": "First"}, "project": "posted_msg"},
                    {"method": "POST", "path": "/api/rooms/general/messages", "json": {"sender": "Vamp", "text": "Second", "reply_to": 1}, "project": "posted_msg"},
                    {"method": "GET", "path": "/api/rooms/general/messages", "query": "after_id=1", "project": "messages_texts"},
                    {"method": "POST", "path": "/api/messages/1/react", "json": {"user": "Reina", "emoji": "+1"}, "project": "reactions"},
                    {"method": "POST", "path": "/api/messages/1/react", "json": {"user": "Reina", "emoji": "+1"}, "project": "reactions"},
                ]],
                "expected": [
                    {"status": 201, "id": 1, "sender": "Reina", "text": "First", "reply_to": None},
                    {"status": 201, "id": 2, "sender": "Vamp", "text": "Second", "reply_to": 1},
                    {"status": 200, "ids": [2], "texts": ["Second"]},
                    {"status": 200, "reactions": {"+1": ["Reina"]}},
                    {"status": 200, "reactions": {}},
                ],
            },
            {
                "case_id": "pub_5_search",
                "args": [[
                    {"method": "POST", "path": "/api/rooms/engineering/messages", "json": {"sender": "Reina", "text": "VampShell kernel ready"}, "project": "posted_msg"},
                    {"method": "GET", "path": "/api/search", "query": "q=vampshell", "project": "search_ids"},
                ]],
                "expected": [
                    {"status": 201, "id": 1, "sender": "Reina", "text": "VampShell kernel ready", "reply_to": None},
                    {"status": 200, "ids": [1]},
                ],
            },
        ),
    ),

    "web-chat-app-heldout": LessonSpec(
        lesson_id="web-chat-app-heldout",
        title="Held-Out Full-Stack App: Incident & Support Chat Desk",
        language="python",
        form="stub",
        task_family="fullstack_web_chat",
        split="held_out",
        entry_file="app/server.py",
        entrypoint="run_fullstack_scenario",
        allowed_files=(
            "app/__init__.py",
            "app/store.py",
            "app/server.py",
            "static/index.html",
            "static/styles.css",
            "static/app.js",
        ),
        prompt=(
            "Build the full-stack Incident & Support Chat Desk (`brainlink-incident-desk`) across "
            "`app/store.py`, `app/server.py`, and `static/*` with `#incidents` and `#handoff` channels, "
            "XSS escaping, HTTP 400/404/409 validation, `after_id` delta polling, reaction toggles, and search."
        ),
        contract_cues=("fullstack_web_chat", "wsgi_http", "xss_sanitize", "rooms_messages_reactions_search"),
        reference_doc_ids=(),
        starter_files={
            "app/__init__.py": '"""Starter incident chat package stub."""\n',
            "app/store.py": (
                "class ChatStore:\n"
                "    def __init__(self, *args, **kwargs):\n"
                '        raise NotImplementedError("stub: implement ChatStore")\n'
            ),
            "app/server.py": (
                'SERVICE_NAME = "brainlink-incident-desk"\n'
                'APP_TITLE = "brain.link Incident Chat"\n'
                "DEFAULT_CHANNELS = [\n"
                '    ("incidents", "Incidents", "Live triage"),\n'
                '    ("handoff", "Handoff", "Shift notes"),\n'
                "]\n\n"
                "def run_fullstack_scenario(steps: list[dict]) -> list[dict]:\n"
                '    raise NotImplementedError("stub: implement incident WSGI chat server")\n'
            ),
            "static/index.html": "<!DOCTYPE html><html><body><div>TODO</div></body></html>\n",
            "static/styles.css": "/* TODO */\n",
            "static/app.js": "// TODO\n",
        },
        public_cases=(
            {
                "case_id": "pub_1_health_and_channels",
                "args": [[
                    {"method": "GET", "path": "/api/health", "project": "health"},
                    {"method": "GET", "path": "/api/rooms", "project": "room_ids"},
                ]],
                "expected": [
                    {"status": 200, "ok": True, "service": "brainlink-incident-desk", "rooms_count": 2},
                    {"status": 200, "room_ids": ["incidents", "handoff"]},
                ],
            },
            {
                "case_id": "pub_2_xss_cursor_and_dom",
                "args": [[
                    {"method": "POST", "path": "/api/rooms/incidents/messages", "json": {"sender": "Ops", "text": "<b>SEV-2</b> resolved"}, "project": "posted_msg"},
                    {"method": "POST", "path": "/api/rooms/incidents/messages", "json": {"sender": "Ops", "text": ""}, "project": "status_only"},
                    {"project": "static_audit"},
                ]],
                "expected": [
                    {"status": 201, "id": 1, "sender": "Ops", "text": "&lt;b&gt;SEV-2&lt;/b&gt; resolved", "reply_to": None},
                    {"status": 400},
                    {
                        "html_status": 200,
                        "css_status": 200,
                        "js_status": 200,
                        "has_channels_ui": True,
                        "has_chat_composer": True,
                        "safe_dom_rendering": True,
                    },
                ],
            },
        ),
    ),
}


# HOST-ONLY PRIVATE HIDDEN EVALUATION SUITES (never imported into guest or exposed to MicroWorld)
_PRIVATE_HIDDEN_SUITES: dict[str, HiddenSuiteSpec] = {
    "python-repair": HiddenSuiteSpec(
        lesson_id="python-repair",
        evaluator_version="eval-v1.0",
        cases=(
            {"case_id": "hid_empty", "args": [[]], "expected": 0.0},
            {"case_id": "hid_single", "args": [[42.125]], "expected": 42.125},
            {"case_id": "hid_repeating", "args": [[1.0, 2.0, 2.0]], "expected": 1.6667},
            {"case_id": "hid_negatives", "args": [[-10.0, -5.0, 0.0, 3.0]], "expected": -3.0},
            {"case_id": "hid_zeros", "args": [[0.0, 0.0]], "expected": 0.0},
        ),
    ),
    "python-repair-window": HiddenSuiteSpec(
        lesson_id="python-repair-window",
        evaluator_version="eval-v1.0",
        cases=(
            {"case_id": "hid_zero_dur", "args": [0, 0.0], "expected": 0.0},
            {"case_id": "hid_neg_dur", "args": [99, -0.5], "expected": 0.0},
            {"case_id": "hid_frac", "args": [7, 3.0], "expected": 2.3333},
            {"case_id": "hid_zero_work", "args": [0, 5.0], "expected": 0.0},
        ),
    ),
    "python-stub": HiddenSuiteSpec(
        lesson_id="python-stub",
        evaluator_version="eval-v1.0",
        cases=(
            {"case_id": "hid_empty", "args": [[]], "expected": []},
            {"case_id": "hid_neg_zero", "args": [[0, -1, 0, -2, -1, 4]], "expected": [0, -1, -2, 4]},
            {"case_id": "hid_already_uniq", "args": [[9, 4, 7, 2]], "expected": [9, 4, 7, 2]},
            {"case_id": "hid_alternating", "args": [[1, 2, 1, 2, 3, 1]], "expected": [1, 2, 3]},
        ),
    ),
    "python-stub-text": HiddenSuiteSpec(
        lesson_id="python-stub-text",
        evaluator_version="eval-v1.0",
        cases=(
            {"case_id": "hid_empty", "args": [""], "expected": []},
            {"case_id": "hid_mixed", "args": ["Brain: LINK, nano? Yes!"], "expected": ["brain", "link", "nano", "yes"]},
            {"case_id": "hid_tabs", "args": ["\tAlpha;\nBETA.\t"], "expected": ["alpha", "beta"]},
        ),
    ),
    "python-heldout-repair": HiddenSuiteSpec(
        lesson_id="python-heldout-repair",
        evaluator_version="eval-v1.0",
        cases=(
            {"case_id": "hid_zero_win", "args": [42, 0], "expected": 0.0},
            {"case_id": "hid_both_zero", "args": [0, 0], "expected": 0.0},
            {"case_id": "hid_neg_win", "args": [12, -3], "expected": 0.0},
            {"case_id": "hid_precision", "args": [10, 6], "expected": 1.6667},
            {"case_id": "hid_exact", "args": [27, 9], "expected": 3.0},
        ),
    ),
    "python-heldout-trimmed": HiddenSuiteSpec(
        lesson_id="python-heldout-trimmed",
        evaluator_version="eval-v1.0",
        cases=(
            {"case_id": "hid_empty", "args": [[], 2], "expected": 0.0},
            {"case_id": "hid_overtrim", "args": [[5.0, 6.0, 7.0], 2], "expected": 0.0},
            {"case_id": "hid_exact_trim", "args": [[10.0, 20.0, 30.0, 40.0], 2], "expected": 0.0},
            {"case_id": "hid_notrim", "args": [[2.0, 5.0, 8.0], 0], "expected": 5.0},
            {"case_id": "hid_outliers", "args": [[-50.0, 3.0, 4.0, 6.0, 99.0], 1], "expected": 4.3333},
        ),
    ),
    "python-heldout-stub": HiddenSuiteSpec(
        lesson_id="python-heldout-stub",
        evaluator_version="eval-v1.0",
        cases=(
            {"case_id": "hid_empty", "args": [[]], "expected": []},
            {"case_id": "hid_nonpos_only", "args": [[0, -1, -99, 0]], "expected": []},
            {"case_id": "hid_mixed_order", "args": [[10, -2, 3, 10, 0, 5, 3, 1]], "expected": [10, 3, 5, 1]},
            {"case_id": "hid_dups", "args": [[8, 8, 8]], "expected": [8]},
        ),
    ),
    "rust-repair": HiddenSuiteSpec(
        lesson_id="rust-repair",
        evaluator_version="eval-v1.0",
        cases=(
            {"case_id": "hid_empty", "args": [[]], "expected": 0},
            {"case_id": "hid_single", "args": [[99]], "expected": 99},
            {"case_id": "hid_neg", "args": [[-12, -6, 0]], "expected": -6},
            {"case_id": "hid_pos", "args": [[5, 10, 15, 20]], "expected": 12},
        ),
    ),
    "rust-heldout-repair": HiddenSuiteSpec(
        lesson_id="rust-heldout-repair",
        evaluator_version="eval-v1.0",
        cases=(
            {"case_id": "hid_zero_den", "args": [10, 0], "expected": 0},
            {"case_id": "hid_neg_den", "args": [10, -5], "expected": 0},
            {"case_id": "hid_zero_num", "args": [0, 7], "expected": 0},
            {"case_id": "hid_valid", "args": [7, 8], "expected": 87},
        ),
    ),
    "js-repair": HiddenSuiteSpec(
        lesson_id="js-repair",
        evaluator_version="eval-v1.0",
        cases=(
            {"case_id": "hid_empty", "args": [[]], "expected": 0},
            {"case_id": "hid_frac", "args": [[1, 2, 2]], "expected": 1.6667},
            {"case_id": "hid_neg", "args": [[-4, 10]], "expected": 3},
            {"case_id": "hid_single", "args": [[7.5]], "expected": 7.5},
        ),
    ),
    "js-heldout-repair": HiddenSuiteSpec(
        lesson_id="js-heldout-repair",
        evaluator_version="eval-v1.0",
        cases=(
            {"case_id": "hid_zero_tot", "args": [9, 0], "expected": 0},
            {"case_id": "hid_neg_tot", "args": [9, -3], "expected": 0},
            {"case_id": "hid_both_zero", "args": [0, 0], "expected": 0},
            {"case_id": "hid_third", "args": [1, 3], "expected": 0.3333},
        ),
    ),
    "web-chat-app": HiddenSuiteSpec(
        lesson_id="web-chat-app",
        evaluator_version="eval-v1.0",
        cases=(
            {
                "case_id": "hid_1_static_bundle_and_404s",
                "args": [[
                    {"project": "static_audit"},
                    {"method": "GET", "path": "/api/unknown", "project": "status_only"},
                    {"method": "GET", "path": "/api/rooms/nonexistent/messages", "project": "status_only"},
                ]],
                "expected": [
                    {
                        "html_status": 200,
                        "css_status": 200,
                        "js_status": 200,
                        "has_channels_ui": True,
                        "has_chat_composer": True,
                        "safe_dom_rendering": True,
                    },
                    {"status": 404},
                    {"status": 404},
                ],
            },
            {
                "case_id": "hid_2_multi_room_isolation_and_dup_409",
                "args": [[
                    {"method": "POST", "path": "/api/rooms", "json": {"name": "Design Lab", "topic": "UI"}, "project": "created_room"},
                    {"method": "POST", "path": "/api/rooms", "json": {"name": "Design Lab", "topic": "Dup"}, "project": "status_only"},
                    {"method": "POST", "path": "/api/rooms/design-lab/messages", "json": {"sender": "Ada", "text": "Mockup v2"}, "project": "posted_msg"},
                    {"method": "POST", "path": "/api/rooms/general/messages", "json": {"sender": "Bob", "text": "Hello general"}, "project": "posted_msg"},
                    {"method": "GET", "path": "/api/rooms/design-lab/messages", "project": "messages_texts"},
                    {"method": "GET", "path": "/api/rooms/general/messages", "project": "messages_texts"},
                ]],
                "expected": [
                    {"status": 201, "id": "design-lab"},
                    {"status": 409},
                    {"status": 201, "id": 1, "sender": "Ada", "text": "Mockup v2", "reply_to": None},
                    {"status": 201, "id": 2, "sender": "Bob", "text": "Hello general", "reply_to": None},
                    {"status": 200, "ids": [1], "texts": ["Mockup v2"]},
                    {"status": 200, "ids": [2], "texts": ["Hello general"]},
                ],
            },
            {
                "case_id": "hid_3_xss_quotes_and_bounds",
                "args": [[
                    {"method": "POST", "path": "/api/rooms/general/messages", "json": {"sender": "Eve", "text": "<img src=\"x\" onerror='pwn()'>"}, "project": "posted_msg"},
                    {"method": "POST", "path": "/api/rooms/general/messages", "json": {"sender": "Eve", "text": "X" * 1050}, "project": "status_only"},
                    {"method": "POST", "path": "/api/rooms", "json": {"name": "   "}, "project": "status_only"},
                ]],
                "expected": [
                    {"status": 201, "id": 1, "sender": "Eve", "text": "&lt;img src=&quot;x&quot; onerror=&#x27;pwn()&#x27;&gt;", "reply_to": None},
                    {"status": 400},
                    {"status": 400},
                ],
            },
            {
                "case_id": "hid_4_cross_room_reply_guard_and_cursor",
                "args": [[
                    {"method": "POST", "path": "/api/rooms/general/messages", "json": {"sender": "A", "text": "m1"}, "project": "posted_msg"},
                    {"method": "POST", "path": "/api/rooms/engineering/messages", "json": {"sender": "B", "text": "m2"}, "project": "posted_msg"},
                    {"method": "POST", "path": "/api/rooms/general/messages", "json": {"sender": "A", "text": "bad reply", "reply_to": 2}, "project": "status_only"},
                    {"method": "POST", "path": "/api/rooms/general/messages", "json": {"sender": "C", "text": "good reply", "reply_to": 1}, "project": "posted_msg"},
                    {"method": "GET", "path": "/api/rooms/general/messages", "query": "after_id=1", "project": "messages_texts"},
                ]],
                "expected": [
                    {"status": 201, "id": 1, "sender": "A", "text": "m1", "reply_to": None},
                    {"status": 201, "id": 2, "sender": "B", "text": "m2", "reply_to": None},
                    {"status": 400},
                    {"status": 201, "id": 3, "sender": "C", "text": "good reply", "reply_to": 1},
                    {"status": 200, "ids": [3], "texts": ["good reply"]},
                ],
            },
            {
                "case_id": "hid_5_multi_user_reactions",
                "args": [[
                    {"method": "POST", "path": "/api/rooms/general/messages", "json": {"sender": "Reina", "text": "Ship it"}, "project": "posted_msg"},
                    {"method": "POST", "path": "/api/messages/1/react", "json": {"user": "Alice", "emoji": "fire"}, "project": "reactions"},
                    {"method": "POST", "path": "/api/messages/1/react", "json": {"user": "Bob", "emoji": "fire"}, "project": "reactions"},
                    {"method": "POST", "path": "/api/messages/1/react", "json": {"user": "Alice", "emoji": "fire"}, "project": "reactions"},
                    {"method": "POST", "path": "/api/messages/999/react", "json": {"user": "Alice", "emoji": "fire"}, "project": "status_only"},
                ]],
                "expected": [
                    {"status": 201, "id": 1, "sender": "Reina", "text": "Ship it", "reply_to": None},
                    {"status": 200, "reactions": {"fire": ["Alice"]}},
                    {"status": 200, "reactions": {"fire": ["Alice", "Bob"]}},
                    {"status": 200, "reactions": {"fire": ["Bob"]}},
                    {"status": 404},
                ],
            },
            {
                "case_id": "hid_6_scoped_search",
                "args": [[
                    {"method": "POST", "path": "/api/rooms/general/messages", "json": {"sender": "Reina", "text": "Deploy alpha"}, "project": "posted_msg"},
                    {"method": "POST", "path": "/api/rooms/engineering/messages", "json": {"sender": "Vamp", "text": "Deploy beta"}, "project": "posted_msg"},
                    {"method": "GET", "path": "/api/search", "query": "q=deploy", "project": "search_ids"},
                    {"method": "GET", "path": "/api/search", "query": "q=deploy&room_id=engineering", "project": "search_ids"},
                ]],
                "expected": [
                    {"status": 201, "id": 1, "sender": "Reina", "text": "Deploy alpha", "reply_to": None},
                    {"status": 201, "id": 2, "sender": "Vamp", "text": "Deploy beta", "reply_to": None},
                    {"status": 200, "ids": [1, 2]},
                    {"status": 200, "ids": [2]},
                ],
            },
        ),
    ),
    "web-chat-app-heldout": HiddenSuiteSpec(
        lesson_id="web-chat-app-heldout",
        evaluator_version="eval-v1.0",
        cases=(
            {
                "case_id": "hid_1_incident_isolation_and_dup",
                "args": [[
                    {"method": "POST", "path": "/api/rooms", "json": {"name": "Postmortems", "topic": "RCAs"}, "project": "created_room"},
                    {"method": "POST", "path": "/api/rooms", "json": {"name": "Postmortems", "topic": "Dup"}, "project": "status_only"},
                    {"method": "POST", "path": "/api/rooms/incidents/messages", "json": {"sender": "Reina", "text": "Mitigated <svg onload=1>"}, "project": "posted_msg"},
                    {"method": "POST", "path": "/api/messages/1/react", "json": {"user": "Oncall", "emoji": "ok"}, "project": "reactions"},
                    {"method": "POST", "path": "/api/messages/1/react", "json": {"user": "Oncall", "emoji": "ok"}, "project": "reactions"},
                    {"method": "GET", "path": "/api/search", "query": "q=mitigated&room_id=incidents", "project": "search_ids"},
                ]],
                "expected": [
                    {"status": 201, "id": "postmortems"},
                    {"status": 409},
                    {"status": 201, "id": 1, "sender": "Reina", "text": "Mitigated &lt;svg onload=1&gt;", "reply_to": None},
                    {"status": 200, "reactions": {"ok": ["Oncall"]}},
                    {"status": 200, "reactions": {}},
                    {"status": 200, "ids": [1]},
                ],
            },
            {
                "case_id": "hid_2_handoff_cursor_and_static_safety",
                "args": [[
                    {"project": "static_audit"},
                    {"method": "POST", "path": "/api/rooms/handoff/messages", "json": {"sender": "DayShift", "text": "All green"}, "project": "posted_msg"},
                    {"method": "POST", "path": "/api/rooms/handoff/messages", "json": {"sender": "NightShift", "text": "Ack", "reply_to": 1}, "project": "posted_msg"},
                    {"method": "GET", "path": "/api/rooms/handoff/messages", "query": "after_id=1", "project": "messages_texts"},
                ]],
                "expected": [
                    {
                        "html_status": 200,
                        "css_status": 200,
                        "js_status": 200,
                        "has_channels_ui": True,
                        "has_chat_composer": True,
                        "safe_dom_rendering": True,
                    },
                    {"status": 201, "id": 1, "sender": "DayShift", "text": "All green", "reply_to": None},
                    {"status": 201, "id": 2, "sender": "NightShift", "text": "Ack", "reply_to": 1},
                    {"status": 200, "ids": [2], "texts": ["Ack"]},
                ],
            },
        ),
    ),
}


def get_lesson_spec(lesson_id: str) -> LessonSpec:
    if lesson_id not in LESSON_CATALOG:
        raise KeyError(f"unknown lesson_id {lesson_id!r}; available: {sorted(LESSON_CATALOG)}")
    return LESSON_CATALOG[lesson_id]

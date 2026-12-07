#!/usr/bin/env python3
"""Unprivileged In-Sandbox Worker Entrypoint for VampShell & Guardian.

Staged into a read-only bootstrap directory (`VAMPSHELL_READONLY_DIR`) before the
sandbox process spawns, so guest code inside the zero-capability Windows NT
AppContainer (or POSIX Landlock/rlimit sandbox) cannot modify the harness or
the `sitecustomize.py` quota hooks.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SCRATCH_ROOT = Path(os.environ.get("VAMPSHELL_SCRATCH_ROOT", "/scratch")).resolve()
READONLY_DIR = Path(os.environ.get("VAMPSHELL_READONLY_DIR", str(Path(__file__).resolve().parent))).resolve()
WORK_DIR = SCRATCH_ROOT / "work"
BIN_DIR = SCRATCH_ROOT / "bin"
TMP_DIR = SCRATCH_ROOT / "tmp"

PYTHON_BIN = os.environ.get("VAMPSHELL_PYTHON_BIN", sys.executable)
RUSTC_BIN = os.environ.get("VAMPSHELL_RUSTC_BIN", "rustc")
NODE_BIN = os.environ.get("VAMPSHELL_NODE_BIN", "node")

MAX_STDIN_BYTES = 262_144
MAX_STAGE_FILE_BYTES = 65_536
MAX_FILES = 16
MAX_CASES = 64
MAX_STDIO_CAPTURE = 32_768


def _safe_rel_path(rel: str) -> Path:
    if not isinstance(rel, str) or not rel or "\x00" in rel or rel.startswith(("/", "\\")):
        raise ValueError(f"invalid relative path: {rel!r}")
    norm = Path(rel)
    if norm.is_absolute() or any(part in ("..", "") for part in norm.parts):
        raise ValueError(f"path traversal rejected: {rel!r}")
    resolved = (WORK_DIR / norm).resolve()
    work_resolved = WORK_DIR.resolve()
    if resolved != work_resolved and work_resolved not in resolved.parents:
        raise ValueError(f"path escapes workdir: {rel!r}")
    return resolved


def _stage_files(files: dict) -> list[str]:
    if not isinstance(files, dict) or len(files) > MAX_FILES:
        raise ValueError("invalid files map")
    written: list[str] = []
    for rel, content in files.items():
        if not isinstance(content, str):
            raise ValueError(f"file content must be utf-8 string: {rel!r}")
        raw = content.encode("utf-8")
        if len(raw) > MAX_STAGE_FILE_BYTES:
            raise ValueError(f"file exceeds byte limit: {rel!r}")
        dest = _safe_rel_path(rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        written.append(rel)
    return written


def _child_env(limits: dict) -> dict[str, str]:
    max_fsize = max(65_536, int(limits.get("max_file_bytes", 8 * 1024 * 1024)))
    max_nofile = max(16, int(limits.get("max_open_files", 256)))
    env = {
        "PATH": os.environ.get("VAMPSHELL_SAFE_PATH", os.environ.get("PATH", "")),
        "HOME": str(SCRATCH_ROOT),
        "TMPDIR": str(TMP_DIR),
        "TEMP": str(TMP_DIR),
        "TMP": str(TMP_DIR),
        "PYTHONPATH": str(READONLY_DIR),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "VAMPSHELL_SCRATCH_ROOT": str(SCRATCH_ROOT),
        "VAMPSHELL_READONLY_DIR": str(READONLY_DIR),
        "VAMPSHELL_MAX_FILE_BYTES": str(max_fsize),
        "VAMPSHELL_MAX_OPEN_FILES": str(max_nofile),
        "VAMPSHELL_ENFORCE_QUOTAS": "1",
    }
    if os.name == "nt":
        for sys_key in ("SystemDrive", "SystemRoot", "WINDIR", "ComSpec", "PATHEXT", "ProgramData", "ALLUSERSPROFILE"):
            if sys_key in os.environ:
                env[sys_key] = os.environ[sys_key]
        env["USERPROFILE"] = str(SCRATCH_ROOT)
        env["LOCALAPPDATA"] = str(TMP_DIR)
        env["APPDATA"] = str(TMP_DIR)
    else:
        env["LANG"] = "C.UTF-8"
    return env


def _apply_posix_rlimits(limits: dict) -> None:
    if os.name == "nt":
        return
    import resource
    cpu_s = max(1, int(math.ceil(float(limits.get("cpu_seconds", 4)))))
    fsize_b = max(65_536, int(limits.get("max_file_bytes", 8 * 1024 * 1024)))
    nofile = max(16, int(limits.get("max_open_files", 64)))
    for rtype, val in (
        (resource.RLIMIT_CPU, (cpu_s, cpu_s)),
        (resource.RLIMIT_FSIZE, (fsize_b, fsize_b)),
        (resource.RLIMIT_NOFILE, (nofile, nofile)),
    ):
        try:
            resource.setrlimit(rtype, val)
        except Exception:
            pass


PYTHON_RUNNER_SCRIPT = r"""
import importlib.util
import json
import math
import os
import sys
import traceback

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

def encode_typed(val):
    if val is None:
        return {"__type__": "none", "value": None}
    if isinstance(val, bool):
        return {"__type__": "bool", "value": bool(val)}
    if isinstance(val, int):
        return {"__type__": "int", "value": int(val)}
    if isinstance(val, float):
        if math.isnan(val):
            return {"__type__": "nan", "value": "NaN"}
        if math.isinf(val):
            return {"__type__": "inf", "value": "+Inf" if val > 0 else "-Inf"}
        return {"__type__": "float", "value": float(val)}
    if isinstance(val, str):
        return {"__type__": "str", "value": val[:8192]}
    if isinstance(val, tuple):
        return {"__type__": "tuple", "value": [encode_typed(x) for x in val[:256]]}
    if isinstance(val, list):
        return {"__type__": "list", "value": [encode_typed(x) for x in val[:256]]}
    if isinstance(val, dict):
        return {"__type__": "dict", "value": [[encode_typed(k), encode_typed(v)] for k, v in list(val.items())[:256]]}
    return {"__type__": "repr", "value": repr(val)[:4096]}

spec_payload = json.loads(sys.stdin.read())
module_path = spec_payload["module_path"]
entrypoint = spec_payload["entrypoint"]
cases = spec_payload["cases"]

try:
    mod_spec = importlib.util.spec_from_file_location("candidate_mod", module_path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
except Exception as exc:
    sys.stdout.write(json.dumps({
        "load_ok": False,
        "error_type": type(exc).__name__,
        "error": str(exc)[:1024],
        "traceback": traceback.format_exc()[-2048:],
        "results": [],
    }))
    sys.exit(0)

if not hasattr(mod, entrypoint):
    sys.stdout.write(json.dumps({
        "load_ok": False,
        "error_type": "AttributeError",
        "error": f"entrypoint {entrypoint!r} not found in {module_path}",
        "results": [],
    }))
    sys.exit(0)

fn = getattr(mod, entrypoint)
results = []
for c in cases:
    cid = c.get("case_id", "")
    args = c.get("args", [])
    kwargs = c.get("kwargs", {})
    try:
        out = fn(*args, **kwargs)
        results.append({
            "case_id": cid,
            "ok": True,
            "typed_output": encode_typed(out),
            "error_type": None,
            "error": None,
        })
    except Exception as exc:
        results.append({
            "case_id": cid,
            "ok": False,
            "typed_output": None,
            "error_type": type(exc).__name__,
            "error": str(exc)[:512],
        })

sys.stdout.write(json.dumps({"load_ok": True, "results": results}))
"""


JS_RUNNER_SCRIPT = r"""
const fs = require('fs');
const path = require('path');

function encodeTyped(val) {
  if (val === null || val === undefined) return { __type__: 'none', value: null };
  if (typeof val === 'boolean') return { __type__: 'bool', value: val };
  if (typeof val === 'number') {
    if (Number.isNaN(val)) return { __type__: 'nan', value: 'NaN' };
    if (!Number.isFinite(val)) return { __type__: 'inf', value: val > 0 ? '+Inf' : '-Inf' };
    if (Number.isInteger(val)) return { __type__: 'int', value: val };
    return { __type__: 'float', value: val };
  }
  if (typeof val === 'string') return { __type__: 'str', value: val.slice(0, 8192) };
  if (Array.isArray(val)) return { __type__: 'list', value: val.slice(0, 256).map(encodeTyped) };
  if (typeof val === 'object') {
    const entries = Object.entries(val).slice(0, 256).map(([k, v]) => [encodeTyped(k), encodeTyped(v)]);
    return { __type__: 'dict', value: entries };
  }
  return { __type__: 'repr', value: String(val).slice(0, 4096) };
}

const payload = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
let mod;
try {
  mod = require(path.resolve(payload.module_path));
} catch (err) {
  process.stdout.write(JSON.stringify({
    load_ok: false,
    error_type: err && err.name ? err.name : 'Error',
    error: String(err && err.message ? err.message : err).slice(0, 1024),
    results: [],
  }));
  process.exit(0);
}

const fn = typeof mod === 'function' ? mod : mod[payload.entrypoint];
if (typeof fn !== 'function') {
  process.stdout.write(JSON.stringify({
    load_ok: false,
    error_type: 'TypeError',
    error: `entrypoint ${payload.entrypoint} is not a function`,
    results: [],
  }));
  process.exit(0);
}

const results = [];
for (const c of payload.cases) {
  try {
    const out = fn(...(c.args || []));
    results.push({
      case_id: c.case_id || '',
      ok: true,
      typed_output: encodeTyped(out),
      error_type: null,
      error: null,
    });
  } catch (err) {
    results.push({
      case_id: c.case_id || '',
      ok: false,
      typed_output: null,
      error_type: err && err.name ? err.name : 'Error',
      error: String(err && err.message ? err.message : err).slice(0, 512),
    });
  }
}
process.stdout.write(JSON.stringify({ load_ok: true, results }));
"""


def _run_subprocess(cmd: list[str], stdin_text: str, timeout_s: float, limits: dict) -> dict:
    t0 = time.monotonic()
    kwargs: dict = {}
    if os.name != "nt":
        kwargs["preexec_fn"] = lambda: _apply_posix_rlimits(limits)
    else:
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

    try:
        proc = subprocess.run(
            cmd,
            input=stdin_text.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(WORK_DIR),
            env=_child_env(limits),
            timeout=max(0.2, float(timeout_s)),
            check=False,
            **kwargs,
        )
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
        stdout_b = proc.stdout[:MAX_STDIO_CAPTURE]
        stderr_b = proc.stderr[:MAX_STDIO_CAPTURE]
        output_truncated = len(proc.stdout) > MAX_STDIO_CAPTURE or len(proc.stderr) > MAX_STDIO_CAPTURE
        return {
            "timed_out": False,
            "returncode": proc.returncode,
            "stdout": stdout_b.decode("utf-8", errors="replace"),
            "stderr": stderr_b.decode("utf-8", errors="replace"),
            "output_truncated": output_truncated,
            "elapsed_ms": elapsed_ms,
        }
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
        out_b = (exc.stdout or b"")[:MAX_STDIO_CAPTURE]
        err_b = (exc.stderr or b"")[:MAX_STDIO_CAPTURE]
        return {
            "timed_out": True,
            "returncode": -9,
            "stdout": out_b.decode("utf-8", errors="replace"),
            "stderr": err_b.decode("utf-8", errors="replace"),
            "output_truncated": False,
            "elapsed_ms": elapsed_ms,
        }


def _handle_python_cases(req: dict, limits: dict, timeout_s: float) -> dict:
    _stage_files(req.get("files", {}))
    entry_file = str(_safe_rel_path(req.get("entry_file", "solution.py")))
    entrypoint = str(req["entrypoint"])
    cases = list(req.get("cases", []))[:MAX_CASES]
    runner_file = TMP_DIR / "_py_runner.py"
    runner_file.write_text(PYTHON_RUNNER_SCRIPT, encoding="utf-8")
    payload = json.dumps({"module_path": entry_file, "entrypoint": entrypoint, "cases": cases})
    sub = _run_subprocess([PYTHON_BIN, "-s", "-B", str(runner_file)], payload, timeout_s, limits)
    if sub["timed_out"]:
        return {"status": "timed_out", **sub}
    if sub["output_truncated"]:
        return {"status": "output_limit_exceeded", **sub}
    if sub["returncode"] != 0:
        return {"status": "runtime_error", **sub}
    try:
        parsed = json.loads(sub["stdout"])
    except Exception:
        return {"status": "runner_parse_error", **sub}
    return {"status": "ok", "runner": parsed, **sub}


def _handle_js_cases(req: dict, limits: dict, timeout_s: float) -> dict:
    _stage_files(req.get("files", {}))
    entry_file = str(_safe_rel_path(req.get("entry_file", "solution.js")))
    entrypoint = str(req["entrypoint"])
    cases = list(req.get("cases", []))[:MAX_CASES]
    runner_file = TMP_DIR / "_js_runner.js"
    spec_file = TMP_DIR / "_js_spec.json"
    runner_file.write_text(JS_RUNNER_SCRIPT, encoding="utf-8")
    spec_file.write_text(
        json.dumps({"module_path": entry_file, "entrypoint": entrypoint, "cases": cases}),
        encoding="utf-8",
    )
    sub = _run_subprocess(
        [NODE_BIN, "--disallow-code-generation-from-strings", str(runner_file), str(spec_file)],
        "",
        timeout_s,
        limits,
    )
    if sub["timed_out"]:
        return {"status": "timed_out", **sub}
    if sub["output_truncated"]:
        return {"status": "output_limit_exceeded", **sub}
    if sub["returncode"] != 0:
        return {"status": "runtime_error", **sub}
    try:
        parsed = json.loads(sub["stdout"])
    except Exception:
        return {"status": "runner_parse_error", **sub}
    return {"status": "ok", "runner": parsed, **sub}


def _build_rust_harness(entrypoint: str, signature_kind: str, cases: list[dict]) -> str:
    lines = [
        '#[path = "../work/src/lib.rs"]',
        "mod candidate;",
        "use std::panic::{catch_unwind, AssertUnwindSafe};",
        "",
        "fn main() {",
        '    let mut out = String::from("{\\"load_ok\\":true,\\"results\\":[");',
    ]
    for idx, c in enumerate(cases[:MAX_CASES]):
        raw_cid = "".join(ch for ch in str(c.get("case_id", f"c{idx}")) if ch.isalnum() or ch in ("_", "-"))
        args = c.get("args", [])
        if signature_kind == "slice_i64_to_i64":
            vec_vals = ", ".join(f"{int(x)}i64" for x in args[0])
            call_expr = f"candidate::{entrypoint}(&[{vec_vals}])"
            fmt_ok = 'format!("{{\\"__type__\\":\\"int\\",\\"value\\":{}}}", val)'
        elif signature_kind == "two_i64_to_i64":
            a0 = int(args[0])
            a1 = int(args[1])
            call_expr = f"candidate::{entrypoint}({a0}i64, {a1}i64)"
            fmt_ok = 'format!("{{\\"__type__\\":\\"int\\",\\"value\\":{}}}", val)'
        elif signature_kind == "slice_i64_to_vec_i64":
            vec_vals = ", ".join(f"{int(x)}i64" for x in args[0])
            call_expr = f"candidate::{entrypoint}(&[{vec_vals}])"
            fmt_ok = (
                "{"
                ' let elems: Vec<String> = val.iter().map(|v| format!("{{\\"__type__\\":\\"int\\",\\"value\\":{}}}", v)).collect();'
                ' format!("{{\\"__type__\\":\\"list\\",\\"value\\":[{}]}}", elems.join(","))'
                " }"
            )
        else:
            raise ValueError(f"unsupported rust signature_kind: {signature_kind!r}")

        comma = "," if idx > 0 else ""
        lines.extend([
            f'    out.push_str("{comma}");',
            f"    match catch_unwind(AssertUnwindSafe(|| {call_expr})) {{",
            "        Ok(val) => {",
            f"            let typed = {fmt_ok};",
            f'            out.push_str("{{\\"case_id\\":\\"{raw_cid}\\",\\"ok\\":true,\\"typed_output\\":");',
            "            out.push_str(&typed);",
            '            out.push_str(",\\"error_type\\":null,\\"error\\":null}");',
            "        }",
            "        Err(panic_err) => {",
            '            let msg = if let Some(s) = panic_err.downcast_ref::<&str>() { (*s).to_string() }',
            '                      else if let Some(s) = panic_err.downcast_ref::<String>() { s.clone() }',
            '                      else { String::from("panic") };',
            '            let clean = msg.replace(\'\\\\\', "/").replace(\'"\', "\'").replace(\'\\n\', " ");',
            f'            out.push_str("{{\\"case_id\\":\\"{raw_cid}\\",\\"ok\\":false,\\"typed_output\\":null,\\"error_type\\":\\"Panic\\",\\"error\\":\\"");',
            "            out.push_str(&clean);",
            '            out.push_str("\\"}");',
            "        }",
            "    }",
        ])
    lines.extend([
        '    out.push_str("]}");',
        '    println!("{}", out);',
        "}",
    ])
    return "\n".join(lines) + "\n"


def _handle_rust_cases(req: dict, limits: dict, timeout_s: float) -> dict:
    _stage_files(req.get("files", {}))
    _safe_rel_path(req.get("entry_file", "src/lib.rs"))
    entrypoint = str(req["entrypoint"])
    sig_kind = str(req.get("signature_kind", "slice_i64_to_i64"))
    cases = list(req.get("cases", []))[:MAX_CASES]

    harness_path = TMP_DIR / "driver.rs"
    bin_path = BIN_DIR / ("runner.exe" if os.name == "nt" else "runner")
    harness_path.write_text(_build_rust_harness(entrypoint, sig_kind, cases), encoding="utf-8")

    compile_limits = {
        **limits,
        "max_file_bytes": max(int(limits.get("max_file_bytes", 8_388_608)), 33_554_432),
        "max_open_files": max(int(limits.get("max_open_files", 256)), 256),
    }
    comp = _run_subprocess(
        [RUSTC_BIN, "--edition=2021", "--error-format=short", "-Awarnings", "-C", "strip=symbols", "-o", str(bin_path), str(harness_path)],
        "",
        max(timeout_s, 10.0),
        compile_limits,
    )
    if comp["timed_out"]:
        return {"status": "timed_out", "stage": "compile", **comp}
    if comp["returncode"] != 0:
        return {
            "status": "ok",
            "compile_ms": comp["elapsed_ms"],
            "runner": {
                "load_ok": False,
                "error_type": "CompileError",
                "error": comp["stderr"][:1536] or comp["stdout"][:1536],
                "results": [],
            },
            **comp,
        }

    run_sub = _run_subprocess([str(bin_path)], "", timeout_s, limits)
    run_sub["compile_ms"] = comp["elapsed_ms"]
    if run_sub["timed_out"]:
        return {"status": "timed_out", "stage": "run", **run_sub}
    if run_sub["output_truncated"]:
        return {"status": "output_limit_exceeded", **run_sub}
    if run_sub["returncode"] != 0:
        return {"status": "runtime_error", **run_sub}
    try:
        parsed = json.loads(run_sub["stdout"])
    except Exception:
        return {"status": "runner_parse_error", **run_sub}
    return {"status": "ok", "runner": parsed, **run_sub}


def _handle_sandbox_expr(req: dict, limits: dict, timeout_s: float) -> dict:
    code = str(req.get("code", ""))
    inputs = req.get("inputs", {})
    max_steps = max(50, int(req.get("max_steps", 2000)))
    max_output_chars = max(128, int(req.get("max_output_chars", 4096)))

    wrapper = TMP_DIR / "_sandbox_exec.py"
    wrapper.write_text(
        r"""
import ast, copy, json, sys

ALLOWED_NODES = (
    ast.Module, ast.Assign, ast.AugAssign, ast.Expr, ast.Return, ast.FunctionDef, ast.arguments, ast.arg,
    ast.If, ast.For, ast.While, ast.Break, ast.Continue, ast.Pass,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.Name, ast.Load, ast.Store, ast.Constant, ast.Attribute,
    ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Subscript, ast.Slice,
    ast.Call, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp, ast.IfExp, ast.comprehension,
)
SAFE_METHODS = frozenset({"append", "extend", "pop", "get", "keys", "values", "items", "add", "update"})
SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
    "range": lambda *a: range(*a) if len(range(*a)) <= 1000 else (_ for _ in ()).throw(RuntimeError("range exceeds limit")),
    "sorted": sorted, "round": round, "int": int, "float": float, "bool": bool,
    "list": list, "tuple": tuple, "set": set, "dict": dict, "enumerate": enumerate,
    "zip": zip, "all": all, "any": any,
}

class FuelTransformer(ast.NodeTransformer):
    def _tick(self):
        return ast.Expr(value=ast.Call(func=ast.Name(id="_sandbox_tick", ctx=ast.Load()), args=[], keywords=[]))
    def visit_For(self, node):
        self.generic_visit(node); node.body.insert(0, self._tick()); return node
    def visit_While(self, node):
        self.generic_visit(node); node.body.insert(0, self._tick()); return node
    def visit_FunctionDef(self, node):
        self.generic_visit(node); node.body.insert(0, self._tick()); return node

payload = json.loads(sys.stdin.read())
code = payload["code"]
inputs = payload["inputs"]
max_steps = payload["max_steps"]
max_output_chars = payload["max_output_chars"]

try:
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise PermissionError(f"disallowed AST construct in sandbox: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise PermissionError("dunder identifiers are prohibited in sandbox")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in SAFE_METHODS:
                raise PermissionError(f"disallowed attribute access in sandbox: {node.attr}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id.startswith("_"):
                    raise PermissionError("internal helper calls are prohibited in sandbox")
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr not in SAFE_METHODS:
                    raise PermissionError(f"disallowed method call in sandbox: {node.func.attr}")
            else:
                raise PermissionError("indirect callable expressions are prohibited in sandbox")

    inst = FuelTransformer().visit(copy.deepcopy(tree))
    ast.fix_missing_locations(inst)
    steps = {"count": 0}
    def _tick():
        steps["count"] += 1
        if steps["count"] > max_steps:
            raise RuntimeError("sandbox computational fuel limit exceeded")
    env_g = {"__builtins__": dict(SAFE_BUILTINS), "_sandbox_tick": _tick}
    env_l = copy.deepcopy(inputs or {})
    exec(compile(inst, "<cpe_sandbox>", "exec"), env_g, env_l)
    res = env_l.get("result")
    if len(repr(res)) > max_output_chars:
        raise RuntimeError("sandbox output size limit exceeded")
    sys.stdout.write(json.dumps({"ok": True, "result": res, "steps_used": steps["count"]}))
except Exception as exc:
    sys.stdout.write(json.dumps({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}))
""",
        encoding="utf-8",
    )
    payload = json.dumps({
        "code": code,
        "inputs": inputs,
        "max_steps": max_steps,
        "max_output_chars": max_output_chars,
    })
    sub = _run_subprocess([PYTHON_BIN, "-s", "-B", str(wrapper)], payload, timeout_s, limits)
    if sub["timed_out"]:
        return {"status": "timed_out", **sub}
    try:
        parsed = json.loads(sub["stdout"])
    except Exception:
        return {"status": "runtime_error", **sub}
    return {"status": "ok", "sandbox": parsed, **sub}


def main() -> int:
    for d in (WORK_DIR, BIN_DIR, TMP_DIR):
        d.mkdir(parents=True, exist_ok=True)

    raw_in = sys.stdin.buffer.read(MAX_STDIN_BYTES + 1)
    if len(raw_in) > MAX_STDIN_BYTES:
        sys.stdout.write(json.dumps({"status": "input_limit_exceeded"}))
        return 0

    try:
        req = json.loads(raw_in.decode("utf-8-sig"))
    except Exception as exc:
        sys.stdout.write(json.dumps({"status": "bad_request", "error": str(exc)[:256]}))
        return 0

    mode = str(req.get("mode", ""))
    language = str(req.get("language", "python")).lower()
    limits = req.get("limits", {}) or {}
    timeout_s = min(30.0, max(0.2, float(limits.get("wall_seconds", 4.0))))

    try:
        if mode == "probe_toolchains":
            out = {}
            for name, cmd in (
                ("python", [PYTHON_BIN, "--version"]),
                ("rust", [RUSTC_BIN, "--version"]),
                ("javascript", [NODE_BIN, "--version"]),
            ):
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
                out[name] = (p.stdout.strip() or p.stderr.strip())
            res = {"status": "ok", "toolchains": out}
        elif mode == "sandbox_expr":
            res = _handle_sandbox_expr(req, limits, timeout_s)
        elif mode in ("run_cases", "evaluate_io"):
            if language == "python":
                res = _handle_python_cases(req, limits, timeout_s)
            elif language == "javascript":
                res = _handle_js_cases(req, limits, timeout_s)
            elif language == "rust":
                res = _handle_rust_cases(req, limits, timeout_s)
            else:
                res = {"status": "unsupported_language", "language": language}
        elif mode == "containment_fixture":
            script = str(req.get("script", ""))
            probe_file = WORK_DIR / "_probe.py"
            probe_file.write_text(script, encoding="utf-8")
            res = _run_subprocess([PYTHON_BIN, "-s", "-B", str(probe_file)], "", timeout_s, limits)
            res["status"] = "timed_out" if res["timed_out"] else ("output_limit_exceeded" if res["output_truncated"] else "ok")
        else:
            res = {"status": "unknown_mode", "mode": mode}
    except Exception as exc:
        res = {"status": "worker_exception", "error_type": type(exc).__name__, "error": str(exc)[:512]}
    finally:
        for d in (WORK_DIR, BIN_DIR, TMP_DIR):
            shutil.rmtree(d, ignore_errors=True)

    sys.stdout.write(json.dumps(res, allow_nan=False))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

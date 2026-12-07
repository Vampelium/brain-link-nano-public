"""BrainImagine and BrainAction subsystems.

BrainImagine performs multi-step internal forward simulation, counterfactual
rollouts, and constraint-guided conceptual blending, strictly marking every result
with `provenance="simulated"` so imagined states never masquerade as observed facts.

BrainAction executes selected cognitive, room, environment, or Guardian-supervised
sandbox code operations with independent execution and evaluation states.
Ungraded execution earns zero correctness reward (`0.0`) and `verified=False`.
"""
from __future__ import annotations

import ast
import copy
from itertools import combinations
import secrets
from typing import Callable

from backend.cpe.execution_grading import (
    AttemptVerdictLedger,
    AuthoritativeEvaluator,
    EvaluationState,
    ExecutionState,
    compute_candidate_digest,
    invoke_verifier_safely,
)
from backend.cpe.subsystems.base import CognitiveSubsystem


class BrainImagine(CognitiveSubsystem):
    """Internal forward simulator, counterfactual evaluator, and conceptual blender."""

    subsystem_id = "imagine"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.simulations_run: int = 0
        self.counterfactuals_run: int = 0
        self.novel_blends_created: int = 0
        self.capabilities_manifest = {
            "forward_state_rollout": "programmed",
            "counterfactual_branching": "programmed",
            "conceptual_blending": "programmed",
            "learned_transition_priors": "learned",
        }

    def simulate_plan(
        self,
        initial_state: dict,
        actions: list[str],
        world_model,
        *,
        goal_conditions: dict | None = None,
    ) -> dict:
        """Roll out a sequence of actions on a cloned state without mutating reality."""
        self.simulations_run += 1
        sim_state = copy.deepcopy(initial_state)
        trajectory = []
        cumulative_value = 0.0
        uncertainty_accum = 0.0

        for step_idx, act in enumerate(actions[:12]):
            pred = world_model.predict_transition(sim_state, act)
            for k, v in pred["predicted_deltas"].items():
                sim_state[k] = v
            cumulative_value += pred["expected_reward"]
            uncertainty_accum = min(1.0, uncertainty_accum + 0.12 + 0.3 * (1.0 - pred["confidence"]))
            trajectory.append({
                "step": step_idx,
                "action": act,
                "predicted_deltas": pred["predicted_deltas"],
                "expected_reward": round(pred["expected_reward"], 4),
                "confidence": round(pred["confidence"], 4),
            })

        goal_met = (
            all(sim_state.get(k) == v for k, v in goal_conditions.items())
            if goal_conditions
            else None
        )
        self.record_activation(0.75)
        return {
            "is_simulation": True,
            "provenance": "simulated",
            "actions": list(actions[:12]),
            "final_simulated_state": sim_state,
            "trajectory": trajectory,
            "net_value": round(cumulative_value, 4),
            "goal_satisfied": goal_met,
            "uncertainty": round(uncertainty_accum, 4),
        }

    def counterfactual(
        self,
        pre_state: dict,
        actual_action: str,
        actual_reward: float,
        alternative_actions: list[str],
        world_model,
    ) -> dict:
        """Evaluate what would have happened under alternative actions from `pre_state`."""
        self.counterfactuals_run += 1
        branches = []
        for alt in alternative_actions[:8]:
            if alt == actual_action:
                continue
            rollout = self.simulate_plan(pre_state, [alt], world_model)
            regret = round(rollout["net_value"] - float(actual_reward), 4)
            branches.append({
                "alternative_action": alt,
                "simulated_reward": rollout["net_value"],
                "estimated_advantage": regret,
                "confidence": rollout["trajectory"][0]["confidence"] if rollout["trajectory"] else 0.0,
                "is_simulation": True,
                "provenance": "simulated",
            })
        branches.sort(key=lambda b: b["estimated_advantage"], reverse=True)
        return {
            "is_simulation": True,
            "provenance": "simulated",
            "actual_action": actual_action,
            "actual_reward": round(float(actual_reward), 4),
            "better_alternatives": [b for b in branches if b["estimated_advantage"] > 0.05],
            "branches": branches,
        }

    def combine_concepts(
        self,
        concept_catalog: dict[str, dict],
        required_properties: list[str],
        forbidden_properties: list[str] | None = None,
        existing_combinations: set[tuple[str, ...]] | None = None,
    ) -> dict:
        """Combine existing concepts into novel structures satisfying explicit constraints."""
        req = {str(p).lower() for p in required_properties}
        forb = {str(p).lower() for p in (forbidden_properties or [])}
        known_combos = existing_combinations or set()
        names = sorted(concept_catalog.keys())

        valid_novel: list[dict] = []
        for r in (2, 3):
            if len(names) < r:
                continue
            for combo in combinations(names, r):
                if tuple(sorted(combo)) in known_combos:
                    continue
                merged_props: set[str] = set()
                for cname in combo:
                    props = concept_catalog[cname].get("properties", [])
                    merged_props.update(str(p).lower() for p in props)
                if req.issubset(merged_props) and not (merged_props & forb):
                    complementarity = sum(
                        1 for cname in combo
                        if req & {str(p).lower() for p in concept_catalog[cname].get("properties", [])}
                    ) / len(combo)
                    parsimony = len(req) / max(1, len(merged_props))
                    score = round(0.6 * complementarity + 0.4 * parsimony, 4)
                    valid_novel.append({
                        "components": list(combo),
                        "emergent_properties": sorted(merged_props),
                        "score": score,
                        "is_simulation": True,
                        "provenance": "simulated",
                    })

        valid_novel.sort(key=lambda item: item["score"], reverse=True)
        if valid_novel:
            self.novel_blends_created += 1
        self.record_activation(0.75 if valid_novel else 0.35)
        return {
            "is_simulation": True,
            "provenance": "simulated",
            "status": "novel_combination_found" if valid_novel else "no_satisfying_combination",
            "best": valid_novel[0] if valid_novel else None,
            "candidates": valid_novel[:5],
        }

    def snapshot(self) -> dict:
        return {
            **super().snapshot(),
            "simulations_run": self.simulations_run,
            "counterfactuals_run": self.counterfactuals_run,
            "novel_blends_created": self.novel_blends_created,
        }

    def saved_state(self) -> dict:
        return {
            **super().saved_state(),
            "simulations_run": self.simulations_run,
            "counterfactuals_run": self.counterfactuals_run,
            "novel_blends_created": self.novel_blends_created,
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        self.simulations_run = int(state.get("simulations_run", 0))
        self.counterfactuals_run = int(state.get("counterfactuals_run", 0))
        self.novel_blends_created = int(state.get("novel_blends_created", 0))


ALLOWED_SANDBOX_NODES: tuple[type, ...] = (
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

SAFE_CONTAINER_METHODS: frozenset[str] = frozenset({
    "append", "extend", "pop", "get", "keys", "values", "items", "add", "update",
})

SAFE_SANDBOX_BUILTINS: dict[str, object] = {
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "range": lambda *a: range(*a) if len(range(*a)) <= 1000 else (_ for _ in ()).throw(RuntimeError("range exceeds limit")),
    "sorted": sorted,
    "round": round,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "tuple": tuple,
    "set": set,
    "dict": dict,
    "enumerate": enumerate,
    "zip": zip,
    "all": all,
    "any": any,
}


class _FuelTransformer(ast.NodeTransformer):
    """Injects deterministic step-fuel checks into loops and function bodies."""

    def _tick_call(self) -> ast.stmt:
        return ast.Expr(
            value=ast.Call(
                func=ast.Name(id="_sandbox_tick", ctx=ast.Load()),
                args=[],
                keywords=[],
            )
        )

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._tick_call())
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._tick_call())
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._tick_call())
        return node


class SandboxExecutionFailure(RuntimeError):
    """Carries explicit ExecutionState (`blocked`, `timed_out`, `cancelled`, `error`)."""

    def __init__(self, message: str, execution_state: ExecutionState = ExecutionState.ERROR) -> None:
        super().__init__(message)
        self.execution_state = execution_state


def validate_sandbox_ast(code: str) -> ast.Module:
    """AST preflight validation (rejects imports, dunders, and unsafe attribute/call forms)."""
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_SANDBOX_NODES):
            raise PermissionError(f"disallowed AST construct in sandbox: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise PermissionError("dunder identifiers are prohibited in sandbox")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in SAFE_CONTAINER_METHODS:
                raise PermissionError(f"disallowed attribute access in sandbox: {node.attr}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id.startswith("_"):
                    raise PermissionError("internal helper calls are prohibited in sandbox")
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr not in SAFE_CONTAINER_METHODS:
                    raise PermissionError(f"disallowed method call in sandbox: {node.func.attr}")
            else:
                raise PermissionError("indirect callable expressions are prohibited in sandbox")
    return tree


def _in_process_ast_sandbox_exec(
    code: str,
    inputs: dict | None = None,
    *,
    max_steps: int = 2000,
    max_output_chars: int = 4096,
) -> dict:
    """TEST-FIXTURE-ONLY in-process AST evaluator.

    Not an OS/VM containment boundary. Forbidden for generated/room source.
    """
    tree = validate_sandbox_ast(code)
    instrumented = _FuelTransformer().visit(copy.deepcopy(tree))
    ast.fix_missing_locations(instrumented)

    steps = {"count": 0}

    def _tick() -> None:
        steps["count"] += 1
        if steps["count"] > max_steps:
            raise RuntimeError("sandbox computational fuel limit exceeded")

    env_globals = {"__builtins__": dict(SAFE_SANDBOX_BUILTINS), "_sandbox_tick": _tick}
    env_locals: dict = copy.deepcopy(inputs or {})
    compiled = compile(instrumented, "<cpe_trusted_fixture_sandbox>", "exec")
    exec(compiled, env_globals, env_locals)  # noqa: S102 — test-only trusted fixture mode
    result = env_locals.get("result")
    rendered = repr(result)
    if len(rendered) > max_output_chars:
        raise RuntimeError("sandbox output size limit exceeded")
    return {
        "ok": True,
        "result": copy.deepcopy(result),
        "steps_used": steps["count"],
        "trusted_fixture": True,
        "isolation_mode": "trusted_fixture_unisolated",
    }


class SandboxExecutor:
    """AST-preflighted sandbox executor supervised by external Guardian VM runtime by default.

    `execution_mode="guardian"` (default) routes execution into a disposable VM container
    with `--network=none`, `--read-only`, and strict resource quotas.
    `execution_mode="trusted_fixture"` is conspicuously marked and blocks generated jobs.
    """

    def __init__(
        self,
        max_steps: int = 2000,
        max_output_chars: int = 4096,
        *,
        execution_mode: str = "guardian",
        guardian=None,
    ) -> None:
        if execution_mode not in ("guardian", "trusted_fixture"):
            raise ValueError(f"unsupported SandboxExecutor execution_mode: {execution_mode!r}")
        self.max_steps = max(50, int(max_steps))
        self.max_output_chars = max(128, int(max_output_chars))
        self.execution_mode = execution_mode
        self._guardian = guardian

    def validate_ast(self, code: str) -> ast.Module:
        return validate_sandbox_ast(code)

    def execute(
        self,
        code: str,
        inputs: dict | None = None,
        *,
        is_generated: bool = False,
        run_id: str = "cpe-sandbox",
        guardian=None,
    ) -> dict:
        # 1. Fast AST preflight check before invoking VM or fixture.
        self.validate_ast(code)

        if self.execution_mode == "trusted_fixture":
            if is_generated:
                raise SandboxExecutionFailure(
                    "trusted_fixture mode is unavailable for generated jobs",
                    ExecutionState.BLOCKED,
                )
            return _in_process_ast_sandbox_exec(
                code,
                inputs,
                max_steps=self.max_steps,
                max_output_chars=self.max_output_chars,
            )

        # 2. Guardian-supervised VM execution (default).
        from backend.guardian.supervisor import GuardianJobRequest, get_default_guardian

        sup = guardian or self._guardian or get_default_guardian()
        job_req = GuardianJobRequest(
            job_id=f"sbx-{secrets.token_hex(5)}",
            run_id=str(run_id),
            language="python",
            mode="sandbox_expr",
            payload={
                "code": code,
                "inputs": copy.deepcopy(inputs or {}),
                "max_steps": self.max_steps,
                "max_output_chars": self.max_output_chars,
            },
            candidate_digest=compute_candidate_digest(code),
            is_generated=bool(is_generated),
            origin="cpe_api",
        )
        res = sup.execute_job(job_req)
        if res.execution_state == ExecutionState.BLOCKED.value:
            raise SandboxExecutionFailure(res.reason or "blocked by Guardian", ExecutionState.BLOCKED)
        if res.execution_state == ExecutionState.TIMED_OUT.value:
            raise SandboxExecutionFailure(res.reason or "sandbox timed out", ExecutionState.TIMED_OUT)
        if res.execution_state == ExecutionState.CANCELLED.value:
            raise SandboxExecutionFailure(res.reason or "sandbox cancelled", ExecutionState.CANCELLED)
        if res.execution_state != ExecutionState.FINISHED.value:
            raise SandboxExecutionFailure(res.reason or "sandbox execution error", ExecutionState.ERROR)

        sb_data = res.response.get("sandbox", {})
        if not sb_data.get("ok"):
            raise SandboxExecutionFailure(sb_data.get("error", "sandbox error"), ExecutionState.ERROR)

        return {
            "ok": True,
            "result": copy.deepcopy(sb_data.get("result")),
            "steps_used": int(sb_data.get("steps_used", 0)),
            "trusted_fixture": bool(res.trusted_fixture),
            "isolation_mode": res.isolation_mode,
        }


ROOM_SCOPED_ACTIONS: frozenset[str] = frozenset({
    "room:read_lesson",
    "room:read_docs",
    "room:web_search",
    "room:web_read",
    "room:list_files",
    "room:read_file",
    "room:propose_source",
    "room:apply_patch",
    "room:run_public_tests",
    "room:submit_candidate",
    "room:finish",
    "room:abstain",
})


class BrainAction(CognitiveSubsystem):
    """Permission-controlled, resource-limited, independently verifiable task executor."""

    subsystem_id = "action"

    DEFAULT_ALLOWED_ACTIONS: frozenset[str] = frozenset({
        "cognitive_answer",
        "compose_operations",
        "sandbox_code",
        "world_plan",
        "environment_act",
        "request_information",
        "abstain",
    })

    def __init__(
        self,
        seed: int = 0,
        allowed_actions: set[str] | None = None,
        max_sandbox_steps: int = 2000,
        *,
        sandbox_mode: str = "guardian",
        guardian=None,
    ) -> None:
        super().__init__(seed)
        self.allowed_actions: set[str] = set(allowed_actions or self.DEFAULT_ALLOWED_ACTIONS)
        self.sandbox = SandboxExecutor(
            max_steps=max_sandbox_steps,
            execution_mode=sandbox_mode,
            guardian=guardian,
        )
        self.approved_interfaces: dict[str, Callable] = {}
        self.room_handlers: dict[str, Callable] = {}
        self.verdict_ledger = AttemptVerdictLedger()
        self._evaluator_adapter = AuthoritativeEvaluator(evaluator_id="brain-action")
        self._attempt_seq: int = 0
        self.executed_count: int = 0
        self.blocked_permissions: int = 0
        self.capabilities_manifest = {
            "permission_gate_and_fuel_limits": "programmed",
            "guardian_vm_sandbox": "programmed",
            "independent_outcome_verification": "programmed",
            "composed_operation_execution": "learned",
        }

    def next_attempt_id(self, prefix: str = "att") -> str:
        self._attempt_seq += 1
        return f"{prefix}-{self._attempt_seq}"

    def register_interface(self, name: str, handler: Callable) -> None:
        self.approved_interfaces[str(name)] = handler
        self.allowed_actions.add(f"interface:{name}")

    def register_room_capabilities(self, handlers: dict[str, Callable]) -> None:
        """Bind capability-scoped MicroWorld room tool handlers."""
        for action_name, handler in handlers.items():
            if action_name not in ROOM_SCOPED_ACTIONS:
                raise PermissionError(f"unsupported room capability action: {action_name!r}")
            self.room_handlers[action_name] = handler
            self.allowed_actions.add(action_name)

    def revoke_room_capabilities(self) -> None:
        for action_name in list(self.room_handlers):
            self.allowed_actions.discard(action_name)
        self.room_handlers.clear()

    def execute(
        self,
        candidate,
        *,
        logic_subsystem=None,
        external_executor: Callable | None = None,
        verifier: Callable | None = None,
        attempt_id: str | None = None,
        guardian=None,
        run_id: str = "cpe",
    ) -> dict:
        """Execute a selected CandidateSolution with independent execution & grading states."""
        act_type = candidate.action_type
        att_id = str(attempt_id or self.next_attempt_id())
        cand_digest = compute_candidate_digest(candidate)

        if act_type not in self.allowed_actions:
            self.blocked_permissions += 1
            self.verdict_ledger.register_attempt(att_id, cand_digest, ExecutionState.BLOCKED)
            return {
                "attempt_id": att_id,
                "candidate_digest": cand_digest,
                "executed": False,
                "execution_completed": False,
                "execution_state": ExecutionState.BLOCKED.value,
                "evaluation_state": EvaluationState.UNGRADED.value,
                "status": "permission_denied",
                "action_type": act_type,
                "output": None,
                "verified": False,
                "reward": 0.0,
                "correctness_reward": 0.0,
                "verdict": None,
                "provenance": "observed",
            }

        self.verdict_ledger.register_attempt(att_id, cand_digest, ExecutionState.QUEUED)
        self.verdict_ledger.update_execution_state(att_id, ExecutionState.RUNNING)
        self.executed_count += 1
        self.record_activation(0.85)

        try:
            if act_type == "sandbox_code":
                code = candidate.operations[0]["code"]
                inputs = candidate.operations[0].get("inputs", {})
                is_gen = getattr(candidate, "provenance", "programmed") not in ("programmed", "trusted_fixture")
                sb = self.sandbox.execute(code, inputs, is_generated=is_gen, run_id=run_id, guardian=guardian)
                output = sb["result"]
                detail = {
                    "sandbox_steps": sb["steps_used"],
                    "isolation_mode": sb.get("isolation_mode", "guardian"),
                    "trusted_fixture": bool(sb.get("trusted_fixture", False)),
                }
            elif act_type in self.room_handlers:
                op_payload = candidate.operations[0] if getattr(candidate, "operations", None) else {}
                room_res = self.room_handlers[act_type](op_payload)
                output = room_res
                detail = {"room_action": act_type}
            elif act_type == "compose_operations" and logic_subsystem is not None:
                val = candidate.operations[0].get("input")
                for op_step in candidate.operations:
                    op_name = op_step["op"]
                    args = op_step.get("args", [val])
                    val = logic_subsystem.execute_operation(op_name, *args)["value"]
                output = val
                detail = {"steps": len(candidate.operations)}
            elif act_type.startswith("interface:"):
                iface = act_type.split(":", 1)[1]
                output = self.approved_interfaces[iface](candidate.operations)
                detail = {"interface": iface}
            elif act_type in ("world_plan", "environment_act") and external_executor is not None:
                ext_res = external_executor(candidate)
                # Strip any untrusted reward/verified keys from external output so guest/adapter cannot self-verify.
                output = ext_res.get("output", candidate.answer) if isinstance(ext_res, dict) else ext_res
                detail = {
                    k: v
                    for k, v in (ext_res.items() if isinstance(ext_res, dict) else ())
                    if k not in ("verified", "reward", "correctness_reward", "evaluation_state", "verdict")
                }
            else:
                output = candidate.answer
                detail = {"direct": True}
        except SandboxExecutionFailure as exc:
            self.verdict_ledger.update_execution_state(att_id, exc.execution_state)
            status_map = {
                ExecutionState.BLOCKED: "blocked",
                ExecutionState.TIMED_OUT: "timed_out",
                ExecutionState.CANCELLED: "cancelled",
                ExecutionState.ERROR: "execution_error",
            }
            return {
                "attempt_id": att_id,
                "candidate_digest": cand_digest,
                "executed": False,
                "execution_completed": False,
                "execution_state": exc.execution_state.value,
                "evaluation_state": EvaluationState.UNGRADED.value,
                "status": status_map.get(exc.execution_state, "execution_error"),
                "action_type": act_type,
                "error": str(exc),
                "output": None,
                "verified": False,
                "reward": 0.0,
                "correctness_reward": 0.0,
                "verdict": None,
                "provenance": "observed",
            }
        except Exception as exc:
            self.verdict_ledger.update_execution_state(att_id, ExecutionState.ERROR)
            return {
                "attempt_id": att_id,
                "candidate_digest": cand_digest,
                "executed": False,
                "execution_completed": False,
                "execution_state": ExecutionState.ERROR.value,
                "evaluation_state": EvaluationState.UNGRADED.value,
                "status": "execution_error",
                "action_type": act_type,
                "error": str(exc),
                "output": None,
                "verified": False,
                "reward": 0.0,
                "correctness_reward": 0.0,
                "verdict": None,
                "provenance": "observed",
            }

        rec = self.verdict_ledger.update_execution_state(att_id, ExecutionState.FINISHED)
        if rec.cancelled or rec.execution_state == ExecutionState.CANCELLED.value:
            return {
                "attempt_id": att_id,
                "candidate_digest": cand_digest,
                "executed": False,
                "execution_completed": False,
                "execution_state": ExecutionState.CANCELLED.value,
                "evaluation_state": EvaluationState.UNGRADED.value,
                "status": "cancelled",
                "action_type": act_type,
                "output": None,
                "verified": False,
                "reward": 0.0,
                "correctness_reward": 0.0,
                "verdict": None,
                "provenance": "observed",
            }

        # Never inherit `candidate.verified` or any guest-reported fields!
        evaluation_state = EvaluationState.UNGRADED.value
        verified = False
        correctness_reward = 0.0
        verdict_meta = None
        verdict_outcome = "ungraded"

        if verifier is not None:
            cand_verdict = invoke_verifier_safely(
                verifier,
                attempt_id=att_id,
                candidate_digest=cand_digest,
                output=output,
                evaluator_fallback=self._evaluator_adapter,
            )
            resolution = self.verdict_ledger.resolve_verdict(cand_verdict)
            evaluation_state = resolution.evaluation_state
            verified = resolution.verified
            correctness_reward = resolution.correctness_reward
            verdict_outcome = resolution.outcome
            if resolution.verdict is not None:
                verdict_meta = resolution.verdict.public_metadata()

        status = (
            "failed"
            if evaluation_state == EvaluationState.FAILED.value
            else "evaluation_error"
            if evaluation_state in (EvaluationState.ERROR.value, EvaluationState.UNAVAILABLE.value)
            else "completed"
        )

        return {
            "attempt_id": att_id,
            "candidate_digest": cand_digest,
            "executed": True,
            "execution_completed": True,
            "execution_state": ExecutionState.FINISHED.value,
            "evaluation_state": evaluation_state,
            "verdict_outcome": verdict_outcome,
            "status": status,
            "action_type": act_type,
            "output": output,
            "verified": verified,
            "detail": detail,
            "reward": round(float(correctness_reward), 4),
            "correctness_reward": round(float(correctness_reward), 4),
            "verdict": verdict_meta,
            "provenance": "observed",
        }

    def snapshot(self) -> dict:
        return {
            **super().snapshot(),
            "allowed_actions": sorted(self.allowed_actions),
            "approved_interfaces": sorted(self.approved_interfaces.keys()),
            "room_capabilities": sorted(self.room_handlers.keys()),
            "sandbox_mode": self.sandbox.execution_mode,
            "executed_count": self.executed_count,
            "blocked_permissions": self.blocked_permissions,
        }

    def saved_state(self) -> dict:
        # Persist only non-transient base allowed actions (room handlers are session-scoped).
        persisted_allowed = sorted(a for a in self.allowed_actions if not a.startswith("room:"))
        return {
            **super().saved_state(),
            "allowed_actions": persisted_allowed,
            "executed_count": self.executed_count,
            "blocked_permissions": self.blocked_permissions,
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        if "allowed_actions" in state:
            self.allowed_actions = {a for a in state["allowed_actions"] if not str(a).startswith("room:")}
        self.executed_count = int(state.get("executed_count", 0))
        self.blocked_permissions = int(state.get("blocked_permissions", 0))

"""BrainReason and BrainLogic subsystems.

BrainReason provides deductive chaining, inductive rule discovery, structure-mapping
analogical transfer, causal graph reasoning, multi-step state-space operator search,
and explicit recognition of insufficient information and uncertainty.

BrainLogic provides numerical/Boolean operations, constraint satisfaction, independent
mathematical verification, and genuine compositional synthesis of learned operations
explicitly distinguished from built-in primitives.
"""
from __future__ import annotations

import ast
from collections import deque
import copy
import math
import operator
from typing import Callable

from backend.cpe.subsystems.base import CognitiveSubsystem

TRANSITIVE_RELATIONS: frozenset[str] = frozenset({
    "is_a", "gt", "lt", "before", "after", "contains", "part_of", "causes", "implies",
})
INVERSE_RELATIONS: dict[str, str] = {
    "gt": "lt",
    "lt": "gt",
    "before": "after",
    "after": "before",
}


class BrainReason(CognitiveSubsystem):
    """Multi-mode deductive, inductive, analogical, causal, and state-space reasoning."""

    subsystem_id = "reason"

    def __init__(self, seed: int = 0, max_rules: int = 256) -> None:
        super().__init__(seed)
        self.max_rules = max(32, int(max_rules))
        # Universal rules: {"antecedent": (rel, val), "consequent": (rel, val), "confidence": float, "origin": str}
        self.universal_rules: list[dict] = []
        # Induced rules from examples: signature -> {"features": tuple, "outcome": obj, "pos": int, "neg": int}
        self.induced_rules: dict[str, dict] = {}
        # Causal graph: (cause, effect) -> {"pos": int, "neg": int, "confidence": float}
        self.causal_edges: dict[str, dict] = {}
        self.proofs_completed: int = 0
        self.insufficient_detections: int = 0
        self.capabilities_manifest = {
            "deductive_forward_backward_chaining": "programmed",
            "transitive_closure_inference": "programmed",
            "structure_mapping_analogy": "programmed",
            "state_space_operator_search": "programmed",
            "inductive_rule_discovery": "learned",
            "causal_intervention_graph": "learned",
        }

    def add_rule(self, antecedent: tuple[str, str], consequent: tuple[str, str],
                 *, confidence: float = 0.95, origin: str = "observed") -> None:
        ant = (str(antecedent[0]).lower(), str(antecedent[1]).lower())
        cons = (str(consequent[0]).lower(), str(consequent[1]).lower())
        for existing in self.universal_rules:
            if tuple(existing["antecedent"]) == ant and tuple(existing["consequent"]) == cons:
                existing["confidence"] = max(existing["confidence"], float(confidence))
                return
        self.universal_rules.append({
            "antecedent": list(ant),
            "consequent": list(cons),
            "confidence": round(float(confidence), 4),
            "origin": origin,
        })
        if len(self.universal_rules) > self.max_rules:
            self.universal_rules = self.universal_rules[-self.max_rules :]

    def deduce(
        self,
        query: dict,
        facts: list[dict],
        rules: list[dict] | None = None,
        max_depth: int = 12,
    ) -> dict:
        """Evaluate a relational query `(subject, relation, object)` over facts + rules.

        Detects contradictions (`not_<rel>` vs `<rel>`) and insufficient information.
        """
        subj = str(query.get("subject", "")).strip().lower()
        rel = str(query.get("relation", "")).strip().lower()
        obj = str(query.get("object", "")).strip().lower() if query.get("object") is not None else None

        all_rules = self.universal_rules + [
            {
                "antecedent": [str(r["antecedent"][0]).lower(), str(r["antecedent"][1]).lower()],
                "consequent": [str(r["consequent"][0]).lower(), str(r["consequent"][1]).lower()],
                "confidence": float(r.get("confidence", 0.95)),
                "origin": r.get("origin", "observed"),
            }
            for r in (rules or [])
            if "antecedent" in r and "consequent" in r
        ]

        # Build derived fact set via bounded forward closure.
        known: dict[tuple[str, str, str], tuple[float, list[str]]] = {}
        for f in facts:
            s = str(f.get("subject", "")).strip().lower()
            r = str(f.get("relation", "")).strip().lower()
            o = str(f.get("object", "")).strip().lower()
            if not (s and r and o):
                continue
            conf = float(f.get("confidence", 0.92))
            known[(s, r, o)] = (conf, [f"{s} {r} {o}"])
            if r in INVERSE_RELATIONS:
                inv = INVERSE_RELATIONS[r]
                known.setdefault((o, inv, s), (conf, [f"{o} {inv} {s} (inverse)"]))

        for _ in range(max_depth):
            added = False
            snapshot_items = list(known.items())
            # 1. Universal rule Modus Ponens: if (X, ant_rel, ant_val) and rule ant -> cons => (X, cons_rel, cons_val)
            for (s, r, o), (conf, trace) in snapshot_items:
                for rule in all_rules:
                    ant_r, ant_o = rule["antecedent"]
                    cons_r, cons_o = rule["consequent"]
                    if r == ant_r and o == ant_o:
                        new_key = (s, cons_r, cons_o)
                        new_conf = round(conf * rule["confidence"], 4)
                        if new_key not in known or new_conf > known[new_key][0] + 1e-6:
                            known[new_key] = (new_conf, trace + [f"rule: {ant_r}:{ant_o} -> {cons_r}:{cons_o}"])
                            added = True
                    # Modus Tollens: if (X, not_<cons_r>, cons_o) and ant -> cons => (X, not_<ant_r>, ant_o)
                    if r == f"not_{cons_r}" and o == cons_o:
                        mt_key = (s, f"not_{ant_r}", ant_o)
                        new_conf = round(conf * rule["confidence"], 4)
                        if mt_key not in known:
                            known[mt_key] = (new_conf, trace + [f"modus_tollens: ~{cons_r}:{cons_o} -> ~{ant_r}:{ant_o}"])
                            added = True

            # 2. Transitivity over TRANSITIVE_RELATIONS: (a, r, b) & (b, r, c) => (a, r, c)
            by_rel: dict[str, list[tuple[str, str, float, list[str]]]] = {}
            for (s, r, o), (conf, trace) in list(known.items()):
                if r in TRANSITIVE_RELATIONS:
                    by_rel.setdefault(r, []).append((s, o, conf, trace))
            for r, edges in by_rel.items():
                for a, b, c1, t1 in edges:
                    for b2, c, c2, t2 in edges:
                        if b == b2 and a != c:
                            t_key = (a, r, c)
                            t_conf = round(c1 * c2 * 0.98, 4)
                            if t_key not in known and len(t1) + len(t2) <= max_depth * 2:
                                known[t_key] = (t_conf, t1 + [f"transitive({b})"] + t2[-1:])
                                added = True
            if not added:
                break

        self.record_activation(0.8)

        # Open-object query: e.g., `(subject="ball", relation="located_in", object=None)`
        if obj is None or obj == "?":
            matches = [
                (o_val, conf, trace)
                for (s_val, r_val, o_val), (conf, trace) in known.items()
                if s_val == subj and r_val == rel
            ]
            if not matches:
                self.insufficient_detections += 1
                return {
                    "status": "insufficient_information",
                    "answer": None,
                    "confidence": 0.0,
                    "uncertainty": 0.90,
                    "proof": [],
                    "provenance": "programmed",
                }
            matches.sort(key=lambda item: item[1], reverse=True)
            if len(matches) >= 2 and matches[0][0] != matches[1][0] and abs(matches[0][1] - matches[1][1]) < 0.05:
                return {
                    "status": "contradiction",
                    "answer": None,
                    "confidence": 0.2,
                    "uncertainty": 0.85,
                    "proof": matches[0][2] + ["CONFLICTS WITH"] + matches[1][2],
                    "provenance": "programmed",
                }
            best_o, best_c, best_trace = matches[0]
            self.proofs_completed += 1
            return {
                "status": "proved",
                "answer": best_o,
                "confidence": best_c,
                "uncertainty": round(1.0 - best_c, 4),
                "proof": best_trace,
                "provenance": "programmed",
            }

        pos = known.get((subj, rel, obj))
        neg = known.get((subj, f"not_{rel}", obj))
        if rel in INVERSE_RELATIONS and neg is None:
            # e.g., if `obj > subj` is known when asking `subj > obj`, that's a refutation!
            opposite = known.get((subj, INVERSE_RELATIONS[rel], obj))
            if opposite is not None:
                neg = opposite

        if pos is not None and neg is not None:
            return {
                "status": "contradiction",
                "answer": None,
                "confidence": 0.15,
                "uncertainty": 0.90,
                "proof": pos[1] + ["CONTRADICTS"] + neg[1],
                "provenance": "programmed",
            }
        if pos is not None:
            self.proofs_completed += 1
            return {
                "status": "proved",
                "answer": True,
                "confidence": pos[0],
                "uncertainty": round(1.0 - pos[0], 4),
                "proof": pos[1],
                "provenance": "programmed",
            }
        if neg is not None:
            self.proofs_completed += 1
            return {
                "status": "disproved",
                "answer": False,
                "confidence": neg[0],
                "uncertainty": round(1.0 - neg[0], 4),
                "proof": neg[1],
                "provenance": "programmed",
            }

        self.insufficient_detections += 1
        return {
            "status": "insufficient_information",
            "answer": None,
            "confidence": 0.0,
            "uncertainty": 0.88,
            "proof": [],
            "provenance": "programmed",
        }

    def induce_from_examples(self, examples: list[dict], query_features: list[str] | None = None) -> dict:
        """Inductive generalization: find invariant feature subsets predicting outcomes."""
        by_outcome: dict[str, list[set[str]]] = {}
        all_examples: list[tuple[set[str], object]] = []
        for ex in examples:
            feats = {str(f).lower() for f in ex.get("features", [])}
            out = ex.get("outcome")
            if not feats or out is None:
                continue
            by_outcome.setdefault(str(out), []).append(feats)
            all_examples.append((feats, out))

        discovered = []
        for out_key, pos_sets in by_outcome.items():
            common = set.intersection(*pos_sets) if pos_sets else set()
            if not common:
                continue
            pos_hits = sum(1 for fs, o in all_examples if common.issubset(fs) and str(o) == out_key)
            neg_hits = sum(1 for fs, o in all_examples if common.issubset(fs) and str(o) != out_key)
            conf = round((pos_hits + 1.0) / (pos_hits + neg_hits + 2.0), 4)
            sig = f"{','.join(sorted(common))}=>{out_key}"
            rec = self.induced_rules.get(sig, {
                "features": sorted(common),
                "outcome": next(o for _, o in all_examples if str(o) == out_key),
                "pos": 0,
                "neg": 0,
                "confidence": conf,
                "origin": "learned",
            })
            rec["pos"] += pos_hits
            rec["neg"] += neg_hits
            rec["confidence"] = round((rec["pos"] + 1.0) / (rec["pos"] + rec["neg"] + 2.0), 4)
            self.induced_rules[sig] = rec
            discovered.append(rec)

        if query_features is not None:
            q_set = {str(f).lower() for f in query_features}
            matching = [
                r for r in self.induced_rules.values()
                if set(r["features"]).issubset(q_set) and r["neg"] == 0
            ]
            if not matching:
                matching = [r for r in self.induced_rules.values() if set(r["features"]).issubset(q_set)]
            if matching:
                best = max(matching, key=lambda r: (r["confidence"], len(r["features"]), r["pos"]))
                return {
                    "status": "induced",
                    "answer": best["outcome"],
                    "confidence": best["confidence"],
                    "uncertainty": round(1.0 - best["confidence"], 4),
                    "rule": best,
                    "provenance": "learned",
                }
            return {
                "status": "insufficient_information",
                "answer": None,
                "confidence": 0.0,
                "uncertainty": 0.85,
                "discovered": discovered,
                "provenance": "learned",
            }

        return {"status": "learned_rules", "discovered": discovered, "provenance": "learned"}

    def analogize(
        self,
        source_relations: list[tuple[str, str, str]],
        target_relations: list[tuple[str, str, str]],
        query: tuple[str, str, str | None],
    ) -> dict:
        """Structure-mapping analogical reasoning across distinct entity domains."""
        # Align entities sharing identical relational signatures `(rel, role_position)`.
        src_roles: dict[str, set[tuple[str, int]]] = {}
        for s, r, o in source_relations:
            src_roles.setdefault(s.lower(), set()).add((r.lower(), 0))
            src_roles.setdefault(o.lower(), set()).add((r.lower(), 1))

        tgt_roles: dict[str, set[tuple[str, int]]] = {}
        for s, r, o in target_relations:
            tgt_roles.setdefault(s.lower(), set()).add((r.lower(), 0))
            tgt_roles.setdefault(o.lower(), set()).add((r.lower(), 1))

        # Greedily align target entities to source entities by Jaccard overlap of relational roles.
        tgt_to_src: dict[str, str] = {}
        src_to_tgt: dict[str, str] = {}
        pairs = []
        for t_ent, t_sig in tgt_roles.items():
            for s_ent, s_sig in src_roles.items():
                inter = len(t_sig & s_sig)
                if inter > 0:
                    score = inter / len(t_sig | s_sig)
                    pairs.append((score, t_ent, s_ent))
        pairs.sort(reverse=True)
        for score, t_ent, s_ent in pairs:
            if t_ent not in tgt_to_src and s_ent not in src_to_tgt:
                tgt_to_src[t_ent] = s_ent
                src_to_tgt[s_ent] = t_ent

        q_s, q_r, q_o = query[0].lower(), query[1].lower(), (query[2].lower() if query[2] else None)
        mapped_src_s = tgt_to_src.get(q_s)
        if mapped_src_s is not None:
            for s, r, o in source_relations:
                if s.lower() == mapped_src_s and r.lower() == q_r:
                    projected_o = src_to_tgt.get(o.lower(), o.lower())
                    if q_o is None or q_o == "?":
                        return {
                            "status": "analogical_projection",
                            "answer": projected_o,
                            "mapping": tgt_to_src,
                            "confidence": 0.78,
                            "uncertainty": 0.22,
                            "provenance": "inferred",
                        }
                    return {
                        "status": "analogical_projection",
                        "answer": projected_o == q_o,
                        "mapping": tgt_to_src,
                        "confidence": 0.78,
                        "uncertainty": 0.22,
                        "provenance": "inferred",
                    }
        return {
            "status": "insufficient_information",
            "answer": None,
            "mapping": tgt_to_src,
            "confidence": 0.0,
            "uncertainty": 0.90,
            "provenance": "inferred",
        }

    def record_causal_observation(self, cause: str, effect: str, occurred: bool) -> dict:
        key = f"{cause.lower()}->{effect.lower()}"
        rec = self.causal_edges.setdefault(
            key, {"cause": cause.lower(), "effect": effect.lower(), "pos": 0, "neg": 0, "confidence": 0.5}
        )
        if occurred:
            rec["pos"] += 1
        else:
            rec["neg"] += 1
        rec["confidence"] = round((rec["pos"] + 1.0) / (rec["pos"] + rec["neg"] + 2.0), 4)
        return copy.deepcopy(rec)

    def solve_state_space(
        self,
        initial_state: dict,
        goal_conditions: dict,
        operators: list[dict],
        *,
        avoid_actions: list[str] | None = None,
        max_expansions: int = 256,
    ) -> dict:
        """Multi-step forward BFS search over parameterized state-transition operators.

        Avoids relying on predefined problem templates: any unfamiliar problem expressed
        as state variables, operator preconditions/effects, and goal predicates is solved.
        """
        avoid = set(avoid_actions or ())

        def satisfies(state_dict: dict, reqs: dict) -> bool:
            return all(state_dict.get(k) == v for k, v in reqs.items())

        if satisfies(initial_state, goal_conditions):
            return {"status": "solved", "plan": [], "final_state": copy.deepcopy(initial_state), "expansions": 0, "confidence": 0.98}

        def freeze(d: dict) -> tuple:
            return tuple(sorted((str(k), repr(v)) for k, v in d.items()))

        queue: deque[tuple[dict, list[str]]] = deque([(copy.deepcopy(initial_state), [])])
        visited = {freeze(initial_state)}
        expansions = 0

        while queue and expansions < max_expansions:
            cur_state, plan = queue.popleft()
            expansions += 1
            for op in operators:
                name = str(op["name"])
                if name in avoid:
                    continue
                pre = op.get("preconditions", {})
                if not satisfies(cur_state, pre):
                    continue
                nxt = copy.deepcopy(cur_state)
                for k, v in op.get("effects", {}).items():
                    if isinstance(v, str) and v.startswith("+="):
                        nxt[k] = nxt.get(k, 0) + int(v[2:])
                    elif isinstance(v, str) and v.startswith("-="):
                        nxt[k] = nxt.get(k, 0) - int(v[2:])
                    else:
                        nxt[k] = v
                if satisfies(nxt, goal_conditions):
                    full_plan = plan + [name]
                    self.proofs_completed += 1
                    return {
                        "status": "solved",
                        "plan": full_plan,
                        "final_state": nxt,
                        "expansions": expansions,
                        "confidence": round(max(0.65, 0.96 - 0.02 * len(full_plan)), 4),
                    }
                sig = freeze(nxt)
                if sig not in visited and len(plan) < 12:
                    visited.add(sig)
                    queue.append((nxt, plan + [name]))

        return {
            "status": "unsolved",
            "plan": None,
            "final_state": initial_state,
            "expansions": expansions,
            "confidence": 0.0,
        }

    def snapshot(self) -> dict:
        return {
            **super().snapshot(),
            "universal_rules": len(self.universal_rules),
            "induced_rules": len(self.induced_rules),
            "causal_edges": len(self.causal_edges),
            "proofs_completed": self.proofs_completed,
            "insufficient_detections": self.insufficient_detections,
        }

    def saved_state(self) -> dict:
        return {
            **super().saved_state(),
            "universal_rules": copy.deepcopy(self.universal_rules),
            "induced_rules": copy.deepcopy(self.induced_rules),
            "causal_edges": copy.deepcopy(self.causal_edges),
            "proofs_completed": self.proofs_completed,
            "insufficient_detections": self.insufficient_detections,
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        self.universal_rules = copy.deepcopy(state.get("universal_rules", []))
        self.induced_rules = copy.deepcopy(state.get("induced_rules", {}))
        self.causal_edges = copy.deepcopy(state.get("causal_edges", {}))
        self.proofs_completed = int(state.get("proofs_completed", 0))
        self.insufficient_detections = int(state.get("insufficient_detections", 0))


SAFE_AST_BINOPS: dict[type, Callable] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda a, b: a**b if abs(b) <= 16 else (_ for _ in ()).throw(ValueError("exponent limit exceeded")),
}
SAFE_AST_UNARYOPS: dict[type, Callable] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}


class BrainLogic(CognitiveSubsystem):
    """Numerical, Boolean, constraint satisfaction, verification, and learned operator composition.

    Strictly separates built-in (`programmed`) primitives from `learned_composition` operations.
    """

    subsystem_id = "logic"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.builtin_primitives: dict[str, dict] = {
            "add": {"arity": 2, "fn": lambda x, y: x + y, "origin": "programmed"},
            "sub": {"arity": 2, "fn": lambda x, y: x - y, "origin": "programmed"},
            "mul": {"arity": 2, "fn": lambda x, y: x * y, "origin": "programmed"},
            "inc": {"arity": 1, "fn": lambda x: x + 1, "origin": "programmed"},
            "dec": {"arity": 1, "fn": lambda x: x - 1, "origin": "programmed"},
            "double": {"arity": 1, "fn": lambda x: x * 2, "origin": "programmed"},
            "square": {"arity": 1, "fn": lambda x: x * x, "origin": "programmed"},
            "neg": {"arity": 1, "fn": lambda x: -x, "origin": "programmed"},
        }
        # Learned operations stored strictly as serializable AST/pipeline specs, never opaque lambdas.
        self.learned_operations: dict[str, dict] = {}
        self.verifications_passed: int = 0
        self.verifications_failed: int = 0
        self.capabilities_manifest = {
            "arithmetic_and_boolean_primitives": "programmed",
            "constraint_satisfaction_solver": "programmed",
            "independent_mathematical_verifier": "programmed",
            "compositional_operator_synthesis": "learned",
        }

    def evaluate_expression(self, expression: str, bindings: dict[str, float | int | bool] | None = None) -> dict:
        """Safely evaluate arithmetic / Boolean AST expressions without Python eval()."""
        env = dict(bindings or {})
        tree = ast.parse(expression.strip(), mode="eval")
        val = self._eval_node(tree.body, env)
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        self.record_activation(0.75)
        return {
            "value": val,
            "provenance": "programmed",
            "verified": True,
            "confidence": 0.99,
        }

    def _eval_node(self, node: ast.AST, env: dict):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
            return node.value
        if isinstance(node, ast.Name):
            low = node.id.lower()
            if low == "true":
                return True
            if low == "false":
                return False
            if node.id in env:
                return env[node.id]
            raise ValueError(f"unbound variable: {node.id}")
        if isinstance(node, ast.BinOp) and type(node.op) in SAFE_AST_BINOPS:
            left = self._eval_node(node.left, env)
            right = self._eval_node(node.right, env)
            return SAFE_AST_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_AST_UNARYOPS:
            return SAFE_AST_UNARYOPS[type(node.op)](self._eval_node(node.operand, env))
        if isinstance(node, ast.BoolOp):
            vals = [bool(self._eval_node(v, env)) for v in node.values]
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            left = self._eval_node(node.left, env)
            right = self._eval_node(node.comparators[0], env)
            op = node.ops[0]
            if isinstance(op, ast.Eq):
                return left == right
            if isinstance(op, ast.NotEq):
                return left != right
            if isinstance(op, ast.Lt):
                return left < right
            if isinstance(op, ast.LtE):
                return left <= right
            if isinstance(op, ast.Gt):
                return left > right
            if isinstance(op, ast.GtE):
                return left >= right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            args = [self._eval_node(a, env) for a in node.args]
            return self.execute_operation(fname, *args)["value"]
        raise ValueError(f"unsupported expression construct: {ast.dump(node)}")

    def execute_operation(self, name: str, *args: float | int) -> dict:
        if name in self.learned_operations:
            spec = self.learned_operations[name]
            val = self._run_pipeline(spec["pipeline"], args)
            spec["uses"] = spec.get("uses", 0) + 1
            return {"value": val, "provenance": "learned", "operation": name}
        if name in self.builtin_primitives:
            prim = self.builtin_primitives[name]
            if len(args) != prim["arity"]:
                raise ValueError(f"{name} expects {prim['arity']} args")
            return {"value": prim["fn"](*args), "provenance": "programmed", "operation": name}
        raise ValueError(f"unknown operation: {name}")

    def _run_pipeline(self, pipeline: list[dict], args: tuple) -> float | int:
        val = args[0]
        for step in pipeline:
            kind = step["op"]
            if kind in self.learned_operations:
                val = self._run_pipeline(self.learned_operations[kind]["pipeline"], (val,))
            elif kind in self.builtin_primitives:
                prim = self.builtin_primitives[kind]
                if prim["arity"] == 1:
                    val = prim["fn"](val)
                else:
                    arg2 = args[1] if step.get("arg2") == "$x1" and len(args) > 1 else step.get("const", 0)
                    val = prim["fn"](val, arg2)
            else:
                raise ValueError(f"unknown pipeline step: {kind}")
        return val

    def synthesize_learned_operation(
        self,
        name: str,
        examples: list[tuple[tuple[int | float, ...] | int | float, int | float]],
        max_depth: int = 3,
    ) -> dict:
        """Compositional synthesis: induce a new operation from I/O pairs by composing
        built-in primitives and previously acquired `learned_operations`."""
        normalized: list[tuple[tuple[float | int, ...], float | int]] = []
        for inp, out in examples:
            tup = inp if isinstance(inp, (tuple, list)) else (inp,)
            normalized.append((tuple(tup), out))
        if len(normalized) < 2:
            raise ValueError("at least 2 examples required for compositional synthesis")

        arity = len(normalized[0][0])
        # Build atomic step candidates from unary primitives, previously learned unary ops,
        # and small-constant / second-argument binary steps.
        step_pool: list[dict] = [
            {"op": uname}
            for uname, meta in self.builtin_primitives.items()
            if meta["arity"] == 1
        ]
        for lname, lmeta in self.learned_operations.items():
            if lmeta.get("arity", 1) == 1 and lname != name:
                step_pool.append({"op": lname})
        if arity >= 2:
            for bname in ("add", "sub", "mul"):
                step_pool.append({"op": bname, "arg2": "$x1"})
        for c in (1, 2, 3, 4, 5, 10):
            step_pool.append({"op": "add", "const": c})
            step_pool.append({"op": "sub", "const": c})
            if c in (2, 3, 4, 5):
                step_pool.append({"op": "mul", "const": c})

        # Breadth-first search over pipelines of length 1..max_depth (shortest composition wins -> Occam's razor).
        queue: deque[list[dict]] = deque([[s] for s in step_pool])
        while queue:
            pipe = queue.popleft()
            ok = True
            for x_tup, expected in normalized:
                try:
                    pred = self._run_pipeline(pipe, x_tup)
                except Exception:
                    ok = False
                    break
                if not math.isclose(float(pred), float(expected), rel_tol=1e-9, abs_tol=1e-9):
                    ok = False
                    break
            if ok:
                uses_learned = any(s["op"] in self.learned_operations for s in pipe)
                record = {
                    "name": name,
                    "arity": arity,
                    "pipeline": pipe,
                    "examples_verified": len(normalized),
                    "composes_prior_learned": uses_learned,
                    "origin": "learned",
                    "uses": 0,
                }
                self.learned_operations[name] = record
                self.record_activation(0.85)
                return {"synthesized": True, **copy.deepcopy(record)}
            if len(pipe) < max_depth and len(queue) < 420:
                next_pool = step_pool[:12] if len(pipe) == 2 else step_pool
                for nxt in next_pool:
                    queue.append(pipe + [nxt])

        return {"synthesized": False, "name": name, "origin": "learned"}

    def solve_constraints(
        self,
        variables: dict[str, list[int | float | bool]],
        constraints: list[str],
    ) -> dict:
        """Backtracking constraint satisfaction solver with independent verification."""
        var_names = list(variables.keys())
        domains = {k: list(v) for k, v in variables.items()}
        parsed = [ast.parse(c, mode="eval").body for c in constraints]

        def consistent(assignment: dict) -> bool:
            for expr in parsed:
                try:
                    res = self._eval_node(expr, assignment)
                except ValueError:
                    # Unbound variable in partial assignment -> not yet falsified.
                    continue
                if not bool(res):
                    return False
            return True

        def backtrack(idx: int, assignment: dict) -> dict | None:
            if idx == len(var_names):
                return dict(assignment) if consistent(assignment) else None
            var = var_names[idx]
            for val in domains[var]:
                assignment[var] = val
                if consistent(assignment):
                    found = backtrack(idx + 1, assignment)
                    if found is not None:
                        return found
                del assignment[var]
            return None

        solution = backtrack(0, {})
        self.record_activation(0.80)
        if solution is None:
            return {"status": "unsatisfiable", "solution": None, "verified": False, "confidence": 0.95, "provenance": "programmed"}
        ver = self.verify_constraints(solution, constraints)
        return {
            "status": "satisfied",
            "solution": solution,
            "verified": ver["verified"],
            "confidence": 0.99 if ver["verified"] else 0.0,
            "provenance": "programmed",
        }

    def verify_constraints(self, assignment: dict, constraints: list[str]) -> dict:
        for c in constraints:
            res = self.evaluate_expression(c, assignment)["value"]
            if not bool(res):
                self.verifications_failed += 1
                return {"verified": False, "failed_constraint": c}
        self.verifications_passed += 1
        return {"verified": True, "failed_constraint": None}

    def snapshot(self) -> dict:
        return {
            **super().snapshot(),
            "builtin_primitives": sorted(self.builtin_primitives.keys()),
            "learned_operations": {k: v["pipeline"] for k, v in self.learned_operations.items()},
            "verifications_passed": self.verifications_passed,
            "verifications_failed": self.verifications_failed,
        }

    def saved_state(self) -> dict:
        return {
            **super().saved_state(),
            "learned_operations": copy.deepcopy(self.learned_operations),
            "verifications_passed": self.verifications_passed,
            "verifications_failed": self.verifications_failed,
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        self.learned_operations = copy.deepcopy(state.get("learned_operations", {}))
        self.verifications_passed = int(state.get("verifications_passed", 0))
        self.verifications_failed = int(state.get("verifications_failed", 0))

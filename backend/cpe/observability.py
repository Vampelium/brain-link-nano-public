"""Cognitive Observability Layer for brain.link CPE.

Exposes computational activity, CSP signal propagation, active concepts, memory
retrievals, goal progression, candidate solutions, prediction errors, learning events,
synaptic/pathway weight changes, skill development, resource consumption, and task
rates without presenting speculative interpretations as verified mental states.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
import sys

from backend.cpe.engine import CognitiveProcessingEngine

EPISTEMIC_DISCLAIMER = (
    "Telemetry reflects internal data structures, numerical activation arrays, and "
    "protocol counters. Labels denote software subsystems, not biological brain regions "
    "or verified subjective mental states."
)


class CognitiveObservability:
    """Structured telemetry, terminal formatter, and standalone HTML monitor for CPE."""

    def __init__(self, engine: CognitiveProcessingEngine) -> None:
        self.engine = engine

    def structured_report(self) -> dict:
        """Return all 12 required observability dimensions in a deterministic dictionary."""
        e = self.engine
        snap = e.snapshot()
        fabric_bytes = sum(
            getattr(e.fabric, name).nbytes for name in e.fabric.ARRAY_NAMES
        ) + sum(
            getattr(e.fabric.synapses, name).nbytes for name in e.fabric.synapses.ARRAY_NAMES
        )
        state_json_bytes = len(json.dumps(e.saved_state(), default=str).encode("utf-8"))

        return {
            "epistemic_note": EPISTEMIC_DISCLAIMER,
            "1_activation_levels": {
                "subsystems": {name: sub.activation_level for name, sub in e.subsystems.items()},
                "neural_populations": snap["fabric_summary"]["populations"],
                "fabric_average_activity": snap["fabric_summary"]["average_activity"],
            },
            "2_signal_propagation": snap["router"],
            "3_active_concepts": snap["state"]["active_concepts"],
            "4_memory_retrieval": e.memory.snapshot(),
            "5_goal_progression": {
                "active_goals": snap["state"]["active_goals"],
                "completed_goals": e.executive.completed_goals,
                "replans_triggered": e.executive.replans_triggered,
                "conflicts_resolved": e.executive.conflicts_resolved,
            },
            "6_candidate_solutions": snap["state"]["candidate_solutions"],
            "7_prediction_errors": snap["state"]["recent_prediction_errors"],
            "8_learning_events": {
                "learn_subsystem": e.learn.snapshot(),
                "learned_vocabulary_count": len(e.language.learned_lexicon),
                "learned_logic_operations": list(e.logic.learned_operations.keys()),
                "induced_reasoning_rules": len(e.reason.induced_rules),
            },
            "9_connection_strength_changes": {
                "neural_fabric_events": dict(e.fabric.events),
                "csp_pathway_metrics": {
                    "strengthened": e.router.metrics["pathway_strengthened"],
                    "weakened": e.router.metrics["pathway_weakened"],
                },
                "top_csp_pathways": snap["router"]["top_pathways"][:8],
            },
            "10_skill_development": e.skill.snapshot(),
            "11_resource_consumption": {
                "last_task_budget": snap["state"]["resource_allocation"],
                "neural_array_bytes": int(fabric_bytes),
                "serialized_cpe_state_bytes": int(state_json_bytes),
                "python_version": sys.version.split()[0],
            },
            "12_task_rates": {
                "total_tasks": e.total_tasks_processed,
                "successes": e.task_successes,
                "failures": e.task_failures,
                "ungraded": e.task_ungraded,
                "abstentions": e.task_abstentions,
                **snap["rates"],
            },
        }

    def format_terminal(self, width: int = 96) -> list[str]:
        """Render concise plain-text lines for interactive terminal TUI (`e` key) and CLI."""
        rep = self.structured_report()
        rates = rep["12_task_rates"]
        router = rep["2_signal_propagation"]
        mem = rep["4_memory_retrieval"]["counts"]
        conn = rep["9_connection_strength_changes"]
        res = rep["11_resource_consumption"]

        lines = [
            "CPE COGNITIVE ENGINE (computational telemetry - non-mentalistic)"[:width],
            (
                f"Tasks {rates['total_tasks']} | verified {rates['success_rate']*100:.0f}% "
                f"fail {rates['failure_rate']*100:.0f}% ungraded {rates.get('ungraded_rate', 0.0)*100:.0f}% "
                f"abstain {rates['abstention_rate']*100:.0f}% | CSP {router['sparsity_ratio']*100:.0f}%"
            )[:width],
            (
                f"Signals routed={router['metrics']['routed']} suppressed={router['metrics']['suppressed']} "
                f"pw(+{conn['csp_pathway_metrics']['strengthened']}/-{conn['csp_pathway_metrics']['weakened']}) | "
                f"Fabric syn(+{conn['neural_fabric_events']['strengthened']}/-{conn['neural_fabric_events']['weakened']})"
            )[:width],
            (
                f"Memory WM={mem['working']} STM={mem['short_term']} LTM={mem['long_term']} "
                f"Ep={mem['episodic']} Sem={mem['semantic']} Proc={mem['procedural']} Assoc={mem['associative_nodes']}"
            )[:width],
            (
                f"Learned: vocab={rep['8_learning_events']['learned_vocabulary_count']} "
                f"ops={len(rep['8_learning_events']['learned_logic_operations'])} "
                f"rules={rep['8_learning_events']['induced_reasoning_rules']} "
                f"skills={rep['10_skill_development']['acquired_skills_count']} | "
                f"State {res['serialized_cpe_state_bytes'] // 1024}KB"
            )[:width],
            "Subsystem Activations:"[:width],
        ]

        acts = rep["1_activation_levels"]["subsystems"]
        row_parts = [f"{k[:6]}:{v:.2f}" for k, v in acts.items()]
        lines.append("  " + " ".join(row_parts[:7])[: width - 2])
        lines.append("  " + " ".join(row_parts[7:])[: width - 2])

        concepts = sorted(rep["3_active_concepts"].items(), key=lambda kv: kv[1]["activation"], reverse=True)[:6]
        if concepts:
            lines.append(("Active Concepts: " + ", ".join(f"{k}({v['activation']:.2f})" for k, v in concepts))[:width])
        if self.engine.cycle_traces:
            last = self.engine.cycle_traces[-1]
            lines.append(
                (
                    f"Last Cycle: status={last['status']} exec={last.get('execution_state', '?')} "
                    f"eval={last.get('evaluation_state', 'ungraded')} verified={last.get('verified', False)} "
                    f"strat={last['strategy']} prov={last['provenance']}"
                )[:width]
            )
        return lines

    def export_html(self, output_path: str | Path) -> str:
        """Write an optional self-contained visual monitoring HTML report."""
        rep = self.structured_report()
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        acts = rep["1_activation_levels"]["subsystems"]
        bars_html = "".join(
            f'<div class="bar-row"><span class="lbl">{html.escape(name)}</span>'
            f'<div class="track"><div class="fill" style="width:{min(100, val*100):.1f}%"></div></div>'
            f'<span class="val">{val:.2f}</span></div>'
            for name, val in acts.items()
        )
        json_blob = html.escape(json.dumps(rep, indent=2))
        doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>brain.link CPE Observability Monitor</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; margin: 24px; }}
  .note {{ background: #161b22; border-left: 4px solid #58a6ff; padding: 10px 14px; margin-bottom: 18px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 14px; }}
  h1 {{ font-size: 20px; margin-top: 0; }}
  h2 {{ font-size: 15px; margin-top: 0; color: #79c0ff; }}
  .bar-row {{ display: flex; align-items: center; gap: 8px; margin: 5px 0; font-size: 12px; }}
  .lbl {{ width: 80px; color: #8b949e; }}
  .track {{ flex: 1; height: 10px; background: #21262d; border-radius: 4px; overflow: hidden; }}
  .fill {{ height: 100%; background: linear-gradient(90deg, #238636, #58a6ff); }}
  .val {{ width: 38px; text-align: right; font-variant-numeric: tabular-nums; }}
  pre {{ background: #090d13; padding: 12px; border-radius: 6px; overflow: auto; max-height: 420px; font-size: 12px; }}
</style>
</head>
<body>
  <h1>brain.link Nano — Cognitive Processing Engine (CPE) Observability</h1>
  <div class="note">{html.escape(rep["epistemic_note"])}</div>
  <div class="grid">
    <div class="card">
      <h2>Subsystem Activation Levels</h2>
      {bars_html}
    </div>
    <div class="card">
      <h2>Task, Memory &amp; Plasticity Summary</h2>
      <p>Total Tasks: <b>{rep["12_task_rates"]["total_tasks"]}</b> | Success Rate: <b>{rep["12_task_rates"]["success_rate"]*100:.1f}%</b></p>
      <p>CSP Sparsity Ratio: <b>{rep["2_signal_propagation"]["sparsity_ratio"]*100:.1f}%</b></p>
      <p>Acquired Skills: <b>{rep["10_skill_development"]["acquired_skills_count"]}</b> | Learned Words: <b>{rep["8_learning_events"]["learned_vocabulary_count"]}</b></p>
      <p>Learned Logic Ops: <b>{len(rep["8_learning_events"]["learned_logic_operations"])}</b> | Induced Rules: <b>{rep["8_learning_events"]["induced_reasoning_rules"]}</b></p>
      <p>Memory Stores: <code>{html.escape(json.dumps(rep["4_memory_retrieval"]["counts"]))}</code></p>
    </div>
  </div>
  <div class="card" style="margin-top:16px">
    <h2>Raw Structured Telemetry Snapshot</h2>
    <pre>{json_blob}</pre>
  </div>
</body>
</html>"""
        path.write_text(doc, encoding="utf-8")
        return str(path)

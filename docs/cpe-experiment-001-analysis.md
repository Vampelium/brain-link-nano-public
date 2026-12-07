# brain.link Nano — Cognitive Integration Experiment 001: Results & Failure Analysis

**Deliverable:** 12 — Experimental Results and Failure Analysis  
**Raw Data Artifact:** `docs/cpe-experiment-001-results.json`  
**Observability Artifact:** `docs/cpe-observability-snapshot.html`  
**Platform:** CPU-only, Python 3.13.14, Windows, zero external pretrained language models

---

## 1. Experimental Protocol & Anti-Leakage Controls

- **Seeds**: `[101, 202, 303]` (`10` held-out trials per capability per seed = `360` held-out capability evaluations per arm, plus training phases).
- **Disjoint Seed Generation**: Every capability benchmark derives held-out task parameters (entity names, numbers, constraint targets, spatial layouts, novel vocabulary tokens) from disjoint seed offsets (`seed * 10000 + capability_index * 313`), ensuring zero overlap with training instances and zero hardcoded benchmark solutions inside `backend/cpe/`.
- **Five-Arm Baseline & Budget Comparison**:
  1. `full_cpe`: Full 14-subsystem CPE (`256` `NeuralFabric` neurons, `16` populations, `max_cycles=6`, `learning_enabled=True`, `memory_enabled=True`).
  2. `single_cycle_budget`: Identical architecture restricted to a single pass (`max_cycles_per_task=1`).
  3. `memory_disabled`: `BrainMemory` disabled (`memory_enabled=False`).
  4. `learning_disabled`: Synaptic, pathway, skill, and policy plasticity frozen (`learning_enabled=False`).
  5. `rule_based_baseline`: Stateless deterministic heuristic lookup (`RuleBasedBaseline`).

---

## 2. Five-Arm Capability Results (Mean Across Seeds 101, 202, 303)

| Capability | `full_cpe` | `single_cycle` (`max_cycles=1`) | `memory_disabled` | `learning_disabled` | `rule_based_baseline` |
|---|---:|---:|---:|---:|---:|
| **Communication** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| **Memory** | **1.0000** | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| **Reasoning** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.5000 |
| **Mathematics** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.4000 |
| **Planning** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| **Learning** | **1.0000** | 1.0000 | 1.0000 | 0.3333 | 0.3000 |
| **Adaptation** | **1.0000** | 1.0000 | 1.0000 | 0.5000 | 0.0000 |
| **Creativity** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| **Reflection** | **1.0000** | 0.8667 | 1.0000 | 0.8667 | 0.0000 |
| **Generalization** | **1.0000** | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| **Persistence** | **1.0000** | 1.0000 | 1.0000 | 0.5000 | 0.0000 |
| **Integration** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| **Overall Mean** | **1.0000** | **0.9889** | **0.9167** | **0.6833** | **0.1000** |

### Resource Consumption & Sparsity Measurements

| Arm | Mean CPU Wall Time (ms) | Peak `tracemalloc` Bytes | Mean Cycles / Task | Mean CSP Inactive Sparsity |
|---|---:|---:|---:|---:|
| `full_cpe` | `5,719.62` ms | `6,921,517` B (~6.60 MB) | `1.008` | `35.71%` |
| `single_cycle_budget` | `5,655.66` ms | `5,134,838` B (~4.90 MB) | `1.000` | `35.71%` |
| `memory_disabled` | `2,446.65` ms | `4,222,878` B (~4.03 MB) | `1.008` | `50.00%` |
| `learning_disabled` | `3,589.44` ms | `4,387,788` B (~4.18 MB) | `1.438` | `35.71%` |

---

## 3. Cognitive Subsystem Ablation Results (Seed 101)

Disabling individual subsystems demonstrates modular causal responsibility rather than monolithic fallback:

| Ablation Arm | Overall Mean | Primary Degraded Capabilities |
|---|---:|---|
| `without_reflect` | `0.9250` | `reflection` (`1.00 -> 0.60`), `integration` (`1.00 -> 0.50`) — fails contradiction detection & self-correction |
| `without_imagine` | `0.9167` | `creativity` (`1.00 -> 0.00`) — loses constraint-guided conceptual blending & forward rollouts |
| `without_skill` | `0.9167` | `generalization` (`1.00 -> 0.00`) — cannot compile or transfer multi-step `acquired_skill` procedures |
| `without_social` | `0.9583` | `integration` (`1.00 -> 0.50`) — fails isolated false-belief perspective tasks while passing sandbox tasks |
| `without_logic` | `0.9167` | `mathematics` (`1.00 -> 0.00`) — loses exact AST evaluation, CSP solver, and operator composition |
| `without_reason` | `0.5417` | `reasoning` (`0.00`), `planning` (`0.00`), `communication` (`0.00`), `generalization` (`0.00`), `persistence` (`0.00`), `integration` (`0.50`) |

---

## 4. Developmental Curriculum Progression

Across all three seeds (`1101`, `1202`, `1303`), `DevelopmentalEnvironment` progressed through all **8 stages** (`Stage 1 — Basic cognition` through `Stage 8 — Integrated cognition`) at `10 / 10` held-out accuracy per stage (`threshold = 0.80`). Conversely, in `tests/test_cpe_integration.py`, disabling learning (`learning_enabled=False`) halts developmental advancement at **Stage 1**, confirming stage progression depends strictly on measured held-out competence rather than tick duration.

---

## 5. Failure Analysis, Negative Results & Open Limits

### 5.1 Unproven Native Neural Emergence (`emergent_transitive_selectivity_demonstrated = false`)
To test whether unguided local Hebbian plasticity in `NeuralFabric` (`128` rate neurons, `120` paired `A-B` and `B-C` exposures) spontaneously produces transitive `A -> C` inference without `BrainReason`:
- Trained `C - D` selectivity: `0.08408`
- Frozen-plasticity `C - D` selectivity: `0.08369`
- Shuffled-pair `C - D` selectivity: `0.08405`

**Conclusion**: Consistent with earlier `docs/superpowers/specs/2026-09-29-cell-connectivity-validation.md` findings, raw symmetric Hebbian co-activity slightly modifies recurrent recruitment relative to frozen weights (`+0.00039`), but does **not** produce selective multi-hop transitive inference above shuffled controls. High-accuracy transitive deduction, planning, and skill transfer in `CPE-001` derive from explicit **neural-symbolic subsystem integration** (`BrainReason`, `BrainLogic`, `BrainSkill`), not unguided emergence from `NeuralFabric` alone.

### 5.2 Architectural Failure Modes Identified & Corrected During Iteration
1. **Premise Contradiction Contamination**: Initially, feeding self-contradictory premises (`P(x)` and `not_P(x)`) into Step 6 committed both into persistent `BrainMemory.semantic`, causing `BrainReflect` to trigger contradiction alerts on subsequent unrelated tasks. *Fix*: Added pre-commit contradiction quarantine in Step 6 plus 3-hop entity-neighborhood scoping in `_gather_available_facts`.
2. **Associative Over-Caching on Algorithmic Tasks**: Allowing `BrainLearn.contextual_policies` to bind domain cue tokens (e.g., `"factorial_sandbox"`) to scalar outputs (`"120"`) degraded `integration` (`1.00 -> 0.50`) and `reasoning` (`1.00 -> 0.70`) on new inputs (`k = 7`). *Fix*: Scoped `contextual_policies` to discrete behavioral/option tasks while letting algorithmic/symbolic tasks reinforce `strategy_weights`, CSP `W_route`, and `NeuralFabric` plasticity.
3. **Permanent Failure Blacklisting Under Environmental Reversal**: When an option was punished in Phase 1 and later became optimal after a Phase 2 contingency reversal, static `BrainReflect.failure_signatures` suppressed recovery on `1 / 3` seeds (`adaptation = 0.6667`). *Fix*: Added non-stationarity detection in `BrainReflect.record_failure` (decaying prior locks when multiple options in the same context fail) and clearing failure locks on verified positive outcomes (`adaptation = 1.0000`).
4. **Episodic Recall Hallucination Under Missing Deductive Premises**: When `BrainReason` returned `insufficient_information` on an unknown entity query, fallback cue recall (`Candidate #9`) previously retrieved loosely overlapping episodes (`reflection = 0.70`). *Fix*: Restricted fallback episodic recall to non-query associative tasks so formal relational queries faithfully abstain (`reflection = 1.00`).

### 5.3 Remaining Limitations
- **Natural-Language Parser Scope**: `BrainLanguage` uses deterministic clause/frame grammars and learned lexical senses rather than broad-coverage syntactic parsing; complex nested English idioms outside supported relational/definitional/perspective clauses fall back to concept bag extraction.
- **Compositional Operator Synthesis Depth**: `BrainLogic.synthesize_learned_operation` bounds breadth-first search to pipeline depth `<= 3` (`<= 420` candidates) to stay within millisecond CPU budgets; synthesis of recursive or branching algorithms requires `BrainAction` sandbox code rather than `BrainLogic` pipeline search.

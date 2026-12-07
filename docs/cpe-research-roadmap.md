# brain.link — Research-Backed Cognitive Development Roadmap

**Document:** Deliverable 14 — Research-Backed Development Roadmap  
**Architecture:** `brain.link Nano` / Cognitive Processing Engine (`CPE-001`)

---

## 1. Scientific Inspirations & Computational Translation

`brain.link` uses computational neuroscience and cognitive science principles as engineering hypotheses rather than assuming biological fidelity automatically yields functional intelligence:

| Mechanism | Scientific Grounding | Current `brain.link` Realization | Empirical Status |
|---|---|---|---|
| **Sparse Recurrent Networks & Homeostasis** | Balanced E/I recurrence, intrinsic plasticity, synaptic scaling (Turrigiano, 2008). | `NeuralFabric` (`rate` & `spiking` models), incoming current budgets, weight-budget normalization, threshold homeostasis. | **Validated** (100k-cycle stability invariants pass; zero saturation/NaNs). |
| **Three-Factor Neuromodulated Hebbian & STDP Learning** | Dopamine-modulated eligibility traces and spike-timing credit assignment (Izhikevich, 2007; Gerstner et al., 2018). | `plasticity.py`, `timing.py`, `actions.py:reward`, and CSP `CognitiveSignalRouter.reinforce_pathways`. | **Validated** on two-choice reward, contingency reversal, and CSP pathway strengthening; **unproven** for deep multi-hop sequence chaining alone. |
| **Predictive Processing** | Hierarchical sensory/outcome prediction-error minimization (Rao & Ballard, 1999; Clark, 2013). | `prediction.py` sparse sensory & reward projections + `BrainWorld` transition error + `GlobalCognitiveState` prediction-error routing. | **Functional** for single-step sensory/reward and multi-step `BrainWorld` state-delta errors. |
| **Global Workspace Coordination** | Competitive coalition ignition and selective broadcast without a central homunculus (Baars, 1988; Dehaene et al., 1998). | `GlobalWorkspace` ignition + `BrainAttention` k-WTA filtering + task-sparse CSP routing (`~36%–50%` inactive subsystem sparsity per task). | **Validated** in `CPE-001`. |
| **Complementary Learning Systems & Consolidation** | Fast episodic encoding paired with slower semantic extraction and offline replay (McClelland et al., 1995; Kumaran et al., 2016). | `BrainMemory` 7-store hierarchy, contextual interference discriminators, `consolidate()`, controlled decay, and `NeuralFabric.sleep()`. | **Validated** for episodic interference isolation and LTM promotion; short-horizon neural sleep replay remains neutral (`~0.0` delta). |
| **Hierarchical Options & Skill Acquisition** | Temporally extended options with learned initiation sets and termination conditions (Sutton, Precup & Singh, 1999). | `SkillRuntime` (`ApplicabilityGate`) for embodied world trajectories + `BrainSkill` parameterized `CognitiveSkill` compilation & `compose_skills`. | **Validated** on zero-shot entity transfer and hierarchical composition (`acquired_skill`). |
| **Structure-Mapping Analogy & Compositional Program Synthesis** | Relational alignment (Gentner, 1983) and compositional library learning (Lake et al., 2017; Ellis et al., 2021). | `BrainReason.analogize` role-signature alignment + `BrainLogic.synthesize_learned_operation` bounded pipeline induction. | **Validated** on held-out unseen entities and composite numerical functions. |

---

## 2. Explicit Epistemic Audit: Programmed vs. Learned vs. Emergent

| Capability | Classification | Evidence & Honest Boundary |
|---|---|---|
| Elementary arithmetic, Boolean AST evaluation, finite-domain CSP backtracking | **Programmed** | Built-in foundational operators in `BrainLogic` (`provenance="programmed"`). |
| Synthesized composite mathematical operations (`double_plus_3`, nested learned ops) | **Learned (Compositional)** | Induced from input-output examples and verified before registration (`provenance="learned"`). |
| Forward/backward deductive unification, Modus Tollens, state-space BFS search | **Programmed** | Explicit symbolic inference mechanics in `BrainReason`. |
| Inductive feature-to-outcome rules & causal intervention edges | **Learned** | Extracted incrementally from observed examples with Laplace confidence (`provenance="learned"`). |
| Vocabulary definitions & polysemous word-to-concept senses | **Learned** | Stored in `BrainLanguage.learned_lexicon`, strictly separate from `SEED_LEXICON`. |
| Multi-step cognitive & world procedures (`cskill_*`, `skill_*`) | **Acquired Skill** | Compiled from repeated successful trajectories with discriminative `ApplicabilityGate` preconditions (`provenance="acquired_skill"`). |
| Forward rollouts, counterfactuals & conceptual blends | **Simulated** | Generated on cloned states in `BrainImagine`; quarantined from observed `BrainWorld` beliefs (`provenance="simulated"`). |
| Cue-to-action policies, strategy weights & CSP `W_route` gains | **Learned** | Adapted online from prediction error and eligibility traces (`BrainLearn`, `CognitiveSignalRouter`). |
| Multi-hop transitive reasoning purely from unguided `NeuralFabric` co-activity | **Not Emergent (Open)** | Native fabric emergence probe confirms local co-activity alters recurrent recruitment over frozen weights, but selective transitive chaining requires `BrainReason`. |

---

## 3. Phased Research & Engineering Roadmap

### Phase 1 — Integrated CPE-001 Prototype *(Completed)*
- Implemented the 14 cognitive subsystems, Cognitive Signal Protocol (CSP), persistent `GlobalCognitiveState`, 16-step recurrent cycle, 8-stage capability-gated developmental curriculum, AST-isolated `SandboxExecutor`, observability monitor, and 12-domain benchmark suite on CPU.

### Phase 2 — Temporal Sequence Asymmetry in `NeuralFabric`
- **Problem**: Both prior `cell_demo` experiments (`2/5` seeds) and the `CPE-001` native emergence probe show symmetric co-activity recruitment (`shuffled` controls recruit downstream cells comparably to ordered training).
- **Research Direction**: Introduce asymmetric dendritic compartmentalization / heterogeneous axonal delay learning and inhibitory disinhibition gates in `SynapticGraph` so `A -> B -> C` sequence order is selectively encoded in native spiking dynamics without requiring `SkillCandidate` macro wrappers.

### Phase 3 — Closed-Loop `ChunkWorld` Executive & World-Model Integration
- **Problem**: `NeuralFabric` `neural` control mode (`-0.00235` mean reward) still trails `shadow` scaffolding (`+0.00846`) in open-ended 2D survival chunks, and `ChunkWorld` lacks compositional object construction.
- **Research Direction**: Couple `BrainExecutive` subgoal decomposition and `BrainImagine` multi-step rollouts directly to `ChunkWorld` navigation and multi-resource crafting entities under matched CPU tick budgets.

### Phase 4 — Sleep-Driven Schema Abstraction & Continual Interference Stress Testing
- **Problem**: Over short 12-tick windows, `NeuralFabric.sleep()` shows neutral retention delta (`~0.0`), while long-horizon 10,000-task continual learning across shifting domains has not yet been stress-tested for semantic drift.
- **Research Direction**: Evaluate long-horizon interleaved curricula (10+ task families) comparing replay-enabled vs. replay-disabled consolidation on catastrophic interference and cross-domain skill abstraction.

### Phase 5 — Optional External Linguistic & Tool Interfaces
- **Architecture Rule**: Keep `CognitiveProcessingEngine` 100% independently runnable and testable on CPU without LLMs. Introduce an optional external translator adapter strictly confined to `BrainLanguage` surface parsing/realization for open-domain natural text, verified by `BrainReflect` and `BrainLogic` so external fluency never substitutes for internal reasoning.

# `brain.link Nano` Documentation & Active Research Index

> [!NOTE]
> **Active Research Notice** — This repository contains the public **Code Simulation Edition** of `brain.link Nano` by **Vampelium** (excluding the internal web frontend, FastAPI server, 2D procedural grid world, and unvalidated language-room prototypes). All claims in these documents are scoped to measured artifacts and unit-tested invariants in this repository.

## Core Guides & Specifications

1. **[Virtual Learning Room, VampShell & Guardian Operator Guide](virtual-learning-room-operator-guide.md)**
   - Complete architecture and CLI reference for `SimCore`, `MicroWorld`, the 9×5 Workstation PC (`web-chat-app` & `--forever` study mode), `AttemptVerdictLedger` execution vs. hidden grading separation, `VampShell` zero-daemon Windows NT Kernel `AppContainer` + `JobObject` isolation, `Guardian` latched emergency stop, and terminal key bindings.
2. **[Embodied Psychophysiology Bridge & Companion Analyzers](embodied-simulation.md)**
   - How `RoomEmbodimentBridge` connects `EmbodiedSystem` (28+ anatomical regions, peripheral-to-thalamic signal conduction, vitals, hydration, muscular load) and `FemalePhysiologySystem` (28-day endocrine curves, interoception, reward neurotransmitters, circadian sleep pressure) into `MicroWorld` and `CognitiveProcessingEngine`, plus usage of `brain-body`, `brain-mind`, and `brain-bodymind`.
3. **[Cognitive Processing Engine (CPE) Architectural Specification](cpe-architectural-specification.md)**
   - Specification of the 14 cognitive subsystems (`BrainComm`, `BrainLanguage`, `BrainMemory`, `BrainAttention`, `BrainReason`, `BrainLogic`, `BrainExecutive`, `BrainImagine`, `BrainAction`, `BrainLearn`, `BrainReflect`, `BrainSkill`, `BrainWorld`, `BrainSocial`), the typed Cognitive Signal Protocol (`CSP`), sparse dynamic routing, Global Cognitive State, and the 16-step cognitive cycle.
4. **[CPE Experiment 001 Results & Failure Analysis](cpe-experiment-001-analysis.md)**
   - Multi-seed 12-capability benchmark results, subsystem ablation findings, and explicit failure-mode analysis.
5. **[Research-Backed Development Roadmap](cpe-research-roadmap.md)**
   - Next research milestones for open-ended program synthesis, native neural sequence chaining, and cross-session skill consolidation.

## Reproducible Artifacts & Terminal Captures

- [`vlr-experiment-report.json`](vlr-experiment-report.json) — Machine-readable report produced by `python -m scripts.vlr_demo` covering NT kernel containment health, grading-ledger checks, 30-day virtual clock benchmarks, polyglot room conformance, and 3-arm learning comparisons.
- [`cpe-experiment-001-results.json`](cpe-experiment-001-results.json) — Raw multi-seed output from `python -m scripts.cpe_experiment_001`.
- [`captures/`](captures/) — Reference wide (`132×38`) and compact (`80×24`) plain-text captures of the Simulation and Companion Body terminal dashboards.

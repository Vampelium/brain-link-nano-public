# brain.link Nano (`brain-link-nano`)

> [!IMPORTANT]
> **Active Research Status** — `brain.link` is an active research prototype developed by **Vampelium**. It studies local, CPU-only cognitive architectures, embodied psychophysiological modulation, and kernel-isolated code-learning environments **without external LLM APIs, GPU dependencies, web servers, or Docker daemons**. Every subsystem explicitly labels provenance (`programmed`, `learned`, `acquired_skill`, `recalled`, `observed`, `simulated`, or `scripted_fixture`) so verified engineering results remain strictly separated from open research questions in emergent neural synthesis.

`brain.link Nano` (Public Code Simulation Edition) is a headless, terminal-first Python + NumPy runtime that couples:

1. **`SimCore` & `MicroWorld` (`backend/simcore/`)** — Contained programming learning rooms and a simulated **9×5 Studio & Dual-Monitor Workstation PC** (confined VS Code IDE, read-only developer browser, and integrated terminal) supporting Python, Rust, JavaScript, and multi-file web application synthesis (`web-chat-app`) across `1`-, `7`-, `30`-day, and `--forever` virtual time horizons.
2. **`CognitiveProcessingEngine` (`CPE`, `backend/cpe/`) & `NeuralFabric` (`backend/brain/`)** — A 14-subsystem cognitive architecture communicating over a sparse typed **Cognitive Signal Protocol (CSP)** coupled to a recurrent/spiking NumPy neural graph (`1,024` rate neurons by default; `5,000` spiking cells in `config/brain.cells.yaml`) with Hebbian/eligibility plasticity and sleep replay.
3. **Embodied Mind × Body Bridge (`backend/simcore/embodied_mind_bridge.py`, `backend/embodiment/`, `backend/physiology/`)** — Closed-loop homeostatic, neuroendocrine, autonomic, and interoceptive coupling that modulates working memory capacity, attention stability, fatigue, and sleep consolidation while the agent works at the Workstation PC.
4. **`VampShell` (`backend/vampshell/`) & `GuardianSupervisor` (`backend/guardian/`)** — Zero-daemon, `0 MB` idle RAM sandbox isolation modeled on declarative `version: 1` OpenShell YAML policies, Cedar-style `forbid`-overrides-`permit` formal safety verification, and OCSF v1.8.0 hash-chained telemetry, backed directly by native Windows NT Kernel `AppContainer` (`CapabilityCount=0` Windows Filtering Platform default-deny network) + protected SDDL NTFS DACLs + `JobObject` limits (with POSIX `Landlock`/`rlimit` fallback).

---

## Quickstart

Requires **Python 3.12+** (tested on Python 3.13) and only two Python dependencies (`numpy` and `PyYAML`). No frontend build, Node.js runtime, web server, or Docker Desktop is required.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Verify zero-daemon NT kernel isolation & Guardian health
.\.venv\Scripts\vampshell.exe status
.\.venv\Scripts\python.exe -m backend.main guardian status

# Run a 30-virtual-day Python code-repair room
.\.venv\Scripts\python.exe -m backend.main room start --lesson python-repair --seed 101 --virtual-days 30
```

### Linux / macOS (POSIX fallback)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m backend.main room start --lesson python-repair --seed 101 --virtual-days 30
```

> [!NOTE]
> On Windows 10/11, `VampShell` enforces full kernel `AppContainer` + Windows Filtering Platform + NTFS DACL + `JobObject` isolation. On Linux/POSIX, `VampShell` uses `PosixLandlockRlimitDriver` process/resource containment.

---

## Live Terminal Dashboards & Companion Analyzers

Start a detached background learning room (for example, in continuous `--forever` workstation study mode) and attach any combination of read-only terminal analyzers concurrently in separate terminals:

```powershell
# 1. Start a detached background room at the Desk & Workstation PC
.\.venv\Scripts\python.exe -m backend.main room start --lesson python-repair --seed 101 --virtual-days 30 --detach --step-delay 1.0 --run-id demo-101

# 2. Primary Virtual Learning Room Operator Command Center (dashed containment boundary, clock, diffs, tests, Guardian E-Stop)
.\.venv\Scripts\python.exe -m backend.main terminal --view simulation --run-id demo-101

# 3. Companion Mind, CPE & Learning Analyzer (5 tabs: CPE 14-subsystem matrix, NeuralFabric, memory, code progress)
.\.venv\Scripts\brain-mind.exe --run-id demo-101

# 4. Companion Body, Anatomy & Physiology Analyzer (clinical silhouette, vitals, F1-F10 overlays, organ inspector)
.\.venv\Scripts\brain-body.exe --run-id demo-101

# 5. Coupled Body x Mind Psychophysiology Analyzer (live homeostatic/neurochemical modulation of CPE working memory & attention)
.\.venv\Scripts\brain-bodymind.exe --run-id demo-101
```

All four views are also accessible through `python -m backend.main terminal --view <simulation|mind|body|bodymind>`. Closing any viewer (`q`) preserves your scroll/panel cursor and leaves background rooms supervised by `Guardian`.

---

## Code Simulation Workflows

### Built-in Curriculum & Held-Out Lessons

| Lesson ID | Language | Split | Task Family | Description |
| --- | --- | --- | --- | --- |
| `python-repair` | Python | Curriculum | `guard_division` | Repair empty-input `ZeroDivisionError` in `safe_mean` |
| `python-repair-window` | Python | Curriculum | `guard_division` | Repair non-positive duration handling in `throughput_per_sec` |
| `python-stub` | Python | Curriculum | `seq_dedupe_filter` | Synthesize order-preserving positive deduplication from an empty stub |
| `python-stub-text` | Python | Curriculum | `text_normalize` | Synthesize whitespace/case token normalizer from an empty stub |
| `python-heldout-repair` | Python | Held-Out | `guard_division` | Unseen weighted-average empty/zero-weight guard transfer check |
| `python-heldout-trimmed` | Python | Held-Out | `guard_division` | Unseen trimmed-mean empty-slice transfer check |
| `python-heldout-stub` | Python | Held-Out | `seq_dedupe_filter` | Unseen sequence deduplication transfer check |
| `rust-repair` / `rust-heldout-repair` | Rust | Curriculum / Held-Out | `guard_division` | Cross-language division-guard repair (`rustc` toolchain when installed) |
| `js-repair` / `js-heldout-repair` | JavaScript | Curriculum / Held-Out | `guard_division` | Cross-language division-guard repair (`node` toolchain when installed) |
| `web-chat-app` / `web-chat-app-heldout` | Python (WSGI + HTML/JS) | Curriculum / Held-Out | `fullstack_web_chat` | Multi-file workstation room challenge (HTTP API, XSS sanitization, rooms, reactions, search) |

### Polyglot Parallel Rooms, Workstation `--forever` Mode, and Experiments

```powershell
# Run concurrent polyglot rooms (World A / Python, World B / Rust, World C / JavaScript)
.\.venv\Scripts\python.exe -m backend.main room parallel --preset polyglot --seed 301

# Run the unassisted multi-file VS Code Workstation room continuously
.\.venv\Scripts\python.exe -m backend.main room start --lesson web-chat-app --seed 101 --forever --detach --run-id chat-study-101

# Run controlled learning-enabled vs learning-disabled vs scripted-baseline comparisons
.\.venv\Scripts\python.exe -m backend.main room experiment --suite all --seed 101 --output docs\room-experiments.json

# Run full end-to-end verification & regenerate machine-readable report + wide/narrow TUI captures
.\.venv\Scripts\python.exe -m scripts.vlr_demo --output docs\vlr-experiment-report.json
```

### Safety, Containment & Emergency Stop (`Guardian` + `VampShell`)

```powershell
# Inspect sandbox isolation, active/queued job leases, doc gateway status, and OCSF telemetry
.\.venv\Scripts\python.exe -m backend.main guardian status
.\.venv\Scripts\vampshell.exe status

# Trigger latched Emergency Stop across all rooms and active guest processes
.\.venv\Scripts\python.exe -m backend.main guardian stop --all --reason "operator halt"

# Reconcile orphan leases and explicitly rearm Guardian after verifying clean state
.\.venv\Scripts\python.exe -m backend.main guardian reconcile
.\.venv\Scripts\python.exe -m backend.main guardian rearm --reason "verified clean sandbox state"
```

---

## Independent Execution vs. Authoritative Grading

`backend/cpe/execution_grading.py` separates process execution from correctness evaluation:

- **Execution states**: `queued`, `running`, `finished`, `error`, `timed_out`, `blocked`, `cancelled`
- **Evaluation states**: `ungraded`, `passed`, `failed`, `unavailable`, `error`

Ungraded executions always receive `0.0` correctness reward (`verified=False`) and cannot promote `VerifiedLesson`s or skills. `IndependentEvaluator` keeps hidden test suites (`_PRIVATE_HIDDEN_SUITES`) strictly on the host outside every room workspace and guest sandbox, grading candidates over a typed I/O vector protocol (`eval-protocol-v1.0`) and sealing at most one HMAC-authenticated `AuthoritativeVerdict` per attempt in `AttemptVerdictLedger`.

---

## Active Research Boundaries & Known Limitations

Because `brain.link` is an **active research platform**, we document both what is empirically verified today and what remains unsolved:

- **Verified today**:
  - Zero-daemon Windows NT Kernel containment (`AppContainer` + WFP default-deny network + protected SDDL NTFS DACLs + `JobObject` memory/CPU/PID caps) and latched `Guardian` emergency-stop recovery.
  - Strict separation of execution vs. hidden authoritative grading (`AttemptVerdictLedger`), preventing ungraded, duplicate, stale-digest, or conflicting rewards.
  - Curriculum-to-held-out `VerifiedLesson` retention across `MicroWorld.reset_room()`, reducing held-out Python repair attempts once an operator schema is verified (`docs/vlr-experiment-report.json`).
  - Deterministic `O(1)` event-driven `VirtualClock` (`30` simulated days in `< 50 ms` of clock/CPE overhead, plus unbounded `--forever` circadian scheduling).
  - Bidirectional psychophysiological modulation (`RoomEmbodimentBridge`) coupling hydration, nutrition, fatigue, HPA stress, neuroendocrine curves, and sleep replay to CPE working memory and subsystem activations.
- **Open research problems (not yet solved)**:
  - **Open-ended program synthesis**: `CPECodeAuthor` and `OpenEndedVSCodeExplorer` currently search over bounded AST repair operators, combinator grammars, and stdlib curiosity probes. Unassisted synthesis of complex multi-file applications (such as solving `web-chat-app` from scratch without pre-written templates) remains an open research benchmark rather than a solved capability.
  - **Native neural sequence chaining**: While `NeuralFabric` and spiking cells (`config/brain.cells.yaml`) achieve `100%` held-out accuracy on small reward-reversal tasks across 5 seeds, selective order-specific `A → B → C` recurrent sequence chaining has not yet outperformed shuffled association controls.
  - **Computational abstractions**: The anatomical, endocrine, and spiking-cell models are normalized mathematical signals for embodied cognitive research, not clinical, medical, or biological simulations.

---

## Repository Layout

```text
brain-link-nano-public/
├── backend/
│   ├── brain/          # NeuralFabric sparse recurrent & spiking NumPy graph, plasticity, modulation
│   ├── consolidation/  # Bounded sparse activity traces, sleep replay, pure-recurrent retention probes
│   ├── cpe/            # 14-subsystem Cognitive Processing Engine, CSP router, AttemptVerdictLedger
│   ├── diagnostics/    # NeuralFabric connectivity, population mutual information, coactivity assemblies
│   ├── embodiment/     # 28+ anatomical regions, peripheral-to-thalamic conduction, TUI body renderer
│   ├── encoding/       # Deterministic sparse distributed sensory & action encoders
│   ├── guardian/       # External supervisor, latched E-Stop, HMAC leases, inert HTTPS doc importer
│   ├── persistence/    # Validated allow_pickle=False NumPy checkpoint serialization
│   ├── physiology/     # Neuroendocrine curves, interoception, homeostatic & reward dynamics
│   ├── simcore/        # SimCore, MicroWorld, 9x5 Workstation PC (VS Code/Browser/Terminal), evaluator, TUI
│   ├── vampshell/      # OpenShell-compatible YAML policy, Cedar prover, OCSF logger, Win32 AppContainer driver
│   ├── body_cli.py     # Companion Body, Anatomy & Physiology Analyzer CLI (brain-body)
│   ├── bodymind_cli.py # Coupled Body x Mind Psychophysiology Analyzer CLI (brain-bodymind)
│   ├── mind_cli.py     # Companion Mind, CPE & Learning Analyzer CLI (brain-mind)
│   ├── main.py         # Unified CLI entrypoint (brain / brainlink)
│   └── terminal.py     # Cross-platform ANSI/keyboard console driver
├── config/             # Neural presets (brain.yaml, brain.cells.yaml) & VampShell YAML policies
├── docs/               # Operator guides, architectural specs, captures, and JSON experiment reports
├── scripts/            # Reproducible VLR, CPE, NeuralFabric, and spiking-cell benchmarks & demos
├── tests/              # Comprehensive unit, containment, grading, workstation, and CLI test suite
├── LICENSE             # MIT License (Copyright (c) 2026 Vampelium)
├── pyproject.toml      # Package metadata & console scripts
└── requirements.txt    # Minimal CPU-only dependencies (numpy, PyYAML)
```

---

## Verification & Testing

Run the full automated test suite and standalone research benchmarks from the repository root:

```powershell
# Full unit & containment test suite
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Standalone CPE 16-step cognitive cycle demo & multi-seed 12-capability evaluation
.\.venv\Scripts\python.exe -m backend.main cpe demo
.\.venv\Scripts\python.exe -m scripts.cpe_experiment_001 --seeds 101 202 303 --trials 10

# NeuralFabric & spiking-cell benchmarks
.\.venv\Scripts\python.exe -m scripts.fabric_demo --experiment all --seeds 1 2 3 4 5 --trials 2000 --json
.\.venv\Scripts\python.exe -m scripts.cell_demo --experiment all --seeds 1 2 3 4 5 --trials 2000 --json
```

---

## Documentation

- [Documentation & Research Index](docs/README.md)
- [Virtual Learning Room, VampShell & Guardian Operator Guide](docs/virtual-learning-room-operator-guide.md)
- [Embodied Psychophysiology Bridge & Companion Analyzers](docs/embodied-simulation.md)
- [CPE Architectural Specification](docs/cpe-architectural-specification.md)
- [CPE Experiment 001 Results & Failure Analysis](docs/cpe-experiment-001-analysis.md)
- [Research-Backed Development Roadmap](docs/cpe-research-roadmap.md)
- [Virtual Learning Room Experiment Report (`JSON`)](docs/vlr-experiment-report.json)

Public documentation and empirical research summaries are also published at **[brainlink.vamps.dev](https://brainlink.vamps.dev)**.

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Vampelium.

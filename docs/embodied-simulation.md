# Embodied Psychophysiology Bridge & Companion Analyzers

> [!IMPORTANT]
> **Active Research Abstraction** — The anatomical, neuroendocrine, and homeostatic models in `brain.link Nano` are normalized mathematical signals designed to study how bodily constraints (fatigue, stress, hydration, pain, circadian sleep pressure, and neuromodulators) modulate cognitive problem-solving in a code-learning environment. They are **not** clinical, medical, or biomechanical simulations.

## Overview

Inside every `MicroWorld` Virtual Learning Room, `RoomEmbodimentBridge` (`backend/simcore/embodied_mind_bridge.py`) closes a bidirectional loop between the agent's virtual body and its `CognitiveProcessingEngine` (`CPE`) + `NeuralFabric` while working in the 9×5 Studio & Workstation PC (`Desk`, `Workstation PC`, `Bookshelf`, `Kitchenette`, `Restroom/Care`, and `Sleep Bed`):

1. **`EmbodiedSystem` (`backend/embodiment/`)**:
   - Models 28+ canonical anatomical regions and tissues, peripheral → spinal → brainstem → thalamic signal conduction with finite stage latencies, cardiovascular vitals, HPA axis (`cortisol`, `adrenaline`), hydration/bladder balance, immune healing, and wrist/posture motor load during extended VS Code typing.
2. **`FemalePhysiologySystem` (`backend/physiology/`)**:
   - Models a configurable 21–35 day (28-day mean) endocrine clock (`GnRH`, `FSH`, `LH`, `estradiol`, `progesterone`, `inhibin`, `prolactin`), phase-dependent interoceptive sensations, hunger, sleep pressure, and `RewardPleasureSystem` (`dopamine`, `serotonin`, `oxytocin`, `endorphins`).
3. **Somatic → Cognitive Modulation**:
   - Delivered thalamic signals project directly into `NeuralFabric` via sparse distributed sensory encoding.
   - `FemalePhysiologySystem.modifiers()` dynamically bounds prefrontal working-memory capacity (`3..7` slots), attention stability, reward sensitivity, and rest motivation on every room step.
   - When thirst, hunger, bladder urgency, posture strain, or sleep pressure crosses homeostatic thresholds, the agent autonomously walks from the Workstation PC (`4,1`) to the Kitchenette (`7,2`), Restroom/Care station (`2,3`), or Sleep Bed (`1,4`) for physiological recovery and `NeuralFabric` sleep replay consolidation.
4. **Cognitive → Somatic Feedback**:
   - Syntax/lint errors, failed test runs, verified hidden evaluations, and documentation discoveries drive amygdala appraisal, autonomic arousal, cortisol spikes, or dopaminergic/serotonergic relief.

---

## Live Companion Analyzer CLIs (Windows PowerShell)

Start a background Virtual Learning Room and inspect its live mind and body telemetry from separate terminal windows:

```powershell
# Start a background learning room
.\.venv\Scripts\python.exe -m backend.main room start --lesson python-repair --seed 101 --virtual-days 30 --detach --step-delay 1.0 --run-id run-101

# 1. Body, Anatomy & Physiology Analyzer
.\.venv\Scripts\brain-body.exe --run-id run-101
# (or: .\.venv\Scripts\python.exe -m backend.main terminal --view body --run-id run-101)

# 2. Mind, CPE & Learning Analyzer
.\.venv\Scripts\brain-mind.exe --run-id run-101
# (or: .\.venv\Scripts\python.exe -m backend.main terminal --view mind --run-id run-101)

# 3. Coupled Body x Mind Psychophysiology Analyzer
.\.venv\Scripts\brain-bodymind.exe --run-id run-101
# (or: .\.venv\Scripts\python.exe -m backend.main terminal --view bodymind --run-id run-101)
```

Pass `--once --no-color` to render a single plain-text snapshot frame, or `--json` to emit machine-readable telemetry (`mind_telemetry.json` / `body_telemetry.json`). All three analyzers are strictly read-only and never mutate RNG or room state.

### Companion Analyzer Controls

- **`brain-body` (`--view body`)**:
  - Draws a clinical anatomical silhouette alongside live vitals, HPA stress, hydration/hunger/bladder meters, cycle hormones, and active Workstation PC posture.
  - `Up` / `Down` or `[` / `]`: Navigate anatomical regions (`brain`, `heart`, `lungs`, `stomach`, `liver`, `kidneys`, `bladder`, `spinal_cord`, `ovaries`, `uterus`, `left_hand`, `right_hand`, etc.).
  - `o` or `F1`–`F10`: Cycle clinical overlays (`anatomy`, `neural`, `pain`, `perfusion`, `temperature`, `hormones`, `stress`, `injury`, `inflammation`, `reproductive`).
  - `s`: Toggle live peripheral → thalamic nerve signal queue view.
  - `w` / `Tab`: Switch between active/recent Virtual Learning Room runs.
  - `q`: Quit analyzer (leaves background room running).
- **`brain-mind` (`--view mind`)**:
  - `1`–`5` or `[` / `]`: Switch across 5 cognitive inspection tabs (CPE 14-subsystem activations & CSP routing sparsity, `NeuralFabric` population dynamics, working/episodic/verified memory stores, code authoring & evaluation metrics, and cognitive event timeline).
- **`brain-bodymind` (`--view bodymind`)**:
  - Displays side-by-side somatic telemetry, active cognitive modifiers (`working_memory_capacity`, `attention_stability`, `reward_sensitivity`), recent `coupling_log` events, and time-series sparklines (`telemetry_series.jsonl`).

---

## Configuration (`config/brain.yaml`)

```yaml
body:
  biological_sex: female
  age_group: adult
  neural_cycles: 8
  slow_interval: 10
  max_events: 256
  max_signals: 256
  max_injuries: 64
  max_samples: 128

reproductive_system:
  enabled: true
  cycle_simulation: true

nervous_system:
  interoception: true
  nociception: true
  noise: 0.015

endocrine:
  enabled: true

immune_system:
  enabled: true

injury_simulation:
  enabled: true
```

Disabling `nociception`, `interoception`, `reproductive_system`, `endocrine`, or `immune_system` cleanly suppresses the corresponding pathway and its downstream modulation (verified in `tests/test_embodiment.py` and `tests/test_companion_analyzers.py`).

---

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_embodiment.py tests/test_companion_analyzers.py -v
```

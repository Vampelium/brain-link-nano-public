"""Closed-Loop Artificial Human & Brain Psychophysiology Bridge for MicroWorld.

Connects `brain.link`'s complete biological and cognitive architecture into one
bidirectional artificial human inside the Virtual Learning Room:
- `FemalePhysiologySystem`: 28-day endocrine cycle (`E2`, `P4`, `LH`, `FSH`), appetite/hunger,
  sleep pressure, nociceptive cramps/headache, `RewardPleasureSystem` (`dopamine`,
  `serotonin`, `oxytocin`, `endorphins`), and `modifiers()` (`working_memory_capacity`,
  `attention_stability`, `reward_sensitivity`, `stress_sensitivity`, `rest_motivation`).
- `EmbodiedSystem`: 28+ anatomical regions/tissues, peripheral -> spinal -> brainstem ->
  thalamus signal conduction, cardiovascular vitals, HPA cortisol/adrenaline, hydration &
  bladder, immune tissue healing, and skeletal muscle motor load/strain.
- `Hypothalamus` & `Amygdala`: homeostatic drives and emotional appraisal.
- `CognitiveProcessingEngine` + `NeuralFabric`: receives thalamic interoceptive/nociceptive
  neural projections on every tick, dynamically adjusts working memory capacity and
  subsystem activations from physiological modifiers, tags episodic memories with somatic
  context, and autonomously satisfies human needs (hydration, nutrition, restroom,
  self-care/stretching, and circadian sleep consolidation).
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np

from backend.brain.amygdala import Amygdala
from backend.brain.hypothalamus import Hypothalamus
from backend.cpe.engine import CognitiveProcessingEngine
from backend.cpe.observability import CognitiveObservability
from backend.embodiment.system import EmbodiedSystem, JOINTS
from backend.guardian.audit import atomic_write_json, utc_iso
from backend.physiology.endocrine import clamp
from backend.physiology.female_physiology import FemalePhysiologySystem
from backend.physiology.physiology_profile import FemalePhysiologyProfile


class RoomEmbodimentBridge:
    """Bidirectional Artificial Human Body <-> CPE Brain loop for MicroWorld."""

    def __init__(self, *, run_dir: Path, run_id: str, seed: int, cpe: CognitiveProcessingEngine) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.run_id = str(run_id)
        self.seed = int(seed)
        self.cpe = cpe
        self.observability = CognitiveObservability(self.cpe)

        profile = FemalePhysiologyProfile(seed=self.seed)
        self.physiology = FemalePhysiologySystem(profile=profile, ticks_per_day=50)
        self.body = EmbodiedSystem(self.physiology, seed=self.seed)
        self.drives = Hypothalamus()
        self.emotions = Amygdala()
        self.coupling_log: deque[dict] = deque(maxlen=64)
        self.attempt_metrics: deque[dict] = deque(maxlen=80)

        self.mind_path = self.run_dir / "mind_telemetry.json"
        self.body_path = self.run_dir / "body_telemetry.json"
        self.series_path = self.run_dir / "telemetry_series.jsonl"
        self._series_seq = 0

        # Advance 1 baseline physiological tick and project initial interoception into Brain
        self.body.posture["position"] = [4, 2]
        self.body.posture["last_action"] = "sit_at_desk"
        signals = self.body.advance(self.body.tick + 1, sleeping=False)
        self._project_body_signals_to_brain(signals)
        self._sync_physiology_to_brain()

    # ------------------------------------------------------------------
    # Core Bidirectional Body <-> Brain Neural & Hormonal Coupling
    # ------------------------------------------------------------------

    def _project_body_signals_to_brain(self, signals: list[dict]) -> None:
        """Project delivered Peripheral -> Spinal -> Brainstem -> Thalamus signals into NeuralFabric."""
        if not signals or not self.cpe.owns_fabric:
            return
        pattern = np.zeros(self.cpe.fabric.config.neurons, dtype=np.float32)
        for sig in signals[-16:]:
            encoded = self.cpe.sensory_encoder.encode({
                "content": f"body:{sig.get('modality', 'interoception')}",
                "properties": {"body_region": sig.get("origin", "body")},
            })
            weight = float(sig.get("strength", 0.0)) * float(sig.get("attention", 0.5)) * 0.35
            if weight > 0.005:
                pattern = np.maximum(pattern, encoded * weight)
        if float(pattern.max()) > 0.0:
            self.cpe.fabric.step(pattern, cycles=1, learn=False)

    def _sync_physiology_to_brain(self) -> dict:
        """Apply `FemalePhysiologySystem.modifiers()` and interoceptive state directly onto CPE."""
        mods = self.physiology.modifiers()
        # 1. Fatigue & sleep pressure dynamically constrain Prefrontal Working Memory slots (4..7)
        self.cpe.memory.wm_limit = max(3, int(mods["working_memory_capacity"]))
        self.cpe.state.effective_wm_limit = self.cpe.memory.wm_limit
        while len(self.cpe.memory.working) > self.cpe.memory.wm_limit:
            self.cpe.memory.working.pop(0)

        # 2. Modulate CPE subsystem baseline readiness from hormones, neurotransmitters & arousal
        attn_stab = float(mods["attention_stability"])
        rew_sens = float(mods["reward_sensitivity"])
        oxyt = float(self.physiology.reward.oxytocin)
        sero = float(self.physiology.reward.serotonin)
        self.cpe.subsystems["attention"].activation_level = clamp(
            0.35 + 0.45 * attn_stab - 0.15 * self.body.stress["cortisol"]
        )
        self.cpe.subsystems["social"].activation_level = clamp(0.18 + 0.55 * oxyt + 0.15 * sero)
        self.cpe.subsystems["comm"].activation_level = clamp(0.42 + 0.30 * attn_stab + 0.15 * oxyt)
        self.cpe.subsystems["world"].activation_level = clamp(0.45 + 0.25 * self.body.autonomic["arousal"])

        # 3. Surface salient bodily sensations into CPE Global Cognitive Workspace (`active_concepts`)
        sensations = [
            ("hunger", self.physiology.hunger, 0.35),
            ("thirst", self.body.thirst, 0.22),
            ("bladder_urgency", self.body.bladder, 0.50),
            ("fatigue", self.body.fatigue, 0.38),
            ("pelvic_or_muscle_pain", max(r["pain"] for r in self.body.regions.values()), 0.14),
            ("dopamine_drive", self.physiology.reward.dopamine, 0.32),
        ]
        for label, val, thresh in sensations:
            if val >= thresh:
                self.cpe.state.activate_concept(f"interoception:{label}", float(val), source="world")
                if val >= thresh + 0.15:
                    self.cpe.memory.store_working(
                        f"body:{label}",
                        {"sensation": label, "intensity": round(float(val), 3)},
                        concepts=[f"interoception:{label}"],
                        context_id=self.run_id,
                        strength=clamp(float(val)),
                        tick=self.body.tick,
                    )
        return mods

    def _advance_awake_metabolism(self, virtual_minutes: float) -> list[dict]:
        """Advance realistic human hydration, hunger, bladder & circadian clock over `virtual_minutes`."""
        scale = max(0.25, float(virtual_minutes) / 30.0)
        self.body.hydration = clamp(self.body.hydration - 0.022 * scale)
        self.body.thirst = round(1.0 - self.body.hydration, 6)
        self.body.bladder = clamp(self.body.bladder + 0.026 * scale)
        self.physiology.hunger = clamp(self.physiology.hunger + 0.020 * scale)
        self.physiology.sleep_pressure = clamp(self.physiology.sleep_pressure + 0.018 * scale)
        self.body.energy = clamp(self.body.energy - 0.012 * scale)
        signals = self.body.advance(self.body.tick + 1, sleeping=False)
        self._project_body_signals_to_brain(signals)
        return signals

    def _record_somatic_episode(self, *, action: str, summary: str, reward: float) -> None:
        """Bind bodily context (`cycle_day`, `hormones`, `pain`, `cortisol`, `dopamine`) to memory."""
        self.body.record_memory({"observation": summary[:64], "action": action, "reward": round(float(reward), 4)})
        ctx = self.body.memory_context()
        cues = [
            f"phase:{ctx.get('phase', 'active')}",
            f"action:{action}",
            "state:stressed" if self.body.stress["cortisol"] > 0.12 else "state:regulated",
        ]
        self.cpe.memory.store_episode(
            cues=cues,
            action=action,
            outcome={"summary": summary[:80], "somatic": {"hr": round(self.body.vitals["heart_rate"], 1), "da": round(self.physiology.reward.dopamine, 3)}},
            reward=float(reward),
            context_id=self.run_id,
            tick=self.body.tick,
        )

    def _log_coupling(self, trigger: str, mind_effect: str, body_effect: str, valence: float) -> None:
        self.coupling_log.append({
            "seq": len(self.coupling_log) + 1 + self._series_seq,
            "timestamp_utc": utc_iso(),
            "body_tick": self.body.tick,
            "cpe_tick": self.cpe.state.tick,
            "trigger": trigger[:88],
            "mind_effect": mind_effect[:96],
            "body_effect": body_effect[:96],
            "valence": round(float(valence), 3),
        })

    def cognitive_exploration_profile(self) -> dict:
        """Return Brain-Body state parameters that modulate CPE/VSCode problem-solving."""
        mods = self.physiology.modifiers()
        return {
            "attention_stability": mods["attention_stability"],
            "working_memory_capacity": mods["working_memory_capacity"],
            "reward_sensitivity": mods["reward_sensitivity"],
            "curiosity": round(self.drives.curiosity, 3),
            "dopamine": round(self.physiology.reward.dopamine, 3),
            "cortisol": round(self.body.stress["cortisol"], 3),
        }

    # ------------------------------------------------------------------
    # Autonomous Human Homeostatic Actions (Water, Food, Restroom, Care, Sleep)
    # ------------------------------------------------------------------

    def on_drink_water(self, *, workstation_pos: list[int]) -> None:
        """Walk to Kitchenette (`K`) to hydrate mouth, bloodstream & kidneys."""
        self.body.posture["position"] = list(workstation_pos)
        self.body.posture["last_action"] = "drink_water"
        for j in JOINTS:
            self.body.muscles["activation"][j] = 0.14 if j in ("right_arm", "right_hand", "left_leg", "right_leg") else 0.03
        self.body.hydration = clamp(self.body.hydration + 0.25)
        self.body.thirst = round(1.0 - self.body.hydration, 6)
        self.body.bladder = clamp(self.body.bladder + 0.14)
        self.body.regions["kidneys"]["perfusion"] = clamp(self.body.regions["kidneys"]["perfusion"] + 0.08)

        total_rew, _ = self.physiology.apply_outcome("interact", 0.16)
        self.physiology.reward.respond(total_rew, social=False)
        self.drives.outcome(0.14)
        self.emotions.process(0.14, target="drink_water")
        signals = self.body.advance(self.body.tick + 1, sleeping=False)
        self._project_body_signals_to_brain(signals)
        mods = self._sync_physiology_to_brain()
        self._record_somatic_episode(action="drink_water", summary="Hydrated at Kitchenette", reward=total_rew)

        self._log_coupling(
            "Kitchenette (7,2): drank water (thirst relieved)",
            f"AttnStab={mods['attention_stability']:.2f} WM={self.cpe.memory.wm_limit}/7 Serotonin={self.physiology.reward.serotonin:.2f}",
            f"Hydration={self.body.hydration:.0%} Thirst={self.body.thirst:.0%} Dopamine={self.physiology.reward.dopamine:.2f}",
            total_rew,
        )

    def on_eat_meal(self, *, workstation_pos: list[int]) -> None:
        """Walk to Kitchenette (`K`) to eat, activating stomach/gut/liver digestion & restoring energy."""
        self.body.posture["position"] = list(workstation_pos)
        self.body.posture["last_action"] = "eat_meal"
        self.physiology.hunger = clamp(self.physiology.hunger - 0.58)
        self.body.energy = clamp(self.body.energy + 0.30)
        self.body.hydration = clamp(self.body.hydration + 0.08)
        self.body.thirst = round(1.0 - self.body.hydration, 6)
        for organ in ("stomach", "intestines", "liver"):
            self.body.regions[organ]["perfusion"] = clamp(self.body.regions[organ]["perfusion"] + 0.10)

        total_rew, _ = self.physiology.apply_outcome("interact", 0.28)
        self.physiology.reward.respond(total_rew, social=True)
        self.drives.energy = clamp(self.drives.energy + 0.32)
        self.drives.outcome(0.24)
        self.emotions.process(0.24, target="eat_meal")
        signals = self.body.advance(self.body.tick + 1, sleeping=False)
        self._project_body_signals_to_brain(signals)
        mods = self._sync_physiology_to_brain()
        self._record_somatic_episode(action="eat_meal", summary="Ate nourishing meal at Kitchenette", reward=total_rew)

        self._log_coupling(
            "Kitchenette (7,2): ate meal (stomach/gut digestion)",
            f"DriveEnergy={self.drives.energy:.2f} Serotonin={self.physiology.reward.serotonin:.2f} Oxytocin={self.physiology.reward.oxytocin:.2f}",
            f"Hunger={self.physiology.hunger:.0%} BodyEnergy={self.body.energy:.0%} Dopamine={self.physiology.reward.dopamine:.2f}",
            total_rew,
        )

    def on_use_restroom(self, *, workstation_pos: list[int]) -> None:
        """Walk to Restroom (`R`) to void bladder and relieve pelvic interoceptive urgency."""
        before_b = self.body.bladder
        self.body.posture["position"] = list(workstation_pos)
        self.body.posture["last_action"] = "use_restroom"
        self.body.bladder = 0.03
        self.physiology.relief = clamp(self.physiology.relief + 0.25)

        total_rew, _ = self.physiology.apply_outcome("self_care", 0.18)
        self.physiology.reward.respond(total_rew, social=False)
        self.drives.outcome(0.15)
        self.emotions.process(0.16, target="restroom_relief")
        signals = self.body.advance(self.body.tick + 1, sleeping=False)
        self._project_body_signals_to_brain(signals)
        mods = self._sync_physiology_to_brain()
        self._record_somatic_episode(action="use_restroom", summary=f"Voided bladder ({before_b:.0%}->3%)", reward=total_rew)

        self._log_coupling(
            f"Restroom (2,3): bladder relief ({before_b:.0%} -> 3%)",
            f"AttnStab={mods['attention_stability']:.2f} Stress={self.emotions.stress:.2f}",
            f"Bladder={self.body.bladder:.0%} Endorphins={self.physiology.reward.endorphins:.2f} HR={self.body.vitals['heart_rate']:.1f}bpm",
            total_rew,
        )

    def on_self_care_stretch(self, *, workstation_pos: list[int]) -> None:
        """Perform stretching & warm self-care at `R` when cramps, pain, or typing strain build up."""
        self.body.posture["position"] = list(workstation_pos)
        self.body.posture["last_action"] = "self_care_stretch"
        self.body.muscles["load"] = 0.02
        self.body.muscles["tension"] = clamp(self.body.muscles["tension"] * 0.45)
        # Accelerate wrist/hand strain recovery via targeted stretching & circulation
        for inj in self.body.injuries:
            if inj["type"] == "strain":
                inj["tissue_damage"] = clamp(inj["tissue_damage"] * 0.4)
                inj["nociception"] = clamp(inj["nociception"] * 0.4)
                inj["healing_progress"] = clamp(inj["healing_progress"] + 0.45)
        self.body.regions["right_hand"]["nociception"] *= 0.45
        self.body.regions["uterus"]["pain"] *= 0.55

        total_rew, rel_info = self.physiology.apply_outcome("self_care", 0.26)
        self.physiology.reward.respond(total_rew, social=True, intimate=False)
        self.emotions.process(total_rew, target="self_care")
        signals = self.body.advance(self.body.tick + 1, sleeping=False)
        self._project_body_signals_to_brain(signals)
        mods = self._sync_physiology_to_brain()
        self._record_somatic_episode(action="self_care", summary="Stretched wrists/back & eased cramps", reward=total_rew)

        self._log_coupling(
            f"Self-Care (2,3): stretch & cramp relief (pain_rel={rel_info['pain_relief']:.2f})",
            f"WM={self.cpe.memory.wm_limit}/7 AttnStab={mods['attention_stability']:.2f} Oxytocin={self.physiology.reward.oxytocin:.2f}",
            f"Endorphins={self.physiology.reward.endorphins:.2f} Relief={self.physiology.relief:.2f} Cortisol={self.body.stress['cortisol']:.3f}",
            total_rew,
        )

    def evaluate_and_satisfy_human_needs(self, workstation) -> list[dict]:
        """Autonomously check interoceptive body needs and take human care breaks when needed."""
        actions_taken: list[dict] = []

        # 1. Bladder urgency -> Restroom (`R`)
        if self.body.bladder >= 0.62:
            workstation.walk_to("restroom_care")
            workstation.restroom_visits += 1
            before_b = self.body.bladder
            self.on_use_restroom(workstation_pos=workstation.agent_pos)
            actions_taken.append({
                "kind": "restroom",
                "virtual_cost_s": 240.0,
                "summary": f"Walked to Restroom (2,3) -> relieved bladder ({before_b:.0%} -> 3%, visit #{workstation.restroom_visits})",
            })

        # 2. Thirst / dehydration -> Kitchenette (`K`)
        if self.body.thirst >= 0.26 or self.body.hydration <= 0.74:
            workstation.walk_to("kitchenette")
            workstation.water_drinks += 1
            self.on_drink_water(workstation_pos=workstation.agent_pos)
            actions_taken.append({
                "kind": "drink_water",
                "virtual_cost_s": 180.0,
                "summary": f"Walked to Kitchenette (7,2) -> drank water (hydration={self.body.hydration:.0%}, drink #{workstation.water_drinks})",
            })

        # 3. Hunger / low caloric energy -> Kitchenette (`K`)
        if self.physiology.hunger >= 0.46 or self.body.energy <= 0.54:
            workstation.walk_to("kitchenette")
            workstation.meals_eaten += 1
            self.on_eat_meal(workstation_pos=workstation.agent_pos)
            actions_taken.append({
                "kind": "eat_meal",
                "virtual_cost_s": 1200.0,
                "summary": f"Walked to Kitchenette (7,2) -> ate meal (hunger={self.physiology.hunger:.0%}, energy={self.body.energy:.0%}, meal #{workstation.meals_eaten})",
            })

        # 4. Cramps, headache, or wrist/hand typing strain -> Self-Care (`R`)
        peak_pain = max(r["pain"] for r in self.body.regions.values())
        if peak_pain >= 0.22 or self.physiology.symptoms.get("cramps", 0.0) >= 0.30 or len(self.body.injuries) > 0:
            workstation.walk_to("restroom_care")
            workstation.self_care_sessions += 1
            self.on_self_care_stretch(workstation_pos=workstation.agent_pos)
            actions_taken.append({
                "kind": "self_care",
                "virtual_cost_s": 420.0,
                "summary": f"Self-care & wrist/posture stretch at (2,3) -> eased strain/cramps (endorphins={self.physiology.reward.endorphins:.2f}, session #{workstation.self_care_sessions})",
            })

        return actions_taken

    def needs_sleep(self, workstation_fatigue: float) -> bool:
        """True when either cognitive workstation fatigue or biological sleep pressure/fatigue warrants sleep."""
        mods = self.physiology.modifiers()
        return bool(
            workstation_fatigue >= 0.72
            or self.body.fatigue >= 0.65
            or self.physiology.sleep_pressure >= 0.56
            or self.body.sleep_debt >= 0.42
            or mods["rest_motivation"] >= 0.46
        )

    # ------------------------------------------------------------------
    # Workstation Cognitive & Motor Events (Study, VS Code, Pytest, Sleep)
    # ------------------------------------------------------------------

    def on_study_or_search(self, *, query: str, found_docs: int, new_sigs: int, workstation_pos: list[int]) -> None:
        """Update drives, neurochemistry, eye/hand posture, and NeuralFabric during PC Browser study."""
        interesting = bool(new_sigs > 0)
        reward = 0.24 if new_sigs > 0 else (0.10 if found_docs > 0 else -0.04)

        for j in JOINTS:
            act = 0.18 if j in ("right_hand", "left_hand", "right_arm", "head", "torso") else 0.03
            self.body.muscles["activation"][j] = act
            self.body.posture["joints"][j] = clamp(self.body.posture["joints"][j] * 0.75 + act * 0.5)
        self.body.muscles["load"] = clamp(self.body.muscles["load"] + 0.08)
        self.body.posture["position"] = list(workstation_pos)
        self.body.posture["last_action"] = f"browser_study:{query[:18]}"

        self.drives.tick(interesting=interesting, body_burden=self.body.fatigue)
        self.drives.outcome(reward)
        salience = self.emotions.process(reward, target=query)
        total_rew, _ = self.physiology.apply_outcome("interact", reward)
        self.physiology.reward.respond(total_rew, social=False)
        self.body.outcome({"action": "interact", "reward": total_rew})
        self._advance_awake_metabolism(virtual_minutes=12.0)
        self._sync_physiology_to_brain()

        self.cpe.subsystems["attention"].activation_level = clamp(0.76 if interesting else 0.50)
        self.cpe.subsystems["language"].activation_level = clamp(0.84 if interesting else 0.54)
        self.cpe.subsystems["memory"].activation_level = clamp(0.78)

        if self.cpe.owns_fabric and (found_docs > 0 or new_sigs > 0):
            pat = self.cpe.sensory_encoder.encode(f"study {query} sigs={new_sigs}")
            self.cpe.fabric.step(pat, cycles=2, learn=True)
            self.cpe.fabric.remember(pat, reward=total_rew, category=f"study:{query[:16]}")

        self._record_somatic_episode(action="browser_study", summary=f"Studied '{query}' (sigs={new_sigs})", reward=total_rew)
        self._log_coupling(
            f"Browser study '{query}' (docs={found_docs}, sigs={new_sigs})",
            f"Curiosity={self.drives.curiosity:.2f} Salience={salience:.2f} Vocab={len(self.cpe.language.learned_lexicon)}",
            f"Dopamine={self.physiology.reward.dopamine:.2f} Serotonin={self.physiology.reward.serotonin:.2f} HR={self.body.vitals['heart_rate']:.1f}bpm",
            total_rew,
        )

    def on_vscode_edit(self, *, operator_name: str, files_count: int, vscode_errors: int, workstation_pos: list[int]) -> None:
        """Model motor typing load in hands/arms/torso and prefrontal executive effort during VS Code editing."""
        typing_effort = min(0.42, 0.14 + 0.04 * files_count)
        for j in JOINTS:
            act = typing_effort if j in ("left_hand", "right_hand", "left_arm", "right_arm") else (0.15 if j in ("torso", "head") else 0.02)
            self.body.muscles["activation"][j] = round(act, 4)
            self.body.posture["joints"][j] = clamp(self.body.posture["joints"][j] * 0.7 + act * 0.6)
        self.body.muscles["load"] = clamp(self.body.muscles["load"] + typing_effort)
        self.body.posture["position"] = list(workstation_pos)
        self.body.posture["last_action"] = f"vscode_edit:{operator_name[:20]}"

        # Prolonged typing under fatigue can cause mild reversible wrist/hand strain
        if self.body.fatigue >= 0.48:
            self.body.contact("right_hand", "strain", min(0.16, 0.04 + 0.08 * self.body.fatigue))

        lint_valence = 0.09 if vscode_errors == 0 else -0.12
        self.drives.tick(interesting=False, body_burden=self.body.fatigue)
        self.emotions.process(lint_valence, target=operator_name)
        if lint_valence > 0:
            self.physiology.reward.respond(lint_valence * 0.6, social=False)
        self._advance_awake_metabolism(virtual_minutes=20.0)
        mods = self._sync_physiology_to_brain()

        attn_f = float(mods["attention_stability"])
        self.cpe.subsystems["executive"].activation_level = clamp((0.68 + 0.05 * min(4, files_count)) * (0.7 + 0.3 * attn_f))
        self.cpe.subsystems["imagine"].activation_level = clamp(0.66 if vscode_errors == 0 else 0.48)
        self.cpe.subsystems["reason"].activation_level = clamp(0.64 * (0.75 + 0.25 * attn_f))
        self.cpe.subsystems["logic"].activation_level = clamp(0.62 if vscode_errors == 0 else 0.74)
        self.cpe.subsystems["action"].activation_level = clamp(0.78)
        self.cpe.subsystems["skill"].activation_level = clamp(0.56)
        if operator_name.startswith("vscode_ast_gen_"):
            self.cpe.cycle_traces.append({
                "tick": int(self.cpe.state.tick) + len(self.attempt_metrics) + 1,
                "cycles_used": 2,
                "strategy": operator_name[:28],
                "status": "acting",
                "confidence": round((0.60 if vscode_errors == 0 else 0.40) * attn_f, 2),
                "active_subsystems": ["attention", "memory", "executive", "reason", "imagine", "logic", "action"],
            })

        self._log_coupling(
            f"VS Code edit {operator_name[:26]} ({files_count}f, lint_err={vscode_errors})",
            f"ExecAct={self.cpe.executive.activation_level:.2f} WM={self.cpe.memory.wm_limit}/7 Attn={attn_f:.2f}",
            f"HandLoad={typing_effort:.2f} Energy={self.body.energy:.0%} Hunger={self.physiology.hunger:.0%} Thirst={self.body.thirst:.0%}",
            lint_valence,
        )

    def on_test_or_eval_result(
        self,
        *,
        attempt_num: int,
        operator_name: str,
        passed_count: int,
        total_count: int,
        exception_free: int,
        verified: bool = False,
    ) -> None:
        """Couple VampShell test/evaluation outcome into HPA stress, Amygdala, Dopamine/Serotonin & NeuralFabric."""
        pass_ratio = passed_count / max(1, total_count)
        exc_ratio = exception_free / max(1, total_count)
        if verified:
            valence = 0.92
        elif passed_count == total_count and total_count > 0:
            valence = 0.58
        elif passed_count > 0:
            valence = 0.20 + 0.34 * pass_ratio
        elif exception_free > 0:
            # Clean non-crashing execution earns a small craft micro-reward alongside mild test-gap stress
            valence = -0.11 + 0.05 * exc_ratio
        else:
            valence = -0.28

        self.drives.tick(interesting=(passed_count > 0), body_burden=self.body.fatigue)
        self.drives.outcome(valence)
        self.emotions.process(valence, target=operator_name)
        total_rew, _ = self.physiology.apply_outcome("interact", valence)
        # Micro-dopamine pulse when code executes 100% exception-free or passes tests!
        neuro_signal = total_rew if total_rew > 0 else (0.06 * exc_ratio if exception_free > 0 else total_rew)
        self.physiology.reward.respond(neuro_signal, social=verified)
        self.body.outcome({"action": "interact", "reward": total_rew})
        self._advance_awake_metabolism(virtual_minutes=15.0)
        self._sync_physiology_to_brain()

        self.cpe.subsystems["reflect"].activation_level = clamp(0.84 if passed_count < total_count else 0.58)
        self.cpe.subsystems["learn"].activation_level = clamp(0.76 if passed_count > 0 or exception_free > 0 else 0.54)

        if self.cpe.owns_fabric:
            pat = self.cpe.sensory_encoder.encode(f"test {operator_name} {passed_count}/{total_count}")
            self.cpe.fabric.step(pat, cycles=2, learn=True)
            self.cpe.fabric.remember(pat, reward=total_rew, category=operator_name[:24])

        self._record_somatic_episode(
            action="run_tests",
            summary=f"Attempt {attempt_num} {operator_name[:20]} -> {passed_count}/{total_count}",
            reward=total_rew,
        )

        self.attempt_metrics.append({
            "attempt": int(attempt_num),
            "operator": operator_name[:32],
            "passed": int(passed_count),
            "total": int(total_count),
            "exception_free": int(exception_free),
            "verified": bool(verified),
            "valence": round(total_rew, 3),
            "hr": round(self.body.vitals["heart_rate"], 1),
            "cortisol": round(self.body.stress["cortisol"], 3),
            "dopamine": round(self.physiology.reward.dopamine, 3),
        })

        kind = "Hidden Eval VERIFIED" if verified else f"Terminal pytest {passed_count}/{total_count} (no_exc={exception_free}/{total_count})"
        self._log_coupling(
            kind,
            f"Amygdala(stress={self.emotions.stress:.2f}, rew={self.emotions.reward:.2f}) Cur={self.drives.curiosity:.2f}",
            f"HR={self.body.vitals['heart_rate']:.1f}bpm Cort={self.body.stress['cortisol']:.3f} DA={self.physiology.reward.dopamine:.2f} 5HT={self.physiology.reward.serotonin:.2f}",
            total_rew,
        )

    def on_sleep_consolidation(self, *, sleep_cycle: int, sleep_pos: list[int]) -> None:
        """Advance multi-tick physiological sleep recovery on the Sleep Mat (`Z`) alongside CPE consolidation."""
        self.body.posture["position"] = list(sleep_pos)
        self.body.posture["last_action"] = "sleep_mat_consolidation"
        for j in JOINTS:
            self.body.muscles["activation"][j] = 0.0
            self.body.posture["joints"][j] *= 0.25
        self.body.muscles["load"] = 0.0

        self.drives.restore()
        self.physiology.on_sleep()
        total_rew, _ = self.physiology.apply_outcome("rest", 0.32)
        self.physiology.reward.respond(total_rew, social=True)
        # Run 12 slow-wave/REM physiological sleep ticks (advances circadian cycle ~5.8h + HPA recovery + tissue healing!)
        last_sigs: list[dict] = []
        for _ in range(12):
            last_sigs = self.body.advance(self.body.tick + 1, sleeping=True)
        self._project_body_signals_to_brain(last_sigs)
        self.emotions.process(0.22, target="sleep_consolidation")
        mods = self._sync_physiology_to_brain()

        self.cpe.subsystems["attention"].activation_level = 0.28
        self.cpe.subsystems["action"].activation_level = 0.12
        self.cpe.subsystems["executive"].activation_level = 0.30
        self.cpe.subsystems["memory"].activation_level = 0.90
        self.cpe.subsystems["learn"].activation_level = 0.84

        self._record_somatic_episode(action="sleep_consolidation", summary=f"8h sleep & REM replay #{sleep_cycle}", reward=total_rew)
        self._log_coupling(
            f"Sleep Mat (7,3) 8h sleep & REM replay #{sleep_cycle} (Day {self.physiology.clock.day:.1f})",
            f"WM={self.cpe.memory.wm_limit}/7 AttnStab={mods['attention_stability']:.2f} Syn(+{self.cpe.fabric.events['strengthened']})",
            f"Parasymp={self.body.autonomic['parasympathetic']:.2f} Energy={self.body.energy:.0%} Endorphins={self.physiology.reward.endorphins:.2f}",
            total_rew,
        )

    # ------------------------------------------------------------------
    # Full Checkpoint Persistence & Lock-Free Telemetry Snapshots
    # ------------------------------------------------------------------

    def saved_state(self) -> dict:
        return {
            "bridge_version": 1,
            "series_seq": self._series_seq,
            "body": self.body.saved_state(),
            "drives": asdict(self.drives),
            "emotions": asdict(self.emotions),
            "coupling_log": list(self.coupling_log),
            "attempt_metrics": list(self.attempt_metrics),
        }

    def restore_state(self, saved: dict) -> None:
        if not isinstance(saved, dict):
            return
        if isinstance(saved.get("body"), dict):
            try:
                self.body = EmbodiedSystem(self.physiology, seed=self.seed, saved=saved["body"])
            except Exception:
                pass
        if isinstance(saved.get("drives"), dict):
            for k, v in saved["drives"].items():
                if hasattr(self.drives, k):
                    setattr(self.drives, k, float(v))
        if isinstance(saved.get("emotions"), dict):
            for k, v in saved["emotions"].items():
                if hasattr(self.emotions, k):
                    setattr(self.emotions, k, float(v))
        if isinstance(saved.get("coupling_log"), list):
            self.coupling_log.clear()
            self.coupling_log.extend(saved["coupling_log"][-64:])
        if isinstance(saved.get("attempt_metrics"), list):
            self.attempt_metrics.clear()
            self.attempt_metrics.extend(saved["attempt_metrics"][-80:])
        self._series_seq = int(saved.get("series_seq", self._series_seq))
        self._sync_physiology_to_brain()

    def build_payloads(
        self,
        *,
        room_snapshot: dict,
        advance_series: bool = True,
    ) -> tuple[dict, dict, dict | None]:
        """Construct `(mind_payload, body_payload, series_point)` in memory without disk I/O."""
        now_ep = round(float(room_snapshot.get("snapshot_epoch") or time.time()), 3)
        now_utc = str(room_snapshot.get("snapshot_utc") or utc_iso())
        obs_report = self.observability.structured_report()
        body_snap = self.body.snapshot()
        # Ensure `cycle_length` and `day` are both exposed on `reproductive` for all CLI viewers
        if isinstance(body_snap.get("reproductive"), dict):
            body_snap["reproductive"]["cycle_length"] = int(self.physiology.clock.cycle_length)
            body_snap["reproductive"]["day"] = round(float(self.physiology.clock.day), 2)
        cog_mods = self.physiology.modifiers()

        drives_dict = asdict(self.drives)
        emotions_dict = asdict(self.emotions)
        reward_neuro = {
            "dopamine": round(self.physiology.reward.dopamine, 4),
            "serotonin": round(self.physiology.reward.serotonin, 4),
            "oxytocin": round(self.physiology.reward.oxytocin, 4),
            "endorphins": round(self.physiology.reward.endogenous_opioid_activity, 4),
            "pleasure": round(self.physiology.reward.physical_pleasure, 4),
            "satisfaction": round(self.physiology.reward.satisfaction, 4),
            "relief": round(self.physiology.relief, 4),
        }

        mind_payload = {
            "telemetry_epoch": now_ep,
            "telemetry_utc": now_utc,
            "run_id": self.run_id,
            "lifecycle_state": room_snapshot.get("lifecycle_state"),
            "forever_mode": bool(room_snapshot.get("forever_mode", False)),
            "stage": room_snapshot.get("stage"),
            "lesson": room_snapshot.get("lesson", {}),
            "clock": room_snapshot.get("clock", {}),
            "budgets": room_snapshot.get("budgets", {}),
            "evaluation": room_snapshot.get("evaluation", {}),
            "verified": bool(room_snapshot.get("verified", False)),
            "workstation": room_snapshot.get("workstation", {}),
            "room_memory": room_snapshot.get("memory", {}),
            "shared_knowledge": room_snapshot.get("shared_knowledge", {}),
            "drives": drives_dict,
            "emotions": emotions_dict,
            "neurochemistry": reward_neuro,
            "cognitive_modifiers": cog_mods,
            "cpe_observability": obs_report,
            "learned_words_sample": list(self.cpe.language.learned_lexicon.keys())[-24:],
            "cycle_traces": list(self.cpe.cycle_traces)[-12:],
            "attempt_metrics": list(self.attempt_metrics)[-30:],
            "coupling_events": list(self.coupling_log)[-25:],
        }

        ws = room_snapshot.get("workstation", {})
        body_payload = {
            "telemetry_epoch": now_ep,
            "telemetry_utc": now_utc,
            "run_id": self.run_id,
            "lifecycle_state": room_snapshot.get("lifecycle_state"),
            "forever_mode": bool(room_snapshot.get("forever_mode", False)),
            "stage": room_snapshot.get("stage"),
            "goal": room_snapshot.get("current_goal", ""),
            "reward": self.attempt_metrics[-1]["valence"] if self.attempt_metrics else 0.0,
            "body": body_snap,
            "drives": drives_dict,
            "emotions": emotions_dict,
            "neurochemistry": reward_neuro,
            "cognitive_modifiers": cog_mods,
            "workstation": ws,
            "world": {
                "biome": "studio_room",
                "weather": "indoor_climate",
                "time": f"vday_{room_snapshot.get('clock', {}).get('virtual_days_elapsed', 0.0):.1f}",
                "grid": ws.get("ascii_map", []),
                "agent": ws.get("agent_pos", [4, 2]),
                "chunk": [0, 0],
                "seed": self.seed,
            },
            "fabric": {
                "control_mode": "active_cpe",
                "neurons": self.cpe.config.neurons,
                "synapses": len(self.cpe.fabric.synapses),
                "average_activity": obs_report["1_activation_levels"]["fabric_average_activity"],
                "executed_action": room_snapshot.get("last_action", "none"),
            },
            "skills": {
                "mode": "active",
                "candidate_count": obs_report["10_skill_development"]["acquired_skills_count"],
                "last_decision": None,
            },
            "selected": {"action": room_snapshot.get("last_action", "none")},
            "working_memory": [w.get("key") for w in self.cpe.memory.working[:4]],
            "coupling_events": list(self.coupling_log)[-25:],
        }

        series_point = None
        if advance_series:
            self._series_seq += 1
            series_point = {
                "seq": self._series_seq,
                "epoch": now_ep,
                "virtual_s": room_snapshot.get("clock", {}).get("virtual_time_s", 0.0),
                "attempts": room_snapshot.get("budgets", {}).get("attempts_used", 0),
                "pub_passed": ((room_snapshot.get("code_lab", {}).get("last_public_tests") or {}).get("passed_count", 0)),
                "hr": round(body_snap["vitals"]["heart_rate"], 2),
                "cortisol": round(body_snap["stress"]["cortisol"], 4),
                "adrenaline": round(body_snap["stress"]["adrenaline"], 4),
                "dopamine": reward_neuro["dopamine"],
                "serotonin": reward_neuro["serotonin"],
                "energy": round(body_snap["metabolism"]["energy"], 4),
                "fatigue": round(body_snap["metabolism"]["fatigue"], 4),
                "hunger": round(body_snap["metabolism"]["hunger"], 4),
                "thirst": round(body_snap["metabolism"]["thirst"], 4),
                "bladder": round(body_snap["sensory"]["bladder_fullness"], 4),
                "pain": round(body_snap["pain"]["intensity"], 4),
                "fabric_act": round(float(obs_report["1_activation_levels"]["fabric_average_activity"]), 4),
                "vocab": int(obs_report["8_learning_events"]["learned_vocabulary_count"]),
                "syn_plus": int(obs_report["9_connection_strength_changes"]["neural_fabric_events"]["strengthened"]),
                "curiosity": round(self.drives.curiosity, 4),
                "amygdala_stress": round(self.emotions.stress, 4),
            }
        return mind_payload, body_payload, series_point

    def publish_telemetry(self, *, room_snapshot: dict) -> None:
        """Write lock-free atomic `mind_telemetry.json`, `body_telemetry.json`, and `telemetry_series.jsonl`."""
        mind_payload, body_payload, series_point = self.build_payloads(
            room_snapshot=room_snapshot,
            advance_series=True,
        )
        atomic_write_json(self.mind_path, mind_payload)
        atomic_write_json(self.body_path, body_payload)

        assert series_point is not None
        line = (json.dumps(series_point, allow_nan=False) + "\n").encode("utf-8")
        fd = os.open(str(self.series_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)

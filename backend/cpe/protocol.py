"""Cognitive Signal Protocol (CSP) with sparse dynamic routing and learned pathways.

Provides structured, provenance-tagged, asynchronous inter-subsystem communication
coupled to NeuralFabric population dynamics without relying on natural-language prompts.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
import copy
import math
import time
import numpy as np


SUBSYSTEM_IDS: tuple[str, ...] = (
    "comm",
    "language",
    "memory",
    "attention",
    "reason",
    "logic",
    "executive",
    "imagine",
    "action",
    "learn",
    "reflect",
    "skill",
    "world",
    "social",
)

SUBSYSTEM_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(SUBSYSTEM_IDS)}

PROVENANCE_ORIGINS: frozenset[str] = frozenset({
    "observed",
    "simulated",
    "inferred",
    "recalled",
    "programmed",
    "learned",
    "acquired_skill",
    "external",
})


class SignalType(StrEnum):
    OBSERVATION = "observation"
    INTERPRETATION = "interpretation"
    MEMORY_QUERY = "memory_query"
    MEMORY_RESULT = "memory_result"
    CONCEPT_ACTIVATION = "concept_activation"
    GOAL = "goal"
    HYPOTHESIS = "hypothesis"
    CANDIDATE_SOLUTION = "candidate_solution"
    SIMULATION_RESULT = "simulation_result"
    EVALUATION = "evaluation"
    ACTION_PROPOSAL = "action_proposal"
    ACTION_OUTCOME = "action_outcome"
    PREDICTION_ERROR = "prediction_error"
    REFLECTION_ALERT = "reflection_alert"
    SKILL_PROPOSAL = "skill_proposal"
    SOCIAL_INFERENCE = "social_inference"
    COMMUNICATION_OUT = "communication_out"
    MODULATION = "modulation"


VALID_SIGNAL_TYPES: frozenset[str] = frozenset(item.value for item in SignalType)


def _finite_float(value: float | int, name: str, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)) or not math.isfinite(float(value)):
        raise ValueError(f"invalid finite number for {name}: {value!r}")
    fval = float(value)
    if low is not None and fval < low - 1e-12:
        raise ValueError(f"{name} below lower bound {low}: {fval}")
    if high is not None and fval > high + 1e-12:
        raise ValueError(f"{name} above upper bound {high}: {fval}")
    if low is not None:
        fval = max(low, fval)
    if high is not None:
        fval = min(high, fval)
    return fval


def _nonneg_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"invalid nonnegative integer for {name}: {value!r}")
    return int(value)


@dataclass
class CognitiveSignal:
    """Unified structured internal cognitive signal."""

    signal_id: str
    source: str
    destination: str
    classification: str
    activation_strength: float = 0.5
    confidence: float = 0.5
    priority: float = 0.5
    context_id: str = "default"
    associated_concepts: list[str] = field(default_factory=list)
    payload: dict = field(default_factory=dict)
    timestamp: dict = field(default_factory=lambda: {"tick": 0, "cycle": 0, "created_at": 0.0})
    prediction_error: float = 0.0
    learning_value: float = 0.0
    provenance: dict = field(default_factory=lambda: {"origin": "programmed", "subsystem": "system", "parent_signals": []})
    expiration: dict = field(default_factory=lambda: {"max_cycles": 4, "expires_at_cycle": 4, "min_activation": 0.05})

    def __post_init__(self) -> None:
        if not isinstance(self.signal_id, str) or not self.signal_id.strip():
            raise ValueError("signal_id must be a nonempty string")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must be a nonempty string")
        if not isinstance(self.destination, str) or not self.destination.strip():
            raise ValueError("destination must be a nonempty string")
        if self.classification not in VALID_SIGNAL_TYPES:
            raise ValueError(f"unsupported signal classification: {self.classification!r}")
        self.activation_strength = _finite_float(self.activation_strength, "activation_strength", 0.0, 1.0)
        self.confidence = _finite_float(self.confidence, "confidence", 0.0, 1.0)
        self.priority = _finite_float(self.priority, "priority", 0.0, 1.0)
        self.prediction_error = _finite_float(self.prediction_error, "prediction_error", -100.0, 100.0)
        self.learning_value = _finite_float(self.learning_value, "learning_value", 0.0, 1.0)
        if not isinstance(self.context_id, str) or not self.context_id:
            raise ValueError("context_id must be a nonempty string")
        if not isinstance(self.associated_concepts, list) or any(not isinstance(c, str) for c in self.associated_concepts):
            raise ValueError("associated_concepts must be a list of strings")
        self.associated_concepts = [c.strip() for c in self.associated_concepts if c.strip()][:32]
        if not isinstance(self.payload, dict):
            raise ValueError("payload must be a dictionary")
        if not isinstance(self.timestamp, dict):
            raise ValueError("timestamp must be a dictionary")
        tick = _nonneg_int(self.timestamp.get("tick", 0), "timestamp.tick")
        cycle = _nonneg_int(self.timestamp.get("cycle", 0), "timestamp.cycle")
        created = _finite_float(self.timestamp.get("created_at", time.time()), "timestamp.created_at", 0.0)
        self.timestamp = {"tick": tick, "cycle": cycle, "created_at": created}

        if not isinstance(self.provenance, dict):
            raise ValueError("provenance must be a dictionary")
        origin = self.provenance.get("origin", "programmed")
        if origin not in PROVENANCE_ORIGINS:
            raise ValueError(f"invalid provenance origin: {origin!r}")
        parents = self.provenance.get("parent_signals", [])
        if not isinstance(parents, list) or any(not isinstance(p, str) for p in parents):
            raise ValueError("provenance.parent_signals must be a list of strings")
        self.provenance = {
            "origin": origin,
            "subsystem": str(self.provenance.get("subsystem", self.source)),
            "parent_signals": list(parents[:16]),
        }

        if not isinstance(self.expiration, dict):
            raise ValueError("expiration must be a dictionary")
        max_cycles = max(1, _nonneg_int(self.expiration.get("max_cycles", 4), "expiration.max_cycles"))
        expires_at = _nonneg_int(
            self.expiration.get("expires_at_cycle", cycle + max_cycles),
            "expiration.expires_at_cycle",
        )
        min_act = _finite_float(self.expiration.get("min_activation", 0.05), "expiration.min_activation", 0.0, 1.0)
        self.expiration = {
            "max_cycles": max_cycles,
            "expires_at_cycle": expires_at,
            "min_activation": min_act,
        }

    def is_expired(self, current_cycle: int) -> bool:
        return (
            current_cycle > self.expiration["expires_at_cycle"]
            or self.activation_strength < self.expiration["min_activation"]
        )

    def decayed_copy(self, decay_factor: float = 0.85, destination: str | None = None,
                     effective_activation: float | None = None) -> "CognitiveSignal":
        act = (
            _finite_float(effective_activation, "effective_activation", 0.0, 1.0)
            if effective_activation is not None
            else max(0.0, min(1.0, self.activation_strength * decay_factor))
        )
        return CognitiveSignal(
            signal_id=self.signal_id,
            source=self.source,
            destination=destination or self.destination,
            classification=self.classification,
            activation_strength=act,
            confidence=self.confidence,
            priority=self.priority,
            context_id=self.context_id,
            associated_concepts=list(self.associated_concepts),
            payload=copy.deepcopy(self.payload),
            timestamp=dict(self.timestamp),
            prediction_error=self.prediction_error,
            learning_value=self.learning_value,
            provenance=copy.deepcopy(self.provenance),
            expiration=dict(self.expiration),
        )

    def to_dict(self) -> dict:
        return {
            "signal_id": self.signal_id,
            "source": self.source,
            "destination": self.destination,
            "classification": self.classification,
            "activation_strength": round(self.activation_strength, 6),
            "confidence": round(self.confidence, 6),
            "priority": round(self.priority, 6),
            "context_id": self.context_id,
            "associated_concepts": list(self.associated_concepts),
            "payload": copy.deepcopy(self.payload),
            "timestamp": dict(self.timestamp),
            "prediction_error": round(self.prediction_error, 6),
            "learning_value": round(self.learning_value, 6),
            "provenance": copy.deepcopy(self.provenance),
            "expiration": dict(self.expiration),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CognitiveSignal":
        if not isinstance(data, dict):
            raise ValueError("signal record must be a dictionary")
        return cls(
            signal_id=data["signal_id"],
            source=data["source"],
            destination=data["destination"],
            classification=data["classification"],
            activation_strength=data.get("activation_strength", 0.5),
            confidence=data.get("confidence", 0.5),
            priority=data.get("priority", 0.5),
            context_id=data.get("context_id", "default"),
            associated_concepts=list(data.get("associated_concepts", [])),
            payload=copy.deepcopy(data.get("payload", {})),
            timestamp=dict(data.get("timestamp", {"tick": 0, "cycle": 0, "created_at": 0.0})),
            prediction_error=data.get("prediction_error", 0.0),
            learning_value=data.get("learning_value", 0.0),
            provenance=copy.deepcopy(data.get("provenance", {"origin": "programmed", "subsystem": "system", "parent_signals": []})),
            expiration=dict(data.get("expiration", {"max_cycles": 4, "expires_at_cycle": 4, "min_activation": 0.05})),
        )


# Default functional broadcast fanout by signal classification (sparse selective broadcast, not all-to-all).
SELECTIVE_BROADCAST_TARGETS: dict[str, tuple[str, ...]] = {
    SignalType.OBSERVATION.value: ("language", "attention"),
    SignalType.INTERPRETATION.value: ("attention", "memory", "executive", "reason", "logic"),
    SignalType.MEMORY_QUERY.value: ("memory",),
    SignalType.MEMORY_RESULT.value: ("reason", "executive", "skill"),
    SignalType.CONCEPT_ACTIVATION.value: ("reason", "memory", "skill"),
    SignalType.GOAL.value: ("executive", "attention"),
    SignalType.HYPOTHESIS.value: ("reason", "imagine", "reflect"),
    SignalType.CANDIDATE_SOLUTION.value: ("reflect", "executive"),
    SignalType.SIMULATION_RESULT.value: ("reflect", "executive"),
    SignalType.EVALUATION.value: ("executive", "learn"),
    SignalType.ACTION_PROPOSAL.value: ("action", "reflect"),
    SignalType.ACTION_OUTCOME.value: ("learn", "comm"),
    SignalType.PREDICTION_ERROR.value: ("learn", "reflect", "attention"),
    SignalType.REFLECTION_ALERT.value: ("attention", "executive"),
    SignalType.SKILL_PROPOSAL.value: ("executive", "reflect"),
    SignalType.SOCIAL_INFERENCE.value: ("executive", "comm"),
    SignalType.COMMUNICATION_OUT.value: ("comm",),
    SignalType.MODULATION.value: ("attention", "learn"),
}


class CognitiveSignalRouter:
    """Asynchronous sparse router with learned pathway reinforcement."""

    MIN_WEIGHT = 0.05
    MAX_WEIGHT = 1.0
    ROW_BUDGET = 9.5

    def __init__(
        self,
        seed: int = 0,
        sparse_threshold: float = 0.28,
        max_inbox: int = 128,
        log_limit: int = 256,
    ) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.sparse_threshold = _finite_float(sparse_threshold, "sparse_threshold", 0.0, 0.95)
        self.max_inbox = max(8, int(max_inbox))
        self.log_limit = max(16, int(log_limit))
        self.seq = 0

        n = len(SUBSYSTEM_IDS)
        # Initialize sparse-friendly directed pathway weights with weak background + structured priors.
        base = self.rng.uniform(0.28, 0.42, size=(n, n))
        np.fill_diagonal(base, 0.20)  # Recurrent self-feedback allowed but attenuated.
        self._apply_functional_priors(base)
        self.weights = base.astype(np.float64)
        self._normalize_weights()
        self.eligibility = np.zeros((n, n), dtype=np.float64)
        self.usage_counts = np.zeros((n, n), dtype=np.int64)

        self.inboxes: dict[str, list[CognitiveSignal]] = {name: [] for name in SUBSYSTEM_IDS}
        self.external_outbox: deque[CognitiveSignal] = deque(maxlen=64)
        self.signal_log: deque[dict] = deque(maxlen=self.log_limit)
        self.active_subsystems_last_cycle: set[str] = set()
        self.metrics: dict[str, int] = {
            "emitted": 0,
            "routed": 0,
            "suppressed": 0,
            "expired": 0,
            "broadcasts": 0,
            "pathway_strengthened": 0,
            "pathway_weakened": 0,
        }

    @staticmethod
    def _apply_functional_priors(matrix: np.ndarray) -> None:
        priors = (
            ("comm", "language", 0.72),
            ("language", "memory", 0.65),
            ("language", "reason", 0.65),
            ("language", "logic", 0.65),
            ("language", "executive", 0.68),
            ("attention", "executive", 0.70),
            ("attention", "reason", 0.65),
            ("memory", "reason", 0.68),
            ("memory", "executive", 0.64),
            ("memory", "skill", 0.64),
            ("reason", "imagine", 0.66),
            ("reason", "executive", 0.70),
            ("logic", "executive", 0.70),
            ("logic", "reflect", 0.65),
            ("skill", "executive", 0.68),
            ("imagine", "reflect", 0.70),
            ("imagine", "executive", 0.68),
            ("reflect", "executive", 0.75),
            ("reflect", "attention", 0.72),
            ("executive", "action", 0.78),
            ("action", "world", 0.76),
            ("action", "learn", 0.72),
            ("world", "learn", 0.68),
            ("world", "reason", 0.64),
            ("social", "executive", 0.62),
            ("social", "comm", 0.68),
        )
        for src, dst, w in priors:
            matrix[SUBSYSTEM_INDEX[src], SUBSYSTEM_INDEX[dst]] = w

    def _normalize_weights(self) -> None:
        mag = np.clip(self.weights, self.MIN_WEIGHT, self.MAX_WEIGHT)
        excess = mag - self.MIN_WEIGHT
        row_sums = excess.sum(axis=1, keepdims=True)
        remaining = max(0.0, self.ROW_BUDGET - mag.shape[1] * self.MIN_WEIGHT)
        scale = np.minimum(1.0, remaining / np.maximum(row_sums, 1e-12))
        self.weights[:] = self.MIN_WEIGHT + excess * scale

    def next_signal_id(self, tick: int, cycle: int) -> str:
        self.seq += 1
        return f"sig-{tick}-{cycle}-{self.seq}"

    def create_signal(
        self,
        *,
        source: str,
        destination: str,
        classification: str | SignalType,
        payload: dict | None = None,
        activation_strength: float = 0.6,
        confidence: float = 0.6,
        priority: float = 0.5,
        context_id: str = "default",
        associated_concepts: list[str] | None = None,
        tick: int = 0,
        cycle: int = 0,
        prediction_error: float = 0.0,
        learning_value: float = 0.0,
        origin: str = "programmed",
        parent_signals: list[str] | None = None,
        max_cycles: int = 4,
    ) -> CognitiveSignal:
        cls_val = classification.value if isinstance(classification, SignalType) else str(classification)
        return CognitiveSignal(
            signal_id=self.next_signal_id(tick, cycle),
            source=source,
            destination=destination,
            classification=cls_val,
            activation_strength=activation_strength,
            confidence=confidence,
            priority=priority,
            context_id=context_id,
            associated_concepts=list(associated_concepts or []),
            payload=copy.deepcopy(payload or {}),
            timestamp={"tick": tick, "cycle": cycle, "created_at": time.time()},
            prediction_error=prediction_error,
            learning_value=learning_value,
            provenance={
                "origin": origin,
                "subsystem": source,
                "parent_signals": list(parent_signals or []),
            },
            expiration={
                "max_cycles": max_cycles,
                "expires_at_cycle": cycle + max_cycles,
                "min_activation": 0.05,
            },
        )

    def route(
        self,
        signal: CognitiveSignal,
        current_cycle: int,
        attention_gains: dict[str, float] | None = None,
        fabric=None,
    ) -> list[str]:
        """Route a signal to one destination or selective broadcast targets.

        Returns the list of subsystems to which the signal was actually delivered.
        """
        self.metrics["emitted"] += 1
        if signal.is_expired(current_cycle):
            self.metrics["expired"] += 1
            return []

        if signal.destination == "external":
            self.external_outbox.append(signal)
            self.metrics["routed"] += 1
            self._record_log(signal, ["external"], suppressed=[])
            return ["external"]

        if signal.destination == "*":
            self.metrics["broadcasts"] += 1
            explicit_targets = signal.payload.get("_targets")
            if isinstance(explicit_targets, (list, tuple)):
                targets = [t for t in explicit_targets if t in SUBSYSTEM_INDEX and t != signal.source]
            else:
                targets = [
                    t for t in SELECTIVE_BROADCAST_TARGETS.get(signal.classification, SUBSYSTEM_IDS)
                    if t != signal.source
                ]
        elif signal.destination in SUBSYSTEM_INDEX:
            targets = [signal.destination]
        else:
            raise ValueError(f"unknown CSP destination: {signal.destination!r}")

        delivered: list[str] = []
        suppressed: list[str] = []
        src_idx = SUBSYSTEM_INDEX.get(signal.source)
        critical_bypass = (
            signal.classification in (
                SignalType.REFLECTION_ALERT.value,
                SignalType.ACTION_OUTCOME.value,
                SignalType.OBSERVATION.value,
                SignalType.GOAL.value,
            )
            and signal.priority >= 0.72
        )

        for dst in targets:
            dst_idx = SUBSYSTEM_INDEX[dst]
            pathway_w = float(self.weights[src_idx, dst_idx]) if src_idx is not None else 0.65
            att_gain = float((attention_gains or {}).get(dst, 1.0))
            effective = min(1.0, max(0.0, signal.activation_strength * (0.45 + 0.55 * pathway_w) * att_gain))

            if effective < self.sparse_threshold and not critical_bypass:
                self.metrics["suppressed"] += 1
                suppressed.append(dst)
                continue

            routed_sig = signal.decayed_copy(destination=dst, effective_activation=max(effective, 0.15 if critical_bypass else effective))
            inbox = self.inboxes[dst]
            inbox.append(routed_sig)
            inbox.sort(key=lambda item: (item.priority, item.activation_strength, item.confidence), reverse=True)
            if len(inbox) > self.max_inbox:
                del inbox[self.max_inbox:]

            self.metrics["routed"] += 1
            delivered.append(dst)
            self.active_subsystems_last_cycle.add(dst)

            if src_idx is not None:
                self.eligibility[src_idx, dst_idx] = min(
                    1.0,
                    0.85 * self.eligibility[src_idx, dst_idx] + 0.35 * routed_sig.activation_strength,
                )
                self.usage_counts[src_idx, dst_idx] += 1

            if fabric is not None and dst_idx < len(fabric.populations):
                pop = fabric.populations[dst_idx]
                drive = min(0.35, 0.25 * routed_sig.activation_strength)
                if fabric.config.cell_model == "spiking":
                    fabric.membrane[pop.start:pop.stop] = np.clip(
                        fabric.membrane[pop.start:pop.stop] + drive * 0.25, -1.0, 1.0
                    )
                else:
                    fabric.activation[pop.start:pop.stop] = np.clip(
                        np.maximum(fabric.activation[pop.start:pop.stop], drive), 0.0, 1.0
                    )

        self._record_log(signal, delivered, suppressed)
        return delivered

    def drain_inbox(self, subsystem: str, current_cycle: int, limit: int = 24) -> list[CognitiveSignal]:
        if subsystem not in self.inboxes:
            raise ValueError(f"unknown subsystem inbox: {subsystem!r}")
        queue = self.inboxes[subsystem]
        valid: list[CognitiveSignal] = []
        remaining: list[CognitiveSignal] = []
        for sig in queue:
            if sig.is_expired(current_cycle):
                self.metrics["expired"] += 1
            elif len(valid) < limit:
                valid.append(sig)
            else:
                remaining.append(sig)
        self.inboxes[subsystem] = remaining
        return valid

    def decay_eligibility(self, decay: float = 0.90) -> None:
        self.eligibility *= float(np.clip(decay, 0.0, 1.0))

    def reinforce_pathways(self, reward_signal: float, learning_rate: float = 0.08) -> dict[str, int]:
        """Update learned CSP routing weights from eligibility traces and outcome signal."""
        err = _finite_float(reward_signal, "reward_signal", -2.0, 2.0)
        lr = _finite_float(learning_rate, "learning_rate", 0.0, 1.0)
        before = self.weights.copy()
        delta = lr * err * self.eligibility
        self.weights[:] = np.clip(self.weights * 0.9995 + delta, self.MIN_WEIGHT, self.MAX_WEIGHT)
        self._normalize_weights()
        strengthened = int(np.count_nonzero(self.weights > before + 1e-9))
        weakened = int(np.count_nonzero(self.weights < before - 1e-9))
        self.metrics["pathway_strengthened"] += strengthened
        self.metrics["pathway_weakened"] += weakened
        return {"strengthened": strengthened, "weakened": weakened}

    def pathway_strength(self, source: str, destination: str) -> float:
        return float(self.weights[SUBSYSTEM_INDEX[source], SUBSYSTEM_INDEX[destination]])

    def clear_transient(self) -> None:
        for queue in self.inboxes.values():
            queue.clear()
        self.external_outbox.clear()
        self.active_subsystems_last_cycle.clear()

    def _record_log(self, signal: CognitiveSignal, delivered: list[str], suppressed: list[str]) -> None:
        self.signal_log.append({
            "signal_id": signal.signal_id,
            "source": signal.source,
            "destination": signal.destination,
            "classification": signal.classification,
            "activation": round(signal.activation_strength, 4),
            "confidence": round(signal.confidence, 4),
            "priority": round(signal.priority, 4),
            "origin": signal.provenance["origin"],
            "delivered": list(delivered),
            "suppressed": list(suppressed),
            "tick": signal.timestamp["tick"],
            "cycle": signal.timestamp["cycle"],
        })

    def snapshot(self) -> dict:
        top_edges = []
        for i, src in enumerate(SUBSYSTEM_IDS):
            for j, dst in enumerate(SUBSYSTEM_IDS):
                if i == j:
                    continue
                top_edges.append({
                    "source": src,
                    "destination": dst,
                    "weight": round(float(self.weights[i, j]), 4),
                    "usage": int(self.usage_counts[i, j]),
                })
        top_edges.sort(key=lambda item: (item["weight"], item["usage"]), reverse=True)
        return {
            "sparse_threshold": self.sparse_threshold,
            "pending_counts": {k: len(v) for k, v in self.inboxes.items() if v},
            "active_subsystems": sorted(self.active_subsystems_last_cycle),
            "sparsity_ratio": round(
                1.0 - (len(self.active_subsystems_last_cycle) / len(SUBSYSTEM_IDS)), 4
            ),
            "metrics": dict(self.metrics),
            "top_pathways": top_edges[:12],
            "recent_signals": list(self.signal_log)[-20:],
        }

    def saved_state(self) -> dict:
        return {
            "version": 2,
            "seed": self.seed,
            "seq": self.seq,
            "sparse_threshold": self.sparse_threshold,
            "weights": self.weights.tolist(),
            "eligibility": self.eligibility.tolist(),
            "usage_counts": self.usage_counts.tolist(),
            "metrics": dict(self.metrics),
        }

    def restore_state(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("invalid CSP router state")
        n = len(SUBSYSTEM_IDS)
        weights = np.asarray(state["weights"], dtype=np.float64)
        eligibility = np.asarray(state["eligibility"], dtype=np.float64)
        usage = np.asarray(state["usage_counts"], dtype=np.int64)
        if weights.shape != (n, n) or eligibility.shape != (n, n) or usage.shape != (n, n):
            raise ValueError("CSP pathway matrix dimension mismatch")
        if not np.isfinite(weights).all() or not np.isfinite(eligibility).all():
            raise ValueError("nonfinite CSP pathway weights")
        if (weights < self.MIN_WEIGHT - 1e-6).any() or (weights > self.MAX_WEIGHT + 1e-6).any():
            raise ValueError("CSP pathway weights out of bounds")
        self.seq = _nonneg_int(state.get("seq", 0), "router.seq")
        self.sparse_threshold = _finite_float(state.get("sparse_threshold", self.sparse_threshold), "sparse_threshold", 0.0, 0.95)
        self.weights[:] = np.clip(weights, self.MIN_WEIGHT, self.MAX_WEIGHT)
        self.eligibility[:] = np.clip(eligibility, 0.0, 1.0)
        self.usage_counts[:] = np.maximum(0, usage)
        for key in self.metrics:
            if key in state.get("metrics", {}):
                self.metrics[key] = _nonneg_int(state["metrics"][key], f"metrics.{key}")

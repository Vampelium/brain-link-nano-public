"""Base interface and shared deterministic utilities for CPE cognitive subsystems."""
from __future__ import annotations

import hashlib
import math
import re
import numpy as np

from backend.cpe.protocol import SUBSYSTEM_INDEX


def hash_embed(tokens_or_text: str | list[str], dim: int = 64, seed: int = 0) -> np.ndarray:
    """Deterministic CPU-lightweight sparse normalized vector without external models."""
    vec = np.zeros(dim, dtype=np.float64)
    if isinstance(tokens_or_text, str):
        tokens = re.findall(r"[a-z0-9_<>=+\-*/:$]+", tokens_or_text.lower())
    else:
        tokens = [str(t).lower() for t in tokens_or_text if str(t).strip()]
    for tok in tokens:
        digest = hashlib.blake2b(f"{seed}:{tok}".encode("utf-8"), digest_size=8).digest()
        idx1 = int.from_bytes(digest[:4], "little") % dim
        idx2 = int.from_bytes(digest[4:], "little") % dim
        vec[idx1] += 1.0
        vec[idx2] += 0.5
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    return vec


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip((a @ b) / (na * nb), -1.0, 1.0))


class CognitiveSubsystem:
    """Modular base class for all 14 brain.link CPE cognitive subsystems."""

    subsystem_id: str = "base"

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self.population_id: int = SUBSYSTEM_INDEX.get(self.subsystem_id, 0)
        self.activation_level: float = 0.0
        self.invocations: int = 0
        self.capabilities_manifest: dict[str, str] = {}

    def record_activation(self, level: float) -> None:
        if not math.isfinite(level):
            level = 0.0
        self.activation_level = round(max(0.0, min(1.0, float(level))), 4)
        self.invocations += 1

    def snapshot(self) -> dict:
        return {
            "subsystem_id": self.subsystem_id,
            "population_id": self.population_id,
            "activation_level": self.activation_level,
            "invocations": self.invocations,
            "capabilities": dict(self.capabilities_manifest),
        }

    def saved_state(self) -> dict:
        return {
            "activation_level": self.activation_level,
            "invocations": self.invocations,
        }

    def restore_state(self, state: dict) -> None:
        if isinstance(state, dict):
            self.activation_level = float(state.get("activation_level", 0.0))
            self.invocations = int(state.get("invocations", 0))

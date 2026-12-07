"""BrainMemory — Interconnected 7-store cognitive memory system.

Implements Working, Short-Term, Long-Term, Episodic, Semantic, Procedural, and
Associative memory with multi-factor retrieval (relevance, similarity, context,
temporal links, learned associations), contextual interference isolation,
consolidation, and controlled forgetting.
"""
from __future__ import annotations

from collections import deque
import copy
import math

import numpy as np

from backend.cpe.subsystems.base import CognitiveSubsystem, cosine_sim, hash_embed


class BrainMemory(CognitiveSubsystem):
    """Unified multi-store cognitive memory bridged to NeuralFabric traces."""

    subsystem_id = "memory"

    def __init__(
        self,
        seed: int = 0,
        *,
        wm_limit: int = 7,
        stm_limit: int = 64,
        ltm_limit: int = 512,
        episodic_limit: int = 512,
        semantic_limit: int = 1024,
        procedural_limit: int = 128,
        associative_limit: int = 512,
        decay_rate: float = 0.015,
    ) -> None:
        super().__init__(seed)
        self.wm_limit = max(3, int(wm_limit))
        self.stm_limit = max(16, int(stm_limit))
        self.ltm_limit = max(64, int(ltm_limit))
        self.episodic_limit = max(64, int(episodic_limit))
        self.semantic_limit = max(128, int(semantic_limit))
        self.procedural_limit = max(16, int(procedural_limit))
        self.associative_limit = max(64, int(associative_limit))
        self.decay_rate = float(decay_rate)

        self.seq = 0
        self.working: list[dict] = []
        self.short_term: deque[dict] = deque(maxlen=self.stm_limit)
        self.long_term: dict[str, dict] = {}
        self.episodic: list[dict] = []
        self.semantic: dict[str, dict] = {}  # "subj|rel|obj" -> record
        self.procedural: dict[str, dict] = {}
        self.associative: dict[str, dict[str, float]] = {}  # concept -> {concept: weight}
        self.interference_events: int = 0
        self.forgotten_count: int = 0
        self.consolidated_count: int = 0

        self.capabilities_manifest = {
            "seven_store_hierarchy": "programmed",
            "five_factor_retrieval": "programmed",
            "interference_discriminator_splitting": "learned",
            "associative_spreading_weights": "learned",
            "consolidation_and_forgetting": "programmed",
        }

    def _next_id(self, prefix: str) -> str:
        self.seq += 1
        return f"{prefix}-{self.seq}"

    def store_working(self, key: str, value: object, *, concepts: list[str] | None = None,
                      context_id: str = "default", strength: float = 0.8, tick: int = 0) -> dict:
        self.working = [w for w in self.working if w["key"] != key]
        rec = {
            "id": self._next_id("wm"),
            "key": str(key),
            "value": copy.deepcopy(value),
            "concepts": [str(c).lower() for c in (concepts or [])[:12]],
            "context_id": context_id,
            "strength": round(float(strength), 4),
            "retrievals": 0,
            "tick": int(tick),
        }
        self.working.append(rec)
        self.working.sort(key=lambda r: (r["strength"], r["tick"]), reverse=True)
        if len(self.working) > self.wm_limit:
            overflow = self.working[self.wm_limit :]
            self.working = self.working[: self.wm_limit]
            for item in overflow:
                self.short_term.append({
                    **item,
                    "content": item.get("value"),
                    "importance": item.get("strength", 0.5),
                })
        return rec

    def store_short_term(self, content: object, *, concepts: list[str] | None = None,
                         context_id: str = "default", importance: float = 0.5, tick: int = 0) -> dict:
        rec = {
            "id": self._next_id("stm"),
            "content": copy.deepcopy(content),
            "concepts": [str(c).lower() for c in (concepts or [])[:16]],
            "context_id": context_id,
            "importance": round(float(importance), 4),
            "strength": round(float(importance), 4),
            "retrievals": 0,
            "tick": int(tick),
        }
        self.short_term.append(rec)
        return rec

    def store_episode(
        self,
        *,
        cues: list[str],
        action: str,
        outcome: object,
        reward: float = 0.0,
        prediction_error: float = 0.0,
        context_id: str = "default",
        tick: int = 0,
        fabric=None,
        sensory_encoder=None,
    ) -> dict:
        norm_cues = sorted({str(c).lower() for c in cues if str(c).strip()})[:24]
        prev_id = self.episodic[-1]["id"] if self.episodic else None
        ep_id = self._next_id("ep")
        if self.episodic:
            self.episodic[-1]["next_id"] = ep_id

        # Interference detection: check existing episodes with high cue overlap but opposite outcome valence.
        discriminators: list[str] = []
        cue_set = set(norm_cues)
        for prior in reversed(self.episodic[-40:]):
            prior_set = set(prior["cues"])
            union = len(cue_set | prior_set)
            if union == 0:
                continue
            jaccard = len(cue_set & prior_set) / union
            opposite_valence = (reward > 0.1 and prior["reward"] < -0.1) or (reward < -0.1 and prior["reward"] > 0.1)
            different_answer = str(outcome) != str(prior["outcome"]) and prior["action"] == action
            if jaccard >= 0.50 and (opposite_valence or different_answer):
                self.interference_events += 1
                diff_new = sorted(cue_set - prior_set)
                diff_old = sorted(prior_set - cue_set)
                discriminators = diff_new or [f"ctx:{context_id}"]
                if diff_old and not prior.get("discriminators"):
                    prior["discriminators"] = diff_old
                break

        importance = min(1.0, max(0.15, 0.35 + 0.35 * abs(reward) + 0.30 * min(1.0, abs(prediction_error))))
        episode = {
            "id": ep_id,
            "cues": norm_cues,
            "discriminators": discriminators,
            "action": str(action),
            "outcome": copy.deepcopy(outcome),
            "reward": round(float(reward), 4),
            "prediction_error": round(float(prediction_error), 4),
            "importance": round(importance, 4),
            "strength": round(importance, 4),
            "retrievals": 0,
            "context_id": context_id,
            "tick": int(tick),
            "prev_id": prev_id,
            "next_id": None,
        }
        self.episodic.append(episode)
        if len(self.episodic) > self.episodic_limit:
            self._prune_episodic()

        # Update associative co-activation graph.
        self.strengthen_associations(norm_cues + [f"act:{action}"], amount=0.12 + 0.15 * abs(reward))

        # Bridge into NeuralFabric trace buffer if provided.
        if fabric is not None and sensory_encoder is not None and norm_cues:
            pattern = sensory_encoder.encode(" ".join(norm_cues))
            fabric.remember(pattern, reward=float(np.clip(reward, -1.0, 1.0)), category=str(action)[:32])

        self.record_activation(0.7)
        return episode

    def store_semantic(
        self,
        subject: str,
        relation: str,
        obj: str,
        *,
        confidence: float = 0.75,
        provenance: str = "learned",
        context_id: str = "default",
        tick: int = 0,
    ) -> dict:
        s, r, o = str(subject).strip().lower(), str(relation).strip().lower(), str(obj).strip().lower()
        key = f"{s}|{r}|{o}"
        existing = self.semantic.get(key)
        if existing is not None:
            existing["count"] += 1
            existing["confidence"] = round(min(0.99, 0.75 * existing["confidence"] + 0.25 * float(confidence) + 0.03), 4)
            existing["strength"] = min(1.0, existing["strength"] + 0.1)
            existing["tick"] = int(tick)
            rec = existing
        else:
            # Check semantic interference: same subject + functional relation but different object!
            for k_other, other in list(self.semantic.items()):
                if other["subject"] == s and other["relation"] == r and other["object"] != o:
                    if r in ("located_in", "equals", "value", "color", "state"):
                        self.interference_events += 1
                        other.setdefault("context_exceptions", []).append({"context_id": context_id, "override": o, "tick": tick})
                        if provenance == "observed":
                            other["confidence"] = round(max(0.1, other["confidence"] * 0.5), 4)
            rec = {
                "id": key,
                "subject": s,
                "relation": r,
                "object": o,
                "confidence": round(float(confidence), 4),
                "strength": round(float(confidence), 4),
                "count": 1,
                "retrievals": 0,
                "provenance": provenance,
                "context_id": context_id,
                "context_exceptions": [],
                "tick": int(tick),
            }
            self.semantic[key] = rec
            if len(self.semantic) > self.semantic_limit:
                weakest = min(self.semantic, key=lambda k: (self.semantic[k]["strength"], self.semantic[k]["tick"]))
                if weakest != key:
                    self.semantic.pop(weakest, None)

        self.strengthen_associations([s, o, f"rel:{r}"], amount=0.10)
        return copy.deepcopy(rec)

    def store_procedural(self, procedure_id: str, steps: list, preconditions: list[str],
                         origin: str = "acquired_skill", success_rate: float = 0.8, tick: int = 0) -> dict:
        rec = {
            "id": str(procedure_id),
            "steps": copy.deepcopy(steps),
            "preconditions": list(preconditions),
            "origin": origin,
            "success_rate": round(float(success_rate), 4),
            "strength": round(float(success_rate), 4),
            "retrievals": 0,
            "tick": int(tick),
        }
        self.procedural[rec["id"]] = rec
        if len(self.procedural) > self.procedural_limit:
            weakest = min(self.procedural, key=lambda k: self.procedural[k]["strength"])
            if weakest != rec["id"]:
                self.procedural.pop(weakest, None)
        return copy.deepcopy(rec)

    def strengthen_associations(self, concepts: list[str], amount: float = 0.10) -> None:
        clean = [str(c).strip().lower() for c in concepts if str(c).strip()][:16]
        for i, src in enumerate(clean):
            adj = self.associative.setdefault(src, {})
            for dst in clean[i + 1 :]:
                if src == dst:
                    continue
                adj[dst] = round(min(1.0, adj.get(dst, 0.0) + amount * (1.0 - adj.get(dst, 0.0))), 4)
                rev = self.associative.setdefault(dst, {})
                rev[src] = round(min(1.0, rev.get(src, 0.0) + amount * (1.0 - rev.get(src, 0.0))), 4)
            if len(adj) > 32:
                top = dict(sorted(adj.items(), key=lambda kv: kv[1], reverse=True)[:32])
                self.associative[src] = top
        if len(self.associative) > self.associative_limit:
            keep = sorted(self.associative, key=lambda k: sum(self.associative[k].values()), reverse=True)[: self.associative_limit]
            self.associative = {k: self.associative[k] for k in keep}

    def spread_associations(self, seed_concepts: list[str], depth: int = 2, top_k: int = 10) -> dict[str, float]:
        """Spreading activation across learned associative graph."""
        activations: dict[str, float] = {str(c).lower(): 1.0 for c in seed_concepts if str(c).strip()}
        frontier = dict(activations)
        for _ in range(max(1, depth)):
            nxt: dict[str, float] = {}
            for node, act in frontier.items():
                for neighbor, weight in self.associative.get(node, {}).items():
                    propagated = round(act * weight * 0.65, 4)
                    if propagated >= 0.08 and propagated > activations.get(neighbor, 0.0):
                        activations[neighbor] = propagated
                        nxt[neighbor] = propagated
            frontier = nxt
            if not frontier:
                break
        ordered = sorted(activations.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return dict(ordered)

    def retrieve(
        self,
        query: str | list[str],
        *,
        context_id: str = "default",
        current_tick: int = 0,
        top_k: int = 6,
        stores: tuple[str, ...] = ("working", "short_term", "long_term", "episodic", "semantic", "procedural"),
    ) -> list[dict]:
        """Multi-factor memory retrieval across cognitive memory stores."""
        q_tokens = (
            [t.lower() for t in query.split() if t.strip()]
            if isinstance(query, str)
            else [str(t).lower() for t in query if str(t).strip()]
        )
        q_set = set(q_tokens)
        q_vec = hash_embed(q_tokens, seed=self.seed)
        assoc_boosts = self.spread_associations(q_tokens, depth=1, top_k=16)

        candidates: list[dict] = []

        def score_item(item_tokens: list[str], item_ctx: str, item_tick: int, base_strength: float,
                       discriminators: list[str] | None = None) -> float:
            tok_set = {str(t).lower() for t in item_tokens}
            relevance = len(q_set & tok_set) / max(1, len(q_set)) if q_set else 0.0
            sim = max(0.0, cosine_sim(q_vec, hash_embed(list(tok_set), seed=self.seed)))
            ctx_score = 1.0 if item_ctx == context_id else (0.5 if item_ctx == "default" else 0.2)
            age = max(0, current_tick - int(item_tick))
            temporal = 1.0 / (1.0 + 0.02 * age)
            assoc = max((assoc_boosts.get(t, 0.0) for t in tok_set), default=0.0)
            disc_bonus = 0.0
            if discriminators:
                if all(d in q_set or d == f"ctx:{context_id}" for d in discriminators):
                    disc_bonus = 0.22
                else:
                    disc_bonus = -0.18
            total = (
                0.32 * relevance
                + 0.24 * sim
                + 0.14 * ctx_score
                + 0.12 * temporal
                + 0.10 * assoc
                + 0.08 * base_strength
                + disc_bonus
            )
            return round(max(0.0, min(1.0, total)), 4)

        if "working" in stores:
            for item in self.working:
                toks = item["concepts"] + [item["key"], str(item["value"])]
                sc = score_item(toks, item["context_id"], item["tick"], item["strength"])
                if sc >= 0.12:
                    item["retrievals"] += 1
                    candidates.append({"store": "working", "score": sc, "record": copy.deepcopy(item)})

        if "short_term" in stores:
            for item in self.short_term:
                toks = item["concepts"] + [str(item["content"])]
                sc = score_item(toks, item["context_id"], item["tick"], item["strength"])
                if sc >= 0.12:
                    item["retrievals"] += 1
                    candidates.append({"store": "short_term", "score": sc, "record": copy.deepcopy(item)})

        if "long_term" in stores:
            for item in self.long_term.values():
                toks = item["concepts"] + [str(item["summary"])]
                sc = score_item(toks, item["context_id"], item["tick"], item["strength"])
                if sc >= 0.12:
                    item["retrievals"] += 1
                    candidates.append({"store": "long_term", "score": sc, "record": copy.deepcopy(item)})

        if "episodic" in stores:
            for ep in self.episodic[-200:]:
                toks = ep["cues"] + [ep["action"], str(ep["outcome"])]
                sc = score_item(toks, ep["context_id"], ep["tick"], ep["strength"], ep.get("discriminators"))
                if sc >= 0.12:
                    ep["retrievals"] += 1
                    candidates.append({"store": "episodic", "score": sc, "record": copy.deepcopy(ep)})

        if "semantic" in stores:
            for sem in self.semantic.values():
                toks = [sem["subject"], sem["relation"], sem["object"]]
                sc = score_item(toks, sem["context_id"], sem["tick"], sem["confidence"])
                if sc >= 0.12:
                    sem["retrievals"] += 1
                    candidates.append({"store": "semantic", "score": sc, "record": copy.deepcopy(sem)})

        if "procedural" in stores:
            for proc in self.procedural.values():
                toks = proc["preconditions"] + [proc["id"]]
                sc = score_item(toks, "default", proc["tick"], proc["success_rate"])
                if sc >= 0.12:
                    proc["retrievals"] += 1
                    candidates.append({"store": "procedural", "score": sc, "record": copy.deepcopy(proc)})

        candidates.sort(key=lambda c: c["score"], reverse=True)
        self.record_activation(min(1.0, 0.25 + 0.15 * len(candidates[:top_k])))
        return candidates[:top_k]

    def semantic_facts(self) -> list[dict]:
        return [copy.deepcopy(v) for v in self.semantic.values() if v["confidence"] >= 0.25]

    def consolidate(self, current_tick: int = 0) -> dict:
        """Promote recurring or high-importance STM and episodic memories into LTM and Semantic stores."""
        promoted_ltm = 0
        promoted_semantic = 0

        for item in list(self.short_term):
            imp = item.get("importance", item.get("strength", 0.0))
            content_val = item.get("content", item.get("value"))
            if imp >= 0.65 or item["retrievals"] >= 2:
                ltm_id = item["id"].replace("stm-", "ltm-").replace("wm-", "ltm-")
                if ltm_id not in self.long_term:
                    self.long_term[ltm_id] = {
                        "id": ltm_id,
                        "summary": str(content_val)[:200],
                        "content": copy.deepcopy(content_val),
                        "concepts": list(item["concepts"]),
                        "context_id": item["context_id"],
                        "strength": min(1.0, item["strength"] + 0.15),
                        "retrievals": item["retrievals"],
                        "tick": current_tick,
                    }
                    promoted_ltm += 1

        # Group repeated episodic cue-action outcomes into semantic tendencies.
        buckets: dict[tuple[str, str], list[float]] = {}
        for ep in self.episodic:
            for cue in ep["cues"]:
                buckets.setdefault((cue, ep["action"]), []).append(ep["reward"])
        for (cue, action), rewards in buckets.items():
            if len(rewards) >= 2:
                mean_r = sum(rewards) / len(rewards)
                if abs(mean_r) >= 0.15:
                    valence = "beneficial" if mean_r > 0 else "harmful"
                    self.store_semantic(
                        cue,
                        f"action_{action}",
                        valence,
                        confidence=min(0.95, 0.55 + 0.1 * len(rewards)),
                        provenance="learned",
                        tick=current_tick,
                    )
                    promoted_semantic += 1

        if len(self.long_term) > self.ltm_limit:
            keep = sorted(
                self.long_term,
                key=lambda k: (self.long_term[k]["strength"], self.long_term[k]["retrievals"]),
                reverse=True,
            )[: self.ltm_limit]
            self.long_term = {k: self.long_term[k] for k in keep}

        self.consolidated_count += promoted_ltm + promoted_semantic
        return {"promoted_ltm": promoted_ltm, "promoted_semantic": promoted_semantic}

    def decay_and_forget(self, current_tick: int = 0) -> dict:
        """Controlled forgetting using retrieval-reinforced retention curve."""
        removed = 0
        # Decay STM
        kept_stm: deque[dict] = deque(maxlen=self.stm_limit)
        for item in self.short_term:
            age = max(1, current_tick - item["tick"])
            boost = 1.0 + 0.35 * math.log1p(item["retrievals"])
            item["strength"] = round(item["strength"] * math.exp(-self.decay_rate * min(10, age) / boost), 4)
            if item["strength"] >= 0.10:
                kept_stm.append(item)
            else:
                removed += 1
        self.short_term = kept_stm

        # Decay unretrieved low-importance episodes while protecting consolidated/high-reward ones.
        kept_ep = []
        for ep in self.episodic:
            boost = 1.0 + 0.5 * math.log1p(ep["retrievals"])
            ep["strength"] = round(ep["strength"] * (1.0 - self.decay_rate / boost), 4)
            if ep["strength"] >= 0.08 or ep["importance"] >= 0.85:
                kept_ep.append(ep)
            else:
                removed += 1
        self.episodic = kept_ep

        # Gentle associative decay
        for src in list(self.associative):
            adj = {dst: round(w * (1.0 - 0.5 * self.decay_rate), 4) for dst, w in self.associative[src].items() if w * (1.0 - 0.5 * self.decay_rate) >= 0.03}
            if adj:
                self.associative[src] = adj
            else:
                del self.associative[src]

        self.forgotten_count += removed
        return {"forgotten": removed}

    def _prune_episodic(self) -> None:
        self.episodic.sort(key=lambda e: (e["strength"] + 0.2 * math.log1p(e["retrievals"]), e["tick"]))
        removed = len(self.episodic) - self.episodic_limit
        if removed > 0:
            self.episodic = self.episodic[removed:]
            self.forgotten_count += removed

    def snapshot(self) -> dict:
        return {
            **super().snapshot(),
            "counts": {
                "working": len(self.working),
                "short_term": len(self.short_term),
                "long_term": len(self.long_term),
                "episodic": len(self.episodic),
                "semantic": len(self.semantic),
                "procedural": len(self.procedural),
                "associative_nodes": len(self.associative),
            },
            "interference_events": self.interference_events,
            "consolidated_count": self.consolidated_count,
            "forgotten_count": self.forgotten_count,
        }

    def saved_state(self) -> dict:
        return {
            **super().saved_state(),
            "seq": self.seq,
            "working": copy.deepcopy(self.working),
            "short_term": list(self.short_term),
            "long_term": copy.deepcopy(self.long_term),
            "episodic": copy.deepcopy(self.episodic),
            "semantic": copy.deepcopy(self.semantic),
            "procedural": copy.deepcopy(self.procedural),
            "associative": copy.deepcopy(self.associative),
            "interference_events": self.interference_events,
            "forgotten_count": self.forgotten_count,
            "consolidated_count": self.consolidated_count,
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        self.seq = int(state.get("seq", 0))
        self.working = copy.deepcopy(state.get("working", []))[: self.wm_limit]
        self.short_term = deque(copy.deepcopy(state.get("short_term", []))[-self.stm_limit :], maxlen=self.stm_limit)
        self.long_term = copy.deepcopy(state.get("long_term", {}))
        self.episodic = copy.deepcopy(state.get("episodic", []))[-self.episodic_limit :]
        self.semantic = copy.deepcopy(state.get("semantic", {}))
        self.procedural = copy.deepcopy(state.get("procedural", {}))
        self.associative = copy.deepcopy(state.get("associative", {}))
        self.interference_events = int(state.get("interference_events", 0))
        self.forgotten_count = int(state.get("forgotten_count", 0))
        self.consolidated_count = int(state.get("consolidated_count", 0))

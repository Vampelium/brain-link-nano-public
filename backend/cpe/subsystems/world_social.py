"""BrainWorld and BrainSocial subsystems.

BrainWorld maintains internal representations of objects, relationships, temporal
events, learned environmental transition dynamics, confidence, provenance, and
belief revision when observations contradict predictions.

BrainSocial models communication participants, conversational context, stated vs.
inferred intentions, uncertainty about others' intentions, cooperative state, and
separate per-participant belief bases (supporting false-belief / perspective reasoning).
"""
from __future__ import annotations

from collections import deque
import copy
import math

from backend.cpe.subsystems.base import CognitiveSubsystem


class BrainWorld(CognitiveSubsystem):
    """Temporal & relational world model with transition prediction and belief revision."""

    subsystem_id = "world"

    def __init__(self, seed: int = 0, legacy_world_model=None) -> None:
        super().__init__(seed)
        self.legacy_world_model = legacy_world_model
        self.entities: dict[str, dict] = {}
        # "subj|rel" -> {"object": str, "confidence": float, "provenance": str, "tick": int, "revisions": int}
        self.beliefs: dict[str, dict] = {}
        self.event_log: deque[dict] = deque(maxlen=128)
        # action -> {"deltas": {k: {val: count}}, "rewards": list[float], "count": int}
        self.transition_models: dict[str, dict] = {}
        self.belief_revisions: int = 0
        self.capabilities_manifest = {
            "entity_and_temporal_event_tracking": "programmed",
            "transition_outcome_prediction": "learned",
            "contradiction_belief_revision": "programmed",
            "provenance_and_confidence_tracking": "programmed",
        }

    def observe_facts(self, facts: list[dict], tick: int = 0) -> list[dict]:
        """Update world beliefs from observed facts and revise contradicted beliefs."""
        revisions = []
        for fact in facts:
            origin = str(fact.get("origin", "observed"))
            if origin == "simulated":
                # Simulated outcomes are strictly barred from mutating observed world facts.
                continue
            s = str(fact.get("subject", "")).strip().lower()
            r = str(fact.get("relation", "")).strip().lower()
            o = str(fact.get("object", "")).strip().lower()
            if not (s and r and o):
                continue

            ent = self.entities.setdefault(s, {"id": s, "properties": {}, "last_tick": tick})
            ent["properties"][r] = o
            ent["last_tick"] = tick

            key = f"{s}|{r}"
            existing = self.beliefs.get(key)
            if existing is not None and existing["object"] != o:
                self.belief_revisions += 1
                rev = {
                    "subject": s,
                    "relation": r,
                    "previous_object": existing["object"],
                    "new_object": o,
                    "previous_provenance": existing["provenance"],
                    "new_provenance": origin,
                    "tick": tick,
                }
                revisions.append(rev)
                self.event_log.append({"kind": "belief_revision", **rev})
                self.beliefs[key] = {
                    "subject": s,
                    "relation": r,
                    "object": o,
                    "confidence": 0.92 if origin == "observed" else 0.70,
                    "provenance": origin,
                    "tick": tick,
                    "revisions": existing["revisions"] + 1,
                }
            else:
                conf = 0.94 if origin == "observed" else 0.75
                if existing is not None:
                    conf = min(0.99, existing["confidence"] + 0.04)
                self.beliefs[key] = {
                    "subject": s,
                    "relation": r,
                    "object": o,
                    "confidence": round(conf, 4),
                    "provenance": origin,
                    "tick": tick,
                    "revisions": existing["revisions"] if existing else 0,
                }

        if len(self.entities) > 256:
            oldest_ent = min(self.entities, key=lambda k: self.entities[k]["last_tick"])
            self.entities.pop(oldest_ent, None)
        if facts:
            self.record_activation(0.75)
        return revisions

    def record_transition(self, pre_state: dict, action: str, post_state: dict, reward: float, tick: int = 0) -> dict:
        """Learn environmental transition effects `(pre_state, action) -> post_deltas, reward`."""
        pred = self.predict_transition(pre_state, action)
        actual_deltas = {k: v for k, v in post_state.items() if pre_state.get(k) != v}
        reward_error = float(reward) - pred["expected_reward"]
        delta_mismatch = len(set(actual_deltas.items()) ^ set(pred["predicted_deltas"].items()))

        model = self.transition_models.setdefault(str(action), {
            "count": 0,
            "mean_reward": 0.0,
            "delta_counts": {},
        })
        model["count"] += 1
        alpha = 0.30
        model["mean_reward"] = round(model["mean_reward"] + alpha * (float(reward) - model["mean_reward"]), 4)
        for k, v in actual_deltas.items():
            d_bucket = model["delta_counts"].setdefault(str(k), {})
            d_bucket[repr(v)] = (v, d_bucket.get(repr(v), (v, 0))[1] + 1)

        self.event_log.append({
            "kind": "transition",
            "action": action,
            "deltas": copy.deepcopy(actual_deltas),
            "reward": round(float(reward), 4),
            "tick": tick,
        })
        return {
            "reward_error": round(reward_error, 4),
            "state_error": round(min(1.0, 0.35 * delta_mismatch), 4),
            "actual_deltas": actual_deltas,
        }

    def predict_transition(self, state: dict, action: str) -> dict:
        model = self.transition_models.get(str(action))
        if model is None or model["count"] == 0:
            return {
                "predicted_deltas": {},
                "expected_reward": 0.0,
                "confidence": 0.0,
                "provenance": "learned",
            }
        deltas = {}
        for k, val_map in model["delta_counts"].items():
            best_val, cnt = max(val_map.values(), key=lambda pair: pair[1])
            if cnt / model["count"] >= 0.5:
                deltas[k] = best_val
        conf = round(1.0 - math.exp(-model["count"] / 3.0), 4)
        return {
            "predicted_deltas": deltas,
            "expected_reward": model["mean_reward"],
            "confidence": conf,
            "provenance": "learned",
        }

    def current_facts(self) -> list[dict]:
        return [
            {
                "subject": b["subject"],
                "relation": b["relation"],
                "object": b["object"],
                "confidence": b["confidence"],
                "origin": b["provenance"],
            }
            for b in self.beliefs.values()
        ]

    def snapshot(self) -> dict:
        out = {
            **super().snapshot(),
            "known_entities": len(self.entities),
            "belief_count": len(self.beliefs),
            "transition_actions_modeled": len(self.transition_models),
            "belief_revisions": self.belief_revisions,
            "recent_events": list(self.event_log)[-8:],
        }
        if self.legacy_world_model is not None:
            out["grid_world_summary"] = self.legacy_world_model.summary()
        return out

    def saved_state(self) -> dict:
        # Serialize delta_counts cleanly for JSON
        serialized_models = {}
        for act, m in self.transition_models.items():
            serialized_models[act] = {
                "count": m["count"],
                "mean_reward": m["mean_reward"],
                "delta_counts": {
                    k: [[val, cnt] for val, cnt in vmap.values()]
                    for k, vmap in m["delta_counts"].items()
                },
            }
        return {
            **super().saved_state(),
            "entities": copy.deepcopy(self.entities),
            "beliefs": copy.deepcopy(self.beliefs),
            "event_log": list(self.event_log),
            "transition_models": serialized_models,
            "belief_revisions": self.belief_revisions,
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        self.entities = copy.deepcopy(state.get("entities", {}))
        self.beliefs = copy.deepcopy(state.get("beliefs", {}))
        self.event_log = deque(copy.deepcopy(state.get("event_log", []))[-128:], maxlen=128)
        self.belief_revisions = int(state.get("belief_revisions", 0))
        self.transition_models = {}
        for act, m in state.get("transition_models", {}).items():
            d_counts = {}
            for k, pairs in m.get("delta_counts", {}).items():
                d_counts[k] = {repr(val): (val, int(cnt)) for val, cnt in pairs}
            self.transition_models[str(act)] = {
                "count": int(m.get("count", 0)),
                "mean_reward": float(m.get("mean_reward", 0.0)),
                "delta_counts": d_counts,
            }


class BrainSocial(CognitiveSubsystem):
    """Social cognition, participant intention modeling, and isolated perspective tracking."""

    subsystem_id = "social"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        # participant_id -> {"present": bool, "beliefs": {subj|rel: obj}, "stated_intent": str,
        #                    "inferred_intent": str, "intent_uncertainty": float, "cooperativeness": float}
        self.participants: dict[str, dict] = {}
        self.perspective_queries: int = 0
        self.capabilities_manifest = {
            "participant_presence_and_belief_isolation": "programmed",
            "false_belief_perspective_inference": "programmed",
            "intention_and_cooperation_estimation": "learned",
        }

    def ensure_participant(self, participant_id: str) -> dict:
        pid = str(participant_id).strip().lower()
        return self.participants.setdefault(pid, {
            "id": pid,
            "present": True,
            "beliefs": {},
            "stated_intent": None,
            "inferred_intent": "unknown",
            "intent_uncertainty": 0.65,
            "cooperativeness": 0.70,
            "interactions": 0,
        })

    def process_social_events(self, events: list[dict]) -> list[dict]:
        """Update separate participant knowledge bases based on who is present to observe changes."""
        updates = []
        for ev in events:
            etype = ev.get("type")
            if etype == "observe_location":
                agent = self.ensure_participant(ev["agent"])
                agent["present"] = True
                obj = str(ev["object"]).lower()
                loc = str(ev["location"]).lower()
                # Every currently present participant observes this placement.
                for p in self.participants.values():
                    if p["present"]:
                        p["beliefs"][f"{obj}|located_in"] = loc
                updates.append({"agent": agent["id"], "believes": f"{obj} in {loc}"})
            elif etype == "leave":
                agent = self.ensure_participant(ev["agent"])
                agent["present"] = False
                updates.append({"agent": agent["id"], "present": False})
            elif etype == "enter":
                agent = self.ensure_participant(ev["agent"])
                agent["present"] = True
                updates.append({"agent": agent["id"], "present": True})
            elif etype == "move_object":
                actor = self.ensure_participant(ev["actor"])
                actor["present"] = True
                obj = str(ev["object"]).lower()
                loc = str(ev["location"]).lower()
                # ONLY present participants update their belief; absent participants retain their prior belief!
                for p in self.participants.values():
                    if p["present"]:
                        p["beliefs"][f"{obj}|located_in"] = loc
                updates.append({"actor": actor["id"], "moved": obj, "to": loc})
            elif etype == "statement":
                agent = self.ensure_participant(ev["agent"])
                agent["interactions"] += 1
                stated = str(ev.get("intent", "")).strip()
                observed_action = str(ev.get("observed_action", "")).strip()
                agent["stated_intent"] = stated or agent["stated_intent"]
                if stated and observed_action:
                    consistent = stated.lower() == observed_action.lower()
                    if consistent:
                        agent["inferred_intent"] = stated
                        agent["intent_uncertainty"] = round(max(0.10, agent["intent_uncertainty"] - 0.20), 4)
                        agent["cooperativeness"] = round(min(0.98, agent["cooperativeness"] + 0.10), 4)
                    else:
                        # Conflict between stated intention and action raises uncertainty and lowers trust!
                        agent["inferred_intent"] = observed_action
                        agent["intent_uncertainty"] = round(min(0.95, agent["intent_uncertainty"] + 0.30), 4)
                        agent["cooperativeness"] = round(max(0.10, agent["cooperativeness"] - 0.25), 4)
                elif stated:
                    agent["inferred_intent"] = stated
                    agent["intent_uncertainty"] = round(max(0.25, agent["intent_uncertainty"] - 0.10), 4)
                updates.append({
                    "agent": agent["id"],
                    "inferred_intent": agent["inferred_intent"],
                    "uncertainty": agent["intent_uncertainty"],
                })

        if events:
            self.record_activation(0.80)
        return updates

    def query_participant_belief(self, participant_id: str, subject: str, relation: str = "located_in") -> dict:
        """Return what `participant_id` believes `(subject, relation)` is, independent of ground truth."""
        self.perspective_queries += 1
        pid = str(participant_id).strip().lower()
        p = self.participants.get(pid)
        key = f"{str(subject).strip().lower()}|{str(relation).strip().lower()}"
        if p is None or key not in p["beliefs"]:
            return {
                "status": "insufficient_information",
                "participant": pid,
                "belief": None,
                "confidence": 0.0,
                "uncertainty": 0.88,
                "provenance": "inferred",
            }
        self.record_activation(0.85)
        return {
            "status": "resolved",
            "participant": pid,
            "belief": p["beliefs"][key],
            "confidence": 0.90,
            "uncertainty": 0.10,
            "provenance": "inferred",
        }

    def snapshot(self) -> dict:
        return {
            **super().snapshot(),
            "participants_modeled": len(self.participants),
            "perspective_queries": self.perspective_queries,
            "participants": {
                pid: {
                    "present": p["present"],
                    "belief_count": len(p["beliefs"]),
                    "inferred_intent": p["inferred_intent"],
                    "intent_uncertainty": p["intent_uncertainty"],
                    "cooperativeness": p["cooperativeness"],
                }
                for pid, p in self.participants.items()
            },
        }

    def saved_state(self) -> dict:
        return {
            **super().saved_state(),
            "participants": copy.deepcopy(self.participants),
            "perspective_queries": self.perspective_queries,
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        self.participants = copy.deepcopy(state.get("participants", {}))
        self.perspective_queries = int(state.get("perspective_queries", 0))

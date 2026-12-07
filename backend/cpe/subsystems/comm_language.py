"""BrainComm and BrainLanguage subsystems.

Separates external/internal message protocol (BrainComm) and linguistic parsing/realization
plus vocabulary acquisition (BrainLanguage) from underlying cognitive processing.
"""
from __future__ import annotations

from collections import deque
import copy
import re

from backend.cpe.protocol import CognitiveSignalRouter, SignalType
from backend.cpe.subsystems.base import CognitiveSubsystem


class BrainComm(CognitiveSubsystem):
    """Internal/external structured communication codec with feedback correction."""

    subsystem_id = "comm"

    def __init__(self, seed: int = 0, history_limit: int = 64) -> None:
        super().__init__(seed)
        self.history_limit = max(16, int(history_limit))
        self.dialogue_history: deque[dict] = deque(maxlen=self.history_limit)
        self.channel_reliability: dict[str, float] = {"human": 0.85, "system": 0.95, "peer": 0.80}
        self.encoding_verbosity: float = 0.5  # Adjusted via feedback correction
        self.clarification_requests: int = 0
        self.feedback_corrections: int = 0
        self.capabilities_manifest = {
            "envelope_codec": "programmed",
            "context_preservation": "programmed",
            "channel_reliability_calibration": "learned",
            "feedback_verbosity_adaptation": "learned",
        }

    def encode_external(
        self,
        raw_input: str | dict,
        router: CognitiveSignalRouter,
        *,
        tick: int = 0,
        cycle: int = 0,
        context_id: str | None = None,
        sender: str = "human",
    ):
        """Encode an external message/task into a structured CSP OBSERVATION signal."""
        if isinstance(raw_input, str):
            envelope = {
                "kind": "text",
                "text": raw_input.strip(),
                "sender": sender,
                "structured": {},
            }
        elif isinstance(raw_input, dict):
            envelope = {
                "kind": raw_input.get("kind", "structured"),
                "text": str(raw_input.get("text", "")).strip(),
                "sender": str(raw_input.get("sender", sender)),
                "structured": copy.deepcopy(raw_input),
            }
        else:
            raise ValueError("external input must be a string or dictionary")

        ctx = context_id or (raw_input.get("context_id") if isinstance(raw_input, dict) else None) or "ctx-default"
        rel = self.channel_reliability.get(envelope["sender"], 0.75)
        # Preserve prior turn context pointers for multi-turn coherence.
        prior_turns = [
            {"turn": item["turn"], "summary": item["summary"]}
            for item in self.dialogue_history
            if item["context_id"] == ctx
        ][-3:]
        envelope["prior_context"] = prior_turns

        self.dialogue_history.append({
            "turn": len(self.dialogue_history) + 1,
            "direction": "inbound",
            "sender": envelope["sender"],
            "context_id": ctx,
            "summary": (envelope["text"] or str(envelope["structured"]))[:140],
            "tick": tick,
        })
        self.record_activation(0.75)
        return router.create_signal(
            source="comm",
            destination="*",
            classification=SignalType.OBSERVATION,
            payload=envelope,
            activation_strength=0.80,
            confidence=rel,
            priority=0.80,
            context_id=ctx,
            tick=tick,
            cycle=cycle,
            origin="observed",
        )

    def decode_outbound(
        self,
        *,
        text_response: str,
        semantic_content: dict,
        confidence: float,
        uncertainty: float,
        status: str,
        provenance: str,
        context_id: str = "ctx-default",
        tick: int = 0,
    ) -> dict:
        """Package internal cognitive results into a structured outbound message."""
        needs_clarification = status in ("insufficient_information", "contradiction", "clarification_needed")
        if needs_clarification:
            self.clarification_requests += 1
        message = {
            "status": status,
            "response": text_response,
            "semantic": copy.deepcopy(semantic_content),
            "confidence": round(float(confidence), 4),
            "uncertainty": round(float(uncertainty), 4),
            "provenance": provenance,
            "context_id": context_id,
            "verbosity": round(self.encoding_verbosity, 3),
            "needs_clarification": needs_clarification,
        }
        self.dialogue_history.append({
            "turn": len(self.dialogue_history) + 1,
            "direction": "outbound",
            "sender": "brain.link",
            "context_id": context_id,
            "summary": text_response[:140],
            "tick": tick,
        })
        self.record_activation(0.65)
        return message

    def apply_feedback(self, sender: str, understood: bool, clarity_score: float = 0.5) -> dict:
        """Adapt communication encoding verbosity and sender reliability from feedback."""
        self.feedback_corrections += 1
        prev_verb = self.encoding_verbosity
        if not understood or clarity_score < 0.45:
            # Increase explicit structured detail when communication failed.
            self.encoding_verbosity = min(1.0, round(self.encoding_verbosity + 0.15, 4))
        elif clarity_score > 0.8:
            self.encoding_verbosity = max(0.25, round(self.encoding_verbosity - 0.04, 4))

        prev_rel = self.channel_reliability.get(sender, 0.75)
        target = 1.0 if understood else 0.55
        self.channel_reliability[sender] = round(max(0.2, min(0.99, prev_rel + 0.12 * (target - prev_rel))), 4)
        return {
            "verbosity_before": prev_verb,
            "verbosity_after": self.encoding_verbosity,
            "sender_reliability": self.channel_reliability[sender],
        }

    def snapshot(self) -> dict:
        return {
            **super().snapshot(),
            "turns": len(self.dialogue_history),
            "encoding_verbosity": self.encoding_verbosity,
            "clarification_requests": self.clarification_requests,
            "feedback_corrections": self.feedback_corrections,
            "channel_reliability": dict(self.channel_reliability),
        }

    def saved_state(self) -> dict:
        return {
            **super().saved_state(),
            "dialogue_history": list(self.dialogue_history),
            "channel_reliability": dict(self.channel_reliability),
            "encoding_verbosity": self.encoding_verbosity,
            "clarification_requests": self.clarification_requests,
            "feedback_corrections": self.feedback_corrections,
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        self.dialogue_history = deque(state.get("dialogue_history", [])[-self.history_limit :], maxlen=self.history_limit)
        self.channel_reliability = {str(k): float(v) for k, v in state.get("channel_reliability", self.channel_reliability).items()}
        self.encoding_verbosity = float(state.get("encoding_verbosity", 0.5))
        self.clarification_requests = int(state.get("clarification_requests", 0))
        self.feedback_corrections = int(state.get("feedback_corrections", 0))


SEED_LEXICON: dict[str, dict] = {
    "add": {"role": "math_op", "concept": "op:add"},
    "plus": {"role": "math_op", "concept": "op:add"},
    "sum": {"role": "math_op", "concept": "op:add"},
    "subtract": {"role": "math_op", "concept": "op:sub"},
    "minus": {"role": "math_op", "concept": "op:sub"},
    "multiply": {"role": "math_op", "concept": "op:mul"},
    "times": {"role": "math_op", "concept": "op:mul"},
    "divide": {"role": "math_op", "concept": "op:div"},
    "greater": {"role": "relation", "concept": "rel:gt"},
    "larger": {"role": "relation", "concept": "rel:gt"},
    "smaller": {"role": "relation", "concept": "rel:lt"},
    "less": {"role": "relation", "concept": "rel:lt"},
    "causes": {"role": "relation", "concept": "rel:causes"},
    "implies": {"role": "relation", "concept": "rel:implies"},
    "inside": {"role": "relation", "concept": "rel:in"},
    "in": {"role": "relation", "concept": "rel:in"},
    "move": {"role": "action", "concept": "act:move"},
    "inspect": {"role": "action", "concept": "act:inspect"},
    "interact": {"role": "action", "concept": "act:interact"},
}

STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "of", "to", "and", "or", "is", "are", "was", "were", "be",
    "what", "which", "who", "where", "when", "why", "how", "does", "do", "did",
    "if", "then", "all", "every", "that", "this", "it", "at", "by", "with", "from",
})


class BrainLanguage(CognitiveSubsystem):
    """Grounded semantic parser, dynamic vocabulary learner, and state-to-text realizer."""

    subsystem_id = "language"

    def __init__(self, seed: int = 0, max_learned_words: int = 512) -> None:
        super().__init__(seed)
        self.max_learned_words = max(32, int(max_learned_words))
        self.seed_lexicon = copy.deepcopy(SEED_LEXICON)
        # Learned vocabulary stored strictly separately from bootstrap seed_lexicon.
        self.learned_lexicon: dict[str, dict] = {}
        self.word_cooccurrences: dict[str, dict[str, int]] = {}
        self.capabilities_manifest = {
            "semantic_frame_parser": "programmed",
            "meaning_to_text_realizer": "programmed",
            "vocabulary_acquisition": "learned",
            "contextual_polysemy_grounding": "learned",
        }

    def acquire_word(
        self,
        word: str,
        *,
        concept: str,
        role: str = "concept",
        relations: list[tuple[str, str]] | None = None,
        context: str = "default",
        confidence: float = 0.85,
    ) -> dict:
        w = word.strip().lower()
        if not w:
            raise ValueError("word must be nonempty")
        entry = self.learned_lexicon.get(w, {
            "word": w,
            "senses": [],
            "relations": [],
            "exposures": 0,
            "origin": "learned",
        })
        entry["exposures"] += 1
        # Support contextual disambiguation via context-tagged senses.
        matched = next((s for s in entry["senses"] if s["concept"] == concept and s["context"] == context), None)
        if matched is not None:
            matched["confidence"] = round(min(0.99, matched["confidence"] + 0.08), 4)
            matched["count"] += 1
        else:
            entry["senses"].append({
                "concept": concept,
                "role": role,
                "context": context,
                "confidence": round(float(confidence), 4),
                "count": 1,
            })
        for rel, target in (relations or []):
            pair = [str(rel), str(target).lower()]
            if pair not in entry["relations"]:
                entry["relations"].append(pair)
        self.learned_lexicon[w] = entry
        if len(self.learned_lexicon) > self.max_learned_words:
            oldest = min(self.learned_lexicon, key=lambda k: self.learned_lexicon[k]["exposures"])
            if oldest != w:
                self.learned_lexicon.pop(oldest, None)
        return copy.deepcopy(entry)

    def lookup_word(self, word: str, context: str = "default") -> dict | None:
        w = word.strip().lower()
        if w in self.learned_lexicon:
            senses = self.learned_lexicon[w]["senses"]
            # Prefer matching context sense, otherwise highest confidence sense.
            ctx_matches = [s for s in senses if s["context"] in (context, "default")]
            chosen = max(ctx_matches or senses, key=lambda s: (s["context"] == context, s["confidence"], s["count"]))
            return {
                "word": w,
                "concept": chosen["concept"],
                "role": chosen["role"],
                "relations": list(self.learned_lexicon[w]["relations"]),
                "origin": "learned",
            }
        if w in self.seed_lexicon:
            return {"word": w, **self.seed_lexicon[w], "relations": [], "origin": "programmed"}
        return None

    def interpret(self, envelope: dict, context_id: str = "default") -> dict:
        """Convert external envelope into a language-independent semantic representation."""
        structured = copy.deepcopy(envelope.get("structured") or {})
        text = str(envelope.get("text") or structured.get("prompt") or structured.get("query") or "").strip()

        frame: dict = {
            "task_type": structured.get("task_type") or "general",
            "intent": structured.get("intent") or "process",
            "concepts": list(structured.get("concepts") or []),
            "facts": copy.deepcopy(structured.get("facts") or []),
            "rules": copy.deepcopy(structured.get("rules") or []),
            "query": copy.deepcopy(structured.get("query")),
            "math_expression": structured.get("expression"),
            "constraints": copy.deepcopy(structured.get("constraints") or []),
            "examples": copy.deepcopy(structured.get("examples") or []),
            "goal": copy.deepcopy(structured.get("goal")),
            "social_events": copy.deepcopy(structured.get("social_events") or []),
            "learned_words": [],
            "unknown_words": [],
            "raw_text": text,
        }

        if text:
            self._parse_text_into_frame(text, frame, context_id)

        # Ground any referenced tokens through learned_lexicon + seed_lexicon.
        expanded_facts = []
        for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]*", text.lower()):
            if token in STOPWORDS:
                continue
            entry = self.lookup_word(token, context=context_id)
            if entry is not None:
                if entry["concept"] not in frame["concepts"]:
                    frame["concepts"].append(entry["concept"])
                for rel, tgt in entry.get("relations", []):
                    expanded_facts.append({"subject": token, "relation": rel, "object": tgt, "origin": "learned"})
            else:
                if token not in frame["concepts"]:
                    frame["concepts"].append(token)
                if len(token) > 2 and token not in frame["unknown_words"]:
                    frame["unknown_words"].append(token)

        for fact in expanded_facts:
            if fact not in frame["facts"]:
                frame["facts"].append(fact)

        # Record co-occurring concepts for associative lexical learning.
        unique_concepts = sorted(set(frame["concepts"][:16]))
        for i, c1 in enumerate(unique_concepts):
            bucket = self.word_cooccurrences.setdefault(c1, {})
            for c2 in unique_concepts[i + 1 :]:
                bucket[c2] = bucket.get(c2, 0) + 1
                rev = self.word_cooccurrences.setdefault(c2, {})
                rev[c1] = rev.get(c1, 0) + 1

        self.record_activation(0.75 if text or structured else 0.25)
        return frame

    def _parse_text_into_frame(self, text: str, frame: dict, context_id: str) -> None:
        clauses = [c.strip() for c in re.split(r"[.;\n]+", text) if c.strip()]
        for clause in clauses:
            low = clause.lower().strip()

            # 1. Explicit vocabulary definition: "Define <word> as <category/property>" or "A <word> means <concept>"
            m_def = re.match(r"^(?:define|learn word)\s+([a-z0-9_-]+)\s+as\s+([a-z0-9_\s-]+)$", low)
            if m_def:
                word, meaning = m_def.group(1), m_def.group(2).strip()
                parts = meaning.split()
                head = parts[-1]
                rels = [("is_a", head)] + [("has_property", p) for p in parts[:-1]]
                learned = self.acquire_word(word, concept=f"concept:{word}", relations=rels, context=context_id)
                frame["learned_words"].append(learned["word"])
                frame["intent"] = "vocabulary_learning"
                for r_name, r_obj in rels:
                    frame["facts"].append({"subject": word, "relation": r_name, "object": r_obj, "origin": "learned"})
                continue

            # 2. Universal rule: "All X are Y" or "If X is P then X is Q"
            m_all = re.match(r"^(?:all|every)\s+([a-z0-9_-]+?)s?\s+are\s+([a-z0-9_-]+?)s?$", low)
            if m_all:
                ant, cons = m_all.group(1), m_all.group(2)
                frame["rules"].append({"antecedent": ("is_a", ant), "consequent": ("is_a", cons)})
                continue

            # 3. Transitive / comparative facts: "X is greater than Y" / "X > Y"
            m_cmp = re.match(r"^([a-z0-9_-]+)\s+(?:is\s+)?(greater than|larger than|bigger than|smaller than|less than|>|<)\s+([a-z0-9_-]+)$", low)
            if m_cmp:
                subj, op, obj = m_cmp.group(1), m_cmp.group(2), m_cmp.group(3)
                rel = "gt" if op in ("greater than", "larger than", "bigger than", ">") else "lt"
                frame["facts"].append({"subject": subj, "relation": rel, "object": obj})
                continue

            # 4. Causal statement: "X causes Y"
            m_cause = re.match(r"^([a-z0-9_-]+)\s+causes\s+([a-z0-9_-]+)$", low)
            if m_cause:
                frame["facts"].append({"subject": m_cause.group(1), "relation": "causes", "object": m_cause.group(2)})
                continue

            # 5. Social observation / false-belief narratives:
            # "Alice sees ball in basket" / "Alice leaves" / "Bob moves ball to box"
            m_see = re.match(r"^([a-z0-9_-]+)\s+(?:sees|observes|puts)\s+([a-z0-9_-]+)\s+in\s+([a-z0-9_-]+)$", low)
            if m_see:
                frame["social_events"].append({
                    "type": "observe_location",
                    "agent": m_see.group(1),
                    "object": m_see.group(2),
                    "location": m_see.group(3),
                })
                frame["facts"].append({"subject": m_see.group(2), "relation": "located_in", "object": m_see.group(3)})
                continue
            m_leave = re.match(r"^([a-z0-9_-]+)\s+(?:leaves|exits)$", low)
            if m_leave:
                frame["social_events"].append({"type": "leave", "agent": m_leave.group(1)})
                continue
            m_move_obj = re.match(r"^([a-z0-9_-]+)\s+moves\s+([a-z0-9_-]+)\s+to\s+([a-z0-9_-]+)$", low)
            if m_move_obj:
                frame["social_events"].append({
                    "type": "move_object",
                    "actor": m_move_obj.group(1),
                    "object": m_move_obj.group(2),
                    "location": m_move_obj.group(3),
                })
                frame["facts"].append({"subject": m_move_obj.group(2), "relation": "located_in", "object": m_move_obj.group(3)})
                continue

            # 6. Questions:
            if low.endswith("?") or low.startswith(("is ", "where ", "what ", "does ", "calculate ", "compute ")):
                q_clean = low.rstrip("?").strip()
                m_where_bel = re.match(r"^where\s+does\s+([a-z0-9_-]+)\s+(?:think|believe)\s+([a-z0-9_-]+)\s+is$", q_clean)
                if m_where_bel:
                    frame["task_type"] = "social"
                    frame["intent"] = "query"
                    frame["query"] = {
                        "type": "participant_belief",
                        "agent": m_where_bel.group(1),
                        "subject": m_where_bel.group(2),
                        "relation": "located_in",
                    }
                    continue
                m_is_q = re.match(r"^is\s+([a-z0-9_-]+)\s+(?:a\s+|an\s+)?(greater than|smaller than|[a-z0-9_-]+?)(?:\s+([a-z0-9_-]+))?$", q_clean)
                if m_is_q:
                    subj, pred, obj = m_is_q.group(1), m_is_q.group(2), m_is_q.group(3)
                    frame["task_type"] = "reasoning"
                    frame["intent"] = "query"
                    if pred in ("greater than", "smaller than") and obj:
                        frame["query"] = {"subject": subj, "relation": "gt" if pred == "greater than" else "lt", "object": obj}
                    else:
                        frame["query"] = {"subject": subj, "relation": "is_a", "object": pred}
                    continue
                m_math = re.match(r"^(?:what\s+is|calculate|compute)\s+([0-9+\-*/().%\s]+)$", q_clean)
                if m_math:
                    frame["task_type"] = "logic"
                    frame["intent"] = "math"
                    frame["math_expression"] = m_math.group(1).strip()
                    continue

            # 7. Simple copula fact: "Socrates is a human" / "blicket is conductive"
            m_isa = re.match(r"^(?:a\s+|an\s+)?([a-z0-9_-]+)\s+is\s+(?:a\s+|an\s+)?([a-z0-9_-]+)$", low)
            if m_isa:
                subj, obj = m_isa.group(1), m_isa.group(2)
                frame["facts"].append({"subject": subj, "relation": "is_a", "object": obj})

    def realize_response(
        self,
        *,
        status: str,
        answer: object,
        strategy: str,
        provenance: str,
        confidence: float,
        simulated: bool = False,
        missing_info: str | None = None,
        verbosity: float = 0.5,
    ) -> str:
        """Generate natural-language expression strictly from structured cognitive results."""
        prefix = "[Simulated] " if simulated or provenance == "simulated" else ""
        if status == "insufficient_information":
            detail = f": {missing_info}" if missing_info else ""
            return f"{prefix}Insufficient information to determine a verified answer{detail}."
        if status == "contradiction":
            return f"{prefix}Contradiction detected in premises or beliefs ({missing_info or 'conflicting evidence'})."
        if answer is None:
            return f"{prefix}No verified solution found within computational budget (status={status})."
        base = f"{prefix}{answer}"
        if verbosity >= 0.65:
            return f"{base} (strategy={strategy}, provenance={provenance}, confidence={confidence:.2f})"
        return base

    def snapshot(self) -> dict:
        return {
            **super().snapshot(),
            "seed_vocabulary_size": len(self.seed_lexicon),
            "learned_vocabulary_size": len(self.learned_lexicon),
            "learned_words": list(self.learned_lexicon.keys())[-20:],
        }

    def saved_state(self) -> dict:
        return {
            **super().saved_state(),
            "learned_lexicon": copy.deepcopy(self.learned_lexicon),
            "word_cooccurrences": copy.deepcopy(self.word_cooccurrences),
        }

    def restore_state(self, state: dict) -> None:
        super().restore_state(state)
        self.learned_lexicon = copy.deepcopy(state.get("learned_lexicon", {}))
        self.word_cooccurrences = copy.deepcopy(state.get("word_cooccurrences", {}))

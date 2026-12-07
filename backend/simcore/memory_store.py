"""Room Memory Store, Evidence-Gated Lesson Promotion, Quarantine, and Coordinator.

Stores task attempts as `TaskObservation`s, unproven discoveries as `CandidateMemory`,
and promotes to `VerifiedLesson` ONLY with an authentic `AuthoritativeVerdict` tied to
`task_family`, `runtime`, `candidate_digest`, and `evaluator_version`.

Compact concepts and operator strategies are stored strictly separately from raw
executable source. Invalid or disputed lessons are quarantined.
`SharedKnowledgeCoordinator` issues immutable versioned read-only snapshots to rooms
and validates cross-room / cross-language promotions independently before publishing.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import secrets
import threading
from typing import Callable

from backend.cpe.execution_grading import AuthoritativeVerdict, EvaluationState
from backend.guardian.audit import atomic_write_json, utc_iso


FORBIDDEN_CODE_MARKERS: tuple[str, ...] = (
    "def ",
    "pub fn ",
    "function ",
    "module.exports",
    "import ",
    "return round(",
)


def _assert_compact_non_source(strategy_operator: str, concept_summary: str) -> None:
    """Ensure compact memories store abstract operator IDs and concepts, never raw source."""
    if "\n" in strategy_operator or len(strategy_operator) > 80:
        raise ValueError("strategy_operator must be a compact identifier, not raw source code")
    for marker in FORBIDDEN_CODE_MARKERS:
        if marker in strategy_operator or marker in concept_summary:
            raise ValueError(f"raw executable source marker {marker!r} forbidden in compact lesson memory")


@dataclass
class TaskObservation:
    observation_id: str
    run_id: str
    lesson_id: str
    task_family: str
    language: str
    runtime_version: str
    attempt_id: str
    strategy_operator: str
    author_provenance: str
    candidate_digest: str
    execution_state: str
    evaluation_state: str
    verified: bool
    verdict_id: str | None
    diagnostics_summary: list[str]
    virtual_time_s: float
    wall_ms: float
    recorded_at_utc: str = field(default_factory=utc_iso)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CandidateMemory:
    memory_id: str
    concept_id: str
    strategy_operator: str
    task_family: str
    language: str
    runtime_version: str
    precondition_cues: list[str]
    concept_summary: str
    candidate_digest: str
    status: str = "candidate"  # "candidate" | "promoted" | "quarantined"
    uncertainty: float = 0.55
    provenance: str = "observed_unproven"
    created_at_utc: str = field(default_factory=utc_iso)
    quarantine_reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VerifiedLesson:
    lesson_memory_id: str
    concept_id: str
    strategy_operator: str
    task_family: str
    applicability_cues: list[str]
    concept_summary: str
    origin_language: str
    verified_languages: list[str]
    verified_runtimes: dict[str, str]
    uncertainty: float
    provenance: str  # "learned" | "acquired_skill"
    supporting_verdicts: list[dict]  # [{"verdict_id", "lesson_id", "language", "candidate_digest", "evaluator_version"}]
    failed_contexts: list[dict] = field(default_factory=list)
    status: str = "verified"  # "verified" | "quarantined"
    quarantine_reason: str | None = None
    updated_at_utc: str = field(default_factory=utc_iso)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SharedKnowledgeSnapshot:
    """Immutable, versioned read-only snapshot of coordinator-verified compact lessons."""

    version: int
    created_at_utc: str
    lessons: tuple[dict, ...] = ()

    def applicable_lessons(self, *, task_family: str, language: str, cues: list[str] | tuple[str, ...] = ()) -> list[dict]:
        lang = language.lower()
        cue_set = {str(c).lower() for c in cues}
        matched: list[dict] = []
        for item in self.lessons:
            if item.get("status") != "verified":
                continue
            if item.get("task_family") != task_family:
                continue
            # Cross-language transfer requires explicit verification in the receiving language
            # before being counted as verified for that language!
            in_lang = lang in [x.lower() for x in item.get("verified_languages", [])]
            failed_cues = {fc.get("cue") for fc in item.get("failed_contexts", []) if fc.get("cue")}
            if cue_set & failed_cues:
                continue
            app_cues = {str(c).lower() for c in item.get("applicability_cues", [])}
            overlap = len(cue_set & app_cues) / max(1, len(app_cues)) if app_cues else 0.5
            score = round((0.75 if in_lang else 0.45) + 0.25 * overlap - 0.20 * float(item.get("uncertainty", 0.2)), 4)
            matched.append({
                **copy.deepcopy(item),
                "verified_in_target_language": in_lang,
                "match_score": score,
            })
        matched.sort(key=lambda m: (m["verified_in_target_language"], m["match_score"]), reverse=True)
        return matched

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "created_at_utc": self.created_at_utc,
            "lesson_count": len(self.lessons),
            "lessons": copy.deepcopy(list(self.lessons)),
        }


class RoomMemoryStore:
    """Per-room observation, candidate-memory, verified-lesson, and quarantine store."""

    def __init__(self, *, learning_enabled: bool = True) -> None:
        self.learning_enabled = bool(learning_enabled)
        self.observations: list[TaskObservation] = []
        self.candidate_memories: dict[str, CandidateMemory] = {}
        self.verified_lessons: dict[str, VerifiedLesson] = {}
        self.quarantined_memories: dict[str, dict] = {}
        self.learned_api_facts: dict[str, dict] = {}
        self._seq = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq}-{secrets.token_hex(3)}"

    def record_observation(
        self,
        *,
        run_id: str,
        lesson_id: str,
        task_family: str,
        language: str,
        runtime_version: str,
        attempt_id: str,
        strategy_operator: str,
        author_provenance: str,
        candidate_digest: str,
        execution_state: str,
        evaluation_state: str,
        verified: bool,
        verdict_id: str | None,
        diagnostics: list[str],
        virtual_time_s: float,
        wall_ms: float,
        cues: list[str] | tuple[str, ...] = (),
    ) -> TaskObservation:
        obs = TaskObservation(
            observation_id=self._next_id("obs"),
            run_id=str(run_id),
            lesson_id=str(lesson_id),
            task_family=str(task_family),
            language=str(language).lower(),
            runtime_version=str(runtime_version),
            attempt_id=str(attempt_id),
            strategy_operator=str(strategy_operator),
            author_provenance=str(author_provenance),
            candidate_digest=str(candidate_digest),
            execution_state=str(execution_state),
            evaluation_state=str(evaluation_state),
            verified=bool(verified),
            verdict_id=verdict_id,
            diagnostics_summary=[str(d)[:200] for d in diagnostics[:6]],
            virtual_time_s=round(float(virtual_time_s), 3),
            wall_ms=round(float(wall_ms), 3),
        )
        self.observations.append(obs)

        # Track where strategies failed on existing lessons!
        if evaluation_state == EvaluationState.FAILED.value or (execution_state == "finished" and diagnostics and not verified):
            concept_key = f"{task_family}::{strategy_operator}"
            if concept_key in self.verified_lessons:
                les = self.verified_lessons[concept_key]
                les.failed_contexts.append({
                    "lesson_id": lesson_id,
                    "language": language,
                    "cues": list(cues),
                    "diagnostic": diagnostics[0][:160] if diagnostics else "failed",
                })
                les.uncertainty = round(min(0.95, les.uncertainty + 0.25), 4)
                # Quarantine disputed lesson if it failed repeatedly on its own claimed task family & language!
                same_lang_fails = [f for f in les.failed_contexts if f.get("language") == language]
                if len(same_lang_fails) >= 2:
                    self.quarantine_lesson(concept_key, reason="repeated_authoritative_failures_in_claimed_scope")
        return obs

    def store_candidate_memory(
        self,
        *,
        task_family: str,
        strategy_operator: str,
        language: str,
        runtime_version: str,
        precondition_cues: list[str],
        concept_summary: str,
        candidate_digest: str,
    ) -> CandidateMemory | None:
        """Record an unproven discovery (e.g., passed public practice tests) as a candidate memory."""
        if not self.learning_enabled:
            return None
        _assert_compact_non_source(strategy_operator, concept_summary)
        concept_id = f"{task_family}::{strategy_operator}"
        mem = CandidateMemory(
            memory_id=self._next_id("cmem"),
            concept_id=concept_id,
            strategy_operator=strategy_operator,
            task_family=task_family,
            language=language.lower(),
            runtime_version=runtime_version,
            precondition_cues=list(precondition_cues)[:12],
            concept_summary=concept_summary[:240],
            candidate_digest=candidate_digest,
        )
        self.candidate_memories[concept_id] = mem
        return mem

    def promote_with_independent_verdict(
        self,
        *,
        verdict: AuthoritativeVerdict,
        lesson_id: str,
        task_family: str,
        strategy_operator: str,
        language: str,
        runtime_version: str,
        applicability_cues: list[str],
        concept_summary: str,
        failed_attempts_in_run: list[dict] | None = None,
    ) -> VerifiedLesson | None:
        """Promote a candidate memory to a VerifiedLesson ONLY with an authentic passing verdict."""
        if not self.learning_enabled:
            return None
        _assert_compact_non_source(strategy_operator, concept_summary)

        # Reject missing provenance, unauthentic verdict, non-passing state, or missing digest/runtime
        if (
            not isinstance(verdict, AuthoritativeVerdict)
            or not verdict.verified
            or not verdict.candidate_digest
            or not verdict.evaluator_version
            or not runtime_version
            or not task_family
        ):
            self.quarantined_memories[self._next_id("qmem")] = {
                "concept_id": f"{task_family}::{strategy_operator}",
                "reason": "missing_or_unverified_independent_evidence",
                "verdict_id": getattr(verdict, "verdict_id", None),
                "quarantined_at_utc": utc_iso(),
            }
            return None

        concept_id = f"{task_family}::{strategy_operator}"
        if concept_id in self.candidate_memories:
            self.candidate_memories[concept_id].status = "promoted"

        ev_entry = {
            "verdict_id": verdict.verdict_id,
            "attempt_id": verdict.attempt_id,
            "lesson_id": lesson_id,
            "language": language.lower(),
            "runtime_version": runtime_version,
            "candidate_digest": verdict.candidate_digest,
            "evaluator_id": verdict.evaluator_id,
            "evaluator_version": verdict.evaluator_version,
            "passed_cases": verdict.passed_cases,
            "total_cases": verdict.total_cases,
        }

        existing = self.verified_lessons.get(concept_id)
        if existing is not None and existing.status == "verified":
            if not any(v["verdict_id"] == verdict.verdict_id for v in existing.supporting_verdicts):
                existing.supporting_verdicts.append(ev_entry)
            if language.lower() not in existing.verified_languages:
                existing.verified_languages.append(language.lower())
            existing.verified_runtimes[language.lower()] = runtime_version
            existing.uncertainty = round(max(0.05, existing.uncertainty * 0.75), 4)
            existing.updated_at_utc = utc_iso()
            return copy.deepcopy(existing)

        lesson_rec = VerifiedLesson(
            lesson_memory_id=self._next_id("vles"),
            concept_id=concept_id,
            strategy_operator=strategy_operator,
            task_family=task_family,
            applicability_cues=sorted({str(c).lower() for c in applicability_cues})[:16],
            concept_summary=concept_summary[:240],
            origin_language=language.lower(),
            verified_languages=[language.lower()],
            verified_runtimes={language.lower(): runtime_version},
            uncertainty=0.18,
            provenance="learned",
            supporting_verdicts=[ev_entry],
            failed_contexts=copy.deepcopy(failed_attempts_in_run or [])[:8],
        )
        self.verified_lessons[concept_id] = lesson_rec
        return copy.deepcopy(lesson_rec)

    def quarantine_lesson(self, concept_id: str, *, reason: str) -> dict | None:
        if concept_id in self.verified_lessons:
            les = self.verified_lessons.pop(concept_id)
            les.status = "quarantined"
            les.quarantine_reason = str(reason)
            q_rec = les.to_dict()
            self.quarantined_memories[concept_id] = q_rec
            return q_rec
        if concept_id in self.candidate_memories:
            cm = self.candidate_memories.pop(concept_id)
            cm.status = "quarantined"
            cm.quarantine_reason = str(reason)
            q_rec = cm.to_dict()
            self.quarantined_memories[concept_id] = q_rec
            return q_rec
        return None

    def retrieve_verified_strategies(
        self,
        *,
        task_family: str,
        language: str,
        cues: list[str] | tuple[str, ...] = (),
        shared_snapshot: SharedKnowledgeSnapshot | None = None,
    ) -> list[dict]:
        """Retrieve applicable verified compact strategies from local memory + read-only shared snapshot."""
        if not self.learning_enabled:
            return []
        results: dict[str, dict] = {}
        lang = language.lower()
        for cid, les in self.verified_lessons.items():
            if les.status != "verified" or les.task_family != task_family:
                continue
            in_lang = lang in les.verified_languages
            results[cid] = {
                **les.to_dict(),
                "source": "room_verified_memory",
                "verified_in_target_language": in_lang,
                "match_score": round((0.85 if in_lang else 0.50) - 0.2 * les.uncertainty, 4),
            }
        if shared_snapshot is not None:
            for sh in shared_snapshot.applicable_lessons(task_family=task_family, language=lang, cues=cues):
                cid = sh["concept_id"]
                if cid not in results or sh["match_score"] > results[cid]["match_score"]:
                    results[cid] = {**sh, "source": f"shared_knowledge_v{shared_snapshot.version}"}
        return sorted(results.values(), key=lambda r: (r["verified_in_target_language"], r["match_score"]), reverse=True)

    def record_api_fact(self, capability: str, fact: dict) -> dict | None:
        """Record a compact API capability fact discovered from verified documentation snapshots."""
        if not self.learning_enabled:
            return None
        cap = str(capability).strip()
        if not cap or len(cap) > 64:
            raise ValueError(f"invalid capability id: {capability!r}")
        entry = {
            "capability": cap,
            "module": str(fact.get("module", ""))[:80],
            "symbols": [str(s)[:64] for s in fact.get("symbols", [])[:12]],
            "source_url": str(fact.get("source_url", ""))[:180],
            "snapshot_id": str(fact.get("snapshot_id", ""))[:96],
            "sha256": str(fact.get("sha256", ""))[:64],
            "verified_by_eval": bool(fact.get("verified_by_eval", False)),
            "learned_at_utc": utc_iso(),
        }
        self.learned_api_facts[cap] = entry
        return copy.deepcopy(entry)

    def mark_api_facts_verified(self, capabilities: list[str] | set[str]) -> None:
        if not self.learning_enabled:
            return
        for cap in capabilities:
            if cap in self.learned_api_facts:
                self.learned_api_facts[cap]["verified_by_eval"] = True

    def get_learned_capabilities(self, *, verified_only: bool = False) -> set[str]:
        if not self.learning_enabled:
            return set()
        return {
            cap
            for cap, meta in self.learned_api_facts.items()
            if not verified_only or meta.get("verified_by_eval")
        }

    def reset_transient_for_room_reset(self, *, keep_verified: bool = True) -> dict:
        """Room Reset operation: clears transient candidate memories while preserving or clearing verified lessons."""
        dropped_candidates = len(self.candidate_memories)
        self.candidate_memories.clear()
        if not keep_verified:
            self.verified_lessons.clear()
            self.learned_api_facts.clear()
        else:
            # Retain only API facts that were part of an independently verified run!
            self.learned_api_facts = {
                k: v for k, v in self.learned_api_facts.items() if v.get("verified_by_eval")
            }
        return {
            "operation": "room_reset",
            "dropped_candidate_memories": dropped_candidates,
            "retained_verified_lessons": len(self.verified_lessons),
            "retained_api_facts": len(self.learned_api_facts),
            "observations_logged": len(self.observations),
        }

    def snapshot(self) -> dict:
        return {
            "learning_enabled": self.learning_enabled,
            "observations_count": len(self.observations),
            "candidate_memories_count": len(self.candidate_memories),
            "verified_lessons_count": len(self.verified_lessons),
            "quarantined_count": len(self.quarantined_memories),
            "learned_api_facts_count": len(self.learned_api_facts),
            "learned_api_facts": copy.deepcopy(self.learned_api_facts),
            "candidate_memories": [m.to_dict() for m in list(self.candidate_memories.values())[-8:]],
            "verified_lessons": [v.to_dict() for v in self.verified_lessons.values()],
            "quarantined": list(self.quarantined_memories.values())[-8:],
            "recent_observations": [o.to_dict() for o in self.observations[-10:]],
        }

    def saved_state(self) -> dict:
        return {
            "learning_enabled": self.learning_enabled,
            "seq": self._seq,
            "observations": [o.to_dict() for o in self.observations[-256:]],
            "candidate_memories": {k: v.to_dict() for k, v in self.candidate_memories.items()},
            "verified_lessons": {k: v.to_dict() for k, v in self.verified_lessons.items()},
            "quarantined_memories": copy.deepcopy(self.quarantined_memories),
            "learned_api_facts": copy.deepcopy(self.learned_api_facts),
        }

    def restore_state(self, state: dict) -> None:
        self.learning_enabled = bool(state.get("learning_enabled", self.learning_enabled))
        self._seq = int(state.get("seq", 0))
        self.observations = [TaskObservation(**o) for o in state.get("observations", [])]
        self.candidate_memories = {k: CandidateMemory(**v) for k, v in state.get("candidate_memories", {}).items()}
        self.verified_lessons = {}
        self.quarantined_memories = copy.deepcopy(state.get("quarantined_memories", {}))
        self.learned_api_facts = copy.deepcopy(state.get("learned_api_facts", {}))
        for k, v in state.get("verified_lessons", {}).items():
            # Treat legacy/incomplete records missing supporting verdicts or provenance as quarantined/ungraded!
            if not v.get("supporting_verdicts") or not v.get("provenance"):
                self.quarantined_memories[k] = {**v, "status": "quarantined", "quarantine_reason": "missing_legacy_provenance"}
            else:
                self.verified_lessons[k] = VerifiedLesson(**v)


class SharedKnowledgeCoordinator:
    """Coordinator managing versioned read-only shared knowledge and independent promotion."""

    def __init__(self, storage_path: Path | None = None) -> None:
        self.storage_path = Path(storage_path).resolve() if storage_path else None
        self._lock = threading.RLock()
        self.version: int = 0
        self._lessons: dict[str, dict] = {}
        self.pending_proposals: list[dict] = []
        self.promotion_log: list[dict] = []
        self.rejected_proposals: list[dict] = []
        self.cross_language_transfers_verified: list[dict] = []
        if self.storage_path and self.storage_path.exists():
            self._load()

    def _save(self) -> None:
        if self.storage_path is None:
            return
        atomic_write_json(
            self.storage_path,
            {
                "version": self.version,
                "lessons": self._lessons,
                "promotion_log": self.promotion_log[-100:],
                "rejected_proposals": self.rejected_proposals[-100:],
                "cross_language_transfers_verified": self.cross_language_transfers_verified[-100:],
            },
        )

    def _load(self) -> None:
        data = json.loads(self.storage_path.read_text(encoding="utf-8"))
        self.version = int(data.get("version", 0))
        self._lessons = copy.deepcopy(data.get("lessons", {}))
        self.promotion_log = list(data.get("promotion_log", []))
        self.rejected_proposals = list(data.get("rejected_proposals", []))
        self.cross_language_transfers_verified = list(data.get("cross_language_transfers_verified", []))

    def read_snapshot(self) -> SharedKnowledgeSnapshot:
        """Return an immutable versioned read-only snapshot for a room."""
        with self._lock:
            return SharedKnowledgeSnapshot(
                version=self.version,
                created_at_utc=utc_iso(),
                lessons=tuple(copy.deepcopy(v) for v in self._lessons.values() if v.get("status") == "verified"),
            )

    def submit_promotion_proposal(
        self,
        *,
        source_room_id: str,
        lesson_data: dict,
        independent_validator: Callable[[dict], tuple[bool, str]] | None = None,
    ) -> dict:
        """Validate, deduplicate, and transactionally promote a locally verified compact discovery.

        Never accepts raw executable source or merges guest databases.
        """
        with self._lock:
            return self._submit_promotion_proposal_locked(
                source_room_id=source_room_id,
                lesson_data=lesson_data,
                independent_validator=independent_validator,
            )

    def _submit_promotion_proposal_locked(
        self,
        *,
        source_room_id: str,
        lesson_data: dict,
        independent_validator: Callable[[dict], tuple[bool, str]] | None = None,
    ) -> dict:
        proposal_id = f"prop-{len(self.promotion_log) + len(self.rejected_proposals) + 1}"
        try:
            strategy_op = str(lesson_data.get("strategy_operator", ""))
            summary = str(lesson_data.get("concept_summary", ""))
            _assert_compact_non_source(strategy_op, summary)
            if "raw_source" in lesson_data or "files" in lesson_data or "executable" in lesson_data:
                raise ValueError("raw source or executable artifacts are forbidden in coordinator proposals")
            verdicts = lesson_data.get("supporting_verdicts") or []
            if not verdicts or not all(v.get("verdict_id") and v.get("candidate_digest") and v.get("evaluator_version") for v in verdicts):
                raise ValueError("missing authoritative verdict provenance")
        except Exception as exc:
            rej = {
                "proposal_id": proposal_id,
                "source_room_id": source_room_id,
                "status": "rejected",
                "reason": str(exc),
                "timestamp_utc": utc_iso(),
            }
            self.rejected_proposals.append(rej)
            self._save()
            return rej

        if independent_validator is not None:
            ok_val, val_detail = independent_validator(lesson_data)
            if not ok_val:
                rej = {
                    "proposal_id": proposal_id,
                    "source_room_id": source_room_id,
                    "concept_id": lesson_data.get("concept_id"),
                    "status": "rejected",
                    "reason": f"coordinator_validation_failed:{val_detail}",
                    "timestamp_utc": utc_iso(),
                }
                self.rejected_proposals.append(rej)
                self._save()
                return rej

        cid = str(lesson_data["concept_id"])
        new_langs = [str(x).lower() for x in lesson_data.get("verified_languages", [])]

        if cid in self._lessons and self._lessons[cid].get("status") == "verified":
            existing = self._lessons[cid]
            existing_verdict_ids = {v["verdict_id"] for v in existing["supporting_verdicts"]}
            added_lang = False
            for lang in new_langs:
                if lang not in existing["verified_languages"]:
                    existing["verified_languages"].append(lang)
                    added_lang = True
                    self.cross_language_transfers_verified.append({
                        "concept_id": cid,
                        "origin_language": existing["origin_language"],
                        "target_language": lang,
                        "verified_by_room": source_room_id,
                        "timestamp_utc": utc_iso(),
                    })
            added_verdict = False
            for v in verdicts:
                if v["verdict_id"] not in existing_verdict_ids:
                    existing["supporting_verdicts"].append(copy.deepcopy(v))
                    added_verdict = True
            if not added_lang and not added_verdict:
                return {
                    "proposal_id": proposal_id,
                    "source_room_id": source_room_id,
                    "concept_id": cid,
                    "status": "deduplicated_noop",
                    "shared_version": self.version,
                }
            self.version += 1
            existing["updated_at_utc"] = utc_iso()
        else:
            self.version += 1
            self._lessons[cid] = {
                "concept_id": cid,
                "strategy_operator": strategy_op,
                "task_family": str(lesson_data["task_family"]),
                "applicability_cues": list(lesson_data.get("applicability_cues", []))[:16],
                "concept_summary": summary[:240],
                "origin_language": str(lesson_data.get("origin_language", new_langs[0] if new_langs else "python")).lower(),
                "verified_languages": list(new_langs),
                "verified_runtimes": dict(lesson_data.get("verified_runtimes", {})),
                "uncertainty": float(lesson_data.get("uncertainty", 0.18)),
                "provenance": "coordinator_verified",
                "supporting_verdicts": copy.deepcopy(verdicts),
                "failed_contexts": copy.deepcopy(lesson_data.get("failed_contexts", [])),
                "status": "verified",
                "updated_at_utc": utc_iso(),
            }

        prom = {
            "proposal_id": proposal_id,
            "source_room_id": source_room_id,
            "concept_id": cid,
            "status": "promoted",
            "shared_version": self.version,
            "verified_languages": list(self._lessons[cid]["verified_languages"]),
            "timestamp_utc": utc_iso(),
        }
        self.promotion_log.append(prom)
        self._save()
        return prom

    def operator_maintain(self, *, action: str, concept_id: str, reason: str = "operator_maintenance") -> dict:
        """Distinct operator-approved knowledge maintenance (`quarantine`, `approve`, `prune`)."""
        with self._lock:
            if concept_id not in self._lessons:
                raise KeyError(f"concept_id not found in coordinator: {concept_id!r}")
            if action == "quarantine":
                self._lessons[concept_id]["status"] = "quarantined"
                self._lessons[concept_id]["quarantine_reason"] = str(reason)
                self.version += 1
            elif action == "approve":
                self._lessons[concept_id]["status"] = "verified"
                self._lessons[concept_id]["quarantine_reason"] = None
                self.version += 1
            elif action == "prune":
                self._lessons.pop(concept_id, None)
                self.version += 1
            else:
                raise ValueError(f"unsupported knowledge maintenance action: {action!r}")
            self._save()
            return {"ok": True, "action": action, "concept_id": concept_id, "shared_version": self.version}

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "version": self.version,
                "verified_count": sum(1 for v in self._lessons.values() if v.get("status") == "verified"),
                "quarantined_count": sum(1 for v in self._lessons.values() if v.get("status") == "quarantined"),
                "pending_count": len(self.pending_proposals),
                "promoted_count": len(self.promotion_log),
                "rejected_count": len(self.rejected_proposals),
                "cross_language_transfers": list(self.cross_language_transfers_verified[-10:]),
                "recent_promotions": list(self.promotion_log[-8:]),
                "recent_rejections": list(self.rejected_proposals[-8:]),
                "lessons": copy.deepcopy(list(self._lessons.values())),
            }

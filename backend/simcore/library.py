"""Offline Reference Library with Pinned Manifests, Licenses, and SHA-256 Hashes.

Provides read-only programming reference cards to MicroWorld rooms by immutable
`doc_id` (offline built-in manifest) or `snapshot_id` (operator-approved Guardian
documentation snapshots). Content integrity is SHA-256 verified on every read.
"""
from __future__ import annotations

import copy
import hashlib

REFERENCE_LIBRARY_REVISION = "ref-lib-v1.0"

_RAW_OFFLINE_DOCS: tuple[dict, ...] = (
    {
        "doc_id": "py-empty-and-zero-guards",
        "language": "python",
        "title": "Guarding Empty Sequences and Zero Denominators in Python",
        "source": "brain.link Offline Python Core Notes (derived from Python 3 Library Reference)",
        "license": "PSF-2.0 / CC0-1.0",
        "concepts": ["empty_guard", "zero_divisor_guard", "ZeroDivisionError", "mean", "ratio"],
        "content": (
            "When computing ratios, rates, or arithmetic means in Python, dividing by `len(values)` "
            "or a `window` / `total` parameter raises `ZeroDivisionError` when the collection is empty "
            "or the denominator is `<= 0`.\n"
            " Idiom:\n"
            "  if not values:\n"
            "      return 0.0\n"
            "  if divisor <= 0:\n"
            "      return 0.0\n"
            "When slicing trims elements from both ends (`trimmed = items[trim:len(items) - trim]`), "
            "always check `if not trimmed: return 0.0` after slicing as well."
        ),
    },
    {
        "doc_id": "py-sequence-and-text-combinators",
        "language": "python",
        "title": "Pure Sequence Deduplication, Filtering, and Text Normalization in Python",
        "source": "brain.link Offline Python Core Notes (derived from Python 3 Tutorial & stdtypes)",
        "license": "PSF-2.0 / CC0-1.0",
        "concepts": ["dedupe", "preserve_order", "normalize", "positive", "sorted", "compact_runs"],
        "content": (
            "1. Order-preserving deduplication uses a `seen = set()` accumulator:\n"
            "   out = []\n"
            "   for x in items:\n"
            "       if x not in seen:\n"
            "           seen.add(x)\n"
            "           out.append(x)\n"
            "2. Unique sorted positive integers:\n"
            "   return sorted({x for x in nums if x > 0})\n"
            "3. Whitespace/case token normalization:\n"
            "   return [tok.strip().lower() for tok in text.split() if tok.strip()]\n"
            "4. Adjacent run compaction:\n"
            "   append `x` only when `not out or out[-1] != x`."
        ),
    },
    {
        "doc_id": "rust-slice-division-safety",
        "language": "rust",
        "title": "Preventing Integer Division-by-Zero Panics on Rust Slices",
        "source": "brain.link Offline Rust Notes (derived from Rust Standard Library Reference)",
        "license": "MIT OR Apache-2.0",
        "concepts": ["rust", "is_empty", "panic", "divide_by_zero", "slice"],
        "content": (
            "In Rust, integer division `sum / (values.len() as i64)` or `num / den` panics at runtime "
            "with `attempt to divide by zero` when `values.is_empty()` or `den <= 0`.\n"
            "Guard pattern:\n"
            "  if values.is_empty() {\n"
            "      return 0;\n"
            "  }\n"
            "Or for explicit denominators:\n"
            "  if den <= 0 {\n"
            "      return 0;\n"
            "  }"
        ),
    },
    {
        "doc_id": "js-number-nan-and-array-guards",
        "language": "javascript",
        "title": "Avoiding NaN on Empty Array Division in JavaScript",
        "source": "brain.link Offline JS Notes (derived from MDN Array & Number Reference)",
        "license": "CC-BY-SA-2.5 / CC0-1.0",
        "concepts": ["javascript", "NaN", "empty_array", "reduce", "zero_divisor"],
        "content": (
            "In JavaScript, `0 / 0` evaluates to `NaN` rather than throwing an exception or returning `0`.\n"
            "Always guard empty arrays and non-positive denominators explicitly:\n"
            "  if (!Array.isArray(values) || values.length === 0) {\n"
            "    return 0;\n"
            "  }\n"
            "  if (total <= 0) {\n"
            "    return 0;\n"
            "  }"
        ),
    },
)


def _build_pinned_manifest() -> dict[str, dict]:
    manifest: dict[str, dict] = {}
    for entry in _RAW_OFFLINE_DOCS:
        raw_bytes = entry["content"].encode("utf-8")
        digest = hashlib.sha256(raw_bytes).hexdigest()
        manifest[entry["doc_id"]] = {
            **copy.deepcopy(entry),
            "sha256": digest,
            "byte_length": len(raw_bytes),
            "revision": REFERENCE_LIBRARY_REVISION,
            "provenance": "lesson_data",
        }
    return manifest


PINNED_REFERENCE_MANIFEST: dict[str, dict] = _build_pinned_manifest()


class ReferenceLibrary:
    """Read-only offline reference library plus Guardian-approved snapshot reader."""

    def __init__(self, guardian=None) -> None:
        self.revision = REFERENCE_LIBRARY_REVISION
        self._docs = copy.deepcopy(PINNED_REFERENCE_MANIFEST)
        self._guardian = guardian

    def list_documents(self, language: str | None = None) -> list[dict]:
        lang = language.lower() if language else None
        docs = []
        for doc in self._docs.values():
            if lang and doc["language"] != lang:
                continue
            docs.append({
                "doc_id": doc["doc_id"],
                "kind": "offline_pinned",
                "language": doc["language"],
                "title": doc["title"],
                "source": doc["source"],
                "license": doc["license"],
                "sha256": doc["sha256"],
                "byte_length": doc["byte_length"],
                "revision": doc["revision"],
            })
        if self._guardian is not None:
            for snap in self._guardian.doc_importer.list_snapshots():
                if lang and snap.get("language") not in (lang, "general"):
                    continue
                docs.append({
                    "doc_id": snap["snapshot_id"],
                    "kind": "imported_snapshot",
                    "resource_id": snap["resource_id"],
                    "language": snap.get("language", "general"),
                    "title": snap["title"],
                    "source": snap["source_url"],
                    "license": snap["license"],
                    "sha256": snap["sha256"],
                    "byte_length": snap["byte_length"],
                    "cache_age_s": snap["cache_age_s"],
                    "revision": snap["policy_revision"],
                })
        return docs

    def read_document(self, doc_or_snapshot_id: str) -> dict:
        key = str(doc_or_snapshot_id).strip()
        if key in self._docs:
            entry = copy.deepcopy(self._docs[key])
            actual = hashlib.sha256(entry["content"].encode("utf-8")).hexdigest()
            if actual != entry["sha256"]:
                raise ValueError(f"pinned offline reference hash mismatch for {key!r}")
            return entry
        if key.startswith("snap-") and self._guardian is not None:
            return self._guardian.doc_importer.read_snapshot(key)
        raise KeyError(f"approved reference document not found: {key!r}")

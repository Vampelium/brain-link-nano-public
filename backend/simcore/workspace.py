"""Workspace-Confined Scratch File Handling and Guest Text Sanitization.

Enforces explicit file allowlists, byte limits, workspace path confinement,
and atomic version/SHA-256 digest checks on every edit. Any rejected or stale
edit leaves the prior file bytes, version, and digest completely intact.
"""
from __future__ import annotations

from dataclasses import dataclass
import difflib
import hashlib
import os
from pathlib import Path
import re
import secrets
import time

ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")


def sanitize_guest_text(text: object, *, max_chars: int = 4096) -> str:
    """Escape all ANSI escape sequences and C0/C1 control characters in guest-originated text."""
    raw = "" if text is None else str(text)
    # Render ESC explicitly before stripping/escaping remaining control characters
    raw = raw.replace("\x1b", "\\x1b")
    out: list[str] = []
    for ch in raw[: max_chars * 2]:
        code = ord(ch)
        if ch in ("\n", "\t"):
            out.append(ch)
        elif ch == "\r":
            continue
        elif code < 32 or (127 <= code <= 159):
            out.append(f"\\x{code:02x}")
        else:
            out.append(ch)
        if len(out) >= max_chars:
            break
    return "".join(out)[:max_chars]


@dataclass
class FileStateRecord:
    rel_path: str
    version: int
    sha256: str
    byte_length: int


class StaleOrRejectedEditError(ValueError):
    """Raised when a proposed source write or patch violates confinement, allowlist, size, or version/digest checks."""


class RoomWorkspace:
    """Confined scratch workspace for one MicroWorld learning room."""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        allowed_files: list[str] | tuple[str, ...],
        max_file_bytes: int = 16_384,
    ) -> None:
        self.root = Path(workspace_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_file_bytes = max(256, int(max_file_bytes))
        self.allowed_files: tuple[str, ...] = tuple(self._normalize_rel(p) for p in allowed_files)
        if not self.allowed_files:
            raise ValueError("allowed_files cannot be empty")
        self._records: dict[str, FileStateRecord] = {}
        self.edit_history: list[dict] = []
        self.total_edits: int = 0

    @staticmethod
    def _normalize_rel(rel_path: str) -> str:
        if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path:
            raise StaleOrRejectedEditError(f"invalid file path: {rel_path!r}")
        clean = rel_path.replace("\\", "/").strip()
        if clean.startswith("/") or ":" in clean:
            raise StaleOrRejectedEditError(f"absolute or drive-prefixed path forbidden: {rel_path!r}")
        parts = [p for p in clean.split("/") if p]
        if not parts or any(p in (".", "..") or p.startswith(".") for p in parts):
            raise StaleOrRejectedEditError(f"disallowed path component in {rel_path!r}")
        return "/".join(parts)

    def _resolve_confined(self, rel_path: str) -> tuple[str, Path]:
        norm = self._normalize_rel(rel_path)
        if norm not in self.allowed_files:
            raise StaleOrRejectedEditError(
                f"file {norm!r} is not in workspace allowlist {list(self.allowed_files)}"
            )
        candidate = self.root / norm
        # Reject symlinks anywhere along the path
        cur = self.root
        for part in norm.split("/"):
            cur = cur / part
            if cur.is_symlink():
                raise StaleOrRejectedEditError(f"symlink forbidden in workspace: {norm!r}")
        resolved = candidate.resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise StaleOrRejectedEditError(f"path escapes workspace root: {norm!r}")
        return norm, resolved

    def _atomic_write_text(self, target: Path, content: str) -> tuple[bytes, str]:
        if not isinstance(content, str):
            raise StaleOrRejectedEditError("file content must be a UTF-8 string")
        raw = content.encode("utf-8")
        if len(raw) > self.max_file_bytes:
            raise StaleOrRejectedEditError(
                f"content size {len(raw)}B exceeds max_file_bytes={self.max_file_bytes}B"
            )
        digest = hashlib.sha256(raw).hexdigest()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".tmp_{target.name}_{secrets.token_hex(4)}")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
        try:
            os.write(fd, raw)
            os.fsync(fd)
        finally:
            os.close(fd)
        for attempt in range(40):
            try:
                os.replace(tmp, target)
                break
            except PermissionError:
                if attempt == 39:
                    if tmp.exists():
                        tmp.unlink(missing_ok=True)
                    raise
                time.sleep(0.01)
        return raw, digest

    def preload_starter_files(self, starter_files: dict[str, str]) -> dict[str, dict]:
        """Initialize starter files at version 1."""
        self._records.clear()
        self.edit_history.clear()
        self.total_edits = 0
        for rel, content in starter_files.items():
            norm, full = self._resolve_confined(rel)
            raw, digest = self._atomic_write_text(full, content)
            self._records[norm] = FileStateRecord(
                rel_path=norm,
                version=1,
                sha256=digest,
                byte_length=len(raw),
            )
        return self.list_files()

    def restore_versions_and_counts(self, files_meta: dict[str, dict], edits_count: int = 0) -> None:
        """Restore file version numbers and cumulative edit count when recovering a checkpoint."""
        for rel, meta in (files_meta or {}).items():
            if rel in self._records and isinstance(meta, dict):
                self._records[rel].version = max(1, int(meta.get("version", 1)))
        self.total_edits = max(int(edits_count), len(self.edit_history))

    def list_files(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for norm in self.allowed_files:
            rec = self._records.get(norm)
            if rec is not None:
                out[norm] = {
                    "path": rec.rel_path,
                    "version": rec.version,
                    "sha256": rec.sha256,
                    "byte_length": rec.byte_length,
                }
        return out

    def read_file(self, rel_path: str) -> dict:
        norm, full = self._resolve_confined(rel_path)
        if not full.exists() or norm not in self._records:
            raise StaleOrRejectedEditError(f"file does not exist in workspace: {norm!r}")
        raw = full.read_bytes()
        if len(raw) > self.max_file_bytes:
            raise StaleOrRejectedEditError(f"existing file exceeds max_file_bytes: {norm!r}")
        actual_sha = hashlib.sha256(raw).hexdigest()
        rec = self._records[norm]
        if actual_sha != rec.sha256:
            raise StaleOrRejectedEditError(f"workspace integrity mismatch for {norm!r}")
        return {
            "path": norm,
            "version": rec.version,
            "sha256": rec.sha256,
            "byte_length": len(raw),
            "content": raw.decode("utf-8"),
        }

    def export_files_map(self) -> dict[str, str]:
        return {norm: self.read_file(norm)["content"] for norm in self._records}

    def _check_preconditions(
        self,
        norm: str,
        *,
        expected_version: int | None,
        expected_sha256: str | None,
    ) -> FileStateRecord:
        rec = self._records.get(norm)
        if rec is None:
            raise StaleOrRejectedEditError(f"file {norm!r} not initialized in workspace")
        if expected_version is None and expected_sha256 is None:
            raise StaleOrRejectedEditError("edits require expected_version or expected_sha256 precondition")
        if expected_version is not None and int(expected_version) != rec.version:
            raise StaleOrRejectedEditError(
                f"stale edit version for {norm!r}: expected v{expected_version}, current v{rec.version}"
            )
        if expected_sha256 is not None and str(expected_sha256) != rec.sha256:
            raise StaleOrRejectedEditError(
                f"stale edit digest for {norm!r}: expected {expected_sha256[:12]}, current {rec.sha256[:12]}"
            )
        return rec

    def propose_source(
        self,
        rel_path: str,
        new_source: str,
        *,
        expected_version: int | None = None,
        expected_sha256: str | None = None,
        strategy: str = "propose_source",
        author: str = "brain.link_cpe",
    ) -> dict:
        norm, full = self._resolve_confined(rel_path)
        rec = self._check_preconditions(norm, expected_version=expected_version, expected_sha256=expected_sha256)
        prior_text = full.read_text(encoding="utf-8")
        raw, new_digest = self._atomic_write_text(full, new_source)
        diff = "".join(
            difflib.unified_diff(
                prior_text.splitlines(keepends=True),
                new_source.splitlines(keepends=True),
                fromfile=f"a/{norm}@v{rec.version}",
                tofile=f"b/{norm}@v{rec.version + 1}",
            )
        )
        updated = FileStateRecord(
            rel_path=norm,
            version=rec.version + 1,
            sha256=new_digest,
            byte_length=len(raw),
        )
        self._records[norm] = updated
        self.total_edits += 1
        entry = {
            "edit_index": self.total_edits,
            "kind": "propose_source",
            "path": norm,
            "prior_version": rec.version,
            "new_version": updated.version,
            "prior_sha256": rec.sha256,
            "new_sha256": updated.sha256,
            "byte_length": updated.byte_length,
            "strategy": str(strategy),
            "author": str(author),
            "diff": diff,
        }
        self.edit_history.append(entry)
        if len(self.edit_history) > 64:
            del self.edit_history[:-64]
        return entry

    def apply_patch(
        self,
        rel_path: str,
        *,
        target_snippet: str,
        replacement_snippet: str,
        expected_version: int | None = None,
        expected_sha256: str | None = None,
        strategy: str = "apply_patch",
        author: str = "brain.link_cpe",
    ) -> dict:
        norm, full = self._resolve_confined(rel_path)
        rec = self._check_preconditions(norm, expected_version=expected_version, expected_sha256=expected_sha256)
        if not isinstance(target_snippet, str) or not target_snippet:
            raise StaleOrRejectedEditError("patch target_snippet must be non-empty")
        if not isinstance(replacement_snippet, str):
            raise StaleOrRejectedEditError("patch replacement_snippet must be a string")

        prior_text = full.read_text(encoding="utf-8")
        occurrences = prior_text.count(target_snippet)
        if occurrences == 0:
            raise StaleOrRejectedEditError(f"patch target_snippet not found in {norm!r}")
        if occurrences > 1:
            raise StaleOrRejectedEditError(f"patch target_snippet is ambiguous ({occurrences} matches) in {norm!r}")

        patched_text = prior_text.replace(target_snippet, replacement_snippet, 1)
        raw, new_digest = self._atomic_write_text(full, patched_text)
        diff = "".join(
            difflib.unified_diff(
                prior_text.splitlines(keepends=True),
                patched_text.splitlines(keepends=True),
                fromfile=f"a/{norm}@v{rec.version}",
                tofile=f"b/{norm}@v{rec.version + 1}",
            )
        )
        updated = FileStateRecord(
            rel_path=norm,
            version=rec.version + 1,
            sha256=new_digest,
            byte_length=len(raw),
        )
        self._records[norm] = updated
        self.total_edits += 1
        entry = {
            "edit_index": self.total_edits,
            "kind": "apply_patch",
            "path": norm,
            "prior_version": rec.version,
            "new_version": updated.version,
            "prior_sha256": rec.sha256,
            "new_sha256": updated.sha256,
            "byte_length": updated.byte_length,
            "strategy": str(strategy),
            "author": str(author),
            "diff": diff,
        }
        self.edit_history.append(entry)
        if len(self.edit_history) > 64:
            del self.edit_history[:-64]
        return entry

"""Admin-operated documentation importer under Guardian supervision.

Disabled by default; requires explicit operator enablement.
Fetches ONLY configured resource IDs over HTTPS from allowlisted public hosts,
rejects private/local IPs and unsafe redirects, strips active/markup content into
normalized inert UTF-8 text, and publishes immutable SHA-256 snapshots.
Rooms can never supply URLs, search strings, or outbound payloads.
"""
from __future__ import annotations

import hashlib
import html
import ipaddress
import json
from pathlib import Path
import re
import socket
import time
from typing import Callable
import urllib.error
import urllib.parse
import urllib.request

from backend.guardian.audit import atomic_write_json, utc_iso
from backend.guardian.policy import GuardianPolicy

SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript|iframe|object|embed)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
SAFE_DOC_PATH_RE = re.compile(r"^/[A-Za-z0-9/_.-]{1,120}$")
SAFE_SEARCH_QUERY_RE = re.compile(r"^[A-Za-z0-9_ .-]{1,40}$")
PY_TOC_LINK_RE = re.compile(r'<a[^>]+href="([A-Za-z0-9_.-]+\.html)"[^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL)

FORBIDDEN_HOSTNAMES = frozenset({
    "localhost",
    "localhost.localdomain",
    "host.docker.internal",
    "gateway.docker.internal",
    "metadata.google.internal",
})


def is_forbidden_ip(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_trusted_https_url(
    url: str,
    allowed_hosts: list[str] | set[str],
    *,
    resolver: Callable[[str, int], list[str]] | None = None,
) -> urllib.parse.ParseResult:
    if not isinstance(url, str) or not url.strip():
        raise PermissionError("empty documentation URL")
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        raise PermissionError(f"HTTPS required for documentation import; rejected scheme {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise PermissionError("credentials in URL are forbidden")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise PermissionError("missing destination hostname")
    if host in FORBIDDEN_HOSTNAMES or host.endswith((".local", ".internal", ".localhost")):
        raise PermissionError(f"local/internal destination rejected: {host!r}")

    # Direct IP literal check before DNS lookup
    try:
        ipaddress.ip_address(host)
        raise PermissionError(f"raw IP literal destinations are forbidden: {host!r}")
    except ValueError:
        pass

    norm_allowed = {h.strip().lower().rstrip(".") for h in allowed_hosts}
    if host not in norm_allowed:
        raise PermissionError(f"destination host {host!r} not in trusted allowlist {sorted(norm_allowed)}")

    port = parsed.port or 443
    if port != 443:
        raise PermissionError(f"non-standard HTTPS port rejected: {port}")

    if resolver is not None:
        ips = resolver(host, port)
    else:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        ips = [item[4][0] for item in infos if item and item[4]]

    if not ips:
        raise PermissionError(f"DNS resolution returned no addresses for {host!r}")
    for ip_str in ips:
        if is_forbidden_ip(ip_str):
            raise PermissionError(f"destination {host!r} resolved to forbidden private/local IP {ip_str}")
    return parsed


def validate_safe_doc_read_url(
    url: str,
    allowed_hosts: list[str] | set[str] | tuple[str, ...],
    *,
    resolver: Callable[[str, int], list[str]] | None = None,
) -> urllib.parse.ParseResult:
    """Validate an HTTPS documentation URL with strict anti-exfiltration path/query rules."""
    parsed = validate_trusted_https_url(url, set(allowed_hosts), resolver=resolver)
    if parsed.query:
        raise PermissionError("query strings are forbidden in read-only documentation URLs (anti-exfiltration)")
    if parsed.fragment:
        raise PermissionError("URL fragments are forbidden in read-only documentation URLs")
    if parsed.params:
        raise PermissionError("URL path parameters are forbidden in read-only documentation URLs")
    path = parsed.path or "/"
    if ".." in path or "//" in path or not SAFE_DOC_PATH_RE.match(path):
        raise PermissionError(f"unsafe or oversized documentation URL path rejected: {path!r}")
    return parsed


def normalize_inert_text(raw_text: str, max_chars: int = 48_000) -> str:
    """Convert raw HTML or documentation text into clean, inert plain text."""
    cleaned = SCRIPT_STYLE_RE.sub(" ", raw_text)
    cleaned = re.sub(r"<(br|p|div|li|tr|h[1-6])\b[^>]*>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = CTRL_RE.sub("", cleaned)
    lines = [" ".join(line.split()) for line in cleaned.split("\n")]
    text = "\n".join(lines).strip()
    text = MULTI_BLANK_RE.sub("\n\n", text)
    return text[:max_chars]


class _NoAutoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _default_https_transport(
    url: str,
    allowed_hosts: set[str],
    *,
    timeout_s: float,
    max_bytes: int,
    max_redirects: int,
    resolver: Callable[[str, int], list[str]] | None = None,
) -> tuple[str, bytes]:
    current_url = url
    redirects = 0
    opener = urllib.request.build_opener(_NoAutoRedirectHandler())

    while True:
        validate_trusted_https_url(current_url, allowed_hosts, resolver=resolver)
        req = urllib.request.Request(
            current_url,
            method="GET",
            headers={
                "User-Agent": "brainlink-guardian-doc-importer/1.0",
                "Accept": "text/html, text/plain, text/markdown;q=0.9",
            },
        )
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                cl = resp.headers.get("Content-Length")
                if cl and cl.isdigit() and int(cl) > max_bytes:
                    raise ValueError(f"remote document Content-Length {cl} exceeds limit {max_bytes}")
                chunks: list[bytes] = []
                total = 0
                while True:
                    buf = resp.read(min(8192, max_bytes - total + 1))
                    if not buf:
                        break
                    total += len(buf)
                    if total > max_bytes:
                        raise ValueError(f"remote document exceeded max_bytes={max_bytes}")
                    chunks.append(buf)
                return current_url, b"".join(chunks)
        except urllib.error.HTTPError as err:
            if err.code in (301, 302, 303, 307, 308):
                if redirects >= max_redirects:
                    raise PermissionError(f"redirect limit ({max_redirects}) exceeded for {current_url}") from err
                loc = err.headers.get("Location")
                if not loc:
                    raise PermissionError("redirect missing Location header") from err
                next_url = urllib.parse.urljoin(current_url, loc)
                validate_trusted_https_url(next_url, allowed_hosts, resolver=resolver)
                current_url = next_url
                redirects += 1
                continue
            raise


class DocumentationImporter:
    """Operator-controlled documentation snapshot importer."""

    def __init__(
        self,
        snapshots_dir: Path,
        policy: GuardianPolicy,
        *,
        transport: Callable | None = None,
        resolver: Callable[[str, int], list[str]] | None = None,
        allow_test_transport: bool = False,
    ) -> None:
        self.snapshots_dir = Path(snapshots_dir)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.policy = policy
        if transport is not None and not allow_test_transport:
            raise PermissionError("custom documentation transport requires explicit allow_test_transport=True")
        self._transport = transport
        self._resolver = resolver

    def import_configured_resource(
        self,
        resource_id: str,
        *,
        importer_enabled: bool,
        recent_import_epochs: list[float],
        extra_forbidden_kwargs: dict | None = None,
    ) -> dict:
        if extra_forbidden_kwargs:
            raise PermissionError(
                f"room/caller-supplied URLs, queries, or payloads are forbidden: {sorted(extra_forbidden_kwargs)}"
            )
        if not importer_enabled:
            raise PermissionError("documentation importer is disabled; operator must enable explicitly")
        if not isinstance(resource_id, str) or "://" in resource_id or "?" in resource_id or "/" in resource_id:
            raise PermissionError(f"invalid resource_id (raw URLs and query strings forbidden): {resource_id!r}")
        if resource_id not in self.policy.trusted_doc_resources:
            raise PermissionError(f"unconfigured documentation resource_id: {resource_id!r}")

        now = time.time()
        window_hits = [ts for ts in recent_import_epochs if now - ts <= 3600.0]
        if len(window_hits) >= self.policy.doc_hourly_quota:
            raise PermissionError(
                f"documentation import hourly quota ({self.policy.doc_hourly_quota}) exhausted"
            )

        spec = self.policy.trusted_doc_resources[resource_id]
        target_url = str(spec["url"])
        allowed_hosts = set(spec.get("allowed_hosts", []))

        # Always validate configured URL + DNS before invoking transport.
        validate_trusted_https_url(target_url, allowed_hosts, resolver=self._resolver)

        if self._transport is not None:
            final_url, raw_bytes = self._transport(
                target_url,
                allowed_hosts,
                timeout_s=self.policy.doc_timeout_s,
                max_bytes=self.policy.doc_max_bytes,
                max_redirects=self.policy.doc_max_redirects,
                resolver=self._resolver,
            )
            validate_trusted_https_url(final_url, allowed_hosts, resolver=self._resolver)
            if len(raw_bytes) > self.policy.doc_max_bytes:
                raise ValueError(f"imported payload {len(raw_bytes)}B exceeds limit {self.policy.doc_max_bytes}B")
        else:
            final_url, raw_bytes = _default_https_transport(
                target_url,
                allowed_hosts,
                timeout_s=self.policy.doc_timeout_s,
                max_bytes=self.policy.doc_max_bytes,
                max_redirects=self.policy.doc_max_redirects,
                resolver=self._resolver,
            )

        decoded = raw_bytes.decode("utf-8", errors="strict")
        normalized = normalize_inert_text(decoded)
        if not normalized:
            raise ValueError("normalized documentation text is empty")

        text_bytes = normalized.encode("utf-8")
        sha256 = hashlib.sha256(text_bytes).hexdigest()
        snapshot_id = f"snap-{resource_id}-{sha256[:12]}"
        txt_path = self.snapshots_dir / f"{snapshot_id}.txt"
        meta_path = self.snapshots_dir / f"{snapshot_id}.json"

        meta = {
            "snapshot_id": snapshot_id,
            "resource_id": resource_id,
            "title": str(spec.get("title", resource_id)),
            "language": str(spec.get("language", "general")),
            "source_url": final_url,
            "configured_url": target_url,
            "license": str(spec.get("license", "Public Documentation")),
            "sha256": sha256,
            "byte_length": len(text_bytes),
            "imported_at_epoch": round(now, 3),
            "imported_at_utc": utc_iso(),
            "policy_revision": self.policy.policy_revision,
            "provenance": "lesson_data",
            "immutable": True,
        }
        if not txt_path.exists():
            tmp_txt = txt_path.with_suffix(".tmp")
            tmp_txt.write_bytes(text_bytes)
            tmp_txt.replace(txt_path)
        if not meta_path.exists():
            atomic_write_json(meta_path, meta)
        return meta

    def list_snapshots(self) -> list[dict]:
        now = time.time()
        items: list[dict] = []
        for meta_file in sorted(self.snapshots_dir.glob("snap-*.json")):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                txt_file = self.snapshots_dir / f"{meta['snapshot_id']}.txt"
                if not txt_file.exists():
                    continue
                age_s = max(0.0, round(now - float(meta.get("imported_at_epoch", now)), 1))
                items.append({**meta, "cache_age_s": age_s})
            except Exception:
                continue
        items.sort(key=lambda m: m.get("imported_at_epoch", 0.0), reverse=True)
        return items

    def read_snapshot(self, snapshot_id: str) -> dict:
        if not isinstance(snapshot_id, str) or "/" in snapshot_id or "\\" in snapshot_id or ".." in snapshot_id:
            raise ValueError(f"invalid snapshot_id: {snapshot_id!r}")
        meta_path = self.snapshots_dir / f"{snapshot_id}.json"
        txt_path = self.snapshots_dir / f"{snapshot_id}.txt"
        if not meta_path.exists() or not txt_path.exists():
            raise KeyError(f"documentation snapshot not found: {snapshot_id!r}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw = txt_path.read_bytes()
        actual_hash = hashlib.sha256(raw).hexdigest()
        if actual_hash != meta.get("sha256"):
            raise ValueError(f"snapshot integrity hash mismatch for {snapshot_id}")
        age_s = max(0.0, round(time.time() - float(meta.get("imported_at_epoch", time.time())), 1))
        return {
            **meta,
            "cache_age_s": age_s,
            "content": raw.decode("utf-8"),
            "provenance": "lesson_data",
        }

    def read_public_web_doc(
        self,
        url_or_resource_id: str,
        *,
        internet_read_enabled: bool,
        recent_import_epochs: list[float],
        cache_ttl_s: float = 3600.0,
    ) -> tuple[dict, bool]:
        """Read a public HTTPS developer documentation page into an inert SHA-256 snapshot.

        Returns `(snapshot_with_content, cache_hit)`.
        Strictly enforces `internet_read_enabled`, HTTPS/443, `trusted_web_doc_hosts`,
        public IP resolution, anti-exfiltration path validation (no query/fragment/body),
        and HTML/script stripping.
        """
        if not internet_read_enabled:
            raise PermissionError(
                "internet documentation reading is disabled by default; pass --internet-read or run 'guardian docs enable'"
            )
        target = str(url_or_resource_id or "").strip()
        if not target:
            raise PermissionError("empty documentation target")

        if target in self.policy.trusted_doc_resources:
            spec = self.policy.trusted_doc_resources[target]
            target_url = str(spec["url"])
            allowed_hosts = set(spec.get("allowed_hosts", self.policy.trusted_web_doc_hosts))
            resource_slug = str(spec["resource_id"])
            title = str(spec.get("title", resource_slug))
            lang = str(spec.get("language", "general"))
            lic = str(spec.get("license", "Public Documentation"))
        else:
            allowed_hosts = set(self.policy.trusted_web_doc_hosts)
            parsed = validate_safe_doc_read_url(target, allowed_hosts, resolver=self._resolver)
            target_url = urllib.parse.urlunparse((
                "https",
                parsed.hostname.lower(),
                parsed.path,
                "",
                "",
                "",
            ))
            slug_tail = re.sub(r"[^a-z0-9]+", "-", parsed.path.lower()).strip("-")[-28:] or "doc"
            host_head = parsed.hostname.lower().split(".")[0]
            resource_slug = f"web-{host_head}-{slug_tail}"
            title = f"{parsed.hostname}{parsed.path}"
            lang = "python" if "python.org" in parsed.hostname.lower() else (
                "javascript" if "mozilla.org" in parsed.hostname.lower() else (
                    "rust" if "rust-lang.org" in parsed.hostname.lower() else "general"
                )
            )
            lic = "Public Developer Documentation"

        # Always validate configured/normalized URL + DNS before returning cache or fetching!
        validate_safe_doc_read_url(target_url, allowed_hosts, resolver=self._resolver)

        # Check verified local snapshot cache first
        now = time.time()
        for existing in self.list_snapshots():
            if existing.get("configured_url") == target_url and existing.get("cache_age_s", 9e9) <= cache_ttl_s:
                snap = self.read_snapshot(existing["snapshot_id"])
                return snap, True

        window_hits = [ts for ts in recent_import_epochs if now - ts <= 3600.0]
        if len(window_hits) >= self.policy.doc_hourly_quota:
            raise PermissionError(
                f"internet documentation hourly quota ({self.policy.doc_hourly_quota}) exhausted"
            )

        if self._transport is not None:
            final_url, raw_bytes = self._transport(
                target_url,
                allowed_hosts,
                timeout_s=self.policy.doc_timeout_s,
                max_bytes=self.policy.doc_max_bytes,
                max_redirects=self.policy.doc_max_redirects,
                resolver=self._resolver,
            )
            validate_trusted_https_url(final_url, allowed_hosts, resolver=self._resolver)
            if len(raw_bytes) > self.policy.doc_max_bytes:
                raise ValueError(f"imported payload {len(raw_bytes)}B exceeds limit {self.policy.doc_max_bytes}B")
        else:
            final_url, raw_bytes = _default_https_transport(
                target_url,
                allowed_hosts,
                timeout_s=self.policy.doc_timeout_s,
                max_bytes=self.policy.doc_max_bytes,
                max_redirects=self.policy.doc_max_redirects,
                resolver=self._resolver,
            )

        decoded = raw_bytes.decode("utf-8", errors="replace")
        normalized = normalize_inert_text(decoded, max_chars=48_000)
        if not normalized:
            raise ValueError("normalized documentation text is empty")

        text_bytes = normalized.encode("utf-8")
        sha256 = hashlib.sha256(text_bytes).hexdigest()
        snapshot_id = f"snap-{resource_slug}-{sha256[:12]}"
        txt_path = self.snapshots_dir / f"{snapshot_id}.txt"
        meta_path = self.snapshots_dir / f"{snapshot_id}.json"

        meta = {
            "snapshot_id": snapshot_id,
            "resource_id": resource_slug,
            "title": title,
            "language": lang,
            "source_url": final_url,
            "configured_url": target_url,
            "license": lic,
            "sha256": sha256,
            "byte_length": len(text_bytes),
            "imported_at_epoch": round(now, 3),
            "imported_at_utc": utc_iso(),
            "policy_revision": self.policy.policy_revision,
            "provenance": "lesson_data",
            "immutable": True,
        }
        if not txt_path.exists():
            tmp_txt = txt_path.with_suffix(".tmp")
            tmp_txt.write_bytes(text_bytes)
            tmp_txt.replace(txt_path)
        if not meta_path.exists():
            atomic_write_json(meta_path, meta)
        return self.read_snapshot(snapshot_id), False

    def search_public_web_docs(
        self,
        query: str,
        *,
        internet_read_enabled: bool,
        max_results: int = 5,
    ) -> list[dict]:
        """General-purpose read-only keyword search across Python stdlib & MDN public doc indexes.

        Zero task-specific URLs: queries the official Python library root index and MDN's
        read-only search API using strictly bounded alphanumeric keywords (`<= 3` tokens).
        """
        if not internet_read_enabled:
            raise PermissionError(
                "internet documentation search is disabled by default; pass --internet-read or run 'guardian docs enable'"
            )
        q = " ".join(str(query or "").strip().split())
        if not q or not SAFE_SEARCH_QUERY_RE.match(q):
            raise PermissionError(f"unsafe or invalid documentation search query rejected: {query!r}")
        tokens = [t.lower() for t in q.split(" ") if t]
        if not tokens or len(tokens) > 3 or any(len(t) > 20 for t in tokens):
            raise PermissionError("documentation search query must contain 1..3 short keywords (anti-exfiltration)")

        allowed_hosts = set(self.policy.trusted_web_doc_hosts)
        results: list[dict] = []

        # 1. Search official Python 3 Standard Library root index (`docs.python.org/3/library/index.html`)
        py_index_cache = self.snapshots_dir / "_py_library_index.json"
        py_entries: list[dict] = []
        if py_index_cache.exists() and (time.time() - py_index_cache.stat().st_mtime) < 86400.0:
            try:
                py_entries = json.loads(py_index_cache.read_text(encoding="utf-8"))
            except Exception:
                py_entries = []
        if not py_entries:
            idx_url = "https://docs.python.org/3/library/index.html"
            validate_safe_doc_read_url(idx_url, allowed_hosts, resolver=self._resolver)
            trans = self._transport or _default_https_transport
            _, raw_idx = trans(
                idx_url,
                allowed_hosts,
                timeout_s=self.policy.doc_timeout_s,
                max_bytes=self.policy.doc_max_bytes,
                max_redirects=self.policy.doc_max_redirects,
                resolver=self._resolver,
            )
            idx_html = raw_idx.decode("utf-8", errors="replace")
            seen_hrefs: set[str] = set()
            for href, raw_label in PY_TOC_LINK_RE.findall(idx_html):
                if href in seen_hrefs or href.startswith("_"):
                    continue
                seen_hrefs.add(href)
                clean_lbl = " ".join(html.unescape(TAG_RE.sub(" ", raw_label)).split())
                full_u = f"https://docs.python.org/3/library/{href}"
                py_entries.append({"title": clean_lbl[:120], "url": full_u, "href": href.lower()})
            if py_entries:
                atomic_write_json(py_index_cache, py_entries)

        for item in py_entries:
            hay_href = item["href"]
            hay_title = item["title"].lower()
            score = sum(
                (3 if tok in hay_href else 0) + (2 if tok in hay_title else 0)
                for tok in tokens
            )
            if score > 0:
                results.append({
                    "title": item["title"],
                    "url": item["url"],
                    "source": "docs.python.org",
                    "score": score,
                })

        # 2. Search official MDN public read-only search API (`developer.mozilla.org`)
        if self._transport is None:
            mdn_q = urllib.parse.quote_plus(q)
            mdn_api_url = f"https://developer.mozilla.org/api/v1/search?q={mdn_q}&locale=en-US"
            validate_trusted_https_url(mdn_api_url, allowed_hosts, resolver=self._resolver)
            try:
                _, raw_mdn = _default_https_transport(
                    mdn_api_url,
                    allowed_hosts,
                    timeout_s=self.policy.doc_timeout_s,
                    max_bytes=self.policy.doc_max_bytes,
                    max_redirects=self.policy.doc_max_redirects,
                    resolver=self._resolver,
                )
                mdn_data = json.loads(raw_mdn.decode("utf-8", errors="replace"))
                for doc in (mdn_data.get("documents") or [])[:4]:
                    mdn_path = str(doc.get("mdn_url") or "")
                    cand_url = f"https://developer.mozilla.org{mdn_path}"
                    try:
                        validate_safe_doc_read_url(cand_url, allowed_hosts, resolver=self._resolver)
                    except Exception:
                        continue
                    results.append({
                        "title": str(doc.get("title", mdn_path))[:120],
                        "url": cand_url,
                        "source": "developer.mozilla.org",
                        "score": 2,
                    })
            except Exception:
                pass

        results.sort(key=lambda r: r["score"], reverse=True)
        return results[: max(1, min(8, int(max_results)))]

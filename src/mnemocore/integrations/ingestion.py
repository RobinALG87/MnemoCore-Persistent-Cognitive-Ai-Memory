"""Optional source-state & traceable document ingestion adapter (P1-7).

Keeps the main SQLite ``AgentMemory`` database as the single source of truth:
- Content identity via SHA-256 (not stat fingerprints)
- Explicit ``parser_version`` and ``chunker_version`` pinned per chunk & marker
- Exact character source spans ``{start_char, end_char, chunk_index, total_chunks}``
- Ordered ``next_chunk`` bitemporal relations linking sequential chunks
- Completeness markers enabling detection and safe replay of interrupted imports
- Strict ``max_chars``-bounded previous/next neighbor context lookup
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, urlsplit

from ..agent_memory import (
    MemoryKind,
    MemoryNotFoundError,
    MemoryStatus,
    MemoryWrite,
    SyncAgentMemory,
    ValidationError,
)

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_LIST_PAGE_SIZE = 1000
MAX_SOURCE_URI_LENGTH = 2048
_BARE_USERINFO_RE = re.compile(r"^[^/\\\s?#]+:[^/\\\s?#@]+@[^/\\\s?#]+")
_MALFORMED_SCHEME_USERINFO_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9+.-]*:/?[^/\\\s?#]*:[^/\\\s?#@]*@[^/\\\s?#]+"
)
_UNC_USERINFO_RE = re.compile(r"^\\\\[^\\/?#]*@[^\\/?#]+")
_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "token",
        "access_token",
        "id_token",
        "refresh_token",
        "api_key",
        "apikey",
        "key",
        "secret",
        "client_secret",
        "password",
        "passwd",
        "pwd",
        "auth",
        "authorization",
        "bearer",
        "session",
        "jwt",
        "sig",
        "signature",
        "x-amz-signature",
        "x-amz-security-token",
        "x-amz-credential",
        "sas",
        "code",
    }
)


def _check_sensitive_params(raw: str) -> None:
    """Reject credential-bearing key=value pairs separated by ``&`` or ``;``."""
    if not raw:
        return
    for candidate in (raw, unquote(raw)):
        for segment in re.split(r"[&;]", candidate):
            if "=" not in segment:
                continue
            key, _ = segment.split("=", 1)
            normalized = unquote(key).strip().lower()
            if normalized in _SENSITIVE_QUERY_KEYS:
                raise ValidationError(
                    f"source_uri must not contain sensitive credential parameter {normalized!r}"
                )


def _validate_source_uri(source_uri: Any) -> str:
    if not isinstance(source_uri, str) or not source_uri.strip():
        raise ValidationError("source_uri must be a non-empty string")
    uri = source_uri.strip()
    if len(uri) > MAX_SOURCE_URI_LENGTH:
        raise ValidationError(
            f"source_uri must be at most {MAX_SOURCE_URI_LENGTH} characters"
        )
    if any(unicodedata.category(ch) in ("Cc", "Cf") for ch in uri):
        raise ValidationError(
            "source_uri must not contain control or format characters"
        )
    if _UNC_USERINFO_RE.match(uri) is not None:
        raise ValidationError(
            "source_uri must not contain embedded credentials (userinfo)"
        )
    is_mailto = uri.lower().startswith("mailto:")
    if is_mailto:
        addr_part = uri[len("mailto:") :].split("?", 1)[0].split("#", 1)[0]
        local_part = addr_part.split("@", 1)[0] if "@" in addr_part else addr_part
        if "//" in addr_part or ":" in local_part:
            raise ValidationError(
                "source_uri must not contain embedded credentials (userinfo)"
            )
    else:
        if _MALFORMED_SCHEME_USERINFO_RE.match(uri) is not None or (
            not (len(uri) >= 3 and uri[0].isalpha() and uri[1:3] in (":\\", ":/"))
            and _BARE_USERINFO_RE.match(uri) is not None
        ):
            raise ValidationError(
                "source_uri must not contain embedded credentials (userinfo)"
            )
    if "://" in uri or uri.startswith("//") or "?" in uri or "#" in uri or ";" in uri:
        try:
            parsed = urlsplit(uri)
        except ValueError as error:
            raise ValidationError(f"source_uri is not a valid URI: {error}") from error
        if parsed.username is not None or parsed.password is not None:
            raise ValidationError(
                "source_uri must not contain embedded credentials (userinfo)"
            )
        if parsed.fragment and _BARE_USERINFO_RE.match(parsed.fragment) is not None:
            raise ValidationError(
                "source_uri fragment must not contain embedded credentials"
            )
        if ";" in parsed.path:
            _check_sensitive_params(parsed.path.split(";", 1)[1])
        _check_sensitive_params(parsed.query)
        _check_sensitive_params(parsed.fragment)
    return uri


@dataclass(frozen=True, slots=True)
class SourceSpan:
    start_char: int
    end_char: int
    chunk_index: int
    total_chunks: int

    def to_dict(self) -> dict[str, int]:
        return {
            "start_char": self.start_char,
            "end_char": self.end_char,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
        }


@dataclass(frozen=True, slots=True)
class IngestionReceipt:
    source_uri: str
    content_sha256: str
    parser_version: str
    chunker_version: str
    status: str  # "completed" | "skipped_unchanged" | "replayed_changed" | "replayed_incomplete"
    memory_ids: tuple[str, ...]
    relation_ids: tuple[str, ...]
    completeness_marker_id: str


def _chunk_with_spans(text: str, max_chunk_chars: int) -> list[tuple[str, int, int]]:
    """Split *text* into exact-span slices without altering character offsets."""
    if not text.strip():
        raise ValidationError("document content must not be blank")
    spans: list[tuple[str, int, int]] = []
    pos = 0
    for match in _PARAGRAPH_SPLIT.finditer(text):
        seg_start = pos
        seg_end = match.start()
        if seg_end > seg_start:
            _append_bounded_spans(text, seg_start, seg_end, max_chunk_chars, spans)
        pos = match.end()
    if pos < len(text):
        _append_bounded_spans(text, pos, len(text), max_chunk_chars, spans)
    return spans


def _append_bounded_spans(
    text: str,
    start: int,
    end: int,
    max_chunk_chars: int,
    out: list[tuple[str, int, int]],
) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return
    cursor = start
    while cursor < end:
        chunk_end = min(end, cursor + max_chunk_chars)
        if chunk_end < end:
            ws = text.rfind(" ", cursor, chunk_end)
            if ws > cursor:
                chunk_end = ws
        slice_start = cursor
        slice_end = chunk_end
        while slice_start < slice_end and text[slice_start].isspace():
            slice_start += 1
        while slice_end > slice_start and text[slice_end - 1].isspace():
            slice_end -= 1
        if slice_end > slice_start:
            out.append((text[slice_start:slice_end], slice_start, slice_end))
        cursor = chunk_end
        while cursor < end and text[cursor].isspace():
            cursor += 1


class SourceStateIngestor:
    """Idempotent, span-traced document ingestor backed strictly by SQLite."""

    def __init__(
        self,
        memory: SyncAgentMemory,
        *,
        max_chunk_chars: int = 1200,
    ) -> None:
        if (
            isinstance(max_chunk_chars, bool)
            or not isinstance(max_chunk_chars, int)
            or max_chunk_chars < 16
        ):
            raise ValidationError("max_chunk_chars must be an integer >= 16")
        self._memory = memory
        self._max_chunk_chars = max_chunk_chars

    def _iter_active_records(self) -> Iterator[Any]:
        # Page through the whole scope: a single bounded list() would hide
        # earlier ingestions once the scope outgrows one page.
        offset = 0
        while True:
            page = self._memory.list(limit=_LIST_PAGE_SIZE, offset=offset)
            yield from page
            if len(page) < _LIST_PAGE_SIZE:
                return
            offset += _LIST_PAGE_SIZE

    def _active_source_records(self) -> tuple[list[Any], list[Any]]:
        chunks: list[Any] = []
        markers: list[Any] = []
        for rec in self._iter_active_records():
            if rec.status != MemoryStatus.ACTIVE:
                continue
            meta = rec.metadata
            if meta.get("ingestion_marker") is True:
                markers.append(rec)
            elif "source_uri" in meta and "source_span" in meta:
                chunks.append(rec)
        return chunks, markers

    @staticmethod
    def _incomplete_uris_from_records(
        chunks: list[Any], markers: list[Any]
    ) -> tuple[str, ...]:
        active_chunk_ids = {c.id for c in chunks}
        complete_uris: set[str] = set()
        for m in markers:
            uri = str(m.metadata.get("source_uri", ""))
            expected_ids = tuple(m.metadata.get("chunk_memory_ids", ()))
            if (
                uri
                and expected_ids
                and all(cid in active_chunk_ids for cid in expected_ids)
            ):
                complete_uris.add(uri)

        seen_uris = {str(c.metadata.get("source_uri", "")) for c in chunks} | {
            str(m.metadata.get("source_uri", "")) for m in markers
        }
        incomplete = sorted(u for u in seen_uris if u and u not in complete_uris)
        return tuple(incomplete)

    def detect_incomplete_sources(self) -> tuple[str, ...]:
        """Return source URIs with active chunks missing a complete marker or chunk."""
        chunks, markers = self._active_source_records()
        return self._incomplete_uris_from_records(chunks, markers)

    def ingest_document(
        self,
        source_uri: str,
        content: str,
        *,
        parser_version: str = "1.0",
        chunker_version: str = "1.0",
        kind: MemoryKind = MemoryKind.OBSERVATION,
    ) -> IngestionReceipt:
        uri = _validate_source_uri(source_uri)
        if not isinstance(content, str) or not content.strip():
            raise ValidationError("content must be a non-empty string")
        content_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()

        chunks, markers = self._active_source_records()
        active_chunk_ids = {c.id for c in chunks}
        prior_chunks = [c for c in chunks if c.metadata.get("source_uri") == uri]
        prior_markers = [m for m in markers if m.metadata.get("source_uri") == uri]

        # Check for already-complete identical ingestion (idempotent replay).
        for m in prior_markers:
            m_meta = m.metadata
            expected_ids = tuple(str(cid) for cid in m_meta.get("chunk_memory_ids", ()))
            if (
                m_meta.get("source_sha256") == content_sha
                and m_meta.get("parser_version") == parser_version
                and m_meta.get("chunker_version") == chunker_version
                and expected_ids
                and all(cid in active_chunk_ids for cid in expected_ids)
            ):
                prior_rel_ids = tuple(
                    str(rid) for rid in m_meta.get("relation_ids", ())
                )
                return IngestionReceipt(
                    source_uri=uri,
                    content_sha256=content_sha,
                    parser_version=parser_version,
                    chunker_version=chunker_version,
                    status="skipped_unchanged",
                    memory_ids=expected_ids,
                    relation_ids=prior_rel_ids,
                    completeness_marker_id=m.id,
                )

        incomplete_before = uri in self._incomplete_uris_from_records(chunks, markers)
        had_prior = bool(prior_chunks or prior_markers)

        # Ingest new chunks atomically via remember_many before retiring old ones.
        raw_spans = _chunk_with_spans(content, self._max_chunk_chars)
        total = len(raw_spans)
        writes = [
            MemoryWrite(
                content=chunk_text,
                kind=kind,
                confidence=1.0,
                metadata={
                    "source_uri": uri,
                    "source_sha256": content_sha,
                    "parser_version": parser_version,
                    "chunker_version": chunker_version,
                    "source_span": SourceSpan(
                        start_char=s_start,
                        end_char=s_end,
                        chunk_index=idx,
                        total_chunks=total,
                    ).to_dict(),
                },
            )
            for idx, (chunk_text, s_start, s_end) in enumerate(raw_spans)
        ]
        created = self._memory.remember_many(writes)
        new_ids = tuple(rec.id for rec in created)

        rel_ids: list[str] = []
        for idx in range(len(new_ids) - 1):
            rel = self._memory.add_relation(
                new_ids[idx], new_ids[idx + 1], "next_chunk"
            )
            rel_ids.append(rel.id)

        marker = self._memory.remember(
            f"Ingestion completeness marker for {uri} ({total} chunks, sha256={content_sha[:12]})",
            kind=MemoryKind.FACT,
            metadata={
                "ingestion_marker": True,
                "source_uri": uri,
                "source_sha256": content_sha,
                "parser_version": parser_version,
                "chunker_version": chunker_version,
                "expected_chunks": total,
                "chunk_memory_ids": list(new_ids),
                "relation_ids": rel_ids,
            },
        )

        # Retire previous active chunks and markers cleanly after completeness marker commits.
        for old in prior_chunks + prior_markers:
            self._memory.forget(old.id, reason="source_reingested")

        if incomplete_before:
            status = "replayed_incomplete"
        elif had_prior:
            status = "replayed_changed"
        else:
            status = "completed"

        return IngestionReceipt(
            source_uri=uri,
            content_sha256=content_sha,
            parser_version=parser_version,
            chunker_version=chunker_version,
            status=status,
            memory_ids=new_ids,
            relation_ids=tuple(rel_ids),
            completeness_marker_id=marker.id,
        )

    def neighbor_context(
        self,
        memory_id: str,
        *,
        max_chars: int = 2000,
    ) -> dict[str, Any]:
        """Return previous/next chunks around *memory_id*, bounded by *max_chars*."""
        if (
            isinstance(max_chars, bool)
            or not isinstance(max_chars, int)
            or max_chars < 1
        ):
            raise ValidationError("max_chars must be a positive integer")
        rels = self._memory.relation_timeline(
            memory_id=memory_id, relation_type="next_chunk", limit=50
        )
        prev_id = next((r.source_id for r in rels if r.target_id == memory_id), None)
        next_id = next((r.target_id for r in rels if r.source_id == memory_id), None)

        remaining = max_chars
        prev_text: str | None = None
        next_text: str | None = None
        if prev_id is not None and remaining > 0:
            try:
                txt = self._memory.get(prev_id).content[:remaining]
            except MemoryNotFoundError:
                prev_id = None
            else:
                prev_text = txt
                remaining -= len(txt)
        if next_id is not None and remaining > 0:
            try:
                txt = self._memory.get(next_id).content[:remaining]
            except MemoryNotFoundError:
                next_id = None
            else:
                next_text = txt
                remaining -= len(txt)
        return {
            "memory_id": memory_id,
            "previous_id": prev_id,
            "previous": prev_text,
            "next_id": next_id,
            "next": next_text,
            "total_chars": max_chars - remaining,
        }

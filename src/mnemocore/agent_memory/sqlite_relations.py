"""First-class bitemporal relations API over SQLite Schema v3 ``memory_relations``.

Pure stdlib, zero schema changes (``SCHEMA_VERSION == 3`` frozen). Preserves:
- Exact-scope isolation (enforced both in Python and by SQLite triggers)
- Half-open validity intervals ``[valid_from, valid_to)``
- Idempotent ``add_relation``
- Atomic ``supersede_relation`` at shared half-open boundary ``effective_at``
- Append-only content-free ``audit_journal`` entries on every mutation
- Physical GDPR erasure cascade (via ``ON DELETE CASCADE`` / ``erasure.py``)
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ._util import format_utc_micro
from .errors import MemoryConflictError, MemoryNotFoundError, ValidationError
from .hashchain import append_journal_entry
from .models import MAX_IDENTIFIER_LENGTH, MEMORY_ID_PATTERN, MemoryScope, utc_now
from .provenance import _sanitize_quarantine_reason
from .sqlite_codecs import _timestamp_from_input, _timestamp_from_storage
from .tx import write_tx

_RELATION_TYPE_RE = re.compile(r"^[a-z0-9][a-z0-9_:-]{0,63}$")
_SYSTEM_RELATION_TYPES = frozenset({"supersedes", "derived_from"})
_MAX_SQLITE_INTEGER = 2**63 - 1
_MAX_TIMELINE_LIMIT = 500


@dataclass(frozen=True, slots=True)
class MemoryRelation:
    """One bitemporal directed edge between two memories in the same scope."""

    id: str
    scope: MemoryScope
    source_id: str
    target_id: str
    relation_type: str
    valid_from: datetime | None
    valid_to: datetime | None
    confidence: float
    event_id: str
    created_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "scope_key": self.scope.scope_key,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type,
            "valid_from": self.valid_from.isoformat() if self.valid_from else None,
            "valid_to": self.valid_to.isoformat() if self.valid_to else None,
            "confidence": float(self.confidence),
            "event_id": self.event_id,
            "created_at": self.created_at.isoformat(),
        }


def _validate_id(value: str, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > MAX_IDENTIFIER_LENGTH
        or MEMORY_ID_PATTERN.fullmatch(value) is None
    ):
        raise ValidationError(f"{name} must be a valid non-empty identifier")
    return value


def _validate_relation_type(value: str) -> str:
    if not isinstance(value, str):
        raise ValidationError("relation_type must be a string")
    normalized = value.strip().lower()
    if not normalized or _RELATION_TYPE_RE.fullmatch(normalized) is None:
        raise ValidationError(
            "relation_type must be 1-64 lowercase alphanumeric/underscore/colon/hyphen characters"
        )
    if normalized in _SYSTEM_RELATION_TYPES:
        raise ValidationError(
            f"relation_type {normalized!r} is reserved for system-managed lineage"
        )
    return normalized


def _validate_confidence(confidence: float) -> float:
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0.0 <= confidence <= 1.0
    ):
        raise ValidationError("confidence must be a finite number in [0.0, 1.0]")
    return float(confidence)


def _normalize_optional_ts(value: datetime | str | None, name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValidationError(f"{name} must be timezone-aware")
        return format_utc_micro(value)
    return format_utc_micro(_timestamp_from_input(value, name))


def _normalize_required_ts(value: datetime | str, name: str) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValidationError(f"{name} must be timezone-aware")
        return format_utc_micro(value)
    parsed = _timestamp_from_input(value, name)
    if parsed is None:
        raise ValidationError(f"{name} is required")
    return format_utc_micro(parsed)


def _row_to_relation(row: Any, scope: MemoryScope) -> MemoryRelation:
    (
        rel_id,
        _scope_key,
        source_id,
        target_id,
        relation_type,
        raw_vf,
        raw_vt,
        confidence,
        event_id,
        raw_created,
    ) = row
    vf = _timestamp_from_storage(str(raw_vf), "valid_from") if raw_vf else None
    vt = _timestamp_from_storage(str(raw_vt), "valid_to") if raw_vt else None
    return MemoryRelation(
        id=str(rel_id),
        scope=scope,
        source_id=str(source_id),
        target_id=str(target_id),
        relation_type=str(relation_type),
        valid_from=vf,
        valid_to=vt,
        confidence=float(confidence),
        event_id=str(event_id),
        created_at=_timestamp_from_storage(str(raw_created), "created_at"),
    )


def _require_scoped_memory(
    conn: sqlite3.Connection, scope_key: str, memory_id: str, label: str
) -> None:
    row = conn.execute(
        "SELECT 1 FROM memories WHERE id = ? AND scope_key = ?",
        (memory_id, scope_key),
    ).fetchone()
    if row is None:
        raise MemoryNotFoundError(f"{label} memory {memory_id!r} not found in scope")


def _insert_event(
    conn: sqlite3.Connection,
    scope: MemoryScope,
    memory_id: str | None,
    event_type: str,
    payload: dict[str, Any],
    occurred_at: str,
) -> str:
    event_id = f"evt_{uuid4().hex}"
    conn.execute(
        """
        INSERT INTO memory_events (
            id, memory_id, scope_key, tenant_id, user_id, agent_id,
            project_id, session_id, event_type, payload_json,
            idempotency_key, occurred_at, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
        """,
        (
            event_id,
            memory_id,
            scope.scope_key,
            scope.tenant_id,
            scope.user_id,
            scope.agent_id,
            scope.project_id,
            scope.session_id,
            event_type,
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
            occurred_at,
            occurred_at,
        ),
    )
    return event_id


def add_relation_sync(
    connect_fn: Callable[[Path], sqlite3.Connection],
    path: Path,
    scope: MemoryScope,
    source_id: str,
    target_id: str,
    relation_type: str,
    *,
    valid_from: datetime | str | None = None,
    valid_to: datetime | str | None = None,
    confidence: float = 1.0,
    hmac_key: bytes | None = None,
) -> MemoryRelation:
    """Idempotently add a bitemporal directed relation within *scope*."""
    src = _validate_id(source_id, "source_id")
    dst = _validate_id(target_id, "target_id")
    if src == dst:
        raise ValidationError("source_id and target_id must be distinct")
    rel_type = _validate_relation_type(relation_type)
    conf = _validate_confidence(confidence)
    vf_iso = _normalize_optional_ts(valid_from, "valid_from")
    vt_iso = _normalize_optional_ts(valid_to, "valid_to")
    if vf_iso is not None and vt_iso is not None and vf_iso >= vt_iso:
        raise ValidationError("valid_from must be strictly earlier than valid_to")

    now_iso = format_utc_micro(utc_now())
    conn = connect_fn(path)
    try:
        with write_tx(conn, allow_nested=False):
            _require_scoped_memory(conn, scope.scope_key, src, "source")
            _require_scoped_memory(conn, scope.scope_key, dst, "target")

            existing = conn.execute(
                """
                SELECT id, scope_key, source_id, target_id, relation_type,
                       valid_from, valid_to, confidence, event_id, created_at
                FROM memory_relations
                WHERE scope_key = ?
                  AND source_id = ?
                  AND target_id = ?
                  AND relation_type = ?
                  AND valid_from IS ?
                  AND valid_to IS ?
                ORDER BY created_at ASC, id ASC
                LIMIT 1
                """,
                (scope.scope_key, src, dst, rel_type, vf_iso, vt_iso),
            ).fetchone()
            if existing is not None:
                return _row_to_relation(existing, scope)

            rel_id = f"rel_{uuid4().hex}"
            event_id = _insert_event(
                conn,
                scope,
                src,
                "relation_added",
                {
                    "relation_id": rel_id,
                    "source_id": src,
                    "target_id": dst,
                    "relation_type": rel_type,
                    "valid_from": vf_iso,
                    "valid_to": vt_iso,
                    "confidence": conf,
                },
                now_iso,
            )
            conn.execute(
                """
                INSERT INTO memory_relations (
                    id, scope_key, source_id, target_id, relation_type,
                    valid_from, valid_to, confidence, event_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rel_id,
                    scope.scope_key,
                    src,
                    dst,
                    rel_type,
                    vf_iso,
                    vt_iso,
                    conf,
                    event_id,
                    now_iso,
                ),
            )
            append_journal_entry(
                conn,
                scope_key=scope.scope_key,
                event_type="relation_added",
                memory_id=src,
                payload={
                    "relation_id": rel_id,
                    "source_id": src,
                    "target_id": dst,
                    "relation_type": rel_type,
                },
                hmac_key=hmac_key,
            )
            row = conn.execute(
                """
                SELECT id, scope_key, source_id, target_id, relation_type,
                       valid_from, valid_to, confidence, event_id, created_at
                FROM memory_relations WHERE id = ?
                """,
                (rel_id,),
            ).fetchone()
            assert row is not None
            return _row_to_relation(row, scope)
    finally:
        conn.close()


def invalidate_relation_sync(
    connect_fn: Callable[[Path], sqlite3.Connection],
    path: Path,
    scope: MemoryScope,
    relation_id: str,
    *,
    effective_at: datetime | str,
    reason: str | None = None,
    hmac_key: bytes | None = None,
) -> MemoryRelation:
    """Close a relation at half-open boundary ``valid_to = effective_at``.

    *reason* is stored in the relation's event, not in the audit journal, which
    must stay free of text that physical erasure could not remove.
    """
    rid = _validate_id(relation_id, "relation_id")
    eff_iso = _normalize_required_ts(effective_at, "effective_at")
    clean_reason = _sanitize_quarantine_reason(reason)

    now_iso = format_utc_micro(utc_now())
    conn = connect_fn(path)
    try:
        with write_tx(conn, allow_nested=False):
            row = conn.execute(
                """
                SELECT id, scope_key, source_id, target_id, relation_type,
                       valid_from, valid_to, confidence, event_id, created_at
                FROM memory_relations
                WHERE id = ? AND scope_key = ?
                """,
                (rid, scope.scope_key),
            ).fetchone()
            if row is None:
                raise MemoryNotFoundError(f"relation {rid!r} not found in scope")
            row_source_id = str(row[2])
            row_rel_type = str(row[4])
            if row_rel_type in _SYSTEM_RELATION_TYPES:
                raise MemoryConflictError(
                    f"system-managed relation {row_rel_type!r} cannot be invalidated directly"
                )
            old_vf = str(row[5]) if row[5] is not None else None
            old_vt = str(row[6]) if row[6] is not None else None
            if old_vf is not None and eff_iso <= old_vf:
                raise MemoryConflictError(
                    "effective_at must be strictly later than relation valid_from"
                )
            if old_vt is not None and old_vt <= eff_iso:
                raise MemoryConflictError(
                    "relation is already invalidated at or before effective_at"
                )

            _insert_event(
                conn,
                scope,
                row_source_id,
                "relation_invalidated",
                {
                    "relation_id": rid,
                    "valid_to": eff_iso,
                    **({} if clean_reason is None else {"reason": clean_reason}),
                },
                now_iso,
            )
            conn.execute(
                "UPDATE memory_relations SET valid_to = ? WHERE id = ? AND scope_key = ?",
                (eff_iso, rid, scope.scope_key),
            )
            append_journal_entry(
                conn,
                scope_key=scope.scope_key,
                event_type="relation_invalidated",
                memory_id=row_source_id,
                payload={"relation_id": rid, "valid_to": eff_iso},
                hmac_key=hmac_key,
            )
            updated = conn.execute(
                """
                SELECT id, scope_key, source_id, target_id, relation_type,
                       valid_from, valid_to, confidence, event_id, created_at
                FROM memory_relations WHERE id = ?
                """,
                (rid,),
            ).fetchone()
            assert updated is not None
            return _row_to_relation(updated, scope)
    finally:
        conn.close()


def supersede_relation_sync(
    connect_fn: Callable[[Path], sqlite3.Connection],
    path: Path,
    scope: MemoryScope,
    relation_id: str,
    *,
    new_target_id: str,
    effective_at: datetime | str,
    relation_type: str | None = None,
    confidence: float = 1.0,
    hmac_key: bytes | None = None,
) -> tuple[MemoryRelation, MemoryRelation]:
    """Atomically close *relation_id* at ``effective_at`` and open its replacement.

    The replacement ends when the old relation would have ended.
    """
    rid = _validate_id(relation_id, "relation_id")
    new_dst = _validate_id(new_target_id, "new_target_id")
    eff_iso = _normalize_required_ts(effective_at, "effective_at")
    conf = _validate_confidence(confidence)
    explicit_type = (
        _validate_relation_type(relation_type) if relation_type is not None else None
    )

    now_iso = format_utc_micro(utc_now())
    conn = connect_fn(path)
    try:
        with write_tx(conn, allow_nested=False):
            row = conn.execute(
                """
                SELECT id, scope_key, source_id, target_id, relation_type,
                       valid_from, valid_to, confidence, event_id, created_at
                FROM memory_relations
                WHERE id = ? AND scope_key = ?
                """,
                (rid, scope.scope_key),
            ).fetchone()
            if row is None:
                raise MemoryNotFoundError(f"relation {rid!r} not found in scope")
            old_type = str(row[4])
            if old_type in _SYSTEM_RELATION_TYPES:
                raise MemoryConflictError(
                    f"system-managed relation {old_type!r} cannot be superseded directly"
                )
            src = str(row[2])
            if src == new_dst:
                raise ValidationError("source_id and new_target_id must be distinct")
            _require_scoped_memory(conn, scope.scope_key, new_dst, "new_target")

            old_vf = str(row[5]) if row[5] is not None else None
            old_vt = str(row[6]) if row[6] is not None else None
            if old_vf is not None and eff_iso <= old_vf:
                raise MemoryConflictError(
                    "effective_at must be strictly later than relation valid_from"
                )
            if old_vt is not None and old_vt <= eff_iso:
                raise MemoryConflictError(
                    "relation is already closed at or before effective_at"
                )

            next_type = explicit_type if explicit_type is not None else old_type
            new_rel_id = f"rel_{uuid4().hex}"
            event_id = _insert_event(
                conn,
                scope,
                src,
                "relation_superseded",
                {
                    "previous_relation_id": rid,
                    "new_relation_id": new_rel_id,
                    "source_id": src,
                    "new_target_id": new_dst,
                    "relation_type": next_type,
                    "effective_at": eff_iso,
                    **({} if old_vt is None else {"valid_to": old_vt}),
                },
                now_iso,
            )
            conn.execute(
                "UPDATE memory_relations SET valid_to = ? WHERE id = ? AND scope_key = ?",
                (eff_iso, rid, scope.scope_key),
            )
            conn.execute(
                """
                INSERT INTO memory_relations (
                    id, scope_key, source_id, target_id, relation_type,
                    valid_from, valid_to, confidence, event_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_rel_id,
                    scope.scope_key,
                    src,
                    new_dst,
                    next_type,
                    eff_iso,
                    old_vt,
                    conf,
                    event_id,
                    now_iso,
                ),
            )
            append_journal_entry(
                conn,
                scope_key=scope.scope_key,
                event_type="relation_superseded",
                memory_id=src,
                payload={
                    "previous_relation_id": rid,
                    "new_relation_id": new_rel_id,
                    "effective_at": eff_iso,
                },
                hmac_key=hmac_key,
            )
            closed_row = conn.execute(
                """
                SELECT id, scope_key, source_id, target_id, relation_type,
                       valid_from, valid_to, confidence, event_id, created_at
                FROM memory_relations WHERE id = ?
                """,
                (rid,),
            ).fetchone()
            opened_row = conn.execute(
                """
                SELECT id, scope_key, source_id, target_id, relation_type,
                       valid_from, valid_to, confidence, event_id, created_at
                FROM memory_relations WHERE id = ?
                """,
                (new_rel_id,),
            ).fetchone()
            assert closed_row is not None and opened_row is not None
            return _row_to_relation(closed_row, scope), _row_to_relation(
                opened_row, scope
            )
    finally:
        conn.close()


def relation_timeline_sync(
    connect_fn: Callable[[Path], sqlite3.Connection],
    path: Path,
    scope: MemoryScope,
    *,
    memory_id: str | None = None,
    relation_type: str | None = None,
    valid_at: datetime | str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[MemoryRelation, ...]:
    """Return a paginated, exact-scope bitemporal relation timeline."""
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= _MAX_TIMELINE_LIMIT
    ):
        raise ValidationError(f"limit must be an integer in [1, {_MAX_TIMELINE_LIMIT}]")
    if (
        isinstance(offset, bool)
        or not isinstance(offset, int)
        or not 0 <= offset <= _MAX_SQLITE_INTEGER
    ):
        raise ValidationError("offset must be a non-negative 64-bit integer")

    clauses = ["scope_key = ?"]
    params: list[Any] = [scope.scope_key]
    if memory_id is not None:
        mid = _validate_id(memory_id, "memory_id")
        clauses.append("(source_id = ? OR target_id = ?)")
        params.extend((mid, mid))
    if relation_type is not None:
        if not isinstance(relation_type, str):
            raise ValidationError("relation_type must be a string")
        rt = relation_type.strip().lower()
        if not rt or _RELATION_TYPE_RE.fullmatch(rt) is None:
            raise ValidationError("relation_type contains invalid characters")
        clauses.append("relation_type = ?")
        params.append(rt)
    if valid_at is not None:
        va_iso = _normalize_required_ts(valid_at, "valid_at")
        clauses.append(
            "(valid_from IS NULL OR valid_from <= ?) AND (valid_to IS NULL OR valid_to > ?)"
        )
        params.extend((va_iso, va_iso))

    sql = (
        "SELECT id, scope_key, source_id, target_id, relation_type, "
        "valid_from, valid_to, confidence, event_id, created_at "
        "FROM memory_relations WHERE "
        + " AND ".join(clauses)
        + " ORDER BY COALESCE(valid_from, created_at) ASC, created_at ASC, id ASC "
        "LIMIT ? OFFSET ?"
    )
    params.extend((limit, offset))

    conn = connect_fn(path)
    try:
        rows = conn.execute(sql, tuple(params)).fetchall()
        return tuple(_row_to_relation(row, scope) for row in rows)
    finally:
        conn.close()

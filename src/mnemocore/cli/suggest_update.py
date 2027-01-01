"""Read-only correction proposals for explicit human review."""

from __future__ import annotations

import asyncio
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

from mnemocore._surface import serialize_scope
from mnemocore.agent_memory.admission import _normalize_text, records_valid_at
from mnemocore.agent_memory.client import AgentMemory
from mnemocore.agent_memory.conflicts import (
    POLARITY_INVERSION,
    STATEFUL_CONTRADICTION_KINDS,
    find_contradictions,
)
from mnemocore.agent_memory.earlier import EARLIER_VALUE_REASON, find_earlier_value
from mnemocore.agent_memory.errors import ValidationError
from mnemocore.agent_memory.models import (
    MAX_CONTENT_LENGTH,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    utc_now,
)
from mnemocore.agent_memory.schema import _is_up_to_date
from mnemocore.agent_memory.sqlite_codecs import _row_to_record
from mnemocore.agent_memory.sqlite_revision import (
    DEFAULT_MAX_LINEAGE_DEPTH,
    _compute_source_revisions,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore, _read_snapshot
from mnemocore.agent_memory.sqlite_writes import _bind_connection
from mnemocore.agent_memory.untrusted import escape_tags, escape_untrusted_line
from mnemocore.cli.doctor import _readonly_sqlite_uri

_T = TypeVar("_T")
_CANDIDATE_LIMIT = 32


def _reject_surrogates(value: str, label: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValidationError(
            f"{label} must not contain lone UTF-16 surrogates"
        ) from error


class _PreviewStore(SQLiteMemoryStore):
    """Keep the detector's recall and list workers on our read-only connection.

    The normal store opens a writable database per worker thread. This CLI
    owns one connection for one invocation and runs both reads on its thread.
    """

    def __init__(self, path: Path, conn: sqlite3.Connection) -> None:
        super().__init__(path)
        self._snapshot = conn

    async def _run(self, worker: Callable[..., _T], /, *args: Any, **kwargs: Any) -> _T:
        with _bind_connection(self._path, self._snapshot), _read_snapshot(self._path):
            try:
                return worker(self._path, *args, **kwargs)
            except UnicodeEncodeError as error:
                raise ValidationError(
                    "text must not contain lone UTF-16 surrogates"
                ) from error


async def _matches(
    conn: sqlite3.Connection, path: Path, scope: MemoryScope, content: str
) -> dict[str, str]:
    matches: dict[str, str] = {}
    candidates_by_id: dict[str, MemoryRecord] = {}
    search_kinds = tuple(sorted(STATEFUL_CONTRADICTION_KINDS, key=lambda k: k.value))
    async with AgentMemory(_PreviewStore(path, conn), scope) as memory:
        if re.search(r"\w", content):
            try:
                recall_hits = await memory.recall(
                    content,
                    kinds=search_kinds,
                    limit=_CANDIDATE_LIMIT,
                )
                for hit in recall_hits:
                    if (
                        hit.memory.scope == scope
                        and hit.memory.status is MemoryStatus.ACTIVE
                    ):
                        candidates_by_id[hit.memory.id] = hit.memory
            except ValidationError:
                pass
        for rec in await memory.list(
            status=MemoryStatus.ACTIVE,
            limit=_CANDIDATE_LIMIT,
        ):
            if rec.scope == scope and rec.kind in STATEFUL_CONTRADICTION_KINDS:
                candidates_by_id.setdefault(rec.id, rec)
    candidates = records_valid_at(candidates_by_id.values(), utc_now())
    # FACT also compares decisions. Preferences and procedures only
    # compare against their own kind.
    for kind in (MemoryKind.FACT, MemoryKind.PREFERENCE, MemoryKind.PROCEDURE):
        for match in find_contradictions(content, candidates, kind=kind):
            if match.reason == POLARITY_INVERSION:
                matches[match.memory_id] = match.reason
    earlier = find_earlier_value(content, candidates)
    if earlier is not None:
        # A copy of the old text is as much out of date as the newest one.
        stated = _normalize_text(earlier.content)
        for record in candidates:
            if _normalize_text(record.content) == stated:
                matches[record.id] = EARLIER_VALUE_REASON
    return matches


def _current(
    conn: sqlite3.Connection, path: Path, scope: MemoryScope, mid: str, now: datetime
) -> MemoryRecord | None:
    try:
        row = conn.execute(
            "SELECT * FROM memories WHERE scope_key = ? AND id = ? AND status = 'active'",
            (scope.scope_key, mid),
        ).fetchone()
    except UnicodeEncodeError as error:
        raise ValidationError(
            "previous_id must not contain lone UTF-16 surrogates"
        ) from error
    if row is None:
        return None
    record = _row_to_record(path, row, expected_scope=scope)
    if record.scope != scope or record.kind == MemoryKind.EPISODE:
        return None
    return record if records_valid_at((record,), now) else None


def preview(
    db_path: str | Path, scope: MemoryScope, content: str, *, previous_id: str | None
) -> dict[str, Any]:
    """Report one candidate or abstain. Never infer a replacement from a fragment."""
    _reject_surrogates(content, "content")
    if previous_id is not None:
        _reject_surrogates(previous_id, "previous_id")
    if not content.strip() or len(content) > MAX_CONTENT_LENGTH:
        raise ValueError(
            f"Provide a nonblank correction up to {MAX_CONTENT_LENGTH} characters."
        )
    proposed = escape_untrusted_line(content)
    if not proposed.strip():
        raise ValueError("Provide a visible correction.")
    path = Path(db_path)
    with closing(
        sqlite3.connect(_readonly_sqlite_uri(path), uri=True, timeout=2)
    ) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        if not _is_up_to_date(conn, require_optional_indexes=False):
            raise ValueError("The database needs a schema update before preview.")
        now = utc_now()
        reasons = (
            {previous_id: "explicit_previous_id"}
            if previous_id is not None
            else asyncio.run(_matches(conn, path, scope, content))
        )
        current = [
            record
            for mid in reasons
            if (record := _current(conn, path, scope, mid, now)) is not None
        ]
        if previous_id is not None and not current:
            raise ValueError(
                "No current, replaceable memory with this ID in this scope."
            )
        result: dict[str, Any] = {
            "scope": serialize_scope(scope),
            "requires_approval": True,
            "applied": False,
            "proposed_content": proposed,
            "candidate_ids": [record.id for record in current],
        }
        if len(current) != 1:
            return {
                **result,
                "status": "needs_previous_id",
                "reason": "multiple_matches" if current else "no_match",
                "next_step": "Specify --previous-id with the exact ID to review.",
            }
        prior = current[0]
        revision = _compute_source_revisions(
            conn, scope.scope_key, [prior.id], DEFAULT_MAX_LINEAGE_DEPTH
        )[prior.id]
        return {
            **result,
            "status": "review_required",
            "reason": reasons[prior.id],
            "previous_id": prior.id,
            "previous_content": escape_untrusted_line(prior.content),
            "source_revised_since_derivation": revision.source_revised_since_derivation,
            "eligibility_changed_since_review": revision.eligibility_changed_since_review,
            "next_step": (
                "Check the previous memory and its sources. Only after approval, "
                "use supersede with the ID and a complete new statement in this scope."
            ),
        }


def format_preview(result: dict[str, Any]) -> list[str]:
    scope = {
        key: escape_untrusted_line(value or "-")
        for key, value in result["scope"].items()
    }
    lines = [
        "Review only. No changes made.",
        f"Scope: tenant={scope['tenant_id']} user={scope['user_id']} "
        f"agent={scope['agent_id']} workspace={scope['project_id']}",
        f"Reason: {result['reason'].replace('_', ' ')}",
    ]
    if result["candidate_ids"]:
        lines.append("Candidate IDs: " + ", ".join(result["candidate_ids"]))
    if result.get("source_revised_since_derivation"):
        lines.append("Warning: sources revised since derivation or unavailable.")
    if result.get("eligibility_changed_since_review"):
        lines.append("Warning: source eligibility changed since review.")
    lines.append("<<<UNTRUSTED_STORED_CONTENT:UPDATE_PREVIEW>>>")
    if "previous_content" in result:
        lines.append(
            "Previous: "
            + escape_tags(escape_untrusted_line(result["previous_content"]))
        )
    lines.append(
        "Proposed: " + escape_tags(escape_untrusted_line(result["proposed_content"]))
    )
    lines.append("<<<END_UNTRUSTED_STORED_CONTENT>>>")
    lines.append(result["next_step"])
    return lines

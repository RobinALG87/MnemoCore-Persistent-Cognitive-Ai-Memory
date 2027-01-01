"""Read-only, content-free findings for an exact scope in doctor's snapshot."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

from mnemocore.agent_memory._util import iter_chunks
from mnemocore.agent_memory.admission import _normalize_text, records_valid_at
from mnemocore.agent_memory.conflicts import (
    POLARITY_INVERSION,
    STATEFUL_CONTRADICTION_KINDS,
    find_contradictions,
)
from mnemocore.agent_memory.earlier import EARLIER_VALUE_REASON, find_earlier_value
from mnemocore.agent_memory.errors import ScopeError
from mnemocore.agent_memory.models import MemoryRecord, MemoryScope, utc_now
from mnemocore.agent_memory.sqlite_codecs import _row_to_record
from mnemocore.agent_memory.sqlite_revision import (
    DEFAULT_MAX_LINEAGE_DEPTH,
    _compute_source_revisions,
)

# Pairwise comparisons are quadratic. Never truncate a statement before testing
# it, since the omitted tail could reverse its meaning.
_CONFLICT_RECORD_LIMIT = 64
_CONFLICT_CHAR_LIMIT = 2048
_EXAMPLES_PER_ACTION = 5
_IDS_PER_GROUP = 8


def _indexed_ids(conn: sqlite3.Connection, scope: MemoryScope) -> set[str]:
    # memory_id is unindexed in FTS5. Scan once and look up the owner by its
    # primary key, including older databases with non-deterministic FTS rowids.
    return {
        row[0]
        for row in conn.execute(
            """
            SELECT m.id FROM memory_fts AS f CROSS JOIN memories AS m
              ON m.id = f.memory_id
            WHERE +m.scope_key = ? AND +m.status = 'active' AND m.content = f.content
            """,
            (scope.scope_key,),
        )
    }


def scan_memory_care(
    conn: sqlite3.Connection, path: Path, scope: MemoryScope
) -> dict[str, Any]:
    """Inspect active records. Only compare statements valid at the same instant."""
    now = utc_now()
    active_ids: list[str] = []
    current: list[str] = []
    groups: dict[tuple[str, bytes], list[str]] = {}
    candidates: list[MemoryRecord] = []
    eligible = missing = too_long = 0
    suggestions: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    def suggest(action: str, reason: str, ids: list[str]) -> None:
        counts[action] = counts.get(action, 0) + 1
        if counts[action] <= _EXAMPLES_PER_ACTION:
            suggestions.append(
                {
                    "action": action,
                    "reason": reason,
                    "memory_ids": ids[:_IDS_PER_GROUP],
                    "ids_omitted": max(0, len(ids) - _IDS_PER_GROUP),
                }
            )

    for row in conn.execute(
        """
        SELECT * FROM memories WHERE scope_key = ? AND status = 'active'
        ORDER BY observed_at DESC, id ASC
        """,
        (scope.scope_key,),
    ):
        record = _row_to_record(path, row, expected_scope=scope)
        if record.scope != scope:
            raise ScopeError("inconsistent memory scope")
        active_ids.append(record.id)
        if not records_valid_at((record,), now):
            continue
        current.append(record.id)
        digest = hashlib.sha256(_normalize_text(record.content).encode()).digest()
        groups.setdefault((record.kind.value, digest), []).append(record.id)
        if record.kind in STATEFUL_CONTRADICTION_KINDS:
            if len(record.content) > _CONFLICT_CHAR_LIMIT:
                too_long += 1
            else:
                eligible += 1
                if len(candidates) < _CONFLICT_RECORD_LIMIT:
                    candidates.append(record)

    indexed = _indexed_ids(conn, scope) if active_ids else set()
    for mid in active_ids:
        if mid not in indexed:
            missing += 1
            suggest("review_index", "missing_or_mismatched_fts_row", [mid])

    stale = changed = 0
    for chunk in iter_chunks(current):
        revisions = _compute_source_revisions(
            conn, scope.scope_key, chunk, DEFAULT_MAX_LINEAGE_DEPTH
        )
        for mid, revision in revisions.items():
            # Never include ancestor IDs. An unavailable source might be out
            # of scope, forgotten, erased or quarantined.
            if revision.source_revised_since_derivation:
                stale += 1
                if revision.unavailable_source_ids:
                    suggest("review_sources", "source_unavailable", [mid])
                else:
                    suggest(
                        "review_for_revalidation",
                        "source_revised_or_depth_limit",
                        [mid],
                    )
            elif revision.eligibility_changed_since_review:
                changed += 1
                suggest("review_sources", "eligibility_changed_since_review", [mid])

    for ids in groups.values():
        if len(ids) > 1:
            suggest("review_duplicates", "same_kind_and_normalized_text", ids)
    for i, newer in enumerate(candidates):
        older = candidates[i + 1 :]
        earlier = find_earlier_value(newer.content, older)
        if earlier is not None:
            suggest(
                "review_contradiction", EARLIER_VALUE_REASON, [newer.id, earlier.id]
            )
        for match in find_contradictions(newer.content, older, kind=newer.kind):
            if match.reason == POLARITY_INVERSION and (
                earlier is None or match.memory_id != earlier.id
            ):
                suggest(
                    "review_contradiction", match.reason, [newer.id, match.memory_id]
                )

    return {
        "active_indexed": len(indexed),
        "active_missing_from_index": missing,
        "current_records": len(current),
        "stale_derived": stale,
        "eligibility_changed_since_review": changed,
        "lineage_depth_limit": DEFAULT_MAX_LINEAGE_DEPTH,
        "duplicate_groups": counts.get("review_duplicates", 0),
        "potential_contradictions": counts.get("review_contradiction", 0),
        "contradiction_records_checked": len(candidates),
        "contradiction_records_eligible": eligible,
        "contradiction_records_too_long": too_long,
        "contradiction_char_limit": _CONFLICT_CHAR_LIMIT,
        "requires_approval": True,
        "suggestions": suggestions,
        "suggestions_omitted": sum(counts.values()) - len(suggestions),
    }

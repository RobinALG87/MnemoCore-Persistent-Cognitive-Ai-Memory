"""SQLite read-only batch observation of derived-memory inputs.

One read transaction (a single WAL snapshot) resolves, for every requested id
in one exact scope: the subject row, its effective transitive ancestors (the
same transparent-predecessor lineage ``source_revisions()`` walks), the
current supersession head of each ancestor, the native verdict, the latest
live revalidation, eligibility history from the hash-chained audit journal and
the journal head itself. Nothing is written; no stitching of separate
``get()`` / ``source_revisions()`` calls is involved.

What the audit journal can prove
--------------------------------
Every ``remember`` / ``supersede`` (mint), ``quarantine``, ``restore``,
``forget``, ``revalidate`` and ``erase`` appends one entry to the scope's
append-only, hash-chained journal with a per-scope monotonic ``seq``. So, for
a memory minted in this database, the journal establishes every eligibility
change of its sources *after* its derivation, and every change after a
review. It cannot establish history before a bundle import (imported rows
have no per-memory mint entry) or for legacy rows written before the journal
existed: those report ``None`` (unknown), never ``False``.

Keeps ``SCHEMA_VERSION == 3``: no new tables, columns or indexes.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ._util import iter_chunks
from .canonical import canonical_sha256
from .errors import StorageError, ValidationError
from .hashchain import REVALIDATED_EVENT_TYPE, _erased_memory_ids
from .models import MemoryEventType, MemoryScope, MemoryStatus, SourceRevision
from .observation import (
    MemoryInputObservation,
    MemoryInputObservations,
    SourceObservation,
    quarantine_reason_code,
)
from .sqlite_revision import (
    DEFAULT_MAX_LINEAGE_DEPTH,
    _Lineage,
    _LineageGraph,
    _live_revalidations,
    _normalize_memory_ids,
    _placeholders,
    _source_revision_verdicts,
    _validate_max_depth,
    _walk_lineages,
)
from .sqlite_writes import _connection_scope

#: Upper bound on distinct ids per call; larger batches must be split.
MAX_OBSERVATION_IDS = 1000

_ACTIVE = MemoryStatus.ACTIVE.value
_QUARANTINED = MemoryStatus.QUARANTINED.value
_FORGOTTEN = MemoryStatus.FORGOTTEN.value
_CONTRADICTED = MemoryStatus.CONTRADICTED.value
# Head statuses that are a conclusive observation (positive or negative).
_CONCLUSIVE_HEAD_STATUSES = frozenset(
    {_ACTIVE, _QUARANTINED, _FORGOTTEN, _CONTRADICTED}
)
_MINT_EVENTS = frozenset(
    {MemoryEventType.REMEMBERED.value, MemoryEventType.SUPERSEDED.value}
)
_ELIGIBILITY_EVENTS = frozenset(
    {
        MemoryEventType.QUARANTINED.value,
        MemoryEventType.RESTORED.value,
        MemoryEventType.FORGOTTEN.value,
    }
)


@dataclass
class _JournalView:
    """Per-memory journal facts since each memory's last erasure."""

    head_seq: int = 0
    mint_seq: dict[str, int] = field(default_factory=dict)
    eligibility: dict[str, list[int]] = field(default_factory=dict)
    review: dict[str, tuple[int, str]] = field(default_factory=dict)

    def generation(self, memory_id: Optional[str]) -> Optional[int]:
        """Eligibility events since mint; ``None`` when the mint is not journaled."""
        if memory_id is None or memory_id not in self.mint_seq:
            return None
        return len(self.eligibility.get(memory_id, ()))

    def changed_after(self, memory_ids: Iterable[Optional[str]], seq: int) -> bool:
        return any(
            event > seq
            for memory_id in memory_ids
            if memory_id is not None
            for event in self.eligibility.get(memory_id, ())
        )


def _read_journal(
    connection: sqlite3.Connection, scope_key: str, memory_ids: Iterable[str]
) -> _JournalView:
    """One ordered pass over the scope's journal for the ids of interest.

    Mirrors :func:`hashchain._revalidation_anchors`: an ``erased`` entry
    discards everything known about the ids it names, so a re-imported id
    starts with no mint, no eligibility history and no review.
    """
    row = connection.execute(
        "SELECT MAX(seq) FROM audit_journal WHERE scope_key = ?", (scope_key,)
    ).fetchone()
    view = _JournalView(head_seq=int(row[0]) if row and row[0] is not None else 0)
    wanted = set(memory_ids)
    if not wanted:
        return view
    event_types = sorted(
        _MINT_EVENTS | _ELIGIBILITY_EVENTS | {REVALIDATED_EVENT_TYPE, "erased"}
    )
    for seq, event_type, memory_id, entry_id, payload_json in connection.execute(
        f"""
        SELECT seq, event_type, memory_id, entry_id, payload_json
        FROM audit_journal
        WHERE scope_key = ? AND event_type IN ({_placeholders(event_types)})
        ORDER BY seq
        """,
        (scope_key, *event_types),
    ):
        if event_type == "erased":
            erased = set(_erased_memory_ids(payload_json))
            if memory_id is not None:
                erased.add(str(memory_id))
            for erased_id in erased & wanted:
                view.mint_seq.pop(erased_id, None)
                view.eligibility.pop(erased_id, None)
                view.review.pop(erased_id, None)
            continue
        if memory_id is None or str(memory_id) not in wanted:
            continue
        memory_id = str(memory_id)
        if event_type in _MINT_EVENTS:
            view.mint_seq.setdefault(memory_id, int(seq))
        elif event_type in _ELIGIBILITY_EVENTS:
            view.eligibility.setdefault(memory_id, []).append(int(seq))
        else:
            view.review[memory_id] = (int(seq), str(entry_id))
    return view


def _quarantine_reasons(
    connection: sqlite3.Connection, scope_key: str, memory_ids: Iterable[str]
) -> dict[str, str]:
    """Latest quarantine reason code per id (allowlisted, never free text)."""
    reasons: dict[str, str] = {}
    for chunk in iter_chunks(sorted(set(memory_ids))):
        for memory_id, payload_json in connection.execute(
            f"""
            SELECT memory_id, payload_json FROM memory_events
            WHERE scope_key = ? AND event_type = ?
              AND memory_id IN ({_placeholders(chunk)})
            ORDER BY occurred_at, id
            """,
            (scope_key, MemoryEventType.QUARANTINED.value, *chunk),
        ):
            try:
                payload = json.loads(payload_json)
            except (TypeError, ValueError):
                payload = None
            reason = payload.get("reason") if isinstance(payload, dict) else None
            reasons[str(memory_id)] = quarantine_reason_code(reason)
    return reasons


def _has_cycle(graph: _LineageGraph, root: str, lineage: _Lineage) -> bool:
    """Whether the walked lineage (root included) contains a derivation cycle.

    A shared ancestor (diamond) is not a cycle; only an edge back to a node on
    the current DFS path is.
    """
    nodes = set(lineage.ancestors) | {root}
    state: dict[str, int] = {}  # 1 = on path, 2 = done
    for start in sorted(nodes):
        if start in state:
            continue
        stack: list[tuple[str, Iterable[str]]] = [
            (start, iter(sorted(set(graph.parents.get(start, ())) & nodes)))
        ]
        state[start] = 1
        while stack:
            node, parents = stack[-1]
            advanced = False
            for parent in parents:
                if state.get(parent) == 1:
                    return True
                if parent not in state:
                    state[parent] = 1
                    stack.append(
                        (
                            parent,
                            iter(sorted(set(graph.parents.get(parent, ())) & nodes)),
                        )
                    )
                    advanced = True
                    break
            if not advanced:
                state[node] = 2
                stack.pop()
    return False


def _observe_one(
    memory_id: str,
    graph: _LineageGraph,
    lineage: _Lineage,
    heads: Mapping[str, Optional[str]],
    verdict: SourceRevision,
    journal: _JournalView,
    reasons: Mapping[str, str],
) -> MemoryInputObservation:
    record_status = graph.status[memory_id]
    ancestors = sorted(lineage.ancestors)
    mint = journal.mint_seq.get(memory_id)

    sources: list[SourceObservation] = []
    for ancestor in ancestors:
        status = graph.status.get(ancestor)
        present = status is not None
        head = heads.get(ancestor) if present else None
        head_status = graph.status.get(head) if head is not None else None
        checked = head is not None and head_status in _CONCLUSIVE_HEAD_STATUSES
        sources.append(
            SourceObservation(
                source_id=ancestor,
                depth=lineage.depths.get(ancestor, 1),
                present=present,
                status=status,
                current_revision_id=head,
                current_revision_status=head_status,
                revision_matches=None if head is None else head == ancestor,
                eligibility_generation=journal.generation(head),
                eligibility_changed_since_derivation=(
                    None
                    if mint is None or not present
                    else (
                        True
                        if journal.changed_after({ancestor, head}, mint)
                        else (None if head is None else False)
                    )
                ),
                quarantine_reason=(
                    reasons.get(head, "unspecified")
                    if head is not None and head_status == _QUARANTINED
                    else None
                ),
                checked=checked,
            )
        )

    def ids(predicate: Any) -> tuple[str, ...]:
        return tuple(entry.source_id for entry in sources if predicate(entry))

    changed = ids(lambda e: e.revision_matches is False)
    quarantined = ids(lambda e: e.checked and e.current_revision_status == _QUARANTINED)
    revoked = ids(lambda e: e.checked and e.current_revision_status == _FORGOTTEN)
    conflicted = ids(lambda e: e.checked and e.current_revision_status == _CONTRADICTED)
    unchecked = ids(lambda e: not e.checked)
    missing = ids(lambda e: not e.present)
    truncated = tuple(sorted(lineage.truncated_at))
    cycle = _has_cycle(graph, memory_id, lineage)
    derived = bool(ancestors)
    lineage_complete = not truncated and not cycle and not unchecked
    required_count = None if truncated or missing else len(ancestors)

    if changed:
        origin_matches: Optional[bool] = False
    elif lineage_complete:
        origin_matches = True
    else:
        origin_matches = None

    source_changes = [e.eligibility_changed_since_derivation for e in sources]
    if any(change is True for change in source_changes):
        eligibility_changed: Optional[bool] = True
    elif not lineage_complete or any(change is None for change in source_changes):
        eligibility_changed = None
    else:
        eligibility_changed = False

    review = journal.review.get(memory_id)
    if review is None:
        changed_since_review: Optional[bool] = None
    else:
        touched = {memory_id, *ancestors, *(e.current_revision_id for e in sources)}
        if journal.changed_after(touched, review[0]):
            changed_since_review = True
        else:
            changed_since_review = False if lineage_complete else None
    review_current = (
        verdict.revalidated
        and lineage_complete
        and changed_since_review is False
        and record_status == _ACTIVE
    )
    generation = journal.generation(memory_id)

    if record_status == _QUARANTINED:
        status = "quarantined"
    elif record_status != _ACTIVE:
        status = "inactive"
    elif quarantined:
        status = "quarantined"
    elif revoked:
        status = "revoked"
    elif conflicted:
        status = "conflict"
    elif not lineage_complete:
        status = "unknown"
    elif review_current:
        status = "revalidated"
    elif (
        changed
        or eligibility_changed
        or changed_since_review is True
        or verdict.source_revised_since_derivation
    ):
        status = "stale"
    elif eligibility_changed is None:
        status = "unknown"
    else:
        status = "current"

    codes: set[str] = set()
    if record_status == _QUARANTINED:
        codes.add("RECORD_QUARANTINED")
    elif record_status != _ACTIVE:
        codes.add("RECORD_INACTIVE")
    elif generation:
        codes.add("RECORD_ELIGIBILITY_CHANGED")
    for flag, code in (
        (changed, "SOURCE_REVISED"),
        (quarantined, "SOURCE_QUARANTINED"),
        (revoked, "SOURCE_REVOKED"),
        (conflicted, "SOURCE_CONFLICTED"),
        (missing, "SOURCE_MISSING"),
        (len(unchecked) > len(missing), "SOURCE_REVISION_AMBIGUOUS"),
        (truncated, "LINEAGE_DEPTH_EXCEEDED"),
        (cycle, "LINEAGE_CYCLE"),
        (derived and mint is None, "ELIGIBILITY_HISTORY_UNKNOWN"),
        (review is not None and not verdict.revalidated, "REVIEW_NOT_CURRENT"),
        (changed_since_review is True, "REVIEW_PREDATES_ELIGIBILITY_CHANGE"),
    ):
        if flag:
            codes.add(code)
    if any(
        e.eligibility_changed_since_derivation and e.current_revision_status == _ACTIVE
        for e in sources
    ):
        codes.add("SOURCE_ELIGIBILITY_CHANGED")

    if record_status == _QUARANTINED:
        quarantine_reason: Optional[str] = reasons.get(memory_id, "unspecified")
    elif quarantined:
        quarantine_reason = sources[ancestors.index(quarantined[0])].quarantine_reason
    else:
        quarantine_reason = None

    enumerated = required_count is not None and not cycle
    return MemoryInputObservation(
        memory_id=memory_id,
        available=True,
        status=status,
        record_status=record_status,
        current_revision_id=heads.get(memory_id),
        derived=derived,
        origin_matches_current=origin_matches,
        eligibility_changed_since_derivation=(
            eligibility_changed if derived else False
        ),
        source_revised_since_derivation=verdict.source_revised_since_derivation,
        stale_source_ids=verdict.stale_source_ids,
        unavailable_source_ids=verdict.unavailable_source_ids,
        revalidated=verdict.revalidated,
        review_recorded=review is not None,
        review_ref=None if review is None else review[1],
        review_current=review_current,
        eligibility_changed_since_review=changed_since_review,
        eligibility_generation=generation,
        lineage_complete=lineage_complete,
        required_count=required_count,
        checked_count=len(ancestors) - len(unchecked),
        unchecked_ids=unchecked,
        changed_ids=changed,
        quarantined_ids=quarantined,
        revoked_ids=revoked,
        conflicted_ids=conflicted,
        truncated_at_ids=truncated,
        cycle_detected=cycle,
        quarantine_reason=quarantine_reason,
        origin_ref=(canonical_sha256({"sources": ancestors}) if enumerated else None),
        dependency_revision=(
            canonical_sha256(
                {
                    "heads": [
                        list(head)
                        for head in sorted(
                            {
                                (
                                    e.current_revision_id,
                                    e.current_revision_status,
                                    e.eligibility_generation,
                                )
                                for e in sources
                            },
                            key=repr,
                        )
                    ]
                }
            )
            if lineage_complete
            else None
        ),
        reason_codes=tuple(codes),
        sources=tuple(sources),
    )


def _observe_in_snapshot(
    connection: sqlite3.Connection,
    scope_key: str,
    memory_ids: Sequence[str],
    max_depth: int,
) -> MemoryInputObservations:
    graph = _LineageGraph(connection, scope_key)
    lineages = _walk_lineages(graph, memory_ids, max_depth)
    ancestors = set().union(*(lineage.ancestors for lineage in lineages.values()))
    heads = graph.heads(sorted(ancestors | set(lineages)))
    derived = [memory_id for memory_id, lin in lineages.items() if lin.ancestors]
    verdicts = _source_revision_verdicts(
        graph, lineages, heads, _live_revalidations(connection, scope_key, derived)
    )
    relevant = set(lineages) | ancestors | {h for h in heads.values() if h}
    journal = _read_journal(connection, scope_key, relevant)
    reasons = _quarantine_reasons(
        connection,
        scope_key,
        (m for m in relevant if graph.status.get(m) == _QUARANTINED),
    )
    observations = tuple(
        (
            _observe_one(
                memory_id,
                graph,
                lineages[memory_id],
                heads,
                verdicts[memory_id],
                journal,
                reasons,
            )
            if memory_id in lineages
            else MemoryInputObservation.unavailable(memory_id)
        )
        for memory_id in memory_ids
    )
    return MemoryInputObservations(
        journal_seq=journal.head_seq, max_depth=max_depth, observations=observations
    )


def _compute_memory_input_observations(
    connection: sqlite3.Connection,
    scope_key: str,
    memory_ids: Sequence[str],
    max_depth: int,
) -> MemoryInputObservations:
    """Observe *memory_ids* inside one read transaction on *connection*.

    An already-open transaction is reused (its snapshot is the caller's);
    otherwise one is opened and rolled back, so nothing is ever written and a
    read-only connection works.
    """
    own_transaction = not connection.in_transaction
    if own_transaction:
        connection.execute("BEGIN")
    try:
        return _observe_in_snapshot(connection, scope_key, memory_ids, max_depth)
    finally:
        if own_transaction and connection.in_transaction:
            connection.execute("ROLLBACK")


def _normalize_observation_ids(memory_ids: Any) -> tuple[str, ...]:
    normalized = _normalize_memory_ids(memory_ids)
    if len(normalized) > MAX_OBSERVATION_IDS:
        raise ValidationError(
            f"observe_memory_inputs accepts at most {MAX_OBSERVATION_IDS} distinct ids"
        )
    return normalized


def _observe_memory_inputs_sqlite(
    path: Path,
    scope: MemoryScope,
    memory_ids: Sequence[str],
    *,
    max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
) -> MemoryInputObservations:
    """Observe each distinct requested id in *scope* from one read snapshot."""
    normalized_ids = _normalize_observation_ids(memory_ids)
    depth = _validate_max_depth(max_depth)
    try:
        with _connection_scope(path) as connection:
            return _compute_memory_input_observations(
                connection, scope.scope_key, normalized_ids, depth
            )
    except sqlite3.Error as error:
        raise StorageError(
            f"Failed to observe memory inputs in {path}: {error}"
        ) from error


__all__ = ["MAX_OBSERVATION_IDS"]

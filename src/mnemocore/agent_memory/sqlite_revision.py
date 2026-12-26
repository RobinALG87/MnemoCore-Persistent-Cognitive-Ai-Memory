"""SQLite read-time source-revision verdicts and explicit revalidation.

A derived memory (``remember_derived``) names the memories it was derived from.
When a transitive source is later superseded, quarantined, forgotten or erased,
the derived text may describe a world that no longer exists, even when the
source's new revision reads exactly like the old one (the ABA case). The
verdict is therefore computed from memory ids and supersession heads only,
never from text, at read time, and is independent of any token budget.

``revalidate()`` lets an operator record that one derived memory was re-checked
against the current heads of its sources. It appends a single content-free
``revalidated`` audit-journal entry bound to the memory's content commitment
and touches nothing else, so trust and attestation can never be laundered.
Keeps ``SCHEMA_VERSION == 3``: no new tables, columns or indexes.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any

from ._util import iter_chunks
from .errors import (
    MemoryConflictError,
    MemoryNotFoundError,
    ScopeError,
    StorageError,
    ValidationError,
)
from .hashchain import (
    REVALIDATED_EVENT_TYPE,
    _digests_equal,
    _erased_memory_ids,
    _parse_revalidation_payload,
    _revalidation_anchors,
    append_journal_entry,
    revalidation_ancestry_digest,
)
from .models import (
    MemoryEventType,
    MemoryScope,
    MemoryStatus,
    SourceRevision,
    _normalize_identifier,
)
from .provenance import (
    Provenance,
    _has_control_or_format,
    _sanitize_quarantine_reason,
)
from .sqlite_writes import _connection_scope
from .tx import write_tx

DEFAULT_MAX_LINEAGE_DEPTH = 16
MAX_LINEAGE_DEPTH = 256

_ACTIVE = MemoryStatus.ACTIVE.value
_ELIGIBILITY_EVENT_TYPES = frozenset(
    {
        MemoryEventType.QUARANTINED.value,
        MemoryEventType.RESTORED.value,
        MemoryEventType.FORGOTTEN.value,
    }
)
# Statuses an ancestor may have and still be re-anchored to a live head.
# Quarantined, forgotten or unknown ancestors block revalidation; a missing
# ancestor (no row in the scope) is anchored explicitly as absent.
_REANCHORABLE_STATUSES = frozenset(
    {
        MemoryStatus.ACTIVE.value,
        MemoryStatus.SUPERSEDED.value,
        MemoryStatus.CONTRADICTED.value,
    }
)


def _normalize_memory_ids(memory_ids: Any) -> tuple[str, ...]:
    if isinstance(memory_ids, (str, bytes)) or not isinstance(memory_ids, Sequence):
        raise ValidationError("memory_ids must be a sequence of memory IDs")
    if any(not isinstance(item, str) or not item.strip() for item in memory_ids):
        raise ValidationError("memory_ids must contain only non-blank strings")
    return tuple(dict.fromkeys(item.strip() for item in memory_ids))


def _validate_max_depth(max_depth: Any) -> int:
    if (
        not isinstance(max_depth, int)
        or isinstance(max_depth, bool)
        or not 1 <= max_depth <= MAX_LINEAGE_DEPTH
    ):
        raise ValidationError(
            f"max_depth must be an integer between 1 and {MAX_LINEAGE_DEPTH}"
        )
    return max_depth


def _provenance_sources(metadata_json: Any) -> tuple[str, ...]:
    """Return ``provenance.derived_from`` of a stored row, or ``()``."""
    if not isinstance(metadata_json, str) or "provenance" not in metadata_json:
        return ()
    try:
        metadata = json.loads(metadata_json)
    except ValueError:
        return ()
    if not isinstance(metadata, Mapping):
        return ()
    raw = metadata.get("provenance")
    if not isinstance(raw, Mapping):
        return ()
    return Provenance.from_mapping(raw).derived_from


def _placeholders(chunk: Sequence[str]) -> str:
    return ",".join("?" for _ in chunk)


class _LineageGraph:
    """Batched, cached, read-only view of one scope's lineage edges.

    Every query is filtered by the exact ``scope_key`` and keyed by the
    ``(scope_key, source_id)`` / ``(scope_key, target_id)`` relation indexes,
    so cost grows with the lineage that is walked, never with the scope.
    """

    def __init__(self, connection: sqlite3.Connection, scope_key: str) -> None:
        self._connection = connection
        self._scope_key = scope_key
        # ``None`` marks an id with no row in this scope (e.g. erased).
        self.status: dict[str, str | None] = {}
        self.parents: dict[str, tuple[str, ...]] = {}
        self.predecessors: dict[str, frozenset[str]] = {}
        self._successors: dict[str, tuple[str, ...]] = {}

    def load(self, memory_ids: Iterable[str]) -> None:
        """Load status and effective derivation parents for ids not yet cached.

        A superseding replacement records its predecessor in provenance for
        traceability, but it is a new revision of the same fact, not derived
        from it. Predecessors are therefore *transparent*: a memory's parents
        are the ``provenance.derived_from`` and ``derived_from`` relations of
        the memory and of every memory on its ``supersedes`` predecessor chain,
        minus the members of that chain. A plain replacement has no parents; a
        replacement of a derived fact inherits that fact's sources. Predecessor
        hops are not derivation hops and do not count towards ``max_depth``.

        The whole predecessor chain is resolved by one recursive query per
        chunk (``UNION`` makes it cycle-safe), so a fact revised N times costs a
        constant number of statements, not N round trips.
        """
        pending = sorted({mid for mid in memory_ids if mid not in self.parents})
        if not pending:
            return
        revisions: dict[str, set[str]] = {mid: {mid} for mid in pending}
        # The unary plus keeps the planner on the primary key: with the index on
        # scope_key it reads every row of the scope.
        for chunk in iter_chunks(pending):
            for origin, node in self._connection.execute(
                f"""
                WITH RECURSIVE revision(origin, node) AS (
                    SELECT id, id FROM memories
                    WHERE +scope_key = ? AND id IN ({_placeholders(chunk)})
                    UNION
                    SELECT revision.origin, relation.target_id
                    FROM revision
                    JOIN memory_relations AS relation
                      ON relation.scope_key = ?
                     AND relation.source_id = revision.node
                     AND relation.relation_type = 'supersedes'
                )
                SELECT origin, node FROM revision
                """,
                (self._scope_key, *chunk, self._scope_key),
            ):
                revisions[str(origin)].add(str(node))
        nodes = sorted(set().union(*revisions.values()))
        sources: dict[str, set[str]] = {node: set() for node in nodes}
        for chunk in iter_chunks(nodes):
            marks = _placeholders(chunk)
            for memory_id, status, metadata_json in self._connection.execute(
                f"SELECT id, status, metadata_json FROM memories "
                f"WHERE +scope_key = ? AND id IN ({marks})",
                (self._scope_key, *chunk),
            ):
                self.status[str(memory_id)] = str(status)
                sources[str(memory_id)].update(_provenance_sources(metadata_json))
            for source_id, target_id in self._connection.execute(
                f"SELECT source_id, target_id FROM memory_relations "
                f"WHERE scope_key = ? AND source_id IN ({marks}) "
                f"AND relation_type = 'derived_from'",
                (self._scope_key, *chunk),
            ):
                sources[str(source_id)].add(str(target_id))
        for memory_id in pending:
            self.status.setdefault(memory_id, None)
            chain_ids = revisions[memory_id]
            self.predecessors[memory_id] = frozenset(chain_ids - {memory_id})
            self.parents[memory_id] = tuple(
                sorted(set().union(*(sources[node] for node in chain_ids)) - chain_ids)
            )

    def _load_successors(self, memory_ids: Iterable[str]) -> None:
        pending = sorted({mid for mid in memory_ids if mid not in self._successors})
        found: dict[str, set[str]] = {mid: set() for mid in pending}
        for chunk in iter_chunks(pending):
            for target_id, source_id in self._connection.execute(
                f"SELECT target_id, source_id FROM memory_relations "
                f"WHERE scope_key = ? AND relation_type = 'supersedes' "
                f"AND target_id IN ({_placeholders(chunk)})",
                (self._scope_key, *chunk),
            ):
                found[str(target_id)].add(str(source_id))
        for memory_id in pending:
            self._successors[memory_id] = tuple(sorted(found[memory_id]))

    def heads(self, memory_ids: Iterable[str]) -> dict[str, str | None]:
        """Follow ``supersedes`` edges forward to each id's current revision.

        Supersession chains are unbounded (a fact may be revised many times),
        so the walk is bounded only by a per-chain visited set. A fork (more
        than one successor, which the API cannot produce) or a cycle yields
        ``None``: the head is not well defined and the caller fails closed.
        """
        current = {mid: mid for mid in memory_ids}
        seen = {mid: {mid} for mid in current}
        heads: dict[str, str | None] = {}
        while current:
            self._load_successors(current.values())
            advanced: dict[str, str] = {}
            for origin, node in current.items():
                successors = self._successors[node]
                if not successors:
                    heads[origin] = node
                elif len(successors) > 1 or successors[0] in seen[origin]:
                    heads[origin] = None
                else:
                    seen[origin].add(successors[0])
                    advanced[origin] = successors[0]
            current = advanced
        self.load(head for head in heads.values() if head is not None)
        return heads


@dataclass(frozen=True, slots=True)
class _Lineage:
    ancestors: frozenset[str]
    # Ancestors at ``max_depth`` that still have unexplored parents.
    truncated_at: frozenset[str]
    # Shortest derivation distance (1 = direct parent) of every ancestor.
    depths: Mapping[str, int] = field(default_factory=dict)


def _walk_lineages(
    graph: _LineageGraph, roots: Sequence[str], max_depth: int
) -> dict[str, _Lineage]:
    """Breadth-first, cycle-safe upward walk for every root present in scope."""
    graph.load(roots)
    present = [root for root in roots if graph.status[root] is not None]
    visited = {root: {root} for root in present}
    frontier = {root: {root} for root in present}
    depths: dict[str, dict[str, int]] = {root: {} for root in present}
    for level in range(1, max_depth + 1):
        frontier = {
            root: {parent for node in frontier[root] for parent in graph.parents[node]}
            - visited[root]
            for root in present
        }
        if not any(frontier.values()):
            break
        for root in present:
            visited[root] |= frontier[root]
            depths[root].update(dict.fromkeys(frontier[root], level))
        graph.load(chain.from_iterable(frontier.values()))
    return {
        root: _Lineage(
            ancestors=frozenset(visited[root] - {root}),
            truncated_at=frozenset(
                node
                for node in frontier[root]
                if any(parent not in visited[root] for parent in graph.parents[node])
            ),
            depths=depths[root],
        )
        for root in present
    }


def _anchor(
    graph: _LineageGraph, ancestor: str, head: str | None
) -> tuple[bool, str | None]:
    """Return ``(anchorable, recorded_head)`` for *ancestor* as it is now.

    A live ancestor anchors to its single active supersession head. An
    ancestor with no row in the scope (erased, or a source that was never
    exported into an imported bundle) anchors explicitly as absent (``None``);
    should the id reappear, its head no longer matches. Quarantined, forgotten
    or unknown-status ancestors, forks, cycles and non-active heads are not
    anchorable.
    """
    status = graph.status[ancestor]
    if status is None:
        return True, None
    if (
        status not in _REANCHORABLE_STATUSES
        or head is None
        or graph.status[head] != _ACTIVE
    ):
        return False, None
    return True, head


def derivation_lineage(
    connection: sqlite3.Connection, scope_key: str, memory_ids: Sequence[str]
) -> dict[str, tuple[frozenset[str], tuple[str, ...]]]:
    """Return ``(predecessors, effective_parents)`` per id present in the scope.

    Read-only; the same transparent-predecessor rule the verdicts use (see
    :meth:`_LineageGraph.load`), shared with bundle export.
    """
    graph = _LineageGraph(connection, scope_key)
    graph.load(memory_ids)
    return {
        memory_id: (graph.predecessors[memory_id], graph.parents[memory_id])
        for memory_id in memory_ids
        if graph.status[memory_id] is not None
    }


def _content_hashes(
    connection: sqlite3.Connection, scope_key: str, memory_ids: Sequence[str]
) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for chunk in iter_chunks(sorted(memory_ids)):
        for memory_id, content_hash in connection.execute(
            f"SELECT memory_id, content_hash FROM memory_commitments "
            f"WHERE scope_key = ? AND memory_id IN ({_placeholders(chunk)})",
            (scope_key, *chunk),
        ):
            hashes[str(memory_id)] = str(content_hash)
    return hashes


def _live_revalidations(
    connection: sqlite3.Connection, scope_key: str, memory_ids: Sequence[str]
) -> dict[str, dict[str, str | None]]:
    """Return the recorded ``ancestor -> head`` map of each memory's revalidation.

    Only the latest revalidation written after the memory's last erasure is
    considered, and only while it is well formed and bound (constant-time) to
    the memory's current content commitment.
    """
    if not memory_ids:
        return {}
    wanted = set(memory_ids)
    entries = {
        memory_id: entry
        for memory_id, entry in _revalidation_anchors(connection, scope_key).items()
        if memory_id in wanted
    }
    if not entries:
        return {}
    hashes = _content_hashes(connection, scope_key, tuple(entries))
    recorded: dict[str, dict[str, str | None]] = {}
    for memory_id, (commitment, payload_json) in entries.items():
        if not _digests_equal(hashes.get(memory_id), commitment):
            continue
        ancestors = _parse_revalidation_payload(payload_json)
        if ancestors is not None:
            recorded[memory_id] = ancestors
    return recorded


def _eligibility_changed_after_review(
    connection: sqlite3.Connection,
    scope_key: str,
    revalidated_ids: Sequence[str],
    lineages: Mapping[str, _Lineage],
    heads: Mapping[str, str | None],
) -> dict[str, bool]:
    """Check whether any live native review predates an eligibility journal entry.

    Only called when at least one requested memory has ``revalidated=True``, so
    unreviewed or plain memories incur zero extra queries.
    """
    if not revalidated_ids:
        return {}
    wanted = set(revalidated_ids)
    for memory_id in revalidated_ids:
        for ancestor in lineages[memory_id].ancestors:
            wanted.add(ancestor)
            head = heads.get(ancestor)
            if head is not None:
                wanted.add(head)
    event_types = sorted(_ELIGIBILITY_EVENT_TYPES | {REVALIDATED_EVENT_TYPE, "erased"})
    review_seq: dict[str, int] = {}
    eligibility: dict[str, list[int]] = {}
    for seq, event_type, memory_id, payload_json in connection.execute(
        f"""
        SELECT seq, event_type, memory_id, payload_json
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
                review_seq.pop(erased_id, None)
                eligibility.pop(erased_id, None)
            continue
        if memory_id is None or str(memory_id) not in wanted:
            continue
        mid = str(memory_id)
        if event_type in _ELIGIBILITY_EVENT_TYPES:
            eligibility.setdefault(mid, []).append(int(seq))
        else:
            review_seq[mid] = int(seq)
    result: dict[str, bool] = {}
    for memory_id in revalidated_ids:
        seq = review_seq.get(memory_id)
        if seq is None:
            result[memory_id] = False
            continue
        touched = {
            memory_id,
            *lineages[memory_id].ancestors,
            *(
                head
                for ancestor in lineages[memory_id].ancestors
                if (head := heads.get(ancestor)) is not None
            ),
        }
        result[memory_id] = any(
            event > seq for mid in touched for event in eligibility.get(mid, ())
        )
    return result


def _compute_source_revisions(
    connection: sqlite3.Connection,
    scope_key: str,
    memory_ids: Sequence[str],
    max_depth: int,
) -> dict[str, SourceRevision]:
    graph = _LineageGraph(connection, scope_key)
    lineages = _walk_lineages(graph, memory_ids, max_depth)
    derived = [memory_id for memory_id, lin in lineages.items() if lin.ancestors]
    heads = graph.heads(
        sorted(set().union(*(lineages[memory_id].ancestors for memory_id in derived)))
    )
    revalidations = _live_revalidations(connection, scope_key, derived)
    verdicts = _source_revision_verdicts(graph, lineages, heads, revalidations)
    revalidated_ids = [
        memory_id for memory_id, verdict in verdicts.items() if verdict.revalidated
    ]
    if not revalidated_ids:
        return verdicts
    changed = _eligibility_changed_after_review(
        connection, scope_key, revalidated_ids, lineages, heads
    )
    if not any(changed.values()):
        return verdicts
    return _source_revision_verdicts(
        graph,
        lineages,
        heads,
        revalidations,
        eligibility_changed_after_review=changed,
    )


def _source_revision_verdicts(
    graph: _LineageGraph,
    lineages: Mapping[str, _Lineage],
    heads: Mapping[str, str | None],
    revalidations: Mapping[str, Mapping[str, str | None]],
    *,
    eligibility_changed_after_review: Mapping[str, bool] | None = None,
) -> dict[str, SourceRevision]:
    """Native verdicts from already-resolved lineage, heads and revalidations.

    Shared by :func:`_compute_source_revisions` and the batch observation so
    both read exactly the same verdict from one snapshot.
    """
    verdicts: dict[str, SourceRevision] = {}
    for memory_id, lineage in lineages.items():
        if not lineage.ancestors:
            verdicts[memory_id] = SourceRevision(memory_id=memory_id)
            continue
        recorded = revalidations.get(memory_id)
        stale = set(lineage.truncated_at)
        if recorded is None:
            stale.update(a for a in lineage.ancestors if graph.status[a] != _ACTIVE)
        else:
            for ancestor in lineage.ancestors:
                anchorable, head = _anchor(graph, ancestor, heads[ancestor])
                if (
                    not anchorable
                    or ancestor not in recorded
                    or recorded[ancestor] != head
                ):
                    stale.add(ancestor)
        is_revalidated = recorded is not None and not stale
        verdicts[memory_id] = SourceRevision(
            memory_id=memory_id,
            source_revised_since_derivation=bool(stale),
            stale_source_ids=tuple(sorted(stale)),
            revalidated=is_revalidated,
            unavailable_source_ids=tuple(
                sorted(
                    ancestor
                    for ancestor in stale
                    if _unavailable(graph, ancestor, heads.get(ancestor))
                )
            ),
            eligibility_changed_since_review=(
                is_revalidated
                and bool(
                    eligibility_changed_after_review
                    and eligibility_changed_after_review.get(memory_id)
                )
            ),
        )
    return verdicts


def _unavailable(graph: _LineageGraph, ancestor: str, head: str | None) -> bool:
    """Whether a stale *ancestor* has no trustworthy current revision at all.

    True for an ancestor with no row in the scope (erased or never imported)
    and for one that :func:`_anchor` cannot re-anchor: quarantined, forgotten
    or unknown status, or a supersession chain whose head is forked, cyclic or
    not active. A routinely superseded or contradicted ancestor whose chain
    ends in an active head is merely revised, not unavailable. An ancestor
    that is stale only because the lineage walk was truncated there is not
    unavailable either.
    """
    if graph.status[ancestor] is None:
        return True
    anchorable, _ = _anchor(graph, ancestor, head)
    return not anchorable


def _source_revisions_sqlite(
    path: Path,
    scope: MemoryScope,
    memory_ids: Sequence[str],
    *,
    max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
) -> dict[str, SourceRevision]:
    """Return a source-revision verdict for each requested id present in *scope*.

    Read-only: one snapshot read transaction (an already-open transaction is
    reused), no writes, so it also works on a read-only connection. Ids that do
    not exist in this exact scope are omitted.
    """
    normalized_ids = _normalize_memory_ids(memory_ids)
    depth = _validate_max_depth(max_depth)
    if not normalized_ids:
        return {}
    try:
        with _connection_scope(path) as connection:
            own_transaction = not connection.in_transaction
            if own_transaction:
                connection.execute("BEGIN")
            try:
                return _compute_source_revisions(
                    connection, scope.scope_key, normalized_ids, depth
                )
            finally:
                if own_transaction and connection.in_transaction:
                    connection.execute("ROLLBACK")
    except sqlite3.Error as error:
        raise StorageError(
            f"Failed to compute source revisions in {path}: {error}"
        ) from error


def _utf8_sha256(value: str, name: str) -> str:
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValidationError(
            f"{name} must not contain lone UTF-16 surrogates"
        ) from error
    return hashlib.sha256(encoded).hexdigest()


def _actor_digest(actor: Any) -> str | None:
    """Return the SHA-256 of a normalized actor; the identifier is never stored.

    The audit journal is immutable and survives erasure, so it holds only a
    digest that an operator can match against a known actor id.
    """
    if actor is None:
        return None
    try:
        clean_actor = _normalize_identifier(actor, "actor", required=False)
    except ScopeError as error:
        raise ValidationError(str(error)) from error
    if clean_actor is None:
        return None
    if _has_control_or_format(clean_actor):
        raise ValidationError("actor must not contain control or format characters")
    return _utf8_sha256(clean_actor, "actor")


def _reason_digest(reason: Any) -> str | None:
    """Return the SHA-256 of a sanitized reason; the text itself is never stored."""
    clean_reason = _sanitize_quarantine_reason(reason)
    if clean_reason is None:
        return None
    return _utf8_sha256(clean_reason, "reason")


def _revalidate_sqlite(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    *,
    reason: str = "",
    actor: str = "",
    max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    hmac_key: bytes | str | None = None,
) -> SourceRevision:
    """Record that an ACTIVE derived memory was re-checked against its sources.

    Appends exactly one ``revalidated`` audit-journal entry binding the
    memory's content commitment to the current supersession head of every
    transitive ancestor (``null`` for an ancestor with no row in the scope).
    Only SHA-256 digests of ``actor`` and ``reason`` are journaled. Nothing
    else is written: not the memory row, its metadata, provenance, events,
    history, lifecycle or FTS. A later revision of any ancestor, or the
    reappearance of an absent one, no longer matches the recorded heads, so the
    memory reads as source-revised again.
    """
    if not isinstance(memory_id, str) or not memory_id.strip():
        raise ValidationError("memory_id must be a non-empty string")
    memory_id = memory_id.strip()
    actor_digest = _actor_digest(actor)
    reason_digest = _reason_digest(reason)
    depth = _validate_max_depth(max_depth)

    try:
        with _connection_scope(path) as connection:
            with write_tx(connection, allow_nested=False):
                graph = _LineageGraph(connection, scope.scope_key)
                lineage = _walk_lineages(graph, (memory_id,), depth).get(memory_id)
                if lineage is None:
                    raise MemoryNotFoundError(
                        f"Memory {memory_id!r} was not found in this scope"
                    )
                status = graph.status[memory_id]
                if status != _ACTIVE:
                    raise MemoryConflictError(
                        f"Memory {memory_id!r} cannot be revalidated because its "
                        f"status is {status!r}"
                    )
                if not lineage.ancestors:
                    raise MemoryConflictError(
                        f"Memory {memory_id!r} is not derived from any source"
                    )
                if lineage.truncated_at:
                    raise MemoryConflictError(
                        f"Memory {memory_id!r} has a source lineage deeper than "
                        f"{depth} levels and cannot be revalidated; truncated at "
                        f"{sorted(lineage.truncated_at)}"
                    )
                heads = graph.heads(sorted(lineage.ancestors))
                anchors = {
                    ancestor: _anchor(graph, ancestor, heads[ancestor])
                    for ancestor in sorted(lineage.ancestors)
                }
                blocking = [
                    ancestor
                    for ancestor, (anchorable, _) in anchors.items()
                    if not anchorable
                ]
                if blocking:
                    raise MemoryConflictError(
                        f"Memory {memory_id!r} cannot be revalidated: sources "
                        f"{blocking} are quarantined, forgotten or have no single "
                        "active revision"
                    )
                commitment = _content_hashes(
                    connection, scope.scope_key, (memory_id,)
                ).get(memory_id)
                if commitment is None:
                    raise MemoryConflictError(
                        f"Memory {memory_id!r} has no content commitment to bind a "
                        "revalidation to"
                    )
                # A missing ancestor is recorded as JSON null ("absent").
                ancestors = {ancestor: head for ancestor, (_, head) in anchors.items()}
                payload: dict[str, Any] = {
                    "status": _ACTIVE,
                    "ancestors": ancestors,
                    "ancestry_digest": revalidation_ancestry_digest(ancestors),
                }
                if actor_digest is not None:
                    payload["actor_digest"] = actor_digest
                if reason_digest is not None:
                    payload["reason_digest"] = reason_digest
                append_journal_entry(
                    connection,
                    scope_key=scope.scope_key,
                    event_type=REVALIDATED_EVENT_TYPE,
                    memory_id=memory_id,
                    commitment=commitment,
                    payload=payload,
                    hmac_key=hmac_key,
                )
                return SourceRevision(memory_id=memory_id, revalidated=True)
    except sqlite3.Error as error:
        raise StorageError(f"Failed to revalidate memory in {path}: {error}") from error

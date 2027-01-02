"""Read-only batch observation of derived-memory inputs (P2).

``observe_memory_inputs()`` resolves, in one scoped SQLite read snapshot, the
subject's own state, its original dependency identity, the current heads of
its transitive sources, explicit revalidation and coverage. These tests pin
the separation between origin, current review, eligibility history, lineage
completeness and native ``source_revisions()`` semantics, including the
four-row revalidation matrix from Hugging Face discussion #194015.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    OBSERVATION_SCHEMA,
    OBSERVATION_STATUSES,
    QUARANTINE_REASON_CODES,
    REASON_CODES,
    AgentMemory,
    MemoryInputObservation,
    MemoryInputObservations,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    SourceObservation,
    StorageError,
    SyncAgentMemory,
    ValidationError,
    sqlite_observation,
    sqlite_store,
)
from mnemocore.agent_memory.schema import _GUARD_TRIGGER_SQL, _IMMUTABLE_TRIGGER_SQL
from mnemocore.agent_memory.sqlite_observation import (
    _compute_memory_input_observations,
)

SCOPE = MemoryScope(tenant_id="acme", user_id="ops", agent_id="shift", project_id="p1")
OTHER_SCOPE = MemoryScope(
    tenant_id="acme", user_id="ops", agent_id="shift", project_id="p2"
)
NOTE = "Probe Atlas on port 8080 before deploy."


@pytest.fixture
async def memory(tmp_path: Path) -> Any:
    client = await AgentMemory.open(tmp_path / "observe.db", scope=SCOPE)
    try:
        yield client
    finally:
        await client.close()


class _Clock:
    """Strictly increasing ``effective_at`` values for supersessions."""

    def __init__(self) -> None:
        self._day = 0

    def __call__(self) -> str:
        self._day += 1
        return f"2026-11-{self._day:02d}T00:00:00Z"


async def _aba(
    memory: AgentMemory, source: MemoryRecord, clock: _Clock
) -> tuple[MemoryRecord, MemoryRecord]:
    """8080 -> 9090 -> 8080: return the two new revisions."""
    middle = await memory.supersede(
        source.id, "Atlas listens on 9090.", effective_at=clock()
    )
    back = await memory.supersede(
        middle.id, "Atlas listens on 8080.", effective_at=clock()
    )
    return middle, back


async def _observe(memory: AgentMemory, *ids: str, **kwargs: Any) -> Any:
    return await memory.observe_memory_inputs(list(ids), **kwargs)


def _one(batch: MemoryInputObservations, memory_id: str) -> MemoryInputObservation:
    observation = batch[memory_id]
    assert observation.memory_id == memory_id
    return observation


def _rows(db: Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(sql, params).fetchall()


@contextmanager
def _pathological_writer(db: Path) -> Iterator[sqlite3.Connection]:
    """Raw writer that drops the relation scope guards (test-only tampering)."""
    guards = {
        name: sql
        for name, sql in _GUARD_TRIGGER_SQL.items()
        if name.startswith("trg_memory_relations")
    }
    with closing(sqlite3.connect(db)) as conn:
        for name in guards:
            conn.execute(f"DROP TRIGGER IF EXISTS {name}")
        try:
            yield conn
            conn.commit()
        finally:
            for sql in guards.values():
                conn.execute(sql)
            conn.commit()


def _insert_relation(
    conn: sqlite3.Connection, source_id: str, target_id: str, relation_type: str
) -> None:
    event_id = conn.execute(
        "SELECT id FROM memory_events WHERE scope_key = ? LIMIT 1",
        (SCOPE.scope_key,),
    ).fetchone()[0]
    conn.execute(
        """
        INSERT INTO memory_relations (
            id, scope_key, source_id, target_id, relation_type,
            valid_from, valid_to, confidence, event_id, created_at
        ) VALUES (?, ?, ?, ?, ?, NULL, NULL, 1.0, ?, '2026-12-01T00:00:00.000000Z')
        """,
        (
            f"test:{source_id}:{relation_type}:{target_id}",
            SCOPE.scope_key,
            source_id,
            target_id,
            relation_type,
            event_id,
        ),
    )


def _audit_state(db: Path) -> list[Any]:
    """Every row of the tables a read must never touch, for before/after checks."""
    return [
        _rows(db, f"SELECT * FROM {table} ORDER BY rowid")
        for table in (
            "memories",
            "memory_events",
            "memory_history",
            "memory_lifecycle",
            "memory_relations",
            "memory_commitments",
            "audit_journal",
        )
    ]


# ---------------------------------------------------------------------------
# The decisive test and the four-row revalidation matrix (HF #194015)
# ---------------------------------------------------------------------------


async def test_identical_reviewed_notes_keep_distinct_origins(
    memory: AgentMemory,
) -> None:
    clock = _Clock()
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    old_reviewed = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    old_unreviewed = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    _, head = await _aba(memory, source, clock)
    fresh_reviewed = await memory.remember_derived(NOTE, source_memory_ids=[head.id])
    fresh_unreviewed = await memory.remember_derived(NOTE, source_memory_ids=[head.id])
    await memory.revalidate(old_reviewed.id)
    await memory.revalidate(fresh_reviewed.id)

    batch = await _observe(
        memory,
        old_reviewed.id,
        fresh_reviewed.id,
        old_unreviewed.id,
        fresh_unreviewed.id,
    )
    old = _one(batch, old_reviewed.id)
    fresh = _one(batch, fresh_reviewed.id)

    # Both carry a live review...
    for reviewed in (old, fresh):
        assert reviewed.revalidated is True
        assert reviewed.review_recorded is True
        assert reviewed.review_current is True
        assert reviewed.status == "revalidated"
        assert reviewed.source_revised_since_derivation is False
        assert reviewed.lineage_complete is True
        assert (reviewed.checked_count, reviewed.required_count) == (1, 1)
    # ...but only the fresh note was written from the current head.
    assert old.origin_matches_current is False
    assert old.changed_ids == (source.id,)
    assert fresh.origin_matches_current is True
    assert fresh.changed_ids == ()
    # The original dependency identity survives the review.
    assert old.sources[0].source_id == source.id
    assert old.sources[0].current_revision_id == head.id
    assert fresh.sources[0].source_id == head.id
    assert old.origin_ref != fresh.origin_ref
    # The current dependency vector is the same: both point at one head.
    assert old.dependency_revision == fresh.dependency_revision
    assert old.to_dict() != fresh.to_dict()
    assert "SOURCE_REVISED" in old.reason_codes
    assert "SOURCE_REVISED" not in fresh.reason_codes

    # The unreviewed controls.
    old_control = _one(batch, old_unreviewed.id)
    assert (old_control.status, old_control.origin_matches_current) == (
        "stale",
        False,
    )
    assert old_control.revalidated is False
    assert old_control.review_recorded is False
    assert old_control.source_revised_since_derivation is True
    fresh_control = _one(batch, fresh_unreviewed.id)
    assert (fresh_control.status, fresh_control.origin_matches_current) == (
        "current",
        True,
    )
    assert fresh_control.revalidated is False
    assert fresh_control.source_revised_since_derivation is False

    # The legacy verdicts of the two reviewed notes stay identical on purpose.
    legacy = await memory.source_revisions([old_reviewed.id, fresh_reviewed.id])
    assert (
        legacy[old_reviewed.id].source_revised_since_derivation,
        legacy[old_reviewed.id].stale_source_ids,
        legacy[old_reviewed.id].revalidated,
    ) == (
        legacy[fresh_reviewed.id].source_revised_since_derivation,
        legacy[fresh_reviewed.id].stale_source_ids,
        legacy[fresh_reviewed.id].revalidated,
    )


async def test_native_fields_mirror_source_revisions(memory: AgentMemory) -> None:
    clock = _Clock()
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    gone = await memory.remember("Atlas runbook v1.", kind=MemoryKind.FACT)
    note = await memory.remember_derived(NOTE, source_memory_ids=[source.id, gone.id])
    await _aba(memory, source, clock)
    await memory.quarantine(gone.id, reason="withdrawn")

    verdict = (await memory.source_revisions([note.id]))[note.id]
    observation = _one(await _observe(memory, note.id), note.id)
    assert observation.source_revised_since_derivation is (
        verdict.source_revised_since_derivation
    )
    assert observation.stale_source_ids == verdict.stale_source_ids
    assert observation.unavailable_source_ids == verdict.unavailable_source_ids
    assert observation.revalidated is verdict.revalidated


# ---------------------------------------------------------------------------
# Record state versus ancestor state (M01)
# ---------------------------------------------------------------------------


async def test_quarantined_subject_blocks_with_healthy_ancestors(
    memory: AgentMemory,
) -> None:
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    handover = await memory.remember_derived(
        "Handover: Atlas on 8080.", source_memory_ids=[source.id]
    )
    checklist = await memory.remember_derived(NOTE, source_memory_ids=[handover.id])
    unrelated = await memory.remember_derived(
        "Unrelated note.", source_memory_ids=[source.id]
    )
    await memory.quarantine(handover.id, reason="withdrawn")

    batch = await _observe(memory, handover.id, checklist.id, unrelated.id)
    subject = _one(batch, handover.id)
    assert subject.record_status == "quarantined"
    assert subject.status == "quarantined"
    assert subject.quarantine_reason == "withdrawn"
    assert "RECORD_QUARANTINED" in subject.reason_codes
    # Its own ancestors are healthy and say so.
    assert subject.origin_matches_current is True
    assert subject.quarantined_ids == ()
    assert subject.source_revised_since_derivation is False

    downstream = _one(batch, checklist.id)
    assert downstream.record_status == "active"
    assert downstream.status == "quarantined"
    assert downstream.quarantined_ids == (handover.id,)
    assert "SOURCE_QUARANTINED" in downstream.reason_codes
    assert downstream.revalidated is False

    other = _one(batch, unrelated.id)
    assert other.status == "current"
    assert other.reason_codes == ()


async def test_inactive_subject_is_never_treated_as_active(
    memory: AgentMemory,
) -> None:
    clock = _Clock()
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    note = await memory.remember_derived(
        NOTE, source_memory_ids=[source.id], kind=MemoryKind.FACT
    )
    forgotten = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    replacement = await memory.supersede(
        note.id, "Probe Atlas on 8080.", effective_at=clock()
    )
    await memory.forget(forgotten.id)

    batch = await _observe(memory, note.id, forgotten.id, replacement.id)
    superseded = _one(batch, note.id)
    assert (superseded.record_status, superseded.status) == ("superseded", "inactive")
    assert superseded.current_revision_id == replacement.id
    assert "RECORD_INACTIVE" in superseded.reason_codes
    assert superseded.review_current is False

    gone = _one(batch, forgotten.id)
    assert (gone.record_status, gone.status) == ("forgotten", "inactive")
    assert _one(batch, replacement.id).status == "current"


# ---------------------------------------------------------------------------
# Revalidation scope and history (M02, M03)
# ---------------------------------------------------------------------------


async def test_review_clears_only_the_intended_sibling_until_the_next_change(
    memory: AgentMemory,
) -> None:
    clock = _Clock()
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    first = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    second = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    _, head = await _aba(memory, source, clock)
    await memory.revalidate(first.id)

    batch = await _observe(memory, first.id, second.id)
    assert _one(batch, first.id).status == "revalidated"
    assert _one(batch, second.id).status == "stale"
    review_ref = _one(batch, first.id).review_ref
    assert isinstance(review_ref, str) and review_ref

    await memory.supersede(head.id, "Atlas listens on 7070.", effective_at=clock())
    batch = await _observe(memory, first.id, second.id)
    for memory_id in (first.id, second.id):
        assert _one(batch, memory_id).status == "stale"
    reviewed = _one(batch, first.id)
    # The review stays in history but is no longer live.
    assert reviewed.review_recorded is True
    assert reviewed.review_ref == review_ref
    assert (reviewed.revalidated, reviewed.review_current) == (False, False)
    assert "REVIEW_NOT_CURRENT" in reviewed.reason_codes
    assert reviewed.origin_matches_current is False


async def test_review_does_not_rewrite_provenance_or_storage(
    tmp_path: Path,
) -> None:
    db = tmp_path / "history.db"
    clock = _Clock()
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
        note = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
        await _aba(memory, source, clock)
        before = await _observe(memory, note.id)
        await memory.revalidate(note.id)
        after = await _observe(memory, note.id)
        record = await memory.get(note.id)
    assert record is not None
    assert before[note.id].origin_ref == after[note.id].origin_ref
    assert before[note.id].sources[0].source_id == after[note.id].sources[0].source_id
    assert after[note.id].origin_matches_current is False
    assert list(record.metadata["provenance"]["derived_from"]) == [source.id]


# ---------------------------------------------------------------------------
# Missing, erased, imported and inaccessible records (M04, M05, M11)
# ---------------------------------------------------------------------------


async def test_unavailable_results_do_not_reveal_why(tmp_path: Path) -> None:
    db = tmp_path / "scoped.db"
    async with await AgentMemory.open(db, scope=OTHER_SCOPE) as other:
        foreign = await other.remember("Other project secret.", kind=MemoryKind.FACT)
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        erased = await memory.remember("To be erased.", kind=MemoryKind.FACT)
        await memory.erase([erased.id])
        batch = await _observe(memory, foreign.id, erased.id, "never-existed")

    shapes = []
    for memory_id in (foreign.id, erased.id, "never-existed"):
        observation = _one(batch, memory_id)
        assert observation.available is False
        assert observation.status == "unknown"
        assert observation.reason_codes == ("RECORD_UNAVAILABLE",)
        shape = observation.to_dict()
        shape.pop("memory_id")
        shapes.append(shape)
    assert shapes[0] == shapes[1] == shapes[2]
    assert batch.unavailable_ids == (foreign.id, erased.id, "never-existed")
    assert batch.available_count == 0


async def test_forgotten_source_is_revoked_not_healthy(memory: AgentMemory) -> None:
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    note = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    await memory.forget(source.id)

    observation = _one(await _observe(memory, note.id), note.id)
    assert observation.status == "revoked"
    assert observation.revoked_ids == (source.id,)
    assert observation.origin_matches_current is True  # identity unchanged
    assert observation.eligibility_changed_since_derivation is True
    assert "SOURCE_REVOKED" in observation.reason_codes
    assert observation.checked_count == 1
    assert observation.lineage_complete is True


async def _imported_without_parent(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Export after a supersession, so the superseded source is left behind."""
    clock = _Clock()
    source_db = tmp_path / "source.db"
    async with await AgentMemory.open(source_db, scope=SCOPE) as memory:
        fact = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
        handoff = await memory.remember_derived(
            "Handoff: Atlas on 8080.", source_memory_ids=[fact.id]
        )
        checklist = await memory.remember_derived(NOTE, source_memory_ids=[handoff.id])
        await memory.supersede(fact.id, "Atlas listens on 9090.", effective_at=clock())
        bundle = await memory.export_bundle(signing_key=b"bundle-key")
    target_db = tmp_path / "target.db"
    async with await AgentMemory.open(target_db, scope=SCOPE) as imported:
        await imported.import_bundle(bundle, signing_key=b"bundle-key")
    return target_db, {
        "fact": fact.id,
        "handoff": handoff.id,
        "checklist": checklist.id,
    }


async def test_missing_ancestor_after_import_is_unknown(tmp_path: Path) -> None:
    db, ids = await _imported_without_parent(tmp_path)
    async with await AgentMemory.open(db, scope=SCOPE) as imported:
        observation = _one(await _observe(imported, ids["checklist"]), ids["checklist"])
    assert observation.status == "unknown"
    assert observation.lineage_complete is False
    assert observation.required_count is None
    assert observation.checked_count == 1  # the handoff
    assert observation.unchecked_ids == (ids["fact"],)
    assert observation.origin_matches_current is None
    assert observation.dependency_revision is None
    assert observation.origin_ref is None
    assert "SOURCE_MISSING" in observation.reason_codes
    missing = {s.source_id: s for s in observation.sources}[ids["fact"]]
    assert (missing.present, missing.checked, missing.revision_matches) == (
        False,
        False,
        None,
    )


async def test_review_against_absent_ancestor_keeps_native_history_but_holds(
    tmp_path: Path,
) -> None:
    db, ids = await _imported_without_parent(tmp_path)
    async with await AgentMemory.open(db, scope=SCOPE) as imported:
        assert (await imported.revalidate(ids["checklist"])).revalidated
        native = (await imported.source_revisions([ids["checklist"]]))[ids["checklist"]]
        observation = _one(await _observe(imported, ids["checklist"]), ids["checklist"])
    assert native.revalidated is True
    assert observation.revalidated is True  # native semantics preserved
    assert observation.review_recorded is True
    assert observation.review_current is False  # incomplete authority
    assert observation.status == "unknown"
    assert observation.lineage_complete is False


async def test_imported_subject_has_unknown_eligibility_history(
    tmp_path: Path,
) -> None:
    source_db = tmp_path / "source.db"
    async with await AgentMemory.open(source_db, scope=SCOPE) as memory:
        fact = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
        note = await memory.remember_derived(NOTE, source_memory_ids=[fact.id])
        bundle = await memory.export_bundle()
    target_db = tmp_path / "target.db"
    async with await AgentMemory.open(target_db, scope=SCOPE) as imported:
        await imported.import_bundle(bundle)
        observation = _one(await _observe(imported, note.id), note.id)
        await imported.revalidate(note.id)
        reviewed = _one(await _observe(imported, note.id), note.id)
    assert observation.origin_matches_current is True
    assert observation.eligibility_changed_since_derivation is None
    assert observation.eligibility_generation is None
    assert observation.status == "unknown"
    assert "ELIGIBILITY_HISTORY_UNKNOWN" in observation.reason_codes
    # A review recorded after the import is a fresh, journaled binding.
    assert reviewed.review_current is True
    assert reviewed.status == "revalidated"


async def test_old_review_cannot_match_a_reappearing_id(tmp_path: Path) -> None:
    db = tmp_path / "reappear.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        fact = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
        note = await memory.remember_derived(NOTE, source_memory_ids=[fact.id])
        await memory.revalidate(note.id)
        bundle = await memory.export_bundle()
        with closing(sqlite3.connect(db)) as conn:
            saved_row = conn.execute(
                "SELECT * FROM memories WHERE id = ?", (note.id,)
            ).fetchone()
        await memory.erase([note.id])
        assert _one(await _observe(memory, note.id), note.id).available is False
        # import_bundle() refuses to resurrect erased IDs.
        report = await memory.import_bundle(bundle)
        assert report.skipped_erased == 1
        assert _one(await _observe(memory, note.id), note.id).available is False
        # Defense-in-depth: even if the same ID reappears out-of-band in SQLite,
        # the observation layer refuses to match a pre-erasure review.
        with closing(sqlite3.connect(db)) as conn:
            placeholders = ",".join("?" for _ in saved_row)
            conn.execute(f"INSERT INTO memories VALUES ({placeholders})", saved_row)
            conn.commit()
        observation = _one(await _observe(memory, note.id), note.id)
    assert observation.available is True
    assert observation.review_recorded is False
    assert observation.revalidated is False
    assert observation.review_ref is None
    assert observation.status == "unknown"  # needs a fresh assessment
    assert "ELIGIBILITY_HISTORY_UNKNOWN" in observation.reason_codes


# ---------------------------------------------------------------------------
# Coverage (M06, M07, M08) -- per-record versus ancestor coverage
# ---------------------------------------------------------------------------


async def test_batch_deduplicates_and_counts_records_separately(
    memory: AgentMemory,
) -> None:
    a = await memory.remember("a", kind=MemoryKind.FACT)
    b = await memory.remember("b", kind=MemoryKind.FACT)
    c = await memory.remember_derived("c", source_memory_ids=[a.id, b.id])
    batch = await memory.observe_memory_inputs(
        [c.id, a.id, c.id, " missing-1 ", b.id, "missing-2", a.id]
    )
    assert [o.memory_id for o in batch] == [c.id, a.id, "missing-1", b.id, "missing-2"]
    assert batch.requested_count == 5
    assert batch.available_count == 3
    assert batch.unavailable_ids == ("missing-1", "missing-2")
    # Ancestor coverage is per record, never summed with record coverage.
    assert (batch[c.id].checked_count, batch[c.id].required_count) == (2, 2)
    root = batch[a.id]
    assert (root.derived, root.required_count, root.checked_count) == (False, 0, 0)
    assert (root.status, root.lineage_complete) == ("current", True)


async def test_known_quarantine_survives_two_gaps(tmp_path: Path) -> None:
    db = tmp_path / "gaps.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        pulled = await memory.remember("pulled", kind=MemoryKind.FACT)
        gap_1 = await memory.remember("gap 1", kind=MemoryKind.FACT)
        gap_2 = await memory.remember("gap 2", kind=MemoryKind.FACT)
        note = await memory.remember_derived(
            NOTE, source_memory_ids=[pulled.id, gap_1.id, gap_2.id]
        )
        await memory.quarantine(pulled.id, reason="disputed")
    with _pathological_writer(db) as conn:
        for gap in (gap_1.id, gap_2.id):
            for table, column in (
                ("memory_commitments", "memory_id"),
                ("memory_lifecycle", "memory_id"),
                ("memory_history", "memory_id"),
                ("memories", "id"),
            ):
                conn.execute(f"DELETE FROM {table} WHERE {column} = ?", (gap,))
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        observation = _one(await _observe(memory, note.id), note.id)
    assert observation.status == "quarantined"
    assert observation.quarantine_reason == "disputed"
    assert observation.quarantined_ids == (pulled.id,)
    assert observation.checked_count == 1
    assert observation.required_count is None
    assert observation.unchecked_ids == tuple(sorted((gap_1.id, gap_2.id)))
    assert observation.lineage_complete is False
    assert {"SOURCE_QUARANTINED", "SOURCE_MISSING"} <= set(observation.reason_codes)


async def test_empty_request_is_an_explicit_empty_batch(memory: AgentMemory) -> None:
    batch = await memory.observe_memory_inputs([])
    assert len(batch) == 0
    assert batch.requested_count == 0
    assert batch.to_dict()["observations"] == []
    assert isinstance(batch.journal_seq, int)


@pytest.mark.parametrize(
    "bad",
    ["one-id", b"bytes", None, [""], ["  "], [1], [None], ("ok", 2)],
)
async def test_malformed_requests_are_rejected(memory: AgentMemory, bad: Any) -> None:
    with pytest.raises(ValidationError):
        await memory.observe_memory_inputs(bad)


@pytest.mark.parametrize("depth", [0, -1, 257, True, 1.5, "4"])
async def test_invalid_max_depth_is_rejected(memory: AgentMemory, depth: Any) -> None:
    with pytest.raises(ValidationError):
        await memory.observe_memory_inputs(["x"], max_depth=depth)


async def test_request_size_is_bounded(memory: AgentMemory) -> None:
    limit = sqlite_observation.MAX_OBSERVATION_IDS
    batch = await memory.observe_memory_inputs([f"id-{i}" for i in range(limit)])
    assert batch.requested_count == limit
    with pytest.raises(ValidationError):
        await memory.observe_memory_inputs([f"id-{i}" for i in range(limit + 1)])


# ---------------------------------------------------------------------------
# Graph shapes (M09)
# ---------------------------------------------------------------------------


async def test_diamond_counts_a_shared_ancestor_once(memory: AgentMemory) -> None:
    root = await memory.remember("root", kind=MemoryKind.FACT)
    left = await memory.remember_derived("left", source_memory_ids=[root.id])
    right = await memory.remember_derived("right", source_memory_ids=[root.id])
    top = await memory.remember_derived(NOTE, source_memory_ids=[left.id, right.id])
    observation = _one(await _observe(memory, top.id), top.id)
    assert (observation.required_count, observation.checked_count) == (3, 3)
    assert observation.cycle_detected is False
    assert observation.lineage_complete is True
    depths = {s.source_id: s.depth for s in observation.sources}
    assert depths == {left.id: 1, right.id: 1, root.id: 2}
    assert [s.source_id for s in observation.sources] == sorted(depths)


async def test_conflicting_pins_of_one_fact_are_not_current(
    memory: AgentMemory,
) -> None:
    clock = _Clock()
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    early = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    _, head = await _aba(memory, source, clock)
    # One note pins two revisions of the same fact: v1 (through `early`) and v3.
    mixed = await memory.remember_derived(NOTE, source_memory_ids=[early.id, head.id])
    observation = _one(await _observe(memory, mixed.id), mixed.id)
    assert {s.source_id for s in observation.sources} == {early.id, source.id, head.id}
    assert observation.required_count == 3
    assert observation.changed_ids == (source.id,)
    assert observation.origin_matches_current is False
    assert observation.status == "stale"


async def test_derivation_cycle_prevents_a_complete_result(tmp_path: Path) -> None:
    db = tmp_path / "cycle.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        root = await memory.remember("root", kind=MemoryKind.FACT)
        a = await memory.remember_derived("a", source_memory_ids=[root.id])
        b = await memory.remember_derived("b", source_memory_ids=[a.id])
    with _pathological_writer(db) as conn:
        _insert_relation(conn, a.id, b.id, "derived_from")
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        observation = _one(await _observe(memory, b.id), b.id)
    assert observation.cycle_detected is True
    assert observation.lineage_complete is False
    assert observation.status == "unknown"
    assert observation.origin_matches_current is None
    assert observation.dependency_revision is None
    assert "LINEAGE_CYCLE" in observation.reason_codes


async def test_forked_supersession_is_ambiguous(tmp_path: Path) -> None:
    db = tmp_path / "fork.db"
    clock = _Clock()
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
        note = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
        head = await memory.supersede(source.id, "Atlas on 9090.", effective_at=clock())
        rogue = await memory.remember("Atlas on 7070.", kind=MemoryKind.FACT)
    with _pathological_writer(db) as conn:
        _insert_relation(conn, rogue.id, source.id, "supersedes")
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        observation = _one(await _observe(memory, note.id), note.id)
    assert head.id != rogue.id
    entry = observation.sources[0]
    assert (entry.current_revision_id, entry.revision_matches, entry.checked) == (
        None,
        None,
        False,
    )
    assert entry.eligibility_changed_since_derivation is None
    assert observation.unchecked_ids == (source.id,)
    assert observation.status == "unknown"
    assert observation.origin_matches_current is None
    assert "SOURCE_REVISION_AMBIGUOUS" in observation.reason_codes


async def test_depth_cap_is_never_complete_but_keeps_known_mismatch(
    memory: AgentMemory,
) -> None:
    clock = _Clock()
    root = await memory.remember("root", kind=MemoryKind.FACT)
    first = await memory.remember_derived("first", source_memory_ids=[root.id])
    second = await memory.remember_derived(
        "second", source_memory_ids=[first.id], kind=MemoryKind.FACT
    )
    third = await memory.remember_derived("third", source_memory_ids=[second.id])
    await memory.supersede(second.id, "second v2", effective_at=clock())

    capped = _one(await _observe(memory, third.id, max_depth=1), third.id)
    assert capped.truncated_at_ids == (second.id,)
    assert capped.required_count is None
    assert capped.lineage_complete is False
    assert capped.status == "unknown"
    assert capped.origin_matches_current is False  # a known mismatch suffices
    assert capped.changed_ids == (second.id,)
    assert "LINEAGE_DEPTH_EXCEEDED" in capped.reason_codes

    full = _one(await _observe(memory, third.id), third.id)
    assert (full.required_count, full.lineage_complete) == (3, True)
    assert full.status == "stale"


# ---------------------------------------------------------------------------
# Eligibility history: quarantine and restore (M10)
# ---------------------------------------------------------------------------


async def test_restored_source_needs_a_fresh_review(memory: AgentMemory) -> None:
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    note = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    await memory.revalidate(note.id)
    first = _one(await _observe(memory, note.id), note.id)
    assert first.status == "revalidated"
    generation = first.sources[0].eligibility_generation
    assert generation == 0

    await memory.quarantine(source.id, reason="withdrawn")
    pulled = _one(await _observe(memory, note.id), note.id)
    assert pulled.status == "quarantined"
    assert pulled.quarantine_reason == "withdrawn"
    assert pulled.sources[0].quarantine_reason == "withdrawn"

    await memory.restore(source.id)
    restored = _one(await _observe(memory, note.id), note.id)
    native = (await memory.source_revisions([note.id]))[note.id]
    # Native MnemoCore semantics: the old review matches the same heads again.
    assert native.revalidated is True
    assert restored.revalidated is True
    # The observation keeps eligibility history apart from revision identity.
    assert restored.origin_matches_current is True
    assert restored.eligibility_changed_since_derivation is True
    assert restored.eligibility_changed_since_review is True
    assert restored.review_current is False
    assert restored.status == "stale"
    assert restored.sources[0].eligibility_generation == 2
    assert {"SOURCE_ELIGIBILITY_CHANGED", "REVIEW_PREDATES_ELIGIBILITY_CHANGE"} <= set(
        restored.reason_codes
    )
    assert restored.dependency_revision != first.dependency_revision

    await memory.revalidate(note.id)
    again = _one(await _observe(memory, note.id), note.id)
    assert again.review_current is True
    assert again.status == "revalidated"
    assert again.eligibility_changed_since_derivation is True  # history kept


async def test_restored_subject_reports_its_own_eligibility_change(
    memory: AgentMemory,
) -> None:
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    note = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    await memory.revalidate(note.id)
    await memory.quarantine(note.id, reason="needs review")
    await memory.restore(note.id)
    observation = _one(await _observe(memory, note.id), note.id)
    assert observation.record_status == "active"
    assert observation.eligibility_generation == 2
    assert observation.revalidated is True
    assert observation.review_current is False
    assert observation.eligibility_changed_since_review is True
    assert observation.status == "stale"
    assert observation.quarantine_reason is None
    assert "RECORD_ELIGIBILITY_CHANGED" in observation.reason_codes
    assert "REVIEW_PREDATES_ELIGIBILITY_CHANGE" in observation.reason_codes


async def test_free_text_quarantine_reason_is_not_disclosed(
    memory: AgentMemory,
) -> None:
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    note = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    await memory.quarantine(source.id, reason="Leaked by Mallory <script>")
    observation = _one(await _observe(memory, note.id), note.id)
    assert observation.quarantine_reason == "unspecified"
    assert "Mallory" not in json.dumps(observation.to_dict())
    assert observation.quarantine_reason in QUARANTINE_REASON_CODES


async def test_unrelated_change_does_not_affect_the_note(memory: AgentMemory) -> None:
    clock = _Clock()
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    other = await memory.remember("Other service on 8080.", kind=MemoryKind.FACT)
    note = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    moved = await memory.supersede(
        other.id, "Other service on 9090.", effective_at=clock()
    )
    await memory.quarantine(moved.id, reason="withdrawn")
    observation = _one(await _observe(memory, note.id), note.id)
    assert observation.status == "current"
    assert observation.origin_matches_current is True
    assert observation.eligibility_changed_since_derivation is False


# ---------------------------------------------------------------------------
# Late correction (M12): present-tense observation, history untouched
# ---------------------------------------------------------------------------


async def test_late_correction_changes_present_answer_not_history(
    memory: AgentMemory,
) -> None:
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    note = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    history_before = await memory.history(source.id)
    # A correction that is valid from before the note was written.
    await memory.supersede(
        source.id,
        "Atlas has always listened on 8443.",
        effective_at="2020-01-01T00:00:00Z",
    )
    observation = _one(await _observe(memory, note.id), note.id)
    assert observation.status == "stale"
    assert observation.origin_matches_current is False
    history_after = await memory.history(source.id)
    assert history_after[: len(history_before)] == history_before
    assert (await memory.get(note.id)) is not None


# ---------------------------------------------------------------------------
# Snapshot, read-only and determinism (R05, R06)
# ---------------------------------------------------------------------------


async def test_read_changes_nothing_and_is_deterministic(tmp_path: Path) -> None:
    db = tmp_path / "readonly.db"
    clock = _Clock()
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
        note = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
        await _aba(memory, source, clock)
        await memory.revalidate(note.id)
        before = _audit_state(db)
        first = await _observe(memory, note.id, source.id, "missing")
        second = await _observe(memory, note.id, source.id, "missing")
        after = _audit_state(db)
        assert (await memory.verify_chain()).valid
    assert before == after
    assert first.to_dict() == second.to_dict()
    assert json.dumps(first.to_dict(), sort_keys=True) == json.dumps(
        second.to_dict(), sort_keys=True
    )


async def test_works_on_a_read_only_connection(tmp_path: Path) -> None:
    db = tmp_path / "ro.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
        note = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
        expected = (await _observe(memory, note.id)).to_dict()
    uri = f"{db.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        batch = _compute_memory_input_observations(
            conn, SCOPE.scope_key, (note.id,), 16
        )
        assert not conn.in_transaction
    assert batch.to_dict() == expected


def test_concurrent_write_cannot_split_the_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "race.db"
    clock = _Clock()
    writer = SyncAgentMemory.open(db, scope=SCOPE)
    try:
        source = writer.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
        note = writer.remember_derived(NOTE, source_memory_ids=[source.id])
        seq_before = _rows(
            db,
            "SELECT MAX(seq) FROM audit_journal WHERE scope_key = ?",
            (SCOPE.scope_key,),
        )[0][0]

        original_journal = sqlite_observation._read_journal
        original_supersede = sqlite_store._supersede
        committed = threading.Event()

        def supersede_then_signal(*args: Any, **kwargs: Any) -> Any:
            # The store's write transaction has committed when this returns;
            # signal before the store's post-write WAL checkpoint, which would
            # otherwise wait for our still-open read snapshot.
            result = original_supersede(*args, **kwargs)
            committed.set()
            return result

        monkeypatch.setattr(sqlite_store, "_supersede", supersede_then_signal)
        competing = threading.Thread(
            target=writer.supersede,
            args=(source.id, "Atlas listens on 9090."),
            kwargs={"effective_at": clock()},
        )

        def barrier(*args: Any, **kwargs: Any) -> Any:
            # Runs after the lineage was read inside the snapshot: let a
            # competing supersession commit on another connection, then go on.
            if not competing.is_alive() and not committed.is_set():
                competing.start()
                assert committed.wait(timeout=30)
            return original_journal(*args, **kwargs)

        monkeypatch.setattr(sqlite_observation, "_read_journal", barrier)
        with closing(sqlite3.connect(db)) as conn:
            batch = _compute_memory_input_observations(
                conn, SCOPE.scope_key, (note.id,), 16
            )
        competing.join(timeout=30)
        assert committed.is_set() and not competing.is_alive()
        observation = batch[note.id]
        # Everything reflects the state before the competing write.
        assert batch.journal_seq == seq_before
        assert observation.status == "current"
        assert observation.sources[0].current_revision_id == source.id
        assert observation.origin_matches_current is True

        monkeypatch.setattr(sqlite_observation, "_read_journal", original_journal)
        fresh = writer.observe_memory_inputs([note.id])
        assert fresh.journal_seq > seq_before
        assert fresh[note.id].status == "stale"
    finally:
        writer.close()


async def test_storage_errors_are_wrapped(
    memory: AgentMemory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(sqlite_observation, "_read_journal", broken)
    note = await memory.remember("x", kind=MemoryKind.FACT)
    with pytest.raises(StorageError):
        await memory.observe_memory_inputs([note.id])


# ---------------------------------------------------------------------------
# Clients and the JSON contract
# ---------------------------------------------------------------------------


def test_sync_client_and_session_match_async(tmp_path: Path) -> None:
    db = tmp_path / "sync.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        source = memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
        note = memory.remember_derived(NOTE, source_memory_ids=[source.id])
        batch = memory.observe_memory_inputs([note.id], max_depth=4)
        assert isinstance(batch, MemoryInputObservations)
        assert batch.max_depth == 4
        assert batch[note.id].status == "current"
        session = memory.start_session(session_id="s-1")
        scoped = session.observe_memory_inputs([note.id])
        # A session scope is a different exact scope.
        assert scoped[note.id].available is False


async def test_custom_store_without_support_fails_closed() -> None:
    class LegacyStore:
        pass

    client = AgentMemory(LegacyStore(), SCOPE)  # type: ignore[arg-type]
    with pytest.raises(StorageError, match="observe_memory_inputs"):
        await client.observe_memory_inputs(["x"])


_OBSERVATION_KEYS = {
    "memory_id",
    "available",
    "status",
    "record_status",
    "current_revision_id",
    "derived",
    "origin_matches_current",
    "eligibility_changed_since_derivation",
    "source_revised_since_derivation",
    "stale_source_ids",
    "unavailable_source_ids",
    "revalidated",
    "review_recorded",
    "review_ref",
    "review_current",
    "eligibility_changed_since_review",
    "eligibility_generation",
    "lineage_complete",
    "required_count",
    "checked_count",
    "unchecked_ids",
    "changed_ids",
    "quarantined_ids",
    "revoked_ids",
    "conflicted_ids",
    "truncated_at_ids",
    "cycle_detected",
    "quarantine_reason",
    "prior_quarantine_reason",
    "unreviewed_ancestor_ids",
    "origin_ref",
    "dependency_revision",
    "reason_codes",
    "sources",
}
_SOURCE_KEYS = {
    "source_id",
    "depth",
    "present",
    "status",
    "current_revision_id",
    "current_revision_status",
    "revision_matches",
    "eligibility_generation",
    "eligibility_changed_since_derivation",
    "quarantine_reason",
    "prior_quarantine_reason",
    "checked",
}


async def test_json_contract_shape_and_types(memory: AgentMemory) -> None:
    clock = _Clock()
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    note = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
    await _aba(memory, source, clock)
    await memory.revalidate(note.id)
    batch = await _observe(memory, note.id, "missing")
    payload = batch.to_dict()
    assert set(payload) == {
        "schema",
        "journal_seq",
        "max_depth",
        "requested_count",
        "available_count",
        "unavailable_ids",
        "observations",
    }
    assert (
        payload["schema"]
        == OBSERVATION_SCHEMA
        == "mnemocore.memory-input-observation/1"
    )
    assert json.loads(json.dumps(payload)) == payload
    for item in payload["observations"]:
        assert set(item) == _OBSERVATION_KEYS
        assert item["status"] in OBSERVATION_STATUSES
        assert set(item["reason_codes"]) <= REASON_CODES
        assert item["reason_codes"] == sorted(item["reason_codes"])
        assert type(item["checked_count"]) is int
        assert item["required_count"] is None or type(item["required_count"]) is int
        for source_item in item["sources"]:
            assert set(source_item) == _SOURCE_KEYS
    observed = payload["observations"][0]
    assert observed["origin_matches_current"] is False
    assert observed["revalidated"] is True
    assert observed["sources"][0]["revision_matches"] is False
    missing = payload["observations"][1]
    assert missing["available"] is False
    assert missing["sources"] == []
    assert missing["required_count"] is None


def test_models_validate_their_invariants() -> None:
    with pytest.raises(ValidationError):
        SourceObservation(source_id="", depth=1)
    with pytest.raises(ValidationError):
        SourceObservation(source_id="s", depth=0)
    with pytest.raises(ValidationError):
        MemoryInputObservation(memory_id="m", status="green")
    with pytest.raises(ValidationError):
        MemoryInputObservation(memory_id="m", reason_codes=("MADE_UP",))
    with pytest.raises(ValidationError):
        MemoryInputObservation(memory_id="m", required_count=True)
    with pytest.raises(ValidationError):
        MemoryInputObservation(memory_id="m", checked_count=2, required_count=1)
    unavailable = MemoryInputObservation.unavailable("m")
    assert unavailable.available is False
    assert unavailable.reason_codes == ("RECORD_UNAVAILABLE",)
    with pytest.raises(ValidationError):
        MemoryInputObservations(journal_seq=-1, max_depth=16, observations=())
    with pytest.raises(ValidationError):
        MemoryInputObservations(
            journal_seq=0,
            max_depth=16,
            observations=(unavailable, MemoryInputObservation.unavailable("m")),
        )
    batch = MemoryInputObservations(
        journal_seq=0, max_depth=16, observations=(unavailable,)
    )
    assert batch.get("other") is None
    with pytest.raises(KeyError):
        batch["other"]


# ---------------------------------------------------------------------------
# HF #194015 matrix, intermediate ancestors, quarantine reason & max_depth
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("origin", ["pre_aba", "post_aba"])
@pytest.mark.parametrize(
    "scenario",
    [
        "unreviewed_none",
        "unreviewed_qr",
        "reviewed_none",
        "qr_then_review",
        "review_then_qr",
    ],
)
async def test_hf_194015_symmetric_depth_matrix(
    tmp_path: Path, origin: str, scenario: str
) -> None:
    """Symmetric depth-2 matrix across origins, review, and quarantine+restore."""
    from mnemocore.agent_memory.cache_context import compile_cache_stable_context
    from mnemocore.agent_memory.context import (
        REVIEW_STALE_MARKER,
        SOURCE_REVISED_MARKER,
        render_context_item,
    )

    clock = _Clock()
    db = tmp_path / f"{origin}_{scenario}.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        v1 = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
        pre_handoff = await memory.remember_derived(
            "Pre-ABA handoff: Atlas listens on 8080.", source_memory_ids=[v1.id]
        )
        pre_note = await memory.remember_derived(
            NOTE, source_memory_ids=[pre_handoff.id]
        )
        _, v3 = await _aba(memory, v1, clock)
        post_handoff = await memory.remember_derived(
            "Post-ABA handoff: Atlas listens on 8080.", source_memory_ids=[v3.id]
        )
        post_note = await memory.remember_derived(
            NOTE, source_memory_ids=[post_handoff.id]
        )

        if origin == "pre_aba":
            handoff, note = pre_handoff, pre_note
            origin_matches = False
        else:
            handoff, note = post_handoff, post_note
            origin_matches = True

        if scenario == "unreviewed_qr":
            await memory.quarantine(v3.id, reason="disputed")
            await memory.restore(v3.id)
        elif scenario == "reviewed_none":
            await memory.revalidate(handoff.id)
            await memory.revalidate(note.id)
        elif scenario == "qr_then_review":
            await memory.quarantine(v3.id, reason="disputed")
            await memory.restore(v3.id)
            await memory.revalidate(handoff.id)
            await memory.revalidate(note.id)
        elif scenario == "review_then_qr":
            await memory.revalidate(handoff.id)
            await memory.revalidate(note.id)
            await memory.quarantine(v3.id, reason="disputed")
            await memory.restore(v3.id)

        obs = _one(await _observe(memory, note.id), note.id)
        verdict = (await memory.source_revisions([note.id]))[note.id]
        receipt = await memory.explain(note.id)
        pack = await memory.compile_context("Probe Atlas 8080", token_budget=4000)
        items = {
            item.receipt.memory_id: item
            for level in ("core", "working", "episodic", "semantic", "procedural")
            for item in getattr(pack, level)
        }
        item = items[note.id]
        rendered = render_context_item(item)
        cache_res = compile_cache_stable_context(
            [await memory.get(note.id)], source_revisions={note.id: verdict}
        )

    assert (obs.required_count, obs.checked_count) == (2, 2)
    assert obs.origin_matches_current is origin_matches
    assert obs.quarantine_reason is None
    if scenario in {"reviewed_none", "qr_then_review"} or (
        origin == "post_aba" and scenario == "unreviewed_none"
    ):
        assert obs.unreviewed_ancestor_ids == ()
    else:
        assert obs.unreviewed_ancestor_ids == (handoff.id,)
        assert "ANCESTOR_NOT_CURRENT" in obs.reason_codes

    has_qr = scenario in {"unreviewed_qr", "qr_then_review", "review_then_qr"}
    assert obs.eligibility_changed_since_derivation is has_qr
    if has_qr:
        assert obs.prior_quarantine_reason == "disputed"
    else:
        assert obs.prior_quarantine_reason is None

    if scenario == "unreviewed_none":
        expected_status = "stale" if origin == "pre_aba" else "current"
        assert obs.status == expected_status
        assert obs.revalidated is False
        assert obs.review_current is False
        assert verdict.eligibility_changed_since_review is False
        assert verdict.review_current is False
        assert receipt.eligibility_changed_since_review is False
        assert item.eligibility_changed_since_review is False
        assert REVIEW_STALE_MARKER not in rendered
        assert (SOURCE_REVISED_MARKER in rendered) is (origin == "pre_aba")
        assert cache_res.review_stale_ids == ()
    elif scenario == "unreviewed_qr":
        assert obs.status == "stale"
        assert obs.revalidated is False
        assert obs.review_current is False
        assert "SOURCE_ELIGIBILITY_CHANGED" in obs.reason_codes
        assert verdict.eligibility_changed_since_review is False
        assert REVIEW_STALE_MARKER not in rendered
        assert cache_res.review_stale_ids == ()
    elif scenario in {"reviewed_none", "qr_then_review"}:
        assert obs.status == "revalidated"
        assert obs.revalidated is True
        assert obs.review_current is True
        assert obs.eligibility_changed_since_review is False
        assert verdict.revalidated is True
        assert verdict.eligibility_changed_since_review is False
        assert verdict.review_current is True
        assert receipt.review_current is True
        assert item.review_current is True
        assert rendered == item.content
        assert cache_res.review_stale_ids == ()
        assert cache_res.prefix_invalidated is False
    else:  # review_then_qr
        assert obs.status == "stale"
        assert obs.revalidated is True
        assert obs.review_current is False
        assert obs.eligibility_changed_since_review is True
        assert "REVIEW_PREDATES_ELIGIBILITY_CHANGE" in obs.reason_codes
        assert verdict.revalidated is True
        assert verdict.eligibility_changed_since_review is True
        assert verdict.review_current is False
        assert receipt.revalidated is True
        assert receipt.eligibility_changed_since_review is True
        assert receipt.review_current is False
        assert item.revalidated is True
        assert item.eligibility_changed_since_review is True
        assert item.review_current is False
        assert rendered.startswith(f"{REVIEW_STALE_MARKER} ")
        assert cache_res.review_stale_ids == (note.id,)
        assert REVIEW_STALE_MARKER in cache_res.stable_prefix
        assert cache_res.prefix_invalidated is True


async def test_checklist_only_revalidation_flags_stale_intermediate_ancestor(
    memory: AgentMemory,
) -> None:
    clock = _Clock()
    fact = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    handoff = await memory.remember_derived(
        "Handoff: Atlas on 8080.", source_memory_ids=[fact.id]
    )
    checklist = await memory.remember_derived(NOTE, source_memory_ids=[handoff.id])

    # Unreviewed handoff after quarantine+restore, only checklist revalidated.
    await memory.quarantine(fact.id, reason="security")
    await memory.restore(fact.id)
    await memory.revalidate(checklist.id)
    obs = _one(await _observe(memory, checklist.id, handoff.id), checklist.id)
    assert obs.status == "revalidated"
    assert obs.review_current is True
    assert obs.unreviewed_ancestor_ids == (handoff.id,)
    assert "ANCESTOR_NOT_CURRENT" in obs.reason_codes
    assert obs.prior_quarantine_reason == "security"

    # Revalidating handoff clears the ancestor signal.
    await memory.revalidate(handoff.id)
    both = _one(await _observe(memory, checklist.id), checklist.id)
    assert both.unreviewed_ancestor_ids == ()
    assert "ANCESTOR_NOT_CURRENT" not in both.reason_codes

    # Both reviewed -> ABA -> only checklist revalidated -> handoff stale again.
    await _aba(memory, fact, clock)
    await memory.revalidate(checklist.id)
    aba_obs = _one(await _observe(memory, checklist.id), checklist.id)
    assert aba_obs.unreviewed_ancestor_ids == (handoff.id,)
    assert "ANCESTOR_NOT_CURRENT" in aba_obs.reason_codes

    # Revalidate handoff, then quarantine+restore root -> checklist-only re-review
    # flags handoff because handoff's review now predates the eligibility change.
    await memory.revalidate(handoff.id)
    assert (
        _one(await _observe(memory, checklist.id), checklist.id).unreviewed_ancestor_ids
        == ()
    )
    current_fact_id = next(
        s.current_revision_id
        for s in _one(await _observe(memory, checklist.id), checklist.id).sources
        if s.source_id == fact.id
    )
    assert current_fact_id is not None
    await memory.quarantine(current_fact_id, reason="withdrawn")
    await memory.restore(current_fact_id)
    await memory.revalidate(checklist.id)
    stale_rev_obs = _one(await _observe(memory, checklist.id), checklist.id)
    assert stale_rev_obs.unreviewed_ancestor_ids == (handoff.id,)
    assert "ANCESTOR_NOT_CURRENT" in stale_rev_obs.reason_codes


async def test_prior_quarantine_reason_follows_audit_journal_seq_and_allowlist(
    tmp_path: Path,
) -> None:
    db = tmp_path / "reason_order.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
        note = await memory.remember_derived(NOTE, source_memory_ids=[source.id])
        await memory.quarantine(source.id, reason="disputed")
        await memory.restore(source.id)
        await memory.quarantine(source.id, reason="secret-free-text-canary")
        await memory.restore(source.id)

        # Verify restored reason is allowlisted and free text never leaks.
        obs = _one(await _observe(memory, note.id), note.id)
        assert obs.quarantine_reason is None
        assert obs.prior_quarantine_reason == "unspecified"
        assert obs.sources[0].quarantine_reason is None
        assert obs.sources[0].prior_quarantine_reason == "unspecified"
        assert "canary" not in json.dumps(obs.to_dict())

    # Insert a newer-timestamped quarantine event with NO matching journal bump
    # (simulating clock skew where an earlier event_id has a later occurred_at);
    # observation must still pick the event referenced by the highest journal seq.
    with closing(sqlite3.connect(db)) as conn:
        first_q_id = conn.execute(
            "SELECT id FROM memory_events WHERE scope_key = ? AND event_type = 'quarantined' "
            "AND payload_json LIKE '%disputed%'",
            (SCOPE.scope_key,),
        ).fetchone()[0]
        # The immutability trigger lives in _IMMUTABLE_TRIGGER_SQL; restore it
        # verbatim so the schema validator accepts the reopened database.
        trigger_sql = _IMMUTABLE_TRIGGER_SQL["trg_memory_events_immutable_update"]
        conn.execute("DROP TRIGGER IF EXISTS trg_memory_events_immutable_update")
        try:
            conn.execute(
                "UPDATE memory_events SET occurred_at = '2099-01-01T00:00:00.000000Z' WHERE id = ?",
                (first_q_id,),
            )
            conn.commit()
        finally:
            conn.execute(trigger_sql)
            conn.commit()
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        obs_after = _one(await _observe(memory, note.id), note.id)
    assert obs_after.prior_quarantine_reason == "unspecified"
    assert obs_after.sources[0].prior_quarantine_reason == "unspecified"


async def test_max_depth_parity_and_custom_store_compatibility(tmp_path: Path) -> None:
    db = tmp_path / "depth.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        root = await memory.remember("Root fact", kind=MemoryKind.FACT)
        chain = [root]
        for idx in range(18):
            chain.append(
                await memory.remember_derived(
                    f"Level {idx}", source_memory_ids=[chain[-1].id]
                )
            )
        tail = chain[-1]
        # Default 16 truncates; max_depth=20 succeeds on all facades.
        assert (await memory.source_revisions([tail.id]))[
            tail.id
        ].source_revised_since_derivation is True
        assert (await memory.source_revisions([tail.id], max_depth=20))[
            tail.id
        ].source_revised_since_derivation is False
        assert (await memory.revalidate(tail.id, max_depth=20)).revalidated is True
        obs = _one(await _observe(memory, tail.id, max_depth=20), tail.id)
        assert obs.lineage_complete is True
        assert obs.review_current is True
        assert obs.required_count == 18

    # SyncAgentMemory refuses to run on a thread with a running event loop, so
    # the sync facade is exercised from a worker thread.
    def _sync_facade_checks() -> None:
        sess_scope = MemoryScope(
            tenant_id=SCOPE.tenant_id,
            user_id=SCOPE.user_id,
            agent_id=SCOPE.agent_id,
            project_id=SCOPE.project_id,
            session_id="s-depth",
        )
        with SyncAgentMemory.open(db, scope=sess_scope) as sess_writer:
            s_chain = [sess_writer.remember("Session root", kind=MemoryKind.FACT)]
            for idx in range(18):
                s_chain.append(
                    sess_writer.remember_derived(
                        f"Session level {idx}", source_memory_ids=[s_chain[-1].id]
                    )
                )
            s_tail = s_chain[-1].id
        with SyncAgentMemory.open(db, scope=SCOPE) as sync_mem:
            assert (
                sync_mem.source_revisions([tail.id], max_depth=20)[tail.id].revalidated
                is True
            )
            assert sync_mem.revalidate(tail.id, max_depth=20).revalidated is True
            session = sync_mem.start_session(session_id="s-depth")
            # Exact-scope isolation: base-scope tail is absent from session.
            assert session.source_revisions([tail.id], max_depth=20) == {}
            # Real 18-level chain inside session scope verifies max_depth forwarding.
            default_verdict = session.source_revisions([s_tail])[s_tail]
            assert default_verdict.source_revised_since_derivation is True
            deep_verdict = session.source_revisions([s_tail], max_depth=20)[s_tail]
            assert deep_verdict.source_revised_since_derivation is False

    await asyncio.to_thread(_sync_facade_checks)

    class _NoMaxDepthStore:
        async def source_revisions(
            self, scope: MemoryScope, memory_ids: Any
        ) -> dict[str, Any]:
            return {}

        async def revalidate(
            self,
            scope: MemoryScope,
            memory_id: str,
            *,
            reason: str = "",
            actor: str = "",
        ) -> Any:
            from mnemocore.agent_memory.models import SourceRevision

            return SourceRevision(memory_id=memory_id, revalidated=True)

    compat = AgentMemory(_NoMaxDepthStore(), SCOPE)  # type: ignore[arg-type]
    assert await compat.source_revisions(["m"]) == {}
    assert (await compat.revalidate("m")).revalidated is True
    with pytest.raises(StorageError, match="max_depth"):
        await compat.source_revisions(["m"], max_depth=20)
    with pytest.raises(StorageError, match="max_depth"):
        await compat.revalidate("m", max_depth=20)

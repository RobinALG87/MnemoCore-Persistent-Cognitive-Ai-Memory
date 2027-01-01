"""Read-time transitive source-revision staleness and explicit revalidation.

Scenario (Hugging Face forum feedback): FACT -> remember_derived(HANDOFF) ->
remember_derived(CHECKLIST). When the fact is superseded, even back to the same
text (ABA: 47319 -> 51842 -> 47319), every derived descendant must read as
source-revised at pack time, whether or not its ancestors fit the token budget.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    SOURCE_REVISED_MARKER,
    AgentMemory,
    MemoryConflictError,
    MemoryKind,
    MemoryNotFoundError,
    MemoryRecord,
    MemoryScope,
    SourceRevision,
    SyncAgentMemory,
    ValidationError,
    render_context_item,
)
from mnemocore.agent_memory.hashchain import (
    REVALIDATED_EVENT_TYPE,
    _parse_revalidation_payload,
    revalidation_ancestry_digest,
)
from mnemocore.agent_memory.provenance import extract_provenance
from mnemocore.agent_memory.schema import _GUARD_TRIGGER_SQL
from mnemocore.agent_memory.sqlite_revision import _compute_source_revisions

SCOPE = MemoryScope(tenant_id="acme", user_id="ops", agent_id="shift", project_id="p1")
OTHER_SCOPE = MemoryScope(
    tenant_id="acme", user_id="ops", agent_id="shift", project_id="p2"
)
FIRST_REVISION_AT = "2026-12-01T00:00:00Z"
SECOND_REVISION_AT = "2026-12-02T00:00:00Z"
THIRD_REVISION_AT = "2026-12-03T00:00:00Z"


async def _chain(
    memory: AgentMemory, service: str, port: int
) -> tuple[MemoryRecord, MemoryRecord, MemoryRecord]:
    """FACT -> SUMMARY handoff -> PROCEDURE checklist via ``remember_derived``."""
    fact = await memory.remember(
        f"{service} service listens on port {port}", kind=MemoryKind.FACT
    )
    handoff = await memory.remember_derived(
        f"Shift handoff: {service} is reachable on {port}",
        source_memory_ids=[fact.id],
    )
    checklist = await memory.remember_derived(
        f"Checklist: probe {service} on {port} before deploy",
        source_memory_ids=[handoff.id],
        kind=MemoryKind.PROCEDURE,
    )
    return fact, handoff, checklist


async def _aba(memory: AgentMemory, fact: MemoryRecord, *, away: int) -> MemoryRecord:
    """Supersede *fact* to another port and back to its original text."""
    detour = await memory.supersede(
        fact.id, f"{fact.content[:-5]}{away}", effective_at=FIRST_REVISION_AT
    )
    return await memory.supersede(
        detour.id, fact.content, effective_at=SECOND_REVISION_AT
    )


def _stale(memory_id: str, *stale_ids: str) -> SourceRevision:
    return SourceRevision(
        memory_id=memory_id,
        source_revised_since_derivation=True,
        stale_source_ids=tuple(sorted(stale_ids)),
    )


def _removed(memory_id: str, *stale_ids: str) -> SourceRevision:
    """A stale verdict whose stale sources are all quarantined or removed."""
    return replace(
        _stale(memory_id, *stale_ids), unavailable_source_ids=tuple(sorted(stale_ids))
    )


def _rows(db: Path, sql: str, params: tuple = ()) -> list[tuple]:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(sql, params).fetchall()


def _table_counts(db: Path) -> dict[str, int]:
    with closing(sqlite3.connect(db)) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'memory_fts%' ORDER BY name"
            )
        ]
        return {
            name: conn.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
            for name in tables
        }


@contextmanager
def _pathological_writer(db: Path) -> Iterator[sqlite3.Connection]:
    """Raw connection for constructing graphs the public API cannot produce.

    Test-only fixture: it temporarily drops the relation scope guards so a
    test can model tampering or corruption, then restores them.
    """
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
    conn: sqlite3.Connection,
    scope: MemoryScope,
    source_id: str,
    target_id: str,
    relation_type: str,
) -> None:
    event_id = conn.execute(
        "SELECT id FROM memory_events WHERE scope_key = ? LIMIT 1",
        (scope.scope_key,),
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
            scope.scope_key,
            source_id,
            target_id,
            relation_type,
            event_id,
        ),
    )


@pytest.fixture
async def memory(tmp_path: Path):
    client = await AgentMemory.open(tmp_path / "revision.db", scope=SCOPE)
    try:
        yield client
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------


async def test_fresh_lineage_and_plain_memories_are_clean(memory: AgentMemory):
    fact, handoff, checklist = await _chain(memory, "Atlas", 47319)

    verdicts = await memory.source_revisions(
        [fact.id, handoff.id, checklist.id, "missing-id", f"  {fact.id}  "]
    )

    assert verdicts == {
        fact.id: SourceRevision(memory_id=fact.id),
        handoff.id: SourceRevision(memory_id=handoff.id),
        checklist.id: SourceRevision(memory_id=checklist.id),
    }
    assert await memory.source_revisions([]) == {}


async def test_source_revisions_rejects_invalid_input(memory: AgentMemory):
    for bad in ("abc", b"abc", None, [""], [" "], [3]):
        with pytest.raises(ValidationError):
            await memory.source_revisions(bad)  # type: ignore[arg-type]
    for depth in (0, -1, True, 1.5, 10_000):
        with pytest.raises(ValidationError):
            await memory._store.source_revisions(SCOPE, ["x"], max_depth=depth)


async def test_aba_supersession_flags_depth_one_and_depth_two(memory: AgentMemory):
    fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
    current = await _aba(memory, fact, away=51842)
    assert current.content == fact.content  # same text: only ids reveal the ABA

    verdicts = await memory.source_revisions([handoff.id, checklist.id, current.id])

    assert verdicts[handoff.id] == _stale(handoff.id, fact.id)
    assert verdicts[checklist.id] == _stale(checklist.id, fact.id)
    # The live replacement records its predecessor for traceability, but it is
    # a new revision of the fact, not a memory derived from a revised source.
    assert verdicts[current.id] == SourceRevision(memory_id=current.id)


async def test_note_derived_from_current_revision_is_clean(memory: AgentMemory):
    fact, _, _ = await _chain(memory, "Atlas", 47319)
    current = await _aba(memory, fact, away=51842)
    fresh = await memory.remember_derived(
        "Shift handoff: Atlas is reachable on 47319 (re-derived)",
        source_memory_ids=[current.id],
    )

    assert await memory.source_revisions([fresh.id]) == {
        fresh.id: SourceRevision(memory_id=fresh.id)
    }


async def test_compile_context_flags_checklist_when_ancestors_miss_the_budget(
    memory: AgentMemory,
):
    fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
    current = await _aba(memory, fact, away=51842)

    pack = await memory.compile_context("Atlas 47319", token_budget=12)

    assert [item.receipt.memory_id for item in pack.procedural] == [checklist.id]
    selected = {
        item.receipt.memory_id
        for level in ("core", "working", "procedural", "episodic", "semantic")
        for item in getattr(pack, level)
    }
    assert {fact.id, handoff.id, current.id}.isdisjoint(selected)
    assert {handoff.id, current.id} <= set(pack.skipped_ids)
    item = pack.procedural[0]
    assert item.source_revised_since_derivation is True
    assert item.stale_source_ids == (fact.id,)
    assert render_context_item(item).startswith(SOURCE_REVISED_MARKER)

    roomy = await memory.compile_context("Atlas 47319", token_budget=4000)
    assert roomy.skipped_ids == ()
    flagged = {
        item.receipt.memory_id: item.source_revised_since_derivation
        for level in ("procedural", "semantic")
        for item in getattr(roomy, level)
    }
    assert flagged == {checklist.id: True, handoff.id: True, current.id: False}


async def test_unrelated_service_supersession_does_not_flag_atlas(
    memory: AgentMemory,
):
    _, atlas_handoff, atlas_checklist = await _chain(memory, "Atlas", 47319)
    bravo_fact, bravo_handoff, _ = await _chain(memory, "Bravo", 51842)
    await _aba(memory, bravo_fact, away=47319)

    verdicts = await memory.source_revisions(
        [atlas_handoff.id, atlas_checklist.id, bravo_handoff.id]
    )

    assert not verdicts[atlas_handoff.id].source_revised_since_derivation
    assert not verdicts[atlas_checklist.id].source_revised_since_derivation
    assert verdicts[bravo_handoff.id] == _stale(bravo_handoff.id, bravo_fact.id)


async def test_arbitrary_port_swap_is_detected_by_ids_not_text(memory: AgentMemory):
    atlas_fact, atlas_handoff, atlas_checklist = await _chain(memory, "Atlas", 47319)
    bravo_fact, bravo_handoff, bravo_checklist = await _chain(memory, "Bravo", 51842)
    await memory.supersede(
        atlas_fact.id,
        "Atlas service listens on port 51842",
        effective_at=FIRST_REVISION_AT,
    )
    await memory.supersede(
        bravo_fact.id,
        "Bravo service listens on port 47319",
        effective_at=FIRST_REVISION_AT,
    )

    verdicts = await memory.source_revisions(
        [atlas_handoff.id, atlas_checklist.id, bravo_handoff.id, bravo_checklist.id]
    )

    assert verdicts[atlas_handoff.id].stale_source_ids == (atlas_fact.id,)
    assert verdicts[atlas_checklist.id].stale_source_ids == (atlas_fact.id,)
    assert verdicts[bravo_handoff.id].stale_source_ids == (bravo_fact.id,)
    assert verdicts[bravo_checklist.id].stale_source_ids == (bravo_fact.id,)


async def test_quarantined_ancestor_flags_descendants_until_restored(
    memory: AgentMemory,
):
    fact, handoff, checklist = await _chain(memory, "Atlas", 47319)

    await memory.quarantine(handoff.id, reason="poisoned handoff")
    verdicts = await memory.source_revisions([handoff.id, checklist.id])
    assert verdicts[checklist.id] == _removed(checklist.id, handoff.id)
    assert verdicts[handoff.id] == SourceRevision(memory_id=handoff.id)

    await memory.restore(handoff.id, reason="reviewed")
    assert not (await memory.source_revisions([checklist.id]))[
        checklist.id
    ].source_revised_since_derivation

    await memory.quarantine(fact.id, reason="poisoned fact")
    verdicts = await memory.source_revisions([handoff.id, checklist.id])
    assert verdicts[handoff.id] == _removed(handoff.id, fact.id)
    assert verdicts[checklist.id] == _removed(checklist.id, fact.id)


async def test_forgotten_ancestor_flags_descendants(memory: AgentMemory):
    fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
    await memory.forget(fact.id, reason="retired service")

    verdicts = await memory.source_revisions([handoff.id, checklist.id])

    assert verdicts[handoff.id] == _removed(handoff.id, fact.id)
    assert verdicts[checklist.id] == _removed(checklist.id, fact.id)


async def test_missing_ancestor_row_flags_descendants(tmp_path: Path):
    db = tmp_path / "erased.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
    # The public erase() refuses to strand dependants without cascade=True, so
    # a missing ancestor row models out-of-band deletion or corruption.
    with _pathological_writer(db) as conn:
        conn.execute("DELETE FROM memory_relations WHERE target_id = ?", (fact.id,))
        conn.execute("DELETE FROM memory_commitments WHERE memory_id = ?", (fact.id,))
        conn.execute("DELETE FROM memory_lifecycle WHERE memory_id = ?", (fact.id,))
        conn.execute("DELETE FROM memory_history WHERE memory_id = ?", (fact.id,))
        conn.execute("DELETE FROM memories WHERE id = ?", (fact.id,))

    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        verdicts = await memory.source_revisions([handoff.id, checklist.id])
        assert verdicts[handoff.id] == _removed(handoff.id, fact.id)
        assert verdicts[checklist.id] == _removed(checklist.id, fact.id)


async def test_cascade_erase_removes_the_whole_lineage(memory: AgentMemory):
    fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
    await memory.revalidate(checklist.id)

    await memory.erase([fact.id], cascade=True)

    assert await memory.source_revisions([fact.id, handoff.id, checklist.id]) == {}
    assert (await memory.verify_chain()).valid
    assert (await memory.verify_commitments()).valid


async def test_lineage_cycles_terminate(tmp_path: Path):
    db = tmp_path / "cycle.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
    with _pathological_writer(db) as conn:
        _insert_relation(conn, SCOPE, handoff.id, checklist.id, "derived_from")
        _insert_relation(conn, SCOPE, fact.id, fact.id, "derived_from")

    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        verdicts = await memory.source_revisions([fact.id, handoff.id, checklist.id])
        assert all(
            not verdict.source_revised_since_derivation for verdict in verdicts.values()
        )
        await memory.supersede(
            fact.id, "Atlas service listens on port 1", effective_at=FIRST_REVISION_AT
        )
        verdicts = await memory.source_revisions([handoff.id, checklist.id])
        assert verdicts[handoff.id] == _stale(handoff.id, fact.id)
        assert verdicts[checklist.id] == _stale(checklist.id, fact.id)


@pytest.mark.parametrize("anomaly", ["cycle", "fork"])
async def test_ambiguous_supersession_head_blocks_revalidation(
    tmp_path: Path, anomaly: str
):
    db = tmp_path / f"{anomaly}.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        fact, handoff, _ = await _chain(memory, "Atlas", 47319)
        current = await memory.supersede(
            fact.id, "Atlas service listens on port 2", effective_at=FIRST_REVISION_AT
        )
        other = await memory.remember("Unrelated fact", kind=MemoryKind.FACT)
    with _pathological_writer(db) as conn:
        if anomaly == "cycle":
            _insert_relation(conn, SCOPE, fact.id, current.id, "supersedes")
        else:
            _insert_relation(conn, SCOPE, other.id, fact.id, "supersedes")

    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        verdict = (await memory.source_revisions([handoff.id]))[handoff.id]
        assert verdict == _removed(handoff.id, fact.id)
        with pytest.raises(MemoryConflictError, match=fact.id):
            await memory.revalidate(handoff.id)


async def test_lineage_deeper_than_max_depth_fails_closed(memory: AgentMemory):
    root = await memory.remember("Root fact", kind=MemoryKind.FACT)
    chain = [root]
    for level in range(17):
        chain.append(
            await memory.remember_derived(
                f"Derived note level {level}", source_memory_ids=[chain[-1].id]
            )
        )
    tail = chain[-1]

    store = memory._store
    shallow = (await store.source_revisions(SCOPE, [chain[3].id], max_depth=2))[
        chain[3].id
    ]
    assert shallow == _stale(chain[3].id, chain[1].id)
    assert (await store.source_revisions(SCOPE, [chain[3].id], max_depth=3))[
        chain[3].id
    ] == SourceRevision(memory_id=chain[3].id)

    # 17 ancestors: the default 16-level walk cannot see the root.
    verdict = (await memory.source_revisions([tail.id]))[tail.id]
    assert verdict == _stale(tail.id, chain[1].id)
    with pytest.raises(MemoryConflictError, match="deeper than 16"):
        await memory.revalidate(tail.id)
    # One level shallower is fully visible and therefore revalidatable.
    assert (await memory.revalidate(chain[-2].id)).revalidated is True


async def test_exact_scope_isolation(tmp_path: Path):
    db = tmp_path / "scopes.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        _, handoff, checklist = await _chain(memory, "Atlas", 47319)
    async with await AgentMemory.open(db, scope=OTHER_SCOPE) as other:
        other_fact, other_handoff, _ = await _chain(other, "Atlas", 47319)
        await _aba(other, other_fact, away=51842)
        assert await other.source_revisions([handoff.id, checklist.id]) == {}
    # Model a tampered cross-scope edge from this scope's notes to the other
    # scope's superseded fact: it must never leak into this scope's verdict.
    with _pathological_writer(db) as conn:
        _insert_relation(conn, OTHER_SCOPE, checklist.id, other_fact.id, "derived_from")
        _insert_relation(conn, OTHER_SCOPE, handoff.id, other_fact.id, "derived_from")

    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        verdicts = await memory.source_revisions(
            [handoff.id, checklist.id, other_handoff.id]
        )
        assert set(verdicts) == {handoff.id, checklist.id}
        assert not any(v.source_revised_since_derivation for v in verdicts.values())


async def test_session_compile_judges_ancestor_scope_memories(tmp_path: Path):
    async with await AgentMemory.open(tmp_path / "s.db", scope=SCOPE) as memory:
        fact, _, checklist = await _chain(memory, "Atlas", 47319)
        await _aba(memory, fact, away=51842)
        session = await memory.start_session("deploy")

        pack = await session.compile_context("Checklist Atlas", token_budget=4000)

        item = next(i for i in pack.procedural if i.receipt.memory_id == checklist.id)
        assert item.stale_source_ids == (fact.id,)
        assert await session.source_revisions([checklist.id]) == {}


async def test_explain_stamps_present_time_staleness_only(memory: AgentMemory):
    fact, handoff, _ = await _chain(memory, "Atlas", 47319)
    assert not (await memory.explain(handoff.id)).source_revised_since_derivation

    await _aba(memory, fact, away=51842)

    receipt = await memory.explain(handoff.id)
    assert receipt.source_revised_since_derivation is True
    assert receipt.stale_source_ids == (fact.id,)
    historical = await memory.explain(
        handoff.id, known_at=datetime.now(timezone.utc).isoformat()
    )
    assert historical.source_revised_since_derivation is False


async def test_compile_context_tolerates_legacy_store_without_verdicts(
    memory: AgentMemory,
):
    fact, _, checklist = await _chain(memory, "Atlas", 47319)
    await _aba(memory, fact, away=51842)

    class LegacyStore:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        async def recall(self, *args, **kwargs):
            return await self._inner.recall(*args, **kwargs)  # type: ignore[attr-defined]

    legacy = AgentMemory(LegacyStore(memory._store), SCOPE)  # type: ignore[arg-type]
    pack = await legacy.compile_context("Checklist Atlas", token_budget=4000)

    item = next(i for i in pack.procedural if i.receipt.memory_id == checklist.id)
    assert item.source_revised_since_derivation is False


# ---------------------------------------------------------------------------
# Zero-write read path
# ---------------------------------------------------------------------------


async def test_read_path_writes_nothing(tmp_path: Path):
    db = tmp_path / "zero-write.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
        await _aba(memory, fact, away=51842)
        await memory.revalidate(handoff.id)
        before_counts = _table_counts(db)
        before_bytes = hashlib.sha256(db.read_bytes()).hexdigest()
        changes_before = memory._store._conn_holder.get_or_open().total_changes

        for _ in range(2):
            await memory.source_revisions([fact.id, handoff.id, checklist.id])
            await memory.compile_context("Atlas 47319", token_budget=12)
            await memory.explain(checklist.id)

        assert memory._store._conn_holder.get_or_open().total_changes == (
            changes_before
        )
        assert _table_counts(db) == before_counts
        assert hashlib.sha256(db.read_bytes()).hexdigest() == before_bytes

    uri = f"{db.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as read_only:
        verdicts = _compute_source_revisions(
            read_only, SCOPE.scope_key, (handoff.id, checklist.id), 16
        )
    assert verdicts[handoff.id] == SourceRevision(
        memory_id=handoff.id, revalidated=True
    )
    assert verdicts[checklist.id] == _stale(checklist.id, fact.id)


# ---------------------------------------------------------------------------
# revalidate()
# ---------------------------------------------------------------------------


async def test_revalidate_clears_only_the_revalidated_note(memory: AgentMemory):
    fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
    twin = await memory.remember_derived(
        checklist.content, source_memory_ids=[handoff.id], kind=MemoryKind.PROCEDURE
    )
    current = await _aba(memory, fact, away=51842)

    result = await memory.revalidate(checklist.id, reason="probed 47319 by hand")

    assert result == SourceRevision(memory_id=checklist.id, revalidated=True)
    verdicts = await memory.source_revisions([checklist.id, twin.id, handoff.id])
    assert verdicts[checklist.id] == SourceRevision(
        memory_id=checklist.id, revalidated=True
    )
    assert verdicts[twin.id] == _stale(twin.id, fact.id)
    assert verdicts[handoff.id] == _stale(handoff.id, fact.id)

    await memory.supersede(
        current.id,
        "Atlas service listens on port 51842",
        effective_at=THIRD_REVISION_AT,
    )
    # The recorded head of the root fact is no longer its current revision.
    assert (await memory.source_revisions([checklist.id]))[checklist.id] == _stale(
        checklist.id, fact.id
    )


async def test_revalidate_retriggers_on_ancestor_quarantine(memory: AgentMemory):
    fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
    await memory.revalidate(checklist.id)

    await memory.quarantine(handoff.id, reason="suspicious")
    assert (await memory.source_revisions([checklist.id]))[checklist.id] == _removed(
        checklist.id, handoff.id
    )
    await memory.restore(handoff.id)
    assert (await memory.source_revisions([checklist.id]))[checklist.id].revalidated


async def test_revalidate_never_launders_trust_or_touches_the_memory(
    tmp_path: Path,
):
    db = tmp_path / "laundering.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
        await _aba(memory, fact, away=51842)
        before_record = await memory.get(checklist.id)
        before_counts = _table_counts(db)
        before_rows = {
            table: _rows(db, f'SELECT * FROM "{table}" ORDER BY 1')
            for table in ("memories", "memory_events", "memory_history")
        }

        await memory.revalidate(
            checklist.id,
            reason="secret-reason-canary-913",
            actor="actor-canary-ops-bot-771",
        )

        after_record = await memory.get(checklist.id)
        assert after_record == before_record
        provenance = extract_provenance(after_record)
        assert provenance is not None
        assert provenance == extract_provenance(before_record)
        assert provenance.attested is True  # minted by remember_derived, unchanged
        for table, rows in before_rows.items():
            assert _rows(db, f'SELECT * FROM "{table}" ORDER BY 1') == rows
        after_counts = _table_counts(db)
        assert after_counts == {
            **before_counts,
            "audit_journal": before_counts["audit_journal"] + 1,
        }

    entries = _rows(
        db,
        "SELECT memory_id, commitment, payload_json FROM audit_journal "
        "WHERE event_type = ?",
        (REVALIDATED_EVENT_TYPE,),
    )
    assert len(entries) == 1
    memory_id, commitment, payload_json = entries[0]
    assert memory_id == checklist.id
    assert (
        commitment
        == _rows(
            db,
            "SELECT content_hash FROM memory_commitments WHERE memory_id = ?",
            (checklist.id,),
        )[0][0]
    )
    payload = json.loads(payload_json)
    assert "actor" not in payload
    assert (
        payload["actor_digest"]
        == hashlib.sha256(b"actor-canary-ops-bot-771").hexdigest()
    )
    assert (
        payload["reason_digest"]
        == hashlib.sha256(b"secret-reason-canary-913").hexdigest()
    )
    assert payload["ancestry_digest"] == revalidation_ancestry_digest(
        payload["ancestors"]
    )
    assert set(payload["ancestors"]) == {fact.id, handoff.id}
    for path in (db, Path(f"{db}-wal")):
        if path.exists():
            raw = path.read_bytes()
            assert b"secret-reason-canary-913" not in raw
            assert b"actor-canary-ops-bot-771" not in raw


async def test_revalidate_rejects_invalid_targets(memory: AgentMemory):
    fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
    plain = await memory.remember("Plain observation")

    with pytest.raises(MemoryNotFoundError):
        await memory.revalidate("missing-id")
    with pytest.raises(MemoryConflictError, match="not derived"):
        await memory.revalidate(plain.id)
    with pytest.raises(ValidationError):
        await memory.revalidate("")
    with pytest.raises(ValidationError):
        await memory.revalidate(checklist.id, actor="bad\nactor")
    with pytest.raises(ValidationError):
        await memory.revalidate(checklist.id, actor="x" * 257)
    with pytest.raises(ValidationError):
        await memory.revalidate(checklist.id, actor="ops\u200bbot")
    with pytest.raises(ValidationError):
        await memory.revalidate(checklist.id, actor="ops\u202ebot")
    with pytest.raises(ValidationError):
        await memory.revalidate(checklist.id, reason="bad\u202ereason")

    await memory.quarantine(checklist.id, reason="suspicious")
    with pytest.raises(MemoryConflictError, match="quarantined"):
        await memory.revalidate(checklist.id)

    await memory.quarantine(fact.id, reason="poisoned")
    with pytest.raises(MemoryConflictError, match=fact.id):
        await memory.revalidate(handoff.id)
    await memory.restore(fact.id)

    await memory.forget(handoff.id)
    with pytest.raises(MemoryConflictError, match="forgotten"):
        await memory.revalidate(handoff.id)

    current = await memory.supersede(
        fact.id, "Atlas service listens on port 3", effective_at=FIRST_REVISION_AT
    )
    with pytest.raises(MemoryConflictError, match="superseded"):
        await memory.revalidate(fact.id)
    with pytest.raises(MemoryConflictError, match="not derived"):
        await memory.revalidate(current.id)
    assert _rows(
        memory._store._path,
        "SELECT count(*) FROM audit_journal WHERE event_type = ?",
        (REVALIDATED_EVENT_TYPE,),
    ) == [(0,)]


@pytest.mark.parametrize("hmac_key", [None, b"revalidation-chain-key"])
async def test_revalidation_keeps_chain_and_commitments_green(
    tmp_path: Path, hmac_key: bytes | None
):
    from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore

    store = await SQLiteMemoryStore.open(tmp_path / "keyed.db", hmac_key=hmac_key)
    memory = AgentMemory(store, SCOPE)
    try:
        fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
        await _aba(memory, fact, away=51842)
        assert (await memory.verify_chain()).valid
        assert (await memory.verify_commitments()).valid

        await memory.revalidate(handoff.id)
        await memory.revalidate(checklist.id, reason="checked", actor="ops")
        await memory.revalidate(checklist.id)

        chain = await memory.verify_chain()
        assert chain.valid
        assert chain.keyed is (hmac_key is not None)
        commitments = await memory.verify_commitments()
        assert commitments.valid
        assert commitments.revalidation_checked_count == 2
        assert commitments.revalidation_mismatched_ids == ()
    finally:
        await memory.close()


async def test_rebuild_preserves_revalidation(memory: AgentMemory):
    fact, _, checklist = await _chain(memory, "Atlas", 47319)
    await _aba(memory, fact, away=51842)
    await memory.revalidate(checklist.id)

    await memory.rebuild()

    assert (await memory.source_revisions([checklist.id]))[checklist.id].revalidated
    assert (await memory.verify_commitments()).valid


async def test_revalidation_does_not_survive_export_import(tmp_path: Path):
    async with await AgentMemory.open(tmp_path / "a.db", scope=SCOPE) as memory:
        fact, _, checklist = await _chain(memory, "Atlas", 47319)
        await _aba(memory, fact, away=51842)
        await memory.revalidate(checklist.id)
        bundle = await memory.export_bundle(signing_key=b"bundle-key")

    async with await AgentMemory.open(tmp_path / "b.db", scope=SCOPE) as imported:
        await imported.import_bundle(bundle, signing_key=b"bundle-key")
        verdict = (await imported.source_revisions([checklist.id]))[checklist.id]
        assert verdict.revalidated is False
        assert (await imported.verify_chain()).valid
        assert (await imported.verify_commitments()).valid


def test_sync_facade_exposes_verdicts_and_revalidation(tmp_path: Path):
    with SyncAgentMemory.open(tmp_path / "sync.db", scope=SCOPE) as memory:
        fact = memory.remember(
            "Atlas service listens on port 47319", kind=MemoryKind.FACT
        )
        handoff = memory.remember_derived(
            "Handoff: Atlas on 47319", source_memory_ids=[fact.id]
        )
        memory.supersede(
            fact.id,
            "Atlas service listens on port 51842",
            effective_at=FIRST_REVISION_AT,
        )
        assert memory.source_revisions([handoff.id]) == {
            handoff.id: _stale(handoff.id, fact.id)
        }
        assert memory.revalidate(handoff.id).revalidated is True
        assert memory.source_revisions([handoff.id])[handoff.id].revalidated
        session = memory.start_session("shift")
        assert session.source_revisions([handoff.id]) == {}


# ---------------------------------------------------------------------------
# Revalidation payload parsing (fail closed)
# ---------------------------------------------------------------------------


def _payload(**overrides: object) -> str:
    ancestors = {"f1": "f3", "h1": "h1"}
    payload: dict[str, object] = {
        "status": "active",
        "ancestors": ancestors,
        "ancestry_digest": revalidation_ancestry_digest(ancestors),
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_parse_revalidation_payload_accepts_only_well_formed_payloads():
    expected = {"f1": "f3", "h1": "h1"}
    assert _parse_revalidation_payload(_payload()) == expected
    assert (
        _parse_revalidation_payload(
            _payload(actor_digest="b" * 64, reason_digest="a" * 64)
        )
        == expected
    )
    # Unknown extra keys are tolerated for forward compatibility.
    assert _parse_revalidation_payload(_payload(future_field={"x": 1})) == expected
    absent = {"f1": None, "h1": "h1"}
    assert (
        _parse_revalidation_payload(
            _payload(
                ancestors=absent, ancestry_digest=revalidation_ancestry_digest(absent)
            )
        )
        == absent
    )
    for bad in (
        None,
        "not json",
        "[]",
        _payload(status="quarantined"),
        _payload(ancestors={}),
        _payload(ancestors={"f1": ""}),
        _payload(ancestors={"f1": 3}),
        _payload(ancestry_digest="0" * 64),
        _payload(actor_digest=""),
        _payload(actor_digest=None),
        _payload(reason_digest="not-a-digest"),
        _payload(ancestry_digest=None),
        json.dumps({"status": "active", "ancestors": {"f1": "f1"}}),
        json.dumps({"ancestors": {"f1": "f1"}, "ancestry_digest": "0" * 64}),
    ):
        assert _parse_revalidation_payload(bad) is None


def test_source_revision_replace_keeps_invariants():
    revision = _stale("m1", "f1")
    with pytest.raises(ValidationError):
        replace(revision, revalidated=True)


# ---------------------------------------------------------------------------
# Supersession predecessors are transparent
# ---------------------------------------------------------------------------


async def _derived_fact_revised(
    memory: AgentMemory,
) -> tuple[MemoryRecord, MemoryRecord, MemoryRecord, MemoryRecord]:
    """F -> S (derived FACT) -> supersede(S) = S2 -> C derived from S2."""
    root = await memory.remember(
        "Atlas service listens on port 47319", kind=MemoryKind.FACT
    )
    summary = await memory.remember_derived(
        "Atlas runbook fact: port 47319",
        source_memory_ids=[root.id],
        kind=MemoryKind.FACT,
    )
    revised = await memory.supersede(
        summary.id,
        "Atlas runbook fact: port 47319 (reviewed)",
        effective_at=FIRST_REVISION_AT,
    )
    checklist = await memory.remember_derived(
        "Checklist: probe Atlas on 47319",
        source_memory_ids=[revised.id],
        kind=MemoryKind.PROCEDURE,
    )
    return root, summary, revised, checklist


async def test_replacement_of_derived_fact_keeps_upstream_lineage(memory: AgentMemory):
    root, summary, revised, checklist = await _derived_fact_revised(memory)
    assert await memory.source_revisions([revised.id, checklist.id]) == {
        revised.id: SourceRevision(memory_id=revised.id),
        checklist.id: SourceRevision(memory_id=checklist.id),
    }

    await memory.supersede(
        root.id, "Atlas service listens on port 51842", effective_at=FIRST_REVISION_AT
    )

    verdicts = await memory.source_revisions([revised.id, checklist.id])
    # The predecessor ``summary`` is a revision, never a source: only the root.
    assert verdicts[revised.id] == _stale(revised.id, root.id)
    assert verdicts[checklist.id] == _stale(checklist.id, root.id)
    assert (await memory.revalidate(checklist.id)).revalidated
    entry = _rows(
        memory._store._path,
        "SELECT payload_json FROM audit_journal WHERE event_type = ?",
        (REVALIDATED_EVENT_TYPE,),
    )[0][0]
    assert set(json.loads(entry)["ancestors"]) == {revised.id, root.id}
    assert summary.id not in json.loads(entry)["ancestors"]


async def test_three_long_predecessor_chain_is_transparent(memory: AgentMemory):
    root = await memory.remember("Bravo listens on 51842", kind=MemoryKind.FACT)
    node = await memory.remember_derived(
        "Bravo derived fact v1", source_memory_ids=[root.id], kind=MemoryKind.FACT
    )
    for version, at in enumerate(
        (FIRST_REVISION_AT, SECOND_REVISION_AT, THIRD_REVISION_AT), start=2
    ):
        node = await memory.supersede(
            node.id, f"Bravo derived fact v{version}", effective_at=at
        )
    note = await memory.remember_derived("Bravo note", source_memory_ids=[node.id])
    assert not (await memory.source_revisions([note.id]))[
        note.id
    ].source_revised_since_derivation

    await memory.quarantine(root.id, reason="poisoned root")

    verdicts = await memory.source_revisions([node.id, note.id])
    assert verdicts[node.id] == _removed(node.id, root.id)
    assert verdicts[note.id] == _removed(note.id, root.id)
    # Predecessor hops do not count as derivation depth: root is 2 levels up.
    shallow = await memory._store.source_revisions(SCOPE, [note.id], max_depth=2)
    assert shallow[note.id] == _removed(note.id, root.id)


async def test_plain_fact_revised_many_times_is_clean_and_cheap(memory: AgentMemory):
    fact = await memory.remember("Charlie listens on 1000", kind=MemoryKind.FACT)
    for step in range(30):
        fact = await memory.supersede(
            fact.id,
            f"Charlie listens on {1001 + step}",
            effective_at=f"2026-11-{step + 1:02d}T00:00:00Z",
        )

    statements: list[str] = []
    uri = f"{Path(memory._store._path).resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.set_trace_callback(statements.append)
        verdicts = _compute_source_revisions(conn, SCOPE.scope_key, (fact.id,), 16)
    assert verdicts == {fact.id: SourceRevision(memory_id=fact.id)}
    # The 30-long predecessor chain is resolved in one recursive statement:
    # the cost does not grow with the number of revisions.
    assert len(statements) <= 4


# ---------------------------------------------------------------------------
# Absent ancestors (legacy imports, out-of-band deletion)
# ---------------------------------------------------------------------------


async def test_revalidate_accepts_absent_ancestor_until_it_reappears(tmp_path: Path):
    source_db = tmp_path / "source.db"
    async with await AgentMemory.open(source_db, scope=SCOPE) as memory:
        fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
        await memory.supersede(
            fact.id,
            "Atlas service listens on port 51842",
            effective_at=FIRST_REVISION_AT,
        )
        bundle = await memory.export_bundle(signing_key=b"bundle-key")

    target_db = tmp_path / "target.db"
    async with await AgentMemory.open(target_db, scope=SCOPE) as imported:
        await imported.import_bundle(bundle, signing_key=b"bundle-key")
        # The superseded source was not exported: fail closed.
        verdicts = await imported.source_revisions([handoff.id, checklist.id])
        assert verdicts[handoff.id] == _removed(handoff.id, fact.id)
        assert verdicts[checklist.id] == _removed(checklist.id, fact.id)

        assert (await imported.revalidate(checklist.id)).revalidated
        payload = json.loads(
            _rows(
                target_db,
                "SELECT payload_json FROM audit_journal WHERE event_type = ?",
                (REVALIDATED_EVENT_TYPE,),
            )[0][0]
        )
        assert payload["ancestors"] == {fact.id: None, handoff.id: handoff.id}
        verdicts = await imported.source_revisions([handoff.id, checklist.id])
        assert verdicts[checklist.id] == SourceRevision(
            memory_id=checklist.id, revalidated=True
        )
        assert verdicts[handoff.id] == _removed(handoff.id, fact.id)
        assert (await imported.verify_commitments()).valid
        assert (await imported.verify_chain()).valid

    # The absent id reappears in the scope: the recorded "absent" head no
    # longer matches, so the checklist reads as source-revised again.
    with _pathological_writer(target_db) as conn:
        source = sqlite3.connect(source_db)
        try:
            row = source.execute(
                "SELECT * FROM memories WHERE id = ?", (fact.id,)
            ).fetchone()
        finally:
            source.close()
        conn.execute(f"INSERT INTO memories VALUES ({','.join('?' for _ in row)})", row)
    async with await AgentMemory.open(target_db, scope=SCOPE) as imported:
        verdict = (await imported.source_revisions([checklist.id]))[checklist.id]
        assert verdict == _removed(checklist.id, fact.id)


async def test_absent_ancestor_does_not_unblock_quarantined_or_forgotten(
    memory: AgentMemory,
):
    fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
    await memory.quarantine(fact.id, reason="poisoned")
    with pytest.raises(MemoryConflictError, match=fact.id):
        await memory.revalidate(checklist.id)
    await memory.restore(fact.id)
    await memory.forget(fact.id)
    with pytest.raises(MemoryConflictError, match=fact.id):
        await memory.revalidate(checklist.id)


# ---------------------------------------------------------------------------
# Export rewrites revision edges; import keeps what is still resolvable
# ---------------------------------------------------------------------------


def _exported_sources(bundle: dict, memory_id: str) -> list[str]:
    from mnemocore.agent_memory.portable import _decode_value

    for entry in bundle["body"]["memories"]:
        if entry["id"] == memory_id:
            metadata = _decode_value(entry["metadata"], "metadata")
            return list(metadata.get("provenance", {}).get("derived_from", ()))
    raise AssertionError(f"{memory_id} not exported")


async def test_export_rewrites_revision_edges_and_import_reads_clean(tmp_path: Path):
    async with await AgentMemory.open(tmp_path / "a.db", scope=SCOPE) as memory:
        fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
        current = await _aba(memory, fact, away=51842)
        fresh = await memory.remember_derived(
            "Fresh handoff from the current fact", source_memory_ids=[current.id]
        )
        root, _summary, revised, derived_check = await _derived_fact_revised(memory)
        bundle = await memory.export_bundle(signing_key=b"bundle-key")

    # A plain replacement exports with no derivation edge to its predecessor;
    # a replacement of a derived fact exports with that fact's sources.
    assert _exported_sources(bundle, current.id) == []
    assert _exported_sources(bundle, revised.id) == [root.id]
    # Untouched memories keep their provenance exactly.
    assert _exported_sources(bundle, handoff.id) == [fact.id]
    assert _exported_sources(bundle, fresh.id) == [current.id]

    async with await AgentMemory.open(tmp_path / "b.db", scope=SCOPE) as imported:
        await imported.import_bundle(bundle, signing_key=b"bundle-key")
        verdicts = await imported.source_revisions(
            [
                current.id,
                fresh.id,
                revised.id,
                derived_check.id,
                handoff.id,
                checklist.id,
            ]
        )
        assert verdicts[current.id] == SourceRevision(memory_id=current.id)
        assert verdicts[fresh.id] == SourceRevision(memory_id=fresh.id)
        assert verdicts[revised.id] == SourceRevision(memory_id=revised.id)
        assert verdicts[derived_check.id] == SourceRevision(memory_id=derived_check.id)
        # Derived from a source superseded before export: still flagged.
        assert verdicts[handoff.id] == _removed(handoff.id, fact.id)
        assert verdicts[checklist.id] == _removed(checklist.id, fact.id)
        assert (await imported.verify_commitments()).valid


async def test_signed_export_with_rewritten_sources_verifies(tmp_path: Path):
    from mnemocore.agent_memory.portable import verify_bundle

    async with await AgentMemory.open(tmp_path / "a.db", scope=SCOPE) as memory:
        root, _summary, revised, _ = await _derived_fact_revised(memory)
        bundle = await memory.export_bundle(signing_key=b"bundle-key")
    verify_bundle(bundle, signing_key=b"bundle-key")
    async with await AgentMemory.open(tmp_path / "b.db", scope=SCOPE) as imported:
        await imported.import_bundle(bundle, signing_key=b"bundle-key")
        record = await imported.get(revised.id)
        provenance = extract_provenance(record)
        assert provenance is not None and provenance.derived_from == (root.id,)


# ---------------------------------------------------------------------------
# rebuild() keeps verdicts identical
# ---------------------------------------------------------------------------


async def test_rebuild_keeps_verdicts_identical(memory: AgentMemory):
    fact, handoff, checklist = await _chain(memory, "Atlas", 47319)
    current = await _aba(memory, fact, away=51842)
    root, _summary, revised, derived_check = await _derived_fact_revised(memory)
    await memory.supersede(
        root.id, "Atlas service listens on port 1", effective_at=FIRST_REVISION_AT
    )
    _, plain_handoff, plain_checklist = await _chain(memory, "Delta", 40000)
    await memory.revalidate(checklist.id)
    ids = [
        handoff.id,
        checklist.id,
        current.id,
        revised.id,
        derived_check.id,
        plain_handoff.id,
        plain_checklist.id,
    ]
    before = await memory.source_revisions(ids)
    assert before[checklist.id].revalidated
    assert before[derived_check.id] == _stale(derived_check.id, root.id)

    await memory.rebuild()

    assert await memory.source_revisions(ids) == before


# ---------------------------------------------------------------------------
# Single-snapshot explain and compile_context consistency
# ---------------------------------------------------------------------------


def test_explain_and_compile_context_use_single_read_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from mnemocore.agent_memory import sqlite_store
    from mnemocore.agent_memory.errors import StorageError

    db = tmp_path / "snapshot.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        fact, handoff, checklist = memory._run(
            lambda: _chain(memory._client, "Atlas", 47319)
        )
        # Test explain snapshot isolation against a concurrent supersede.
        orig_compute = sqlite_store._compute_source_revisions
        orig_supersede = sqlite_store._supersede
        done = threading.Event()

        def supersede_and_signal(*args, **kwargs):
            result = orig_supersede(*args, **kwargs)
            done.set()
            return result

        monkeypatch.setattr(sqlite_store, "_supersede", supersede_and_signal)
        writer = threading.Thread(
            target=memory.supersede,
            args=(fact.id, "Atlas service listens on port 51842"),
            kwargs={"effective_at": FIRST_REVISION_AT},
        )

        def barrier_explain(*args, **kwargs):
            if not writer.is_alive() and not done.is_set():
                writer.start()
                assert done.wait(timeout=30)
            return orig_compute(*args, **kwargs)

        monkeypatch.setattr(sqlite_store, "_compute_source_revisions", barrier_explain)
        # Direct call uses its own connection (mirrors test_concurrent_write_cannot_split_the_snapshot).
        receipt = sqlite_store._explain_with_source_revision(
            db, SCOPE, handoff.id, valid_at=None, known_at=None
        )
        writer.join(timeout=30)
        assert done.is_set() and not writer.is_alive()
        # Both _explain and _compute_source_revisions saw the pre-supersede snapshot.
        assert receipt.source_revision_checked is True
        assert receipt.source_revised_since_derivation is False

        # Missing verdict in snapshot raises StorageError rather than silent unchecked.
        monkeypatch.setattr(
            sqlite_store, "_compute_source_revisions", lambda *a, **kw: {}
        )
        with pytest.raises(StorageError, match="verdict missing"):
            sqlite_store._explain_with_source_revision(
                db, SCOPE, handoff.id, valid_at=None, known_at=None
            )

        # compile_context sees one consistent snapshot across recall levels + verdicts.
        done2 = threading.Event()

        def supersede_and_signal2(*args, **kwargs):
            result = orig_supersede(*args, **kwargs)
            done2.set()
            return result

        monkeypatch.setattr(sqlite_store, "_supersede", supersede_and_signal2)
        current_fact = memory.recall("Atlas service listens", kinds=(MemoryKind.FACT,))[
            0
        ].memory
        fresh_note = memory.remember_derived(
            "Atlas fresh summary from current head",
            source_memory_ids=[current_fact.id],
        )
        writer2 = threading.Thread(
            target=memory.supersede,
            args=(current_fact.id, "Atlas service listens on port 60000"),
            kwargs={"effective_at": SECOND_REVISION_AT},
        )

        def barrier_pack(*args, **kwargs):
            if not writer2.is_alive() and not done2.is_set():
                writer2.start()
                assert done2.wait(timeout=30)
            return orig_compute(*args, **kwargs)

        monkeypatch.setattr(sqlite_store, "_compute_source_revisions", barrier_pack)
        results_by_level, revisions = sqlite_store._compile_context_sqlite(
            db, SCOPE, "Atlas", include_ancestors=False, max_depth=16
        )
        writer2.join(timeout=30)
        assert done2.is_set() and not writer2.is_alive()
        recalled_ids = {
            r.memory.id for results in results_by_level.values() for r in results
        }
        assert current_fact.id in recalled_ids
        assert fresh_note.id in recalled_ids
        assert revisions[checklist.id].stale_source_ids == (fact.id,)
        # Verdict saw current_fact before writer2 superseded it, so fresh_note is clean.
        assert revisions[fresh_note.id].source_revised_since_derivation is False
        assert set(revisions) >= recalled_ids


def test_snapshot_connection_blocks_escape_attempts(tmp_path: Path) -> None:
    """_SnapshotConnection blocks transaction-ending SQL and raw escape paths."""
    from contextlib import closing

    from mnemocore.agent_memory.sqlite_store import _SnapshotConnection

    db = tmp_path / "guard.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE t (v TEXT)")
        conn.execute("INSERT INTO t VALUES ('v1')")
        conn.commit()
        conn.execute("BEGIN")
        proxy = _SnapshotConnection(conn)
        try:
            assert proxy.in_transaction is True
            assert proxy.execute("BEGIN") is None
            proxy.commit()
            proxy.rollback()
            assert conn.in_transaction is True
            for sql in (
                "COMMIT",
                "commit;",
                "; COMMIT",
                "; ; /* c */ -- x\n; END",
                "  -- lead comment\n  END TRANSACTION",
                "/* block */ /* two */ rOlLbAcK",
                "ROLLBACK TO sp1",
            ):
                with pytest.raises(RuntimeError, match="forbids"):
                    proxy.execute(sql)
                with pytest.raises(RuntimeError, match="forbids"):
                    proxy.executemany(sql, [()])
            with pytest.raises(RuntimeError, match="executescript"):
                proxy.executescript("SELECT 1;")
            with pytest.raises(RuntimeError, match="cursor"):
                proxy.cursor()
            with pytest.raises(RuntimeError, match="close"):
                proxy.close()
            assert conn.in_transaction is True
            assert proxy.execute("SELECT v FROM t").fetchone() == ("v1",)
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")

"""Refreshing the warm pool after a write: only what changed, never a wrong copy."""

from __future__ import annotations

import asyncio
import random
from contextlib import contextmanager
from datetime import datetime, timezone

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryScope,
    MemoryStatus,
    MemoryWrite,
    SyncAgentMemory,
    ValidationError,
    sqlite_recall,
    sqlite_writes,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.hybrid import HybridMemoryRuntime, SyncHybridMemoryRuntime

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
WORDS = "server cache queue token index deploy invoice billing report backup".split()


def _text(rng: random.Random) -> str:
    return " ".join(rng.choices(WORDS, k=5)) + f" {rng.randrange(10_000)}"


def _seed(memory: SyncAgentMemory, rng: random.Random, count: int) -> None:
    memory.remember_many(
        [
            MemoryWrite(content=_text(rng), kind=MemoryKind.FACT, confidence=1.0)
            for _ in range(count)
        ]
    )


def _indexed(runtime: SyncHybridMemoryRuntime) -> set[tuple[str, str]]:
    rows = runtime.fts_index._require_open_conn().execute(
        "SELECT memory_id, content FROM fts_memories"
    )
    return {(str(row[0]), str(row[1])) for row in rows}


def _change(memory: SyncAgentMemory, rng: random.Random) -> None:
    ids = [record.id for record in memory.list(limit=200)]
    quarantined = [record.id for record in memory.list(status=MemoryStatus.QUARANTINED)]
    action = rng.choice("remember supersede forget quarantine restore erase".split())
    if action == "remember":
        memory.remember(_text(rng), kind=MemoryKind.FACT)
    elif action == "supersede":
        memory.supersede(
            rng.choice(ids),
            _text(rng),
            effective_at=datetime.now(timezone.utc).isoformat(),
        )
    elif action == "forget":
        memory.forget(rng.choice(ids))
    elif action == "quarantine":
        memory.quarantine(rng.choice(ids), reason="check")
    elif action == "restore" and quarantined:
        memory.restore(rng.choice(quarantined), reason="fine")
    elif action == "erase":
        memory.erase([rng.choice(ids)], cascade=True)


@pytest.mark.parametrize("budget", [5_000, 40])
def test_a_refreshed_runtime_equals_a_new_one(tmp_path, budget: int) -> None:
    rng = random.Random(budget)
    path = tmp_path / "m.db"
    options = {"scope": SCOPE, "candidate_budget": budget}
    with (
        SyncAgentMemory.open(path, scope=SCOPE) as other,
        SyncHybridMemoryRuntime.open(path, **options) as warm,
    ):
        _seed(other, rng, 60)
        for _ in range(25):
            for _ in range(rng.randrange(1, 4)):
                _change(other, rng)
            if rng.random() < 0.3:
                warm.remember(_text(rng), kind=MemoryKind.FACT)
            query = " ".join(rng.choices(WORDS, k=2))
            got = warm.recall(SCOPE, query, limit=10)
            with SyncHybridMemoryRuntime.open(path, **options) as fresh:
                expected = fresh.recall(SCOPE, query, limit=10)
                assert warm.active_records_snapshot() == fresh.active_records_snapshot()
                assert _indexed(warm) == _indexed(fresh)
            assert [hit.memory.id for hit in got] == [hit.memory.id for hit in expected]
            assert [hit.score for hit in got] == pytest.approx(
                [hit.score for hit in expected], abs=1e-3
            )


def test_a_write_elsewhere_decodes_only_the_new_record(tmp_path, monkeypatch) -> None:
    path = tmp_path / "m.db"
    with (
        SyncAgentMemory.open(path, scope=SCOPE) as other,
        SyncHybridMemoryRuntime.open(path, scope=SCOPE) as runtime,
    ):
        _seed(other, random.Random(1), 100)
        runtime.recall(SCOPE, "server")
        new = other.remember("zanzibar heliotrope")
        decoded: list[str] = []
        original = sqlite_writes._row_to_record

        def counting(db_path, row):
            decoded.append(row["id"])
            return original(db_path, row)

        monkeypatch.setattr(sqlite_writes, "_row_to_record", counting)
        hits = runtime.recall(SCOPE, "zanzibar", limit=1)
    assert [hit.memory.id for hit in hits] == [new.id]
    assert decoded == [new.id]


def test_a_changed_row_is_noticed_without_a_new_timestamp(tmp_path) -> None:
    """The mark covers the whole row, so nothing depends on ``updated_at``."""
    path = tmp_path / "m.db"
    with (
        SyncAgentMemory.open(path, scope=SCOPE) as other,
        SyncHybridMemoryRuntime.open(path, scope=SCOPE) as runtime,
    ):
        _seed(other, random.Random(2), 20)
        runtime.recall(SCOPE, "server")
        target = other.list(limit=1)[0]
        with sqlite_writes._connection_scope(path) as connection, connection:
            connection.execute(
                "UPDATE memories SET confidence = 0.25 WHERE id = ?", (target.id,)
            )
        other.remember("anything that moves the watermark")
        runtime.recall(SCOPE, "server")
        cached = {record.id: record for record in runtime.active_records_snapshot()}
    assert cached[target.id].confidence == 0.25


def test_a_refresh_that_fails_halfway_starts_over(tmp_path, monkeypatch) -> None:
    path = tmp_path / "m.db"
    with (
        SyncAgentMemory.open(path, scope=SCOPE) as other,
        SyncHybridMemoryRuntime.open(path, scope=SCOPE) as runtime,
    ):
        _seed(other, random.Random(3), 40)
        runtime.recall(SCOPE, "server")
        gone = other.list(limit=2)
        new = other.remember("zanzibar heliotrope")
        for record in gone:
            other.forget(record.id)

        def broken(record, **_):
            raise RuntimeError("index write failed")

        with monkeypatch.context() as patch:
            patch.setattr(runtime.fts_index, "upsert", broken)
            with pytest.raises(RuntimeError, match="index write failed"):
                runtime.recall(SCOPE, "zanzibar")
        hits = runtime.recall(SCOPE, "zanzibar", limit=1)
        assert [hit.memory.id for hit in hits] == [new.id]
        assert not {record.id for record in gone} & {
            key for key, _ in _indexed(runtime)
        }


def test_a_custom_store_without_change_tracking_still_works(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(SQLiteMemoryStore, "active_changes", None)
    path = tmp_path / "m.db"
    with (
        SyncAgentMemory.open(path, scope=SCOPE) as other,
        SyncHybridMemoryRuntime.open(path, scope=SCOPE) as runtime,
    ):
        _seed(other, random.Random(4), 10)
        runtime.recall(SCOPE, "server")
        new = other.remember("zanzibar heliotrope")
        hits = runtime.recall(SCOPE, "zanzibar", limit=1)
    assert [hit.memory.id for hit in hits] == [new.id]


@pytest.mark.parametrize("share_in_scope", [0.02, 0.5, 1.0])
def test_ranking_before_lookup_gives_the_same_candidates(
    tmp_path, monkeypatch, share_in_scope: float
) -> None:
    """Also when most matches belong to another scope and the window is no help."""
    rng = random.Random(7)
    elsewhere = MemoryScope(tenant_id="local", user_id="someone", agent_id="else")
    mine = int(600 * share_in_scope)
    path = tmp_path / "m.db"
    for scope, count in ((SCOPE, mine), (elsewhere, 600 - mine)):
        if count:
            with SyncAgentMemory.open(path, scope=scope) as memory:
                _seed(memory, rng, count)

    def candidates(factor: int) -> list[str]:
        monkeypatch.setattr(sqlite_recall, "_MATCH_WINDOW_FACTOR", factor)
        found = sqlite_recall._lexical_candidates(
            path,
            SCOPE,
            ["server", "cache"],
            status=MemoryStatus.ACTIVE,
            kind=None,
            limit=20,
        )
        return [record.id for record in found]

    everything = candidates(10_000)
    assert everything
    assert candidates(1) == candidates(4) == everything


def test_id_lookups_never_scan_the_scope(tmp_path, monkeypatch) -> None:
    """With the wrong index every lookup read all rows of the scope."""
    path = tmp_path / "m.db"
    with SyncAgentMemory.open(path, scope=SCOPE) as memory:
        _seed(memory, random.Random(8), 50)
    plans: list[tuple[str, str]] = []
    original = sqlite_recall._connection_scope

    @contextmanager
    def traced(db_path):
        statements: list[str] = []
        with original(db_path) as connection:
            connection.set_trace_callback(statements.append)
            try:
                yield connection
            finally:
                connection.set_trace_callback(None)
            for sql in statements:
                if "m.id IN (" in sql:
                    steps = connection.execute(f"EXPLAIN QUERY PLAN {sql}")
                    plans.append((sql, " / ".join(str(row[3]) for row in steps)))

    monkeypatch.setattr(sqlite_recall, "_connection_scope", traced)
    sqlite_recall._lexical_candidates(
        path, SCOPE, ["server"], status=MemoryStatus.ACTIVE, kind=None, limit=5
    )
    assert len(plans) == 2  # which matches pass the filters, then the full rows
    for sql, plan in plans:
        assert "(id=?)" in plan, (sql, plan)


@pytest.mark.asyncio
async def test_overlapping_refreshes_leave_no_stale_entries(
    tmp_path, monkeypatch
) -> None:
    """An older read that finishes last must not build on the newer one."""
    path = tmp_path / "m.db"
    async with (
        await AgentMemory.open(path, scope=SCOPE) as other,
        await HybridMemoryRuntime.open(path, scope=SCOPE) as runtime,
    ):
        for index in range(40):
            await other.remember(f"server note {index}")
        await runtime.recall(SCOPE, "server")
        store = runtime._memory._store
        original = store.active_changes
        has_read, may_finish = asyncio.Event(), asyncio.Event()

        async def slow_first_read(*args, **kwargs):
            monkeypatch.setattr(store, "active_changes", original)
            rows = await original(*args, **kwargs)
            has_read.set()
            await may_finish.wait()
            return rows

        monkeypatch.setattr(store, "active_changes", slow_first_read)
        await other.remember("zanzibar one")
        slow = asyncio.create_task(runtime.recall(SCOPE, "server"))
        await has_read.wait()
        late = await other.remember("zanzibar two")
        await runtime.recall(SCOPE, "server")
        may_finish.set()
        await slow
        await other.forget(late.id)
        await runtime.recall(SCOPE, "server")
        rows = runtime.fts_index._require_open_conn().execute(
            "SELECT memory_id FROM fts_memories"
        )
        indexed = {str(row[0]) for row in rows}
        active = {record.id for record in await runtime.active_records_snapshot()}
    assert late.id not in active
    assert indexed == active


def test_erased_text_is_gone_although_the_numbers_add_up(tmp_path) -> None:
    """One erase and one write elsewhere look like nothing to a counter."""
    path = tmp_path / "m.db"
    with (
        SyncAgentMemory.open(path, scope=SCOPE) as other,
        SyncHybridMemoryRuntime.open(path, scope=SCOPE) as runtime,
    ):
        _seed(other, random.Random(5), 20)
        secret = other.remember("zanzibar heliotrope")
        assert runtime.recall(SCOPE, "zanzibar", limit=1)
        other.erase([secret.id])
        found = other.remember("quokka xylophone")
        runtime.remember("a write through the runtime itself")
        for query in ("zanzibar", "zanzibar heliotrope"):
            hits = runtime.recall(SCOPE, query)
            assert secret.id not in {hit.memory.id for hit in hits}
        hits = runtime.recall(SCOPE, "quokka", limit=1)
        assert [hit.memory.id for hit in hits] == [found.id]


@pytest.mark.asyncio
async def test_parallel_writes_on_one_runtime_all_succeed(tmp_path) -> None:
    async with await HybridMemoryRuntime.open(
        tmp_path / "m.db", scope=SCOPE
    ) as runtime:
        await runtime.remember("first")
        for batch in range(5):
            await runtime.recall(SCOPE, "first")
            written = await asyncio.gather(
                *(runtime.remember(f"batch {batch} note {i}") for i in range(6))
            )
            await asyncio.gather(
                runtime.forget(written[0].id),
                runtime.remember(f"extra {batch}"),
                runtime.recall(SCOPE, "note"),
            )
        pool = [record.id for record in await runtime.active_records_snapshot()]
    assert len(pool) == len(set(pool)) == 1 + 5 * 6


def test_a_store_that_hides_records_is_respected(tmp_path) -> None:
    class Hiding(SQLiteMemoryStore):
        async def list(self, *args, **kwargs):
            records = await super().list(*args, **kwargs)
            return [record for record in records if "hidden" not in record.content]

    path = tmp_path / "m.db"
    with SyncAgentMemory.open(path, scope=SCOPE) as other:
        for index in range(30):
            other.remember(f"server note {index}")
        other.remember("hidden server note")
        other.remember("hidden zanzibar")

    async def search(budget: int) -> list[str]:
        memory = AgentMemory(Hiding(path), SCOPE)
        runtime = HybridMemoryRuntime(memory, scope=SCOPE, candidate_budget=budget)
        hits = [
            hit.memory.content
            for query in ("server note", "zanzibar")
            for hit in await runtime.recall(SCOPE, query, limit=50)
        ]
        await runtime.close()
        await memory.close()
        return hits

    for budget in (5_000, 5):
        hits = asyncio.run(search(budget))
        assert hits
        assert not [content for content in hits if "hidden" in content]


@pytest.mark.parametrize("limit", [0, -1, True, "5"])
def test_a_wrong_candidate_limit_is_refused(tmp_path, limit) -> None:
    with pytest.raises(ValidationError, match="limit"):
        sqlite_recall._lexical_candidates(
            tmp_path / "m.db",
            SCOPE,
            ["server"],
            status=MemoryStatus.ACTIVE,
            kind=None,
            limit=limit,
        )

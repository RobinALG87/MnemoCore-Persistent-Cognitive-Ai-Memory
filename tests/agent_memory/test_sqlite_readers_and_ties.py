"""Regression coverage for independent WAL readers and lexical rank ties."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from itertools import count
from time import perf_counter
from uuid import UUID

import pytest

from mnemocore import MemoryKind, MemoryScope, MemoryWrite, SyncAgentMemory
from mnemocore.agent_memory import (
    sqlite_explain,
    sqlite_provenance,
    sqlite_recall,
    sqlite_writes,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore

SCOPE = MemoryScope(user_id="user", agent_id="agent")


def test_committed_transitions_within_one_clock_tick(tmp_path, monkeypatch):
    tick = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for module in (sqlite_writes, sqlite_recall, sqlite_explain, sqlite_provenance):
        monkeypatch.setattr(module, "utc_now", lambda: tick)
    with SyncAgentMemory.open(tmp_path / "tick.db", scope=SCOPE) as mem:
        old = mem.remember(
            "Orchid port 7000", kind=MemoryKind.FACT, valid_from="2025-01-01T00:00:00Z"
        )
        new = mem.supersede(old.id, "Orchid port 8000", effective_at=tick.isoformat())
        assert [x.memory.id for x in mem.recall("Orchid port")] == [new.id]
        assert mem.explain(new.id).memory.id == new.id
        assert [
            x.memory.id for x in mem.recall("Orchid port", known_at=tick.isoformat())
        ] == [old.id]
        assert mem.explain(old.id, known_at=tick.isoformat()).memory.id == old.id
        mem.quarantine(new.id, reason="confirm")
        assert mem.recall("Orchid port") == []
        mem.restore(new.id, reason="confirmed")
        assert mem.recall("Orchid port")[0].memory.id == new.id
        mem.forget(new.id)
        assert mem.recall("Orchid port") == []


async def test_busy_reader_defers_truncation_until_the_next_write(tmp_path):
    path = tmp_path / "reader.db"
    wal = tmp_path / "reader.db-wal"
    store = await SQLiteMemoryStore.open(path)
    try:
        await store.remember(SCOPE, "original")
        connection = store._conn_holder.conn
        connection.execute("PRAGMA busy_timeout=2500")
        with closing(sqlite3.connect(path)) as reader:
            reader.execute("BEGIN")
            assert reader.execute("SELECT COUNT(*) FROM memories").fetchone() == (1,)
            started = perf_counter()
            second = await store.remember(SCOPE, "second")
            assert perf_counter() - started < 1.5
            assert wal.stat().st_size > 0
            assert reader.execute("SELECT COUNT(*) FROM memories").fetchone() == (1,)
            assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 2500
        await store.remember(SCOPE, "third")
        assert wal.stat().st_size == 0
        assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 2500
    finally:
        await store.close()
    reopened = await SQLiteMemoryStore.open(path)
    try:
        assert (await reopened.get(SCOPE, second.id)).content == "second"
    finally:
        await reopened.close()


@pytest.mark.parametrize("size", [5, 25, 410])
async def test_equal_bm25_orders_by_observation_then_content_before_cutoff(
    tmp_path, monkeypatch, size
):
    # Increasing IDs and descending text make a regression deterministic. Exercise
    # a single window, the full-join fallback, and merging multiple VALUES chunks.
    ids = count(1)
    monkeypatch.setattr(sqlite_writes, "uuid4", lambda: UUID(int=next(ids)))
    limit = 40 if size > 400 else 2
    store = await SQLiteMemoryStore.open(tmp_path / "ties.db")
    try:
        await store.remember_many(
            SCOPE,
            [
                MemoryWrite(
                    content=f"Orchid channel {i:03d}",
                    kind=MemoryKind.FACT,
                    confidence=1.0,
                    observed_at="2025-01-02T00:00:00Z"
                    if i == 3
                    else "2025-01-01T00:00:00Z",
                    metadata={"recall_keywords": ["tulip"]},
                )
                for i in reversed(range(size))
            ],
        )
        order = [3, *(i for i in range(size) if i != 3)]
        expected = [f"Orchid channel {i:03d}" for i in order[:limit]]
        hits = await store.recall(SCOPE, "Orchid channel", limit=limit)
        assert [hit.memory.content for hit in hits] == expected
        for term in ("orchid", "tulip"):
            matches = await store.lexical_candidates(SCOPE, [term], limit=limit)
            assert [record.content for record in matches] == expected
    finally:
        await store.close()

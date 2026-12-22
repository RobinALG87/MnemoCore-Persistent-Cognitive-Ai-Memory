"""Lifecycle lookups must stay keyed on memory_id, and core recall on content words."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from mnemocore import (
    MemoryKind,
    MemoryScope,
    MemoryStatus,
    MemoryWrite,
    SyncAgentMemory,
)
from mnemocore.agent_memory.sqlite_writes import _SELECT_WITH_PRIOR_INTERVAL

SCOPE = MemoryScope(user_id="u", agent_id="a")
MEMORY_INDEX = "ix_memory_lifecycle_memory_known"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "plans.db"
    with SyncAgentMemory.open(path, scope=SCOPE) as memory:
        memory.remember_many(
            [
                MemoryWrite(
                    content=f"fact number {i}", kind=MemoryKind.FACT, confidence=1.0
                )
                for i in range(50)
            ]
        )
    return path


def _plan(path: Path, sql: str, parameters: tuple[object, ...]) -> str:
    connection = sqlite3.connect(path)
    try:
        rows = connection.execute("EXPLAIN QUERY PLAN " + sql, parameters).fetchall()
    finally:
        connection.close()
    return "\n".join(row[3] for row in rows)


def test_prior_interval_join_is_keyed_on_memory_id(db: Path) -> None:
    plan = _plan(
        db,
        _SELECT_WITH_PRIOR_INTERVAL + " WHERE m.scope_key = ? AND m.status = ?",
        (SCOPE.scope_key, "superseded"),
    )
    assert MEMORY_INDEX in plan
    assert "ix_memory_lifecycle_scope_status_known" not in plan


def test_lifecycle_close_is_keyed_on_memory_id(db: Path) -> None:
    """Every statement that closes an interval must avoid the scope-wide index."""
    source_dir = Path(__file__).parents[2] / "src" / "mnemocore" / "agent_memory"
    closes = [
        chunk.split('"""')[0]
        for name in ("sqlite_writes.py", "sqlite_provenance.py")
        for chunk in (source_dir / name)
        .read_text(encoding="utf-8")
        .split("UPDATE memory_lifecycle")[1:]
    ]
    assert len(closes) == 4
    for close in closes:
        plan = _plan(
            db,
            "UPDATE memory_lifecycle" + close,
            ("2026-01-01T00:00:00+00:00", "id", SCOPE.scope_key, "active"),
        )
        assert MEMORY_INDEX in plan


def test_list_pages_are_complete_ordered_and_kind_scoped(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember("an observation", kind=MemoryKind.OBSERVATION)
        superseded = memory.list(kind=MemoryKind.FACT, limit=1)[0]
        memory.supersede(
            superseded.id, "fact replaced", effective_at="2026-01-01T00:00:00+00:00"
        )

        whole = memory.list(limit=1000)
        paged = [
            r for offset in range(0, 60, 7) for r in memory.list(limit=7, offset=offset)
        ]
        assert [r.id for r in paged] == [r.id for r in whole]
        assert whole == sorted(whole, key=lambda r: (r.created_at, r.id), reverse=True)
        assert {r.kind for r in memory.list(kind=MemoryKind.FACT, limit=1000)} == {
            MemoryKind.FACT
        }
        (old,) = memory.list(status=MemoryStatus.SUPERSEDED)
        assert old.id == superseded.id
        assert old.superseded_at is not None


def test_core_recall_ignores_stopwords_when_content_words_exist(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "stop.db", scope=SCOPE) as memory:
        memory.remember("What the team is planning for the offsite")
        hit = memory.remember("Paris is the capital of France")
        assert [
            r.memory.id for r in memory.recall("What is the capital of France?")
        ] == [hit.id]
        assert memory.recall("What is the airspeed of a swallow?") == []


def test_core_recall_still_searches_stopword_only_queries(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "only.db", scope=SCOPE) as memory:
        record = memory.remember("To be or not to be")
        assert [r.memory.id for r in memory.recall("to be")] == [record.id]

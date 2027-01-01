"""The store's own full-text search: the same answer as a full join, for less work."""

from __future__ import annotations

import random
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryScope,
    MemoryStatus,
    MemoryWrite,
    SyncAgentMemory,
    sqlite_recall,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.agent_memory.sqlite_writes import _query_hex_prefix_matches

SCOPE = MemoryScope(user_id="u", agent_id="a")
OTHER = MemoryScope(user_id="someone", agent_id="else")
START = datetime(2026, 1, 1, tzinfo=timezone.utc)
KINDS = (MemoryKind.FACT, MemoryKind.DECISION)


def _writes(seed: int, count: int) -> list[MemoryWrite]:
    """Look-alikes: a few texts many times, so most matches are equally good."""
    rng = random.Random(seed)
    words = ("orchid", "port", "valve", "pump", "gate")
    return [
        MemoryWrite(
            content=f"orchid {' '.join(rng.choices(words, k=rng.choice((1, 1, 1, 4))))}",
            kind=rng.choice(KINDS),
            confidence=1.0,
            observed_at=(START + timedelta(hours=rng.randrange(20))).isoformat(),
        )
        for _ in range(count)
    ]


def _full_join(
    db: Path, match: str, limit: int, kinds: tuple[MemoryKind, ...] = ()
) -> list[str]:
    marks = ", ".join("?" for _ in kinds)
    with closing(sqlite3.connect(db)) as connection:
        rows = connection.execute(
            "SELECT m.id FROM memory_fts JOIN memories AS m ON m.id = memory_id "
            "WHERE memory_fts MATCH ? AND m.scope_key = ? AND m.status = 'active' "
            f"{f'AND m.kind IN ({marks})' if kinds else ''} "
            "ORDER BY bm25(memory_fts), m.observed_at DESC, m.content, m.id LIMIT ?",
            (match, SCOPE.scope_key, *(kind.value for kind in kinds), limit),
        ).fetchall()
    return [row[0] for row in rows]


@pytest.fixture(scope="module")
def crowded(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db = tmp_path_factory.mktemp("lookup") / "memory.db"
    for scope, seed, count in ((SCOPE, 1, 700), (OTHER, 2, 900), (SCOPE, 3, 300)):
        with SyncAgentMemory.open(db, scope=scope) as memory:
            memory.remember_many(_writes(seed, count))
    return db


@pytest.mark.parametrize("limit", [1, 7, 60, 400, 2_000])
@pytest.mark.parametrize("kinds", [(), (MemoryKind.DECISION,)])
def test_ties_and_other_scopes_change_nothing(
    crowded: Path, limit: int, kinds: tuple[MemoryKind, ...]
) -> None:
    for words in (["orchid"], ["pump"], ["orchid", "valve"]):
        match = " OR ".join(f'"{word}"' for word in words)
        expected = _full_join(crowded, match, limit, kinds)
        with closing(sqlite3.connect(crowded)) as connection:
            connection.row_factory = sqlite3.Row
            marks = ", ".join("?" for _ in kinds)
            found = sqlite_recall._ranked_content_ids(
                connection,
                match,
                "+m.scope_key = ? AND +m.status = ?"
                + (f" AND +m.kind IN ({marks})" if kinds else ""),
                [SCOPE.scope_key, "active", *(kind.value for kind in kinds)],
                limit,
            )
        assert found == expected
        if limit > 100:  # A core recall returns at most that many.
            continue
        with SyncAgentMemory.open(crowded, scope=SCOPE) as memory:
            hits = memory.recall(" ".join(words), limit=limit, kinds=kinds)
        assert [hit.memory.id for hit in hits] == expected


def test_equal_matches_beyond_the_window_are_not_all_read(
    crowded: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every full row of every look-alike was read, and that took the most time."""
    read: list[int] = []
    real = sqlite_recall._connection_scope

    def traced(path: Path):  # type: ignore[no-untyped-def]
        manager = real(path)

        class Traced:
            def __enter__(self) -> sqlite3.Connection:
                connection = manager.__enter__()
                connection.set_trace_callback(
                    lambda sql: read.append(sql.count("memories.*"))
                )
                return connection

            def __exit__(self, *error: object) -> object:
                return manager.__exit__(*error)

        return Traced()

    monkeypatch.setattr(sqlite_recall, "_connection_scope", traced)
    with SyncAgentMemory.open(crowded, scope=SCOPE) as memory:
        assert len(memory.recall("orchid", limit=5)) == 5
    assert 0 < sum(read) <= 3


async def _candidates(db: Path, *args: object, **options: object) -> list[str]:
    store = await SQLiteMemoryStore.open(db)
    try:
        found = await store.lexical_candidates(SCOPE, *args, **options)  # type: ignore[arg-type]
        return [record.content for record in found]
    finally:
        await store.close()


async def test_a_phrase_outranks_many_texts_with_the_same_words(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    wanted = "Nothing but a long remark that mentions pay_core.py once, near its end."
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        await memory.remember(wanted)
        await memory.remember_many(
            [
                MemoryWrite(
                    content=f"core pay py {n}", kind=MemoryKind.FACT, confidence=1.0
                )
                for n in range(30)
            ]
        )
    words = ["pay", "core", "py"]

    assert wanted not in await _candidates(db, words, limit=5)
    assert (await _candidates(db, [*words, "pay core py"], limit=5))[0] == wanted


@pytest.mark.parametrize("term", ['pay" OR "x', "pay  core", "pay core*", "", " "])
async def test_an_odd_phrase_is_left_out(tmp_path: Path, term: str) -> None:
    db = tmp_path / "memory.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        await memory.remember("x marks the spot")
        await memory.remember("pay day")

    assert await _candidates(db, ["pay", term], limit=5) == ["pay day"]


async def test_known_keyword_ids_give_the_same_answer(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        for number in range(6):
            await memory.remember(
                f"Note {number}",
                metadata={"recall_keywords": ["seafood", f"k{number}"]},
            )
        await memory.remember("Plain note about seafood")
        gone = await memory.remember("Gone", metadata={"recall_keywords": ["seafood"]})
        await memory.forget(gone.id)
    async with await AgentMemory.open(db, scope=OTHER) as memory:
        await memory.remember("Foreign", metadata={"recall_keywords": ["seafood"]})
    store = await SQLiteMemoryStore.open(db)
    try:
        ids = await store.recall_keyword_ids(SCOPE, MemoryStatus.ACTIVE, limit=100)
        assert len(ids) == 6
        assert (
            await store.recall_keyword_ids(SCOPE, MemoryStatus.SUPERSEDED, limit=100)
            == []
        )
        assert (
            len(await store.recall_keyword_ids(SCOPE, MemoryStatus.ACTIVE, limit=2))
            == 2
        )
        for terms in (["seafood"], ["seafood", "k3"], ["nothing"]):
            plain = await store.lexical_candidates(SCOPE, terms, limit=10)
            given = await store.lexical_candidates(
                SCOPE, terms, limit=10, keyword_ids=ids
            )
            assert given == plain
        # Ids of another scope are no way in.
        assert (
            await store.lexical_candidates(OTHER, ["k3"], limit=10, keyword_ids=ids)
            == []
        )
    finally:
        await store.close()


def test_a_short_id_is_looked_up_by_the_primary_key(crowded: Path) -> None:
    """With the index of the scope, each of them took a read of every memory."""
    with closing(sqlite3.connect(crowded)) as connection:
        one = connection.execute(
            "SELECT id FROM memories WHERE scope_key = ?", (OTHER.scope_key,)
        ).fetchone()[0]
        asked: list[str] = []
        connection.set_trace_callback(asked.append)
        assert _query_hex_prefix_matches(connection, OTHER.scope_key, one[:12]) == [one]
        assert _query_hex_prefix_matches(connection, SCOPE.scope_key, one[:12]) == []
        connection.set_trace_callback(None)
        for sql in asked:
            (plan,) = connection.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
            assert "id>? AND id<?" in plan[3]

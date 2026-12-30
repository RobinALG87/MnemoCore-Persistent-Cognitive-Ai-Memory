"""Recall must stay complete when a scope outgrows the runtime's candidate budget.

The runtime keeps the newest ``candidate_budget`` records warm in memory. Before
these tests existed, every older record was invisible to hybrid recall, the CLI
and MCP search, and the caller was told that nothing matched.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryScope,
    MemoryWrite,
    sqlite_writes,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.hybrid import HybridMemoryRuntime
from mnemocore.mcp.v3_stdio import V3StdioMCPServer

BUDGET = 8
SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a")
NEEDLE = "The zanzibar vault code phrase is heliotrope."


@pytest.fixture(autouse=True)
def _monotonic_write_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee strictly increasing write timestamps on coarse OS clocks.

    The warm candidate pool orders by ``created_at DESC, id DESC LIMIT budget``.
    When ``remember(NEEDLE)`` and ``remember_many(_filler(...))`` land on the
    same clock tick (common on Windows), random UUID tie-breaking can place
    ``NEEDLE`` inside the warm pool instead of past ``candidate_budget``.
    """
    current = datetime.now(timezone.utc) - timedelta(hours=1)

    def _tick() -> datetime:
        nonlocal current
        current += timedelta(milliseconds=1)
        return current

    monkeypatch.setattr(sqlite_writes, "utc_now", _tick)


def _filler(count: int, *, kind: MemoryKind = MemoryKind.OBSERVATION):
    return [
        MemoryWrite(content=f"Routine log entry {i}.", kind=kind, confidence=1.0)
        for i in range(count)
    ]


async def _open(tmp_path, *, budget: int = BUDGET, scope: MemoryScope = SCOPE):
    return await HybridMemoryRuntime.open(
        tmp_path / "memory.db", scope=scope, candidate_budget=budget
    )


async def test_oldest_memory_is_found_past_the_candidate_budget(tmp_path):
    runtime = await _open(tmp_path)
    try:
        needle = await runtime._memory.remember(NEEDLE, kind=MemoryKind.FACT)
        await runtime._memory.remember_many(_filler(BUDGET * 3))

        hits = await runtime.recall(SCOPE, "zanzibar heliotrope", limit=3)

        assert [hit.memory.id for hit in hits][:1] == [needle.id]
        observed = runtime.last_retrieval_observability
        assert observed.candidate_count == BUDGET
        assert observed.pool_truncated is True
        assert observed.overflow_count == 1
    finally:
        await runtime.close()


async def test_within_budget_never_touches_the_overflow_path(tmp_path, monkeypatch):
    async def fail(*args, **kwargs):
        raise AssertionError("overflow search must not run within the budget")

    monkeypatch.setattr(SQLiteMemoryStore, "lexical_candidates", fail)
    runtime = await _open(tmp_path)
    try:
        await runtime._memory.remember(NEEDLE)
        await runtime._memory.remember_many(_filler(BUDGET - 1))

        hits = await runtime.recall(SCOPE, "zanzibar heliotrope")

        assert hits[0].memory.content == NEEDLE
        observed = runtime.last_retrieval_observability
        assert (observed.pool_truncated, observed.overflow_count) == (False, 0)
    finally:
        await runtime.close()


async def test_recall_keywords_are_found_past_the_budget(tmp_path):
    runtime = await _open(tmp_path)
    try:
        note = await runtime._memory.remember(
            "I'm allergic to shellfish.",
            metadata={"recall_keywords": ["food allergy", "seafood"]},
        )
        await runtime._memory.remember_many(_filler(BUDGET * 2))

        hits = await runtime.recall(SCOPE, "Which seafood is a problem?", limit=3)

        assert note.id in {hit.memory.id for hit in hits}
    finally:
        await runtime.close()


async def test_kind_filter_reaches_past_the_budget(tmp_path):
    runtime = await _open(tmp_path)
    try:
        needle = await runtime._memory.remember(NEEDLE, kind=MemoryKind.FACT)
        await runtime._memory.remember_many(_filler(BUDGET * 2, kind=MemoryKind.FACT))

        facts = await runtime.recall(SCOPE, "zanzibar", kind=MemoryKind.FACT)
        decisions = await runtime.recall(SCOPE, "zanzibar", kind=MemoryKind.DECISION)

        assert needle.id in {hit.memory.id for hit in facts}
        assert decisions == ()
    finally:
        await runtime.close()


async def test_overflow_respects_scope_status_and_hidden_ids(tmp_path):
    other_scope = MemoryScope(tenant_id="t", user_id="someone-else", agent_id="a")
    foreign = await AgentMemory.open(tmp_path / "memory.db", scope=other_scope)
    try:
        await foreign.remember("Foreign zanzibar secret.")
    finally:
        await foreign.close()

    runtime = await _open(tmp_path)
    memory = runtime._memory
    try:
        forgotten = await memory.remember("Forgotten zanzibar note.")
        quarantined = await memory.remember("Quarantined zanzibar note.")
        replaced = await memory.remember(
            "Outdated zanzibar note.", kind=MemoryKind.FACT
        )
        hidden = await memory.remember("Hidden zanzibar note.")
        visible = await memory.remember("Visible zanzibar note.")
        await memory.forget(forgotten.id)
        await memory.quarantine(quarantined.id, reason="unverified")
        current = await memory.supersede(
            replaced.id,
            "Current zanzibar note.",
            effective_at=datetime.now(timezone.utc).isoformat(),
        )
        await memory.remember_many(_filler(BUDGET * 2))

        hits = await runtime.recall(
            SCOPE, "zanzibar note", limit=10, hidden_memory_ids={hidden.id}
        )

        found = {hit.memory.id for hit in hits if "zanzibar" in hit.memory.content}
        assert found == {visible.id, current.id}
    finally:
        await runtime.close()


async def test_overflow_is_deterministic_and_leaves_the_warm_index_untouched(tmp_path):
    runtime = await _open(tmp_path)
    try:
        await runtime._memory.remember(NEEDLE)
        await runtime._memory.remember("The marmalade quota is seven jars.")
        await runtime._memory.remember_many(_filler(BUDGET * 2))

        async def ranked(query: str):
            hits = await runtime.recall(SCOPE, query, limit=5)
            return [(hit.memory.id, hit.score) for hit in hits]

        first = await ranked("zanzibar vault phrase")
        size = runtime.fts_index.document_count
        await ranked("marmalade quota jars")

        assert await ranked("zanzibar vault phrase") == first
        assert runtime.fts_index.document_count == size == BUDGET
    finally:
        await runtime.close()


async def test_superseded_history_is_found_past_the_budget(tmp_path):
    runtime = await _open(tmp_path)
    memory = runtime._memory
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    try:
        old = await memory.remember(
            "The zanzibar gateway listens on port 7001.",
            kind=MemoryKind.FACT,
            valid_from=start.isoformat(),
        )
        await memory.supersede(
            old.id,
            "The zanzibar gateway listens on port 7002.",
            effective_at=(start + timedelta(days=60)).isoformat(),
        )
        for i in range(BUDGET + 2):
            note = await memory.remember(f"Rotating counter {i}.", kind=MemoryKind.FACT)
            await memory.supersede(
                note.id,
                f"Rotating counter {i} bumped.",
                effective_at=datetime.now(timezone.utc).isoformat(),
            )

        hits = await runtime.recall(
            SCOPE, "zanzibar gateway port as of 2026-01-15", limit=5
        )

        assert [hit.memory.id for hit in hits if "zanzibar" in hit.memory.content] == [
            old.id
        ]
    finally:
        await runtime.close()


async def test_store_without_overflow_search_is_reported_as_truncated(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(SQLiteMemoryStore, "lexical_candidates", None)
    runtime = await _open(tmp_path)
    try:
        await runtime._memory.remember(NEEDLE)
        await runtime._memory.remember_many(_filler(BUDGET * 2))

        assert await runtime.recall(SCOPE, "zanzibar heliotrope") == ()
        observed = runtime.last_retrieval_observability
        assert (observed.pool_truncated, observed.overflow_count) == (True, 0)
    finally:
        await runtime.close()


@pytest.mark.parametrize("query", ["the of and", "?!", '"unbalanced OR (', "NEAR *"])
async def test_overflow_survives_queries_without_searchable_terms(tmp_path, query):
    runtime = await _open(tmp_path)
    try:
        await runtime._memory.remember(NEEDLE)
        await runtime._memory.remember_many(_filler(BUDGET * 2))
        await runtime.recall(SCOPE, query)
        assert runtime.last_retrieval_observability.pool_truncated is True
    finally:
        await runtime.close()


async def test_mcp_search_finds_old_memories_and_reports_the_overflow(tmp_path):
    server = await V3StdioMCPServer.open(
        tmp_path / "memory.db",
        scope=SCOPE,
        candidate_budget=BUDGET,
        response_format="full",
    )
    try:
        await server._memory.remember(NEEDLE)
        await server._memory.remember_many(_filler(BUDGET * 2))

        payload = await server.call_tool(
            "memory_search", {"query": "zanzibar heliotrope"}
        )

        assert payload["results"][0]["content"] == NEEDLE
        assert payload["observability"]["pool_truncated"] is True
        assert payload["observability"]["overflow_count"] == 1
    finally:
        await server.close()

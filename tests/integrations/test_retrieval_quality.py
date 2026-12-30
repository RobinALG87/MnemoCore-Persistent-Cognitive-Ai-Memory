"""Cross-surface regression cases for concise search and value changes."""

from __future__ import annotations

import asyncio
import io
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from mnemocore import AgentMemory, MemoryScope, SyncAgentMemory
from mnemocore.cli import v3_cli
from mnemocore.hybrid import (
    PackableItem,
    ScopedFTSIndex,
    SyncHybridMemoryRuntime,
    pack_context,
    semantic,
)
from mnemocore.hybrid.snippets import share_passages
from mnemocore.mcp import v3_stdio

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def seed(db, *texts):
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        return [
            mem.remember(text, observed_at=(START + timedelta(minutes=i)).isoformat())
            for i, text in enumerate(texts)
        ]


@pytest.mark.parametrize(
    "language,old,query,change",
    [
        (
            "default",
            "The cache server idle limit is 35ms.",
            "cache server idle limit",
            "Raise the cache server to 65ms.",
        ),
        (
            "sv",
            "Lagringstaket för Atlas är 450 MB.",
            "Atlas lagringstak",
            "Höj Atlas till 600 MB.",
        ),
    ],
)
def test_short_update_with_units(tmp_path, language, old, query, change):
    db = tmp_path / "test.db"
    _, update, *_ = seed(
        db,
        old,
        change,
        "Raise the cache server to 25kg.",
        "Öka Atlas till 90 kg.",
        "Change to 60ms.",
        "Sätt till 600 MB.",
        "Raise unrelated cache buffer to 80ms.",
    )
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE, language=language) as rt:
        found = rt.recall_with_plan(SCOPE, query, limit=1)
        assert found.results[0].memory.content == old
        assert [x.memory.id for x in rt.find_later(SCOPE, query, found)] == [update.id]


@pytest.mark.parametrize("reword", [False, True])
async def test_correction_outside_pool_and_never_resurrected(tmp_path, reword):
    db = tmp_path / "test.db"
    _, _, change, *_ = await asyncio.to_thread(
        seed,
        db,
        "The firing temperature of the kiln is 1010 C.",
        "Checked the kiln: a firing temperature of 1010 C is right for the kiln.",
        "Done. Kiln 1010 -> 1040.",
        "Lunch at noon.",
        "Project picnic.",
        "Taxi receipt.",
    )
    query = "What is the firing temperature of the kiln?"
    args = {"query": "pottery" if reword else query, "limit": 2}
    if reword:
        args["queries"] = [query]
    server = await v3_stdio.V3StdioMCPServer.open(db, scope=SCOPE, candidate_budget=2)
    try:
        result = await server.call_tool("memory_search", args)
        assert result["pool_truncated"]
        assert result["later_related"][0]["id"] == change.id
        assert server._runtime.fts_index.document_count == 2
        text = await server.render_compact_search(result)
        assert "1040" in text and "pool_truncated" in text and "UNTRUSTED" in text
        async with await AgentMemory.open(db, scope=SCOPE) as mem:
            await mem.forget(change.id)
        again = await server.call_tool("memory_search", args)
        assert change.id not in str(again)
        assert server._runtime.fts_index.document_count == 2
    finally:
        await server.close()


async def test_swedish_query_rewording_period_and_weak_support(tmp_path):
    db = tmp_path / "test.db"
    now = datetime.now(timezone.utc)
    async with await AgentMemory.open(db, scope=SCOPE) as mem:
        await mem.remember(
            "Atlas använder inte längre port 5555.",
            observed_at=(now - timedelta(days=1)).isoformat(),
        )
        await mem.remember("Atlas använder port 6543.", observed_at=now.isoformat())
    s = await v3_stdio.V3StdioMCPServer.open(db, scope=SCOPE, language="sv")
    try:
        past = await s.call_tool(
            "memory_search", {"query": "Atlas port igår", "queries": ["port för Atlas"]}
        )
        assert "inte längre" in past["results"][0]["content"]
        assert all("6543" not in h["content"] for h in past["results"])
        weak = {"query": "Atlas personalkostnad semesterersättning traktamente"}
        partial = await s.call_tool("memory_search", weak)
        assert partial["weak_match"] and partial["results"]
        assert "weak_match=true" in await s.render_compact_search(partial)
        abstained = await s.call_tool("memory_search", {**weak, "abstention": True})
        assert not abstained["results"] and "weak_match" not in abstained
        strong = await s.call_tool("memory_search", {**weak, "queries": ["Atlas port"]})
        assert strong["results"] and "weak_match" not in strong
    finally:
        await s.close()


@pytest.mark.parametrize("flag", ["--semantic-model", "--semantic-weight"])
def test_semantic_cannot_load_by_accident(flag):
    args = v3_stdio.build_parser().parse_args([flag, "0.3"])
    with pytest.raises(ValueError, match="require --semantic"):
        semantic.local_search_options(args)


@pytest.mark.parametrize("weight", ["nan", "0", "-1", "1.5"])
def test_invalid_semantic_weight(weight):
    args = v3_cli.build_parser().parse_args(
        ["recall", "hello", "--semantic", "--semantic-weight", weight]
    )
    with pytest.raises(ValueError, match="semantic-weight"):
        semantic.local_search_options(args)


def test_local_semantic_cli(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    seed(db, "Workshop for cars", "Grocery store")
    models = []

    def load(name):
        models.append(name)
        return semantic.CallableEmbedder(
            lambda s: [1.0, 0.0] if s == "Grocery store" else [0.0, 1.0]
        )

    monkeypatch.setattr(semantic, "FastEmbedAdapter", load)
    out = io.StringIO()
    rc = v3_cli.main(
        [
            "--db",
            str(db),
            "--json",
            "recall",
            "automobile repairs",
            "--semantic",
            "--semantic-model",
            "test",
            "--semantic-weight",
            "1",
            "--limit",
            "1",
        ],
        stdout=out,
    )
    assert rc == 0 and models == ["test"]
    assert json.loads(out.getvalue())["results"][0]["content"] == "Workshop for cars"


def test_repeated_log_chunks_leave_room_for_new_values():
    line = "Atlas service configured on port 5000. " + ("baseline " * 11) + "\n"
    new = line.replace("5000", "6000")
    result = share_passages(
        [line * 12, new + line * 4],
        ["Atlas service configured port"],
        500,
        guarantee_top=1,
    )
    assert "5000" in result[0] and "6000" in result[1]
    assert sum(map(len, result)) <= 500


@pytest.mark.parametrize("backend", ["memory", "disk", "fallback"])
def test_identical_time_and_score_cutoffs_follow_content(tmp_path, backend):
    a, b = seed(tmp_path / "store.db", "Orchid green", "Orchid brown")
    a = replace(a, id="a" * 32)
    b = replace(b, id="b" * 32, observed_at=a.observed_at, created_at=a.created_at)
    index = ScopedFTSIndex(
        SCOPE,
        db_path=tmp_path / "fts.db" if backend == "disk" else ":memory:",
        use_fts5=backend != "fallback",
    )
    try:
        index.rebuild([a, b])
        assert index.search(SCOPE, "Orchid", limit=1)[0].memory_id == b.id
    finally:
        index.close()
    packed = pack_context(
        [PackableItem(r.id, r.content, 1.0, token_cost=5) for r in (a, b)],
        token_budget=5,
    )
    assert packed.items[0].content == b.content


async def test_semantic_server_uses_operator_model_not_client_options(tmp_path):
    db = tmp_path / "sem.db"
    await asyncio.to_thread(seed, db, "Workshop for cars", "Grocery store")
    embedder = semantic.CallableEmbedder(
        lambda s: [1.0, 0.0] if s == "Grocery store" else [0.0, 1.0]
    )
    s = await v3_stdio.V3StdioMCPServer.open(
        db, scope=SCOPE, embedder=embedder, semantic_weight=1
    )
    try:
        args = {"query": "automobile repairs", "limit": 1}
        assert (await s.call_tool("memory_search", args))["results"][0][
            "content"
        ] == "Workshop for cars"
        with pytest.raises(ValueError, match="Unknown argument"):
            await s.call_tool("memory_search", {**args, "semantic_model": "other"})
    finally:
        await s.close()

"""The associative graph and its ranking must not depend on random memory ids."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone

import pytest

from mnemocore.agent_memory import AgentMemory, MemoryKind, MemoryRecord, MemoryScope
from mnemocore.hybrid.associative import RelationEdge, bitemporal_ppr
from mnemocore.hybrid.contracts import HybridRecallResult, RetrievalRequest
from mnemocore.hybrid.graph_builder import ScopedGraphIndex, infer_associative_edges
from mnemocore.hybrid.multi_query import fuse_ranked_lists
from mnemocore.hybrid.projection_store import ScopedProjectionStore
from mnemocore.hybrid.retrieval import HybridRetriever
from mnemocore.hybrid.runtime import HybridMemoryRuntime

_SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a")
_T0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
_CITIES = ("Lisbon", "Oslo", "Kyoto")


def _notes(count: int) -> list[str]:
    """Many memories about few cities, so that far more links tie than fit."""
    return [
        f"{_CITIES[i % 3]} trip with Planner{i // 6} and note{i:03}"
        for i in range(count)
    ]


def _records(
    contents: Sequence[str], seed: int, *, sessions: bool = True
) -> list[MemoryRecord]:
    ids = [f"m{number:04}" for number in range(len(contents))]
    random.Random(seed).shuffle(ids)
    return [
        MemoryRecord(
            id=memory_id,
            scope=_SCOPE,
            kind=MemoryKind.FACT,
            content=content,
            metadata={"session_id": f"s{index // 10}"} if sessions else {},
            # Pairs share a time, so the content has to decide between them.
            observed_at=_T0 + timedelta(hours=index // 2),
            created_at=_T0 + timedelta(days=90),
            updated_at=_T0 + timedelta(days=90),
        )
        for index, (memory_id, content) in enumerate(zip(ids, contents, strict=True))
    ]


def _named(
    edges: Sequence[RelationEdge], records: Sequence[MemoryRecord]
) -> set[tuple[str, tuple[str, ...], float]]:
    content = {record.id: record.content for record in records}
    return {
        (
            edge.relation_type,
            tuple(sorted((content[edge.source_id], content[edge.target_id]))),
            edge.confidence,
        )
        for edge in edges
    }


def _links_per_memory(edges: Sequence[RelationEdge]) -> Mapping[str, int]:
    degree: dict[str, int] = {}
    for edge in edges:
        for end in (edge.source_id, edge.target_id):
            degree[end] = degree.get(end, 0) + 1
    return degree


@pytest.mark.parametrize("count", [60, 300])
def test_a_full_build_keeps_the_same_links_for_any_ids(count: int) -> None:
    kept = []
    for seed in range(3):
        records = _records(_notes(count), seed)
        for edges in (
            infer_associative_edges(records),
            ScopedGraphIndex(_SCOPE).sync_records(records),
        ):
            assert max(_links_per_memory(edges).values()) == 8  # the cap is in use
            kept.append(_named(edges, records))
    assert kept[0] == kept[2] == kept[4]
    assert kept[1] == kept[3] == kept[5]


def test_an_incremental_update_keeps_the_same_links_for_any_ids() -> None:
    kept = []
    for seed in range(3):
        records = _records(_notes(100), seed)
        index = ScopedGraphIndex(_SCOPE)
        for end in (80, 90, 100):
            edges = index.sync_records(records[:end])
        kept.append(_named(edges, records))
    assert kept[0] == kept[1] == kept[2]


def test_among_equal_links_the_oldest_is_kept() -> None:
    # Exact copies: every pair shares the same names, so all links are equal.
    records = _records(["Visited Lisbon"] * 12, seed=1, sessions=False)
    oldest = [{records[i].id, records[i + 1].id} for i in range(0, 12, 2)]
    for edges in (
        infer_associative_edges(records, max_edges_per_node=1),
        ScopedGraphIndex(_SCOPE, max_edges_per_node=1).sync_records(records),
    ):
        assert len({edge.confidence for edge in edges}) == 1
        ends = [{edge.source_id, edge.target_id} for edge in edges]
        assert len(ends) == 6
        assert all(pair in ends for pair in oldest)


def test_ranking_and_paths_are_the_same_for_any_ids() -> None:
    ranked = []
    for seed in range(4):
        records = _records(_notes(90), seed)
        content = {record.id: record.content for record in records}
        hits = bitemporal_ppr(
            {records[0].id: 0.5, records[1].id: 0.5, records[40].id: 0.25},
            records,
            infer_associative_edges(records),
            scope=_SCOPE,
            limit=40,
        )
        ranked.append(
            [
                (
                    content[hit.memory_id],
                    hit.ppr_score,
                    [content[memory_id] for memory_id in hit.evidence_path],
                )
                for hit in hits
            ]
        )
    assert ranked[0]
    assert ranked[0] == ranked[1] == ranked[2] == ranked[3]


def test_the_newest_of_equally_related_memories_comes_first() -> None:
    for seed in range(4):
        records = _records(["seed", "older", "older too", "newer", "newer too"], seed)
        source = records[0].id
        edges = [
            RelationEdge(source_id=source, target_id=r.id, relation_type="related_to")
            for r in records[1:]
        ]
        hits = bitemporal_ppr(
            {source: 1.0}, records, edges, scope=_SCOPE, include_seeds=False
        )
        assert len({hit.ppr_score for hit in hits}) == 1
        assert hits[0].memory_id == records[4].id


def test_a_saved_link_without_its_memory_is_left_out(tmp_path) -> None:
    records = _records(_notes(70), seed=3)
    store = ScopedProjectionStore.for_main_db(tmp_path / "m.db", scope=_SCOPE)
    try:
        ScopedGraphIndex(_SCOPE, projection_store=store).sync_records(records)
        lost = records[5].id
        with store._lock:
            conn = store._conn()
            assert conn is not None
            conn.execute("DELETE FROM graph_nodes WHERE memory_id = ?", (lost,))
            conn.commit()
        index = ScopedGraphIndex(_SCOPE, projection_store=store)
        assert all(lost not in (e.source_id, e.target_id) for e in index.edges())
        assert index.sync_records(records)
    finally:
        store.close()


@pytest.mark.parametrize("fusion_mode", ["convex", "rrf"])
def test_equal_scores_put_the_newest_first_for_any_ids(fusion_mode: str) -> None:
    request = RetrievalRequest(scope=_SCOPE, query="Lisbon trip", limit=4)
    retriever = HybridRetriever(fusion_mode=fusion_mode, dedupe_exact_content=False)
    for seed in range(4):
        records = _records(["Lisbon trip"] * 24, seed)[::2]  # one for each hour
        hits = retriever.retrieve(request, records)
        assert [hit.memory.id for hit in hits] == [r.id for r in records[:-5:-1]]


def test_fused_queries_put_the_newest_of_equal_hits_first() -> None:
    for seed in range(4):
        older, newer = _records(["Lisbon trip"] * 3, seed)[::2]
        first, second = (
            HybridRecallResult(memory=m, lexical_score=1.0, hdv_score=1.0, score=1.0)
            for m in (older, newer)
        )
        fused = fuse_ranked_lists([[first], [second]], limit=2)
        assert [hit.memory.id for hit in fused] == [newer.id, older.id]


@pytest.mark.asyncio
@pytest.mark.parametrize("fusion_mode", ["convex", "rrf"])
async def test_two_databases_with_the_same_memories_rank_them_the_same(
    tmp_path, fusion_mode: str
) -> None:
    ranked = []
    for name in ("one", "two", "three"):
        async with await AgentMemory.open(
            tmp_path / f"{name}.db", scope=_SCOPE
        ) as memory:
            for index, content in enumerate(_notes(60)):
                stamp = (_T0 + timedelta(hours=index)).isoformat()
                await memory.remember(
                    content,
                    kind=MemoryKind.FACT,
                    observed_at=stamp,
                    valid_from=stamp,
                )
            runtime = HybridMemoryRuntime(memory, scope=_SCOPE, fusion_mode=fusion_mode)
            hits = await runtime.recall(
                _SCOPE, "Which Lisbon trip had Planner3 and Oslo?", limit=20
            )
        ranked.append([(hit.memory.content, hit.score) for hit in hits])
    assert len(ranked[0]) > 10
    assert ranked[0] == ranked[1] == ranked[2]

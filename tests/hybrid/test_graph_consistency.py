"""The associative graph: same result everywhere, and a sidecar that catches up."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import MemoryKind, MemoryRecord, MemoryScope, MemoryStatus
from mnemocore.agent_memory.cache_context import (
    CacheStableContextConfig,
    compile_cache_stable_context,
)
from mnemocore.hybrid import graph_builder
from mnemocore.hybrid.context_packer import (
    PackableItem,
    estimate_tokens,
    pack_context,
)
from mnemocore.hybrid.graph_builder import ScopedGraphIndex, extract_entities
from mnemocore.hybrid.projection_store import ScopedProjectionStore
from mnemocore.hybrid.semantic import ScopedEmbeddingCache

SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a")
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _record(
    index: int, text: str, status: MemoryStatus = MemoryStatus.ACTIVE
) -> MemoryRecord:
    at = T0 + timedelta(minutes=index)
    return MemoryRecord(
        id=f"{index:032x}",
        scope=SCOPE,
        kind=MemoryKind.FACT,
        content=text,
        created_at=at,
        updated_at=at,
        observed_at=at,
        status=status,
    )


_EDGES_SCRIPT = """
import hashlib, sys
sys.path.insert(0, sys.argv[1])
from test_graph_consistency import SCOPE, _record
from mnemocore.hybrid.graph_builder import ScopedGraphIndex
records = [
    _record(i, f"we moved Kubernetes case{i % 7} item{i}")
    if i % 2 else _record(i, f"plain note number {i} about lunch")
    for i in range(700)
]
edges = ScopedGraphIndex(SCOPE).sync_records(records)
print(len(edges), hashlib.sha256(repr(edges).encode()).hexdigest())
"""


def test_the_graph_is_the_same_in_every_process() -> None:
    """A capped scan over a set depended on Python's per-process string hashing."""
    outputs = [
        subprocess.run(
            [sys.executable, "-c", _EDGES_SCRIPT, str(Path(__file__).parent)],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2")
    ]
    assert int(outputs[0].split()[0]) > 0
    assert outputs[0] == outputs[1]


def test_a_failed_sidecar_write_is_made_up_for_by_the_next_one(tmp_path) -> None:
    path = tmp_path / "m.db.hybrid.db"
    records = [
        _record(i, f"we saw Kubernetes and Postgres item {i}") for i in range(80)
    ]
    more = [*records, _record(80, "we saw Kubernetes and Postgres item 80")]
    store = ScopedProjectionStore(SCOPE, db_path=path)
    store.load_graph_state()
    index = ScopedGraphIndex(SCOPE, projection_store=store)
    connection = store._conn()
    assert connection is not None
    connection.execute("PRAGMA busy_timeout=1")
    blocker = sqlite3.connect(path)
    blocker.execute("BEGIN IMMEDIATE")
    index.sync_records(records, watermark=(1, 80, "a"))
    blocker.rollback()
    blocker.close()
    live = index.sync_records(more, watermark=(2, 81, "b"))
    store.close()

    reopened = ScopedProjectionStore(SCOPE, db_path=path)
    restarted = ScopedGraphIndex(SCOPE, projection_store=reopened)
    assert restarted.sync_records(more, watermark=(2, 81, "b")) == live
    assert restarted.node_count == index.node_count == 81
    reopened.close()


def test_historical_edges_reuse_the_active_graph(monkeypatch) -> None:
    active = [_record(i, f"we moved Kubernetes item {i}") for i in range(20)]
    old = _record(90, "we moved Kubernetes item 90", MemoryStatus.SUPERSEDED)
    index = ScopedGraphIndex(SCOPE)
    before = index.sync_records(active, watermark=(1, 20, "a"))

    analysed: list[str] = []
    real = graph_builder.extract_entities

    def counting(text: str) -> tuple[str, ...]:
        analysed.append(text)
        return real(text)

    monkeypatch.setattr(graph_builder, "extract_entities", counting)
    edges = index.historical_edges([*active, old], watermark=(1, 20, "a"))
    assert any(old.id in (e.source_id, e.target_id) for e in edges)
    assert analysed == [old.content]
    assert index.historical_edges([*active, old], watermark=(1, 20, "a")) is edges
    assert analysed == [old.content]
    # The active graph is untouched.
    assert index.edges() == before
    assert index.node_count == 20

    index.invalidate(active[0].id)
    index.sync_records(active[1:], watermark=(2, 19, "b"))
    later = index.historical_edges([*active[1:], old], watermark=(2, 19, "b"))
    assert all(active[0].id not in (e.source_id, e.target_id) for e in later)


@pytest.mark.parametrize("marker", ["- ", "* ", "> ", "## ", "  - ", "1. "])
def test_the_first_word_of_a_list_item_is_not_a_name(marker: str) -> None:
    assert "added" not in extract_entities(f"{marker}Added retries to the worker")
    assert "berlin" in extract_entities(f"{marker}we moved to Berlin last year")


def test_a_hyphen_inside_a_sentence_does_not_start_a_list() -> None:
    assert "berlin" in extract_entities("the office - Berlin - is closed")


def test_the_top_hit_is_kept_on_request() -> None:
    best = PackableItem(
        item_id="best", content=" ".join(["deploy window"] * 40), score=0.9
    )
    cheap = [
        PackableItem(
            item_id=f"c{i}",
            content=" ".join(f"topic{i}x{j}" for j in range(4)),
            score=0.4,
        )
        for i in range(30)
    ]
    hits, budget = [best, *cheap], 160
    default = pack_context(hits, token_budget=budget)
    kept = pack_context(hits, token_budget=budget, keep_top_hit=True)
    assert "best" not in {item.item_id for item in default.items}
    assert kept.items[0].item_id == "best"
    assert kept.total_tokens <= budget
    # Too large to fit: nothing is forced in.
    small = pack_context(hits, token_budget=20, keep_top_hit=True)
    assert small.items
    assert "best" not in {item.item_id for item in small.items}


def test_the_tail_budget_covers_the_rendered_lines() -> None:
    hits = [
        PackableItem(item_id=f"{i:032x}", content=f"note {i} on retry{i}", score=0.5)
        for i in range(200)
    ]
    budget = 600
    result = compile_cache_stable_context(
        (),
        dynamic_hits=hits,
        config=CacheStableContextConfig(tail_token_budget=budget),
    )
    assert result.tail_truncated is True
    # Delimiters and the truncation notice come on top of the items.
    assert estimate_tokens(result.dynamic_tail) <= budget + 60


def test_a_new_vector_size_replaces_the_stored_vector() -> None:
    class Embedder:
        model_id = "local-model"
        size = 4

        def embed(self, text: str) -> list[float]:
            return [1.0] * self.size

    embedder = Embedder()
    cache = ScopedEmbeddingCache(SCOPE)
    record = _record(1, "deploy window")
    assert cache.get_or_embed_quantized(record, embedder, dim=4)[2] == 4
    embedder.size = 8
    assert cache.get_or_embed_quantized(record, embedder, dim=8)[2] == 8
    assert cache.get_or_embed_quantized(record, embedder)[2] == 8

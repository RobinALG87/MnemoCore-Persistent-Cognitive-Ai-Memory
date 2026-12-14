"""Tests for 1-bit binary quantized semantic retrieval, ScopedGraphIndex, sidecar GDPR erasure, and ReDoS bounds."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
)
from mnemocore.hybrid import (
    CallableEmbedder,
    ExactScopeError,
    HybridRetriever,
    RetrievalRequest,
    ScopedEmbeddingCache,
    ScopedGraphIndex,
    ScopedProjectionStore,
    SyncHybridMemoryRuntime,
    binary_hamming_similarity,
    cosine_similarity,
    dot_product_clamped,
    extract_entities,
    l2_normalize_validated,
    quantize_binary,
)
from mnemocore.mcp.v3_stdio import V3StdioMCPServer


def _scope(user_id: str = "u1") -> MemoryScope:
    return MemoryScope(tenant_id="acme", user_id=user_id, agent_id="assistant")


def _record(
    memory_id: str,
    content: str,
    *,
    scope: MemoryScope | None = None,
    kind: MemoryKind = MemoryKind.FACT,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    updated_at: datetime | None = None,
) -> MemoryRecord:
    ts = updated_at or datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    return MemoryRecord(
        id=memory_id,
        scope=scope or _scope(),
        kind=kind,
        content=content,
        status=status,
        observed_at=ts,
        created_at=ts,
        updated_at=ts,
        valid_from=ts,
    )


def test_binary_quantization_zero_norm_mismatch_and_unit_roundtrip() -> None:
    # Zero-norm vectors map to is_zero=True and yield 0.0 Hamming similarity (not 1.0).
    z_bits, z_dim, z_flag = quantize_binary([0.0, 0.0, 0.0, 0.0])
    p_bits, p_dim, p_flag = quantize_binary([1.0, 2.0, 3.0, 4.0])
    assert z_flag is True
    assert z_dim == 4
    assert z_bits == 0
    assert p_flag is False
    assert (
        binary_hamming_similarity(
            z_bits, p_bits, z_dim, left_zero=z_flag, right_zero=p_flag
        )
        == 0.0
    )

    # Identical direction -> Hamming 1.0; opposite -> 0.0.
    n_bits, _, n_flag = quantize_binary([-1.0, -2.0, -3.0, -4.0])
    assert binary_hamming_similarity(p_bits, p_bits, p_dim) == pytest.approx(1.0)
    assert binary_hamming_similarity(
        p_bits, n_bits, p_dim, left_zero=p_flag, right_zero=n_flag
    ) == pytest.approx(0.0)

    # Overflow-safe unit normalization accuracy.
    huge = (1e200, -2e200, 3e200, 0.5e200)
    other = (2.0, -4.0, 6.0, 1.0)
    u_huge, z1 = l2_normalize_validated(huge)
    u_other, z2 = l2_normalize_validated(other)
    assert not z1 and not z2
    assert dot_product_clamped(u_huge, u_other) == pytest.approx(
        cosine_similarity(huge, other), abs=1e-6
    )

    with pytest.raises(ValueError, match="dimension mismatch"):
        dot_product_clamped((1.0, 0.0), (1.0, 0.0, 0.0))


def test_persistent_quantized_embeddings_and_two_stage_screening(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "semantic_sidecar.db"
    scope = _scope("sem")
    foreign_scope = _scope("foreign")

    calls = 0

    def embed_fn(text: str) -> tuple[float, ...]:
        nonlocal calls
        calls += 1
        low = text.casefold()
        vec = [((i % 7) - 3) * 0.02 for i in range(64)]
        if any(w in low for w in ("vegetarian", "meatless", "tofu")):
            for i in range(32):
                vec[i] = 1.0 if i % 2 == 0 else -1.0
        elif any(w in low for w in ("postgres", "database", "sql")):
            for i in range(32, 64):
                vec[i] = 1.0 if i % 2 == 0 else -1.0
        return tuple(vec)

    stable_embedder = CallableEmbedder(embed_fn, model_name="test-64d-v1")
    volatile_embedder = CallableEmbedder(embed_fn)

    records = [
        _record(f"d-{i}", f"Generic log message batch {i}", scope=scope)
        for i in range(298)
    ]
    target_diet = _record(
        "target-diet", "Plant-based meatless dinner uses tofu", scope=scope
    )
    target_db = _record("target-db", "Analytics runs sql database", scope=scope)
    records.extend([target_diet, target_db])

    # 1. Volatile embedder (no model_name) must NOT persist to disk.
    ps1 = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    volatile_cache = ScopedEmbeddingCache(scope, projection_store=ps1)
    volatile_cache.get_or_embed(target_diet, volatile_embedder)
    assert ps1.load_embeddings("CallableEmbedder:embed_fn") == {}

    # 2. Stable embedder persists quantized + float32 vectors and accelerates 2-stage search.
    stable_cache = ScopedEmbeddingCache(scope, projection_store=ps1)
    retriever = HybridRetriever(
        embedder=stable_embedder, semantic_weight=0.6, semantic_screen_k=32
    )
    resp = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="vegetarian", limit=5),
        records,
        embedding_cache=stable_cache,
    )
    assert not resp.abstained
    assert resp.results[0].memory.id == "target-diet"
    assert calls > 0
    ps1.close()

    # 3. Cold restart: reloading from sidecar incurs ZERO re-embed calls for cached records!
    calls_before_reload = calls
    ps2 = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    reloaded_cache = ScopedEmbeddingCache(scope, projection_store=ps2)
    resp_reloaded = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="vegetarian", limit=5),
        records,
        embedding_cache=reloaded_cache,
    )
    assert resp_reloaded.results[0].memory.id == "target-diet"
    # Only the 1 query embedding was computed; all 300 record embeddings loaded from sidecar!
    assert calls - calls_before_reload == 1

    # Foreign scope cannot share sidecar cache.
    with pytest.raises(ExactScopeError):
        ScopedEmbeddingCache(foreign_scope, projection_store=ps2)
    ps2.close()


def test_scoped_graph_index_incremental_eligibility_and_redos_bounds(
    tmp_path: Path,
) -> None:
    # ReDoS regression checks on adversarial inputs (< 50 ms).
    for evil in ("a" + "_" * 5000 + "!", "a/" * 5000):
        t0 = time.perf_counter()
        _ = extract_entities(evil)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 50.0, f"ReDoS regression: {elapsed_ms:.2f} ms"

    scope = _scope("graph")
    db_path = tmp_path / "graph_sidecar.db"
    ps = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    gi = ScopedGraphIndex(scope, projection_store=ps)

    r1 = _record("g1", "CobaltGateway routes requests to RedisShard77.", scope=scope)
    r2 = _record("g2", "RedisShard77 timeout blocked AuroraLedger.", scope=scope)
    r3 = _record("g3", "AuroraLedger writes audit logs.", scope=scope)
    edges = gi.sync_records([r1, r2, r3], watermark=(3, 3, "t1"))
    assert len(edges) >= 2

    # Quarantine r2 -> immediately removed from graph nodes & incident edges!
    r2_quarantined = _record(
        "g2",
        "RedisShard77 timeout blocked AuroraLedger.",
        scope=scope,
        status=MemoryStatus.QUARANTINED,
        updated_at=datetime(2026, 6, 2, 12, 0, tzinfo=timezone.utc),
    )
    edges_after_q = gi.sync_records([r1, r2_quarantined, r3], watermark=(4, 2, "t2"))
    assert all(e.source_id != "g2" and e.target_id != "g2" for e in edges_after_q)
    ps.close()

    # Cold restart reloads persisted graph cleanly.
    ps2 = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    gi2 = ScopedGraphIndex(scope, projection_store=ps2)
    reloaded_edges = gi2.edges()
    assert reloaded_edges == edges_after_q
    ps2.close()


def test_gdpr_erasure_scrubs_sidecar_bytes_and_preserves_foreign_scope_on_windows(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "gdpr_sidecar.db"
    scope_a = _scope("victim-scope")
    scope_b = _scope("other-scope")
    canary = "CanaryRawBytesToken918273"

    def simple_embed(text: str) -> tuple[float, ...]:
        return (
            1.0 if "canary" in text.casefold() else 0.1,
            1.0 if "postgres" in text.casefold() else 0.1,
            0.5,
            0.25,
        )

    embedder = CallableEmbedder(simple_embed, model_name="gdpr-test-4d")

    with SyncAgentMemory.open(db_path, scope=scope_a) as mem_a:
        with SyncAgentMemory.open(db_path, scope=scope_b) as mem_b:
            victim = mem_a.remember(
                f"Secret {canary} connects to VaultService99.",
                kind=MemoryKind.FACT,
            )
            peer = mem_a.remember(
                "VaultService99 rotates encryption keys weekly.",
                kind=MemoryKind.FACT,
            )
            kept_b = mem_b.remember(
                "Other scope keeps Postgres port 5432 safely.",
                kind=MemoryKind.FACT,
            )

            rt_a = SyncHybridMemoryRuntime(
                mem_a,
                scope=scope_a,
                embedder=embedder,
                semantic_weight=0.5,
                persist_projections=True,
            )
            rt_b = SyncHybridMemoryRuntime(
                mem_b,
                scope=scope_b,
                embedder=embedder,
                semantic_weight=0.5,
                persist_projections=True,
            )
            assert rt_a.recall(scope_a, f"{canary} VaultService99")
            assert rt_b.recall(scope_b, "Postgres")[0].memory.id == kept_b.id

            sidecar_path = Path(f"{db_path}.hybrid.db")
            wal_path = Path(f"{sidecar_path}-wal")
            assert sidecar_path.exists()
            pre_sidecar_bytes = sidecar_path.read_bytes() + (
                wal_path.read_bytes() if wal_path.exists() else b""
            )
            assert canary.casefold().encode("utf-8") in pre_sidecar_bytes.lower()

            # Physical erase while rt_a and rt_b are BOTH active must succeed on Windows
            # and scrub canary bytes from BOTH memory.db and memory.db.hybrid.db!
            receipt = mem_a.erase([victim.id])
            assert receipt.erased_count == 1
            assert canary.encode("utf-8") not in db_path.read_bytes()
            assert (
                canary.casefold().encode("utf-8")
                not in sidecar_path.read_bytes().lower()
            )
            assert not wal_path.exists()
            assert mem_a.verify_chain().valid is True

            # Peer and foreign scope remain intact & searchable.
            assert rt_a.recall(scope_a, "VaultService99")[0].memory.id == peer.id
            assert rt_b.recall(scope_b, "Postgres")[0].memory.id == kept_b.id
            rt_a.projection_store.close()  # type: ignore[union-attr]
            rt_b.projection_store.close()  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_mcp_read_only_does_not_create_sidecar_file(tmp_path: Path) -> None:
    db_path = tmp_path / "mcp_ro.db"
    scope = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
    async with await AgentMemory.open(db_path, scope=scope) as mem:
        await mem.remember(
            "Read-only MCP server must not touch disk sidecar.",
            kind=MemoryKind.FACT,
        )

    server = await V3StdioMCPServer.open(db_path, scope=scope, allow_write=False)
    try:
        res = await server.call_tool("memory_search", {"query": "sidecar", "limit": 5})
        assert res["count"] == 1
        assert not Path(f"{db_path}.hybrid.db").exists()
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_quarantined_external_mutation_not_masked_by_remember_fast_path(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "quarantine_mask.db"
    scope = _scope("qmask")
    async with await AgentMemory.open(db_path, scope=scope) as mem:
        r1 = await mem.remember(
            "CobaltGateway secret key rotation policy", kind=MemoryKind.FACT
        )
        rt = (
            SyncHybridMemoryRuntime(
                # Verify async HybridMemoryRuntime parity directly
                mem,
                scope=scope,
            )
            if False
            else None
        )
        del rt
        from mnemocore.hybrid import HybridMemoryRuntime

        runtime = HybridMemoryRuntime(mem, scope=scope)
        assert [h.memory.id for h in await runtime.recall(scope, "CobaltGateway")] == [
            r1.id
        ]

        # External quarantine happens directly on AgentMemory
        await mem.quarantine(r1.id, reason="compromised")
        # Subsequent runtime.remember() must detect stale watermark and NOT serve r1!
        r2 = await runtime.remember(
            "CobaltGateway unrelated note", kind=MemoryKind.FACT
        )
        hits = await runtime.recall(scope, "CobaltGateway")
        hit_ids = {h.memory.id for h in hits}
        assert r1.id not in hit_ids
        assert r2.id in hit_ids


def test_symlinked_sidecar_rejected_before_resolve_and_invalidate_deletes_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "sym.db"
    sidecar_path = tmp_path / "sym.db.hybrid.db"
    scope = _scope("sym")

    # Simulate symlinked sidecar even on Windows without admin privileges via monkeypatch
    real_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        if self.name.endswith(".hybrid.db") and not str(self).endswith("sym.db"):
            return True
        return real_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    with pytest.raises(ValueError, match="symlinked"):
        ScopedProjectionStore.for_main_db(db_path, scope=scope)
    with pytest.raises(ValueError, match="symlinked"):
        ScopedProjectionStore(scope, db_path=sidecar_path)
    monkeypatch.undo()

    # Verify cache.invalidate() also removes the row from sidecar projection_store
    ps = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    emb = CallableEmbedder(lambda t: (1.0, 0.5, 0.25), model_name="inv-test-3d")
    cache = ScopedEmbeddingCache(scope, projection_store=ps)
    rec = _record("m-inv", "invalidate sidecar test", scope=scope)
    cache.get_or_embed(rec, emb)
    assert "m-inv" in ps.load_embeddings("CallableEmbedder:inv-test-3d")
    assert cache.invalidate("m-inv") is True
    assert "m-inv" not in ps.load_embeddings("CallableEmbedder:inv-test-3d")
    ps.close()

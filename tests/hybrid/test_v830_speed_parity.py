"""Parity, cache-safety, and invariant tests for v8.3.0 speed optimizations."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    MemoryWrite,
    SyncAgentMemory,
    utc_now,
)
from mnemocore.agent_memory.sqlite_codecs import _row_to_record
from mnemocore.hybrid import (
    BinaryHDV,
    ExactScopeError,
    HybridMemoryRuntime,
    ScopedFTSIndex,
    ScopedHDVCache,
    SyncHybridMemoryRuntime,
)
from mnemocore.hybrid.planner import (
    filter_records_by_temporal_plan,
    plan_retrieval,
    record_matches_temporal_plan,
)
from mnemocore.hybrid.retrieval import _token_set
from mnemocore.hybrid.runtime import _MAX_READ_ATTEMPTS, _PeriodIndex

SCOPE_A = MemoryScope(tenant_id="tenant-a", user_id="u1", agent_id="a1")
SCOPE_B = MemoryScope(tenant_id="tenant-b", user_id="u2", agent_id="a2")
NOW = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)


def _rec(
    mid: str,
    content: str,
    *,
    scope: MemoryScope = SCOPE_A,
    kind: MemoryKind = MemoryKind.OBSERVATION,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    observed_at: datetime = NOW,
    valid_from: datetime | None = None,
    valid_to: datetime | None = None,
    updated_at: datetime | None = None,
) -> MemoryRecord:
    ts = updated_at or observed_at
    return MemoryRecord(
        id=mid,
        scope=scope,
        kind=kind,
        content=content,
        status=status,
        observed_at=observed_at,
        valid_from=valid_from,
        valid_to=valid_to,
        created_at=observed_at,
        updated_at=ts,
    )


def test_hdv_cache_identity_fast_path_and_invalidation() -> None:
    cache = ScopedHDVCache(SCOPE_A, max_entries=3)
    r1 = _rec("m1", "postgres database port 5432")
    r2 = _rec("m2", "redis cache port 6379")
    r3 = _rec("m3", "worker queue retry policy")
    r4 = _rec("m4", "deploy release pipeline")

    key1 = cache.make_key(r1)
    assert len(key1) == 4 and key1[0] == "m1"

    v1, t1 = cache.get_hdv_and_tokens(r1, encode=BinaryHDV.encode, tokenize=_token_set)
    assert v1 == BinaryHDV.encode(r1.content)
    assert t1 == _token_set(r1.content)
    assert cache.get_or_encode(r1, encode=BinaryHDV.encode) == v1
    assert cache.get_or_tokenize(r1, tokenize=_token_set) == t1

    # Equal content on a distinct MemoryRecord instance still hits cleanly.
    r1_copy = _rec("m1", "postgres database port 5432")
    v1_copy, t1_copy = cache.get_hdv_and_tokens(
        r1_copy, encode=BinaryHDV.encode, tokenize=_token_set
    )
    assert (v1_copy, t1_copy) == (v1, t1)

    # Mutated content or updated_at must miss and recompute (zero stale cache).
    r1_edited = _rec(
        "m1",
        "postgres database port 5433",
        updated_at=NOW + timedelta(seconds=1),
    )
    v1_new, t1_new = cache.get_hdv_and_tokens(
        r1_edited, encode=BinaryHDV.encode, tokenize=_token_set
    )
    assert v1_new == BinaryHDV.encode(r1_edited.content)
    assert t1_new == _token_set(r1_edited.content)
    assert v1_new != v1

    # Batch lookup returns identical vectors and token sets.
    batch = cache.get_many_hdv_and_tokens(
        [r1_edited, r2, r3], encode=BinaryHDV.encode, tokenize=_token_set
    )
    assert batch == [
        (BinaryHDV.encode(r.content), _token_set(r.content))
        for r in (r1_edited, r2, r3)
    ]

    # LRU eviction bounds size at max_entries.
    cache.get_hdv_and_tokens(r4, encode=BinaryHDV.encode, tokenize=_token_set)
    assert len(cache) == 3
    assert cache.stats().evictions >= 1

    # Cross-scope record is rejected fail-closed.
    foreign = _rec("mf", "foreign scope data", scope=SCOPE_B)
    with pytest.raises(ExactScopeError):
        cache.get_hdv_and_tokens(foreign, encode=BinaryHDV.encode, tokenize=_token_set)
    with pytest.raises(ExactScopeError):
        cache.get_many_hdv_and_tokens(
            [r2, foreign], encode=BinaryHDV.encode, tokenize=_token_set
        )


def test_fast_temporal_filter_matches_record_predicate_exactly() -> None:
    tz_plus2 = timezone(timedelta(hours=2))
    records = [
        _rec(
            "a1",
            "old fact open",
            kind=MemoryKind.FACT,
            observed_at=NOW - timedelta(days=40),
            valid_from=NOW - timedelta(days=40),
        ),
        _rec(
            "a2",
            "closed fact inside window",
            kind=MemoryKind.FACT,
            status=MemoryStatus.SUPERSEDED,
            observed_at=NOW - timedelta(days=50),
            valid_from=NOW - timedelta(days=50),
            valid_to=NOW - timedelta(days=5),
        ),
        _rec(
            "a3",
            "closed fact ended before window",
            kind=MemoryKind.FACT,
            status=MemoryStatus.SUPERSEDED,
            observed_at=NOW - timedelta(days=90),
            valid_from=NOW - timedelta(days=90),
            valid_to=NOW - timedelta(days=35),
        ),
        _rec(
            "a4",
            "observation in non-utc tz",
            kind=MemoryKind.OBSERVATION,
            observed_at=(NOW - timedelta(days=3)).astimezone(tz_plus2),
        ),
        _rec(
            "a5",
            "forgotten must never match",
            kind=MemoryKind.FACT,
            status=MemoryStatus.FORGOTTEN,
            observed_at=NOW - timedelta(days=2),
        ),
    ]
    for query in ("port last week", "port last month", "port in May 2026", "port"):
        plan = plan_retrieval(query, reference_time=NOW, enable_ppr=False)
        expected = tuple(
            r for r in records if record_matches_temporal_plan(r, plan.temporal)
        )
        got_dedup = filter_records_by_temporal_plan(
            records, plan.temporal, deduplicated=True
        )
        got_raw = filter_records_by_temporal_plan(
            records, plan.temporal, deduplicated=False
        )
        assert got_dedup == expected
        assert got_raw == expected


def test_period_index_lru_eviction_closes_connections() -> None:
    pidx = _PeriodIndex(SCOPE_A, language="default", max_entries=2)
    r1 = _rec("m1", "alpha one")
    r2 = _rec("m2", "beta two")
    r3 = _rec("m3", "gamma three")

    idx1 = pidx.over([r1])
    idx2 = pidx.over([r2])
    assert pidx.over([r1]) is idx1
    idx3 = pidx.over([r3])
    # idx2 was least recently used and must be closed upon eviction.
    assert idx2._conn is None
    assert idx1._conn is not None
    assert idx3._conn is not None
    pidx.close()
    assert idx1._conn is None
    assert idx3._conn is None


def _just_after_writing() -> datetime:
    """Return a time later than any write so far.

    "last week" ends before the reference time, and the Windows clock can show the
    same time for a write and the search that follows it.
    """
    return utc_now() + timedelta(seconds=1)


def test_runtime_period_cache_invalidation_and_warm_fts_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "speed_parity.db"
    ref_time = utc_now()
    with SyncAgentMemory.open(db, scope=SCOPE_A) as mem:
        writes = [
            MemoryWrite(
                content=f"Note {i}: database postgres port {5000 + i} worker cache",
                kind=MemoryKind.OBSERVATION if i % 2 == 0 else MemoryKind.FACT,
                confidence=1.0,
                observed_at=(ref_time - timedelta(days=(i % 45) + 1)).isoformat(),
                valid_from=(ref_time - timedelta(days=(i % 45) + 1)).isoformat(),
            )
            for i in range(80)
        ]
        mem.remember_many(writes)

    with SyncHybridMemoryRuntime.open(db, scope=SCOPE_A) as rt:
        # Warm active pool (>= 64 records)
        rt.recall_with_plan(SCOPE_A, "database postgres", reference_time=ref_time)

        rebuilds = 0
        orig_rebuild = ScopedFTSIndex.rebuild

        def count_rebuild(self: ScopedFTSIndex, records: object, **kw: bool) -> int:
            nonlocal rebuilds
            rebuilds += 1
            return orig_rebuild(self, records, **kw)  # type: ignore[arg-type]

        monkeypatch.setattr(ScopedFTSIndex, "rebuild", count_rebuild)

        # Full-pool period ("last year") reuses warm FTS directly -> 0 rebuilds!
        y1 = rt.recall_with_plan(
            SCOPE_A, "database postgres last year", reference_time=ref_time
        )
        assert rebuilds == 0
        assert y1.results

        # Strict subset period ("last week") builds once, then reuses from LRU!
        w1 = rt.recall_with_plan(
            SCOPE_A, "database postgres last week", reference_time=ref_time
        )
        assert rebuilds == 1
        w2 = rt.recall_with_plan(
            SCOPE_A, "worker cache last week", reference_time=ref_time
        )
        assert rebuilds == 1
        assert w1.results and w2.results

        # Write, supersede, forget, erase must invalidate cached period indexes immediately.
        uniq = "zephyrquartz830"
        added = rt.remember(f"Unique {uniq} service runs on port 9123.")
        hit_new = rt.recall_with_plan(
            SCOPE_A, f"{uniq} last week", reference_time=_just_after_writing()
        )
        assert hit_new.results and hit_new.results[0].memory.id == added.id

        rt.forget(added.id, reason="cleanup")
        hit_gone = rt.recall_with_plan(
            SCOPE_A, f"{uniq} last week", reference_time=_just_after_writing()
        )
        assert all(h.memory.id != added.id for h in hit_gone.results)

    # Physical erase invalidation on a fresh record
    with SyncAgentMemory.open(db, scope=SCOPE_A) as mem:
        ephemeral = mem.remember("Ephemeral quartzsecret99 token")
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE_A) as rt:
        before = rt.recall_with_plan(
            SCOPE_A, "quartzsecret99 last week", reference_time=_just_after_writing()
        )
        assert any(h.memory.id == ephemeral.id for h in before.results)
        with SyncAgentMemory.open(db, scope=SCOPE_A) as mem:
            mem.erase([ephemeral.id])
        after = rt.recall_with_plan(
            SCOPE_A, "quartzsecret99 last week", reference_time=_just_after_writing()
        )
        assert all(h.memory.id != ephemeral.id for h in after.results)


def test_core_recall_two_stage_boundary_ties_and_multi_scope_fallback(
    tmp_path: Path,
) -> None:
    db = tmp_path / "core_recall_parity.db"
    # Populate foreign scope with many high-scoring matches so Stage-1 window
    # fills with foreign-scope rows and exercises the exact fallback path.
    with SyncAgentMemory.open(db, scope=SCOPE_B) as mem_b:
        mem_b.remember_many(
            [
                MemoryWrite(
                    content=f"database postgres port database postgres {i}",
                    kind=MemoryKind.FACT,
                    confidence=1.0,
                )
                for i in range(150)
            ]
        )
    with SyncAgentMemory.open(db, scope=SCOPE_A) as mem_a:
        base = mem_a.remember(
            "database postgres port 5432",
            kind=MemoryKind.FACT,
            observed_at=(NOW - timedelta(days=30)).isoformat(),
            valid_from=(NOW - timedelta(days=30)).isoformat(),
        )
        rep = mem_a.supersede(
            base.id,
            "database postgres port 5433",
            effective_at=(NOW - timedelta(days=1)).isoformat(),
        )
        # Add 40 identical-score tie rows to exercise exact BM25 boundary tie handling.
        tie_ids = [
            mem_a.remember(
                "identical tie stress token zebra",
                observed_at=(NOW - timedelta(days=1)).isoformat(),
            ).id
            for _ in range(40)
        ]

        # Multi-scope fallback must find SCOPE_A's replacement with zero SCOPE_B leakage.
        hits = mem_a.recall("database postgres", limit=5)
        assert hits
        assert all(h.memory.scope == SCOPE_A for h in hits)
        assert any(h.memory.id == rep.id for h in hits)
        assert all(len(h.evidence_ids) >= 1 for h in hits)

        # Identical BM25, observation time and content still use id ASC.
        tie_hits = mem_a.recall("identical tie stress token zebra", limit=10)
        assert len(tie_hits) == 10
        assert [h.memory.id for h in tie_hits] == sorted(tie_ids)[:10]
        newest = mem_a.remember(
            "identical tie stress token zebra", observed_at=NOW.isoformat()
        )
        assert [
            h.memory.id
            for h in mem_a.recall("identical tie stress token zebra", limit=10)
        ] == [newest.id, *sorted(tie_ids)[:9]]


def test_fast_row_hydration(tmp_path: Path) -> None:
    db = tmp_path / "hydration.db"
    with SyncAgentMemory.open(db, scope=SCOPE_A) as mem:
        rec = mem.remember("hydration test content", kind=MemoryKind.FACT)

    with closing(sqlite3.connect(db)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM memories WHERE id = ?", (rec.id,)).fetchone()
        assert row is not None
        assert _row_to_record(db, row) == rec
        assert _row_to_record(db, row, expected_scope=SCOPE_A) == rec
        # Mismatched expected_scope still decodes true row scope cleanly.
        assert _row_to_record(db, row, expected_scope=SCOPE_B) == rec


def test_wand_pruning_bit_for_bit_parity_with_scoring_everything() -> None:
    """The pruned path returns what scoring every candidate does."""
    from mnemocore.hybrid import (
        AbstentionConfig,
        DecayConfig,
        HybridRetriever,
        RetrievalRequest,
    )

    records: list[MemoryRecord] = []
    # Mix of short and long records, old higher-raw vs newer decayed records,
    # plural targets ("hotels", "cocktails"), and 80 background distractors.
    records.append(
        _rec(
            "old_exact",
            "database postgres port configuration 5433 primary cluster",
            kind=MemoryKind.OBSERVATION,
            observed_at=NOW - timedelta(days=120),
            updated_at=NOW - timedelta(days=120),
        )
    )
    records.append(
        _rec(
            "new_exact",
            "database postgres port configuration 5434 standby cluster",
            kind=MemoryKind.OBSERVATION,
            observed_at=NOW - timedelta(days=1),
            updated_at=NOW - timedelta(days=1),
        )
    )
    records.append(
        _rec(
            "long_exact",
            "database postgres port configuration " + ("verbose detail " * 55),
            kind=MemoryKind.FACT,
            observed_at=NOW - timedelta(days=2),
            updated_at=NOW - timedelta(days=2),
        )
    )
    records.append(
        _rec(
            "plural_hit",
            "best boutique hotels and craft cocktails in stockholm",
            kind=MemoryKind.OBSERVATION,
            observed_at=NOW - timedelta(days=5),
            updated_at=NOW - timedelta(days=5),
        )
    )
    for i in range(80):
        records.append(
            _rec(
                f"bg_{i}",
                f"background note {i} database worker queue cache redis port {6000 + i}",
                kind=MemoryKind.OBSERVATION if i % 2 == 0 else MemoryKind.FACT,
                observed_at=NOW - timedelta(days=(i % 60) + 1),
                updated_at=NOW - timedelta(days=(i % 60) + 1),
            )
        )

    fts = ScopedFTSIndex(SCOPE_A)
    fts.rebuild(records)
    vcache = ScopedHDVCache(SCOPE_A)

    queries = [
        "database postgres port",
        "boutique hotel cocktail",
        "database worker queue",
        "completely nonexistent xyzzyterm",
        "postgres",
    ]
    decay_cfg = DecayConfig.kind_aware()
    abs_on = AbstentionConfig(enabled=True)
    abs_off = AbstentionConfig(enabled=False)

    # Folding equal texts takes the path that scores everything. All texts here are
    # different, so nothing is folded and the answers must be the same.
    try:
        for abs_cfg in (abs_off, abs_on):
            for decay in (None, decay_cfg):
                for allow_prefilter in (True, False):
                    retriever = HybridRetriever(
                        abstention=abs_cfg, prefilter_threshold=10
                    )
                    for q in queries:
                        req = RetrievalRequest(scope=SCOPE_A, query=q, limit=10)
                        wand_resp = retriever.retrieve_with_abstention(
                            req,
                            records,
                            fts_index=fts,
                            vector_cache=vcache,
                            decay=decay,
                            reference_time=NOW,
                            allow_prefilter=allow_prefilter,
                        )
                        ref_resp = retriever.retrieve_with_abstention(
                            req,
                            records,
                            fts_index=fts,
                            vector_cache=vcache,
                            decay=decay,
                            reference_time=NOW,
                            allow_prefilter=allow_prefilter,
                            dedupe_exact_content=True,
                        )
                        assert wand_resp.abstained == ref_resp.abstained, (
                            q,
                            decay,
                            abs_cfg,
                        )
                        assert wand_resp.abstention == ref_resp.abstention, (
                            q,
                            decay,
                            abs_cfg,
                        )
                        assert wand_resp.candidate_count == ref_resp.candidate_count
                        assert (
                            wand_resp.distinct_results_truncated
                            == ref_resp.distinct_results_truncated
                        )
                        assert [
                            (
                                h.memory.id,
                                round(h.score, 12),
                                round(h.lexical_score, 12),
                                round(h.hdv_score, 12),
                            )
                            for h in wand_resp.results
                        ] == [
                            (
                                h.memory.id,
                                round(h.score, 12),
                                round(h.lexical_score, 12),
                                round(h.hdv_score, 12),
                            )
                            for h in ref_resp.results
                        ]
    finally:
        fts.close()


def test_memory_fts5_parity_with_persistent_and_sqlite_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fast :memory: FTS5 (contentless_delete=1 and fallback) matches on-disk FTS5."""
    from mnemocore.hybrid import fts_index as fts_mod

    records = [
        _rec("m1", "postgres database port 5432", observed_at=NOW - timedelta(days=5)),
        _rec("m2", "best hotels and cocktails", observed_at=NOW - timedelta(days=3)),
        _rec(
            "m3",
            "redis cache tuning",
            observed_at=NOW - timedelta(days=2),
        ),
        *[
            _rec(
                f"tie_{i:02d}",
                "identical tie stress token zebra",
                observed_at=NOW - timedelta(days=1, seconds=i),
            )
            for i in range(45)
        ],
    ]
    extra = _rec("m_ov", "overlay hotels zebra port", observed_at=NOW)

    disk_idx = ScopedFTSIndex(SCOPE_A, db_path=tmp_path / "disk.fts.db")
    mem_idx = ScopedFTSIndex(SCOPE_A)
    mem_cd_idx = ScopedFTSIndex(SCOPE_A, contentless=True)
    monkeypatch.setattr(fts_mod, "_CONTENTLESS_DELETE_AVAILABLE", False)
    mem_fallback_idx = ScopedFTSIndex(SCOPE_A, contentless=True)
    monkeypatch.setattr(fts_mod, "_CONTENTLESS_DELETE_AVAILABLE", None)

    try:
        for idx in (disk_idx, mem_idx, mem_cd_idx, mem_fallback_idx):
            idx.rebuild(records)

        for q in (
            "postgres port",
            "hotel cocktail",
            "identical tie stress token zebra",
        ):
            expected = disk_idx.search(SCOPE_A, q, limit=10)
            assert mem_idx.search(SCOPE_A, q, limit=10) == expected
            assert mem_cd_idx.search(SCOPE_A, q, limit=10) == expected
            assert mem_fallback_idx.search(SCOPE_A, q, limit=10) == expected

        # documents_with & document_counts parity
        assert mem_idx.documents_with(
            ["postgres"], ["port"]
        ) == disk_idx.documents_with(["postgres"], ["port"])
        assert mem_cd_idx.documents_with(
            ["postgres"], ["port"]
        ) == disk_idx.documents_with(["postgres"], ["port"])
        assert mem_idx.document_counts(["zebra", "hotels"]) == disk_idx.document_counts(
            ["zebra", "hotels"]
        )
        assert mem_cd_idx.document_counts(
            ["zebra", "hotels"]
        ) == disk_idx.document_counts(["zebra", "hotels"])

        # overlay parity & clean rollback
        with (
            disk_idx.overlay([extra]),
            mem_idx.overlay([extra]),
            mem_cd_idx.overlay([extra]),
            mem_fallback_idx.overlay([extra]),
        ):
            exp_ov = disk_idx.search(SCOPE_A, "overlay hotel", limit=5)
            assert mem_idx.search(SCOPE_A, "overlay hotel", limit=5) == exp_ov
            assert mem_cd_idx.search(SCOPE_A, "overlay hotel", limit=5) == exp_ov
            assert mem_fallback_idx.search(SCOPE_A, "overlay hotel", limit=5) == exp_ov
        assert mem_idx.search(SCOPE_A, "overlay", limit=5) == ()
        assert mem_cd_idx.search(SCOPE_A, "overlay", limit=5) == ()

        # upsert & delete parity (default :memory: matches disk bit-for-bit;
        # contentless_delete=1 leaves FTS5 tombstones on DELETE until rebuild
        # so verify exact ID/rank/visibility and document_count for mem_cd_idx).
        updated = _rec("m1", "postgres database port 5433 upgraded", observed_at=NOW)
        for idx in (disk_idx, mem_idx, mem_cd_idx, mem_fallback_idx):
            idx.upsert(updated)
            idx.delete("m3")
        expected_up = disk_idx.search(SCOPE_A, "upgraded", limit=5)
        assert mem_idx.search(SCOPE_A, "upgraded", limit=5) == expected_up
        assert mem_fallback_idx.search(SCOPE_A, "upgraded", limit=5) == expected_up
        cd_up = mem_cd_idx.search(SCOPE_A, "upgraded", limit=5)
        assert [m.memory_id for m in cd_up] == [m.memory_id for m in expected_up]
        assert mem_idx.search(SCOPE_A, "redis", limit=5) == ()
        assert mem_cd_idx.search(SCOPE_A, "redis", limit=5) == ()
        assert mem_idx.document_count == disk_idx.document_count
        assert mem_cd_idx.document_count == disk_idx.document_count
    finally:
        disk_idx.close()
        mem_idx.close()
        mem_cd_idx.close()
        mem_fallback_idx.close()


async def test_a_dated_search_recovers_after_writes_during_every_read(
    tmp_path: Path,
) -> None:
    """What was read in haste is not kept as the answer to the next search."""
    path = tmp_path / "busy.db"
    memory = await AgentMemory.open(path, scope=SCOPE_A)
    writer = await AgentMemory.open(path, scope=SCOPE_A)
    try:
        old = await memory.remember(
            "billing port is 5000",
            kind="fact",
            valid_from="2026-03-01T00:00:00Z",
            observed_at="2026-03-01T00:00:00Z",
        )
        await memory.supersede(
            old.id, "billing port is 6000", effective_at="2026-06-01T00:00:00Z"
        )
        runtime = HybridMemoryRuntime(memory, scope=SCOPE_A)
        read_page = runtime._page_records
        writes = iter(range(_MAX_READ_ATTEMPTS))

        async def read_while_others_write(**options: Any) -> Any:
            page = await read_page(**options)
            if options.get("status") is MemoryStatus.SUPERSEDED:
                number = next(writes, None)
                if number is not None:
                    await writer.remember(f"unrelated note {number}", kind="episode")
                    await runtime.recall(SCOPE_A, "unrelated note")
            return page

        runtime._page_records = read_while_others_write  # type: ignore[method-assign]
        question = "billing port in March 2026"
        await runtime.recall(SCOPE_A, question)
        assert next(writes, None) is None

        for _ in range(2):
            found = await runtime.recall(SCOPE_A, question)
            assert [hit.memory.id for hit in found] == [old.id]
    finally:
        await memory.close()
        await writer.close()


async def test_period_index_not_poisoned_by_incomplete_superseded_read(
    tmp_path: Path,
) -> None:
    """Exhausting read retries on SUPERSEDED must not poison ``_period_index``."""
    path = tmp_path / "poison.db"
    memory = await AgentMemory.open(path, scope=SCOPE_A)
    writer = await AgentMemory.open(path, scope=SCOPE_A)
    try:
        old = await memory.remember(
            "billing port configuration is 5000",
            kind="fact",
            valid_from="2026-03-01T00:00:00Z",
            observed_at="2026-03-01T00:00:00Z",
        )
        await memory.supersede(
            old.id,
            "billing port configuration is 6000",
            effective_at="2026-06-01T00:00:00Z",
        )
        for i in range(4):
            await memory.remember(
                f"billing note {i} from March discussing quarterly review",
                kind="observation",
                valid_from=f"2026-03-{i + 2:02d}T00:00:00Z",
                observed_at=f"2026-03-{i + 2:02d}T00:00:00Z",
            )
        for i in range(30):
            await memory.remember(
                f"routine March operations log entry {i}",
                kind="observation",
                valid_from="2026-03-15T00:00:00Z",
                observed_at="2026-03-15T00:00:00Z",
            )

        warm = HybridMemoryRuntime(memory, scope=SCOPE_A)
        read_page = warm._page_records
        writes = iter(range(_MAX_READ_ATTEMPTS))

        async def read_while_others_write(**options: Any) -> Any:
            page = await read_page(**options)
            if options.get("status") is MemoryStatus.SUPERSEDED:
                number = next(writes, None)
                if number is not None:
                    await writer.remember(f"unrelated note {number}", kind="episode")
                    await warm.recall(SCOPE_A, "unrelated note")
            return page

        warm._page_records = read_while_others_write  # type: ignore[method-assign]
        question = "billing port configuration in March 2026"
        await warm.recall(SCOPE_A, question, limit=3)
        assert next(writes, None) is None

        fresh = HybridMemoryRuntime(memory, scope=SCOPE_A)
        try:
            expected = await fresh.recall(SCOPE_A, question, limit=3)
            assert expected and expected[0].memory.id == old.id
            for _ in range(3):
                got = await warm.recall(SCOPE_A, question, limit=3)
                assert [h.memory.id for h in got] == [h.memory.id for h in expected]
                assert [round(h.score, 9) for h in got] == [
                    round(h.score, 9) for h in expected
                ]
        finally:
            await fresh.close()
        await warm.close()
    finally:
        await memory.close()
        await writer.close()

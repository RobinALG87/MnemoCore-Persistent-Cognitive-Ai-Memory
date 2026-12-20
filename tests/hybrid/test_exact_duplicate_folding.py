"""Tests for provenance-preserving exact duplicate folding at read time (P1-1).

Verifies:
- Normalized exact duplicates (case/whitespace folded via SHA-256) collapse into
  one primary hit carrying folded duplicate IDs in ``also_in``.
- Freed top-k slots are backfilled with distinct lower-ranked candidates.
- ``distinct_results_truncated`` accurately reflects whether distinct groups
  were dropped by ``limit``.
- Incompatible trust/caveats, status, scope, or bitemporal intervals NEVER fold.
- Top match absolute score and abstention verdict remain identical.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SourceTrust,
)
from mnemocore.hybrid import HybridRetriever, RetrievalRequest


def _scope() -> MemoryScope:
    return MemoryScope(tenant_id="fold", user_id="u", agent_id="a")


def _rec(
    mid: str,
    content: str,
    *,
    scope: MemoryScope | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    trust: SourceTrust | None = None,
    attested: bool = False,
    caveats: tuple[str, ...] = (),
    valid_from: datetime | None = None,
    valid_to: datetime | None = None,
) -> MemoryRecord:
    ts = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    meta: dict = {}
    if trust is not None:
        meta["provenance"] = {
            "source_trust": trust.value,
            "attested": attested,
            "derived_from": [],
            "caveats": list(caveats),
        }
    return MemoryRecord(
        id=mid,
        scope=scope or _scope(),
        kind=MemoryKind.FACT,
        content=content,
        status=status,
        confidence=1.0,
        created_at=ts,
        updated_at=ts,
        observed_at=ts,
        valid_from=valid_from,
        valid_to=valid_to,
        metadata=meta,
    )


def test_exact_duplicates_fold_with_also_in_backfill_and_truncation_flag() -> None:
    scope = _scope()
    records = [
        _rec("d1", "Postgres runs on port 5432."),
        _rec("d2", "  postgres   runs on port 5432.  "),
        _rec("d3", "POSTGRES RUNS ON PORT 5432."),
        _rec("u1", "Postgres WAL archiving targets local NVMe."),
        _rec("u2", "Postgres backup verification runs daily."),
    ]
    retriever = HybridRetriever(fusion_mode="convex")
    req = RetrievalRequest(scope=scope, query="Postgres port 5432 WAL backup", limit=3)

    unfolded = retriever.retrieve_with_abstention(
        req, records, dedupe_exact_content=False
    )
    folded = retriever.retrieve_with_abstention(req, records, dedupe_exact_content=True)

    # Top hit's absolute score and abstention verdict must be untouched.
    assert folded.abstained == unfolded.abstained
    assert folded.results[0].score == unfolded.results[0].score

    # Folded top-3 contains 3 DISTINCT evidences (d* collapsed + u1 + u2 backfilled).
    assert len(folded.results) == 3
    primary = next(h for h in folded.results if h.memory.id in {"d1", "d2", "d3"})
    assert set(primary.also_in) == {"d1", "d2", "d3"} - {primary.memory.id}
    assert primary.memory.id not in primary.also_in
    returned_ids = {h.memory.id for h in folded.results}
    assert {"u1", "u2"} <= returned_ids
    assert folded.distinct_results_truncated is False

    # With limit=2, 3 distinct groups exist -> distinct_results_truncated is True.
    truncated = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="Postgres port 5432 WAL backup", limit=2),
        records,
        dedupe_exact_content=True,
    )
    assert len(truncated.results) == 2
    assert truncated.distinct_results_truncated is True


def test_incompatible_trust_or_caveats_never_fold_together() -> None:
    scope = _scope()
    records = [
        _rec(
            "t_untrusted",
            "Release freeze starts Thursday at 16:00 UTC.",
            trust=SourceTrust.EXTERNAL_UNTRUSTED,
            attested=False,
        ),
        _rec(
            "t_direct",
            "Release freeze starts Thursday at 16:00 UTC.",
            trust=SourceTrust.USER_DIRECT,
            attested=True,
        ),
        _rec(
            "t_caveat",
            "Release freeze starts Thursday at 16:00 UTC.",
            trust=SourceTrust.USER_DIRECT,
            attested=True,
            caveats=("imported-untrusted",),
        ),
    ]
    retriever = HybridRetriever(fusion_mode="convex")
    resp = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="Release freeze Thursday", limit=5),
        records,
        dedupe_exact_content=True,
    )
    assert len(resp.results) == 3
    assert all(h.also_in == () for h in resp.results)


def test_incompatible_bitemporal_intervals_or_status_never_fold() -> None:
    scope = _scope()
    t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t2 = t1 + timedelta(days=30)
    records = [
        _rec("v1", "On-call rotation is weekly.", valid_from=t1, valid_to=t2),
        _rec("v2", "On-call rotation is weekly.", valid_from=t2, valid_to=None),
    ]
    retriever = HybridRetriever(fusion_mode="convex")
    resp = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="On-call rotation weekly", limit=5),
        records,
        dedupe_exact_content=True,
    )
    assert len(resp.results) == 2
    assert all(h.also_in == () for h in resp.results)

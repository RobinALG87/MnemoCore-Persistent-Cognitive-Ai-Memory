"""Async and explicit sync composition for the hybrid retrieval runtime."""

from __future__ import annotations

import heapq
import math
import sqlite3
import statistics
import unicodedata
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

from mnemocore._surface import list_all, split_corrections
from mnemocore.agent_memory import (
    AgentMemory,
    MemoryEventType,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    MemoryWrite,
    SyncAgentMemory,
    utc_now,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore, store_read
from mnemocore.agent_memory.sqlite_writes import _connection_scope
from mnemocore.agent_memory.tx import write_tx

from .associative import AssociativeHit, bitemporal_ppr
from .contracts import (
    SCORING_VERSION,
    ExactScopeError,
    HybridRecallResult,
    RetrievalObservability,
    RetrievalRequest,
)
from .eligibility import arrival_key, newest_first
from .fts_index import ScopedFTSIndex, is_nordic
from .graph_builder import ScopedGraphIndex
from .later import (
    DEFAULT_LATER_RELATED,
    LaterRelated,
    find_later_related,
    validate_later_limit,
)
from .multi_query import fuse_ranked_lists, normalize_reformulations
from .planner import (
    RetrievalPlan,
    _names_period,
    dates_rule_out_period,
    filter_records_by_temporal_plan,
    names_of_period,
    plan_retrieval,
)
from .plans import (
    MINIMUM_APPLY_CONFIDENCE,
    CognitivePlan,
    ProposedMemory,
    ValidatedPlan,
    validate_plan,
)
from .projection_store import ScopedProjectionStore
from .query_parser import ParsedTemporalQuery, _normalize_utc, _safe_add_timedelta
from .retrieval import (
    AbstentionConfig,
    AbstentionDecision,
    BinaryHDV,
    DecayConfig,
    FusionMode,
    HybridRetriever,
    coverage_evidence,
    evaluate_abstention,
    informative_query_coverage,
    lexical_similarity,
    record_decay_factor,
)
from .semantic import ScopedEmbeddingCache, SemanticEmbedder
from .snippets import _fold
from .vector_cache import ScopedHDVCache


@dataclass(frozen=True, slots=True)
class PlanApplyReceipt:
    """Content-free count-only receipt for one atomically applied plan."""

    proposal_count: int
    applied_count: int

    def __post_init__(self) -> None:
        if self.proposal_count < 1 or self.applied_count != self.proposal_count:
            raise ValueError("applied_count must equal a positive proposal_count")


@dataclass(frozen=True, slots=True)
class PlannedRetrievalResponse:
    """Full response returned by ``recall_with_plan`` including intent & PPR traces.

    With ``time_window_dropped`` nothing matched well enough in the period that
    ``plan`` holds, and the results come from a search of all dates. ``periods``
    has the period that limited each query behind the results, or None.
    """

    results: tuple[HybridRecallResult, ...]
    plan: RetrievalPlan
    abstained: bool
    abstention: AbstentionDecision
    fts_backend: str
    candidate_count: int
    ppr_hits: tuple[AssociativeHit, ...] = ()
    time_window_dropped: bool = False
    _reference_time: datetime | None = field(default=None, repr=False, compare=False)
    weak_match: bool = False
    periods: tuple[ParsedTemporalQuery | None, ...] = ()
    #: What the period left to search in; empty without one.
    _pool: Sequence[MemoryRecord] = field(default=(), repr=False, compare=False)


DEFAULT_CANDIDATE_BUDGET = 5_000
MAX_CANDIDATE_BUDGET = 10_000
DEFAULT_RUNTIME_PREFILTER_THRESHOLD = 1_500
_CANDIDATE_PAGE_SIZE = 1_000
_MAX_READ_ATTEMPTS = 5
# Records a scope-wide search may add per channel once the pool is truncated.
_OVERFLOW_CANDIDATES = 200
_OVERFLOW_CANDIDATES_TEMPORAL = 1_000
# Searches of the store's own index that are kept until the scope changes.
_MAX_STORED_MATCHES = 16
# Up to this many memories with recall keywords are looked up by id.
_MAX_KEYWORD_IDS = 500
_PPR_INHIBITION_DECAY = 0.85
_MAX_PERIOD_INDEXES = 4
_MAX_TEMPORAL_POOL_CACHE = 8
# Below this pool size a fresh in-memory FTS index builds in sub-millisecond
# time; at or above it, reusing the warm exact-scope FTS index when a period
# matches every active record avoids a costly full-corpus rebuild.
_WARM_FTS_REUSE_MIN_RECORDS = 64


def _validate_candidate_budget(candidate_budget: int) -> int:
    if (
        not isinstance(candidate_budget, int)
        or isinstance(candidate_budget, bool)
        or not 1 <= candidate_budget <= MAX_CANDIDATE_BUDGET
    ):
        raise ValueError(
            f"candidate_budget must be between 1 and {MAX_CANDIDATE_BUDGET}"
        )
    return candidate_budget


def _validate_ppr_weight(ppr_weight: float) -> float:
    if (
        isinstance(ppr_weight, bool)
        or not isinstance(ppr_weight, (int, float))
        or not math.isfinite(ppr_weight)
        or not 0.0 <= ppr_weight <= 1.0
    ):
        raise ValueError("ppr_weight must be a finite number between 0.0 and 1.0")
    return float(ppr_weight)


def _plan_writes(validated_plan: ValidatedPlan) -> tuple[MemoryWrite, ...]:
    plan = validated_plan.plan
    return tuple(
        MemoryWrite(
            content=proposal.content,
            kind=proposal.kind,
            confidence=proposal.confidence,
            metadata={
                "cognitive": {
                    "synthetic": True,
                    "plan_provenance": plan.provenance,
                    "proposal_provenance": proposal.provenance,
                    "source_memory_ids": proposal.source_memory_ids,
                }
            },
        )
        for proposal in plan.proposals
    )


def _freshly_validate(
    scope: MemoryScope, candidate: CognitivePlan | ValidatedPlan
) -> ValidatedPlan:
    if isinstance(candidate, ValidatedPlan):
        candidate = candidate.plan
    return validate_plan(
        scope,
        candidate,
        min_confidence=MINIMUM_APPLY_CONFIDENCE,
        revalidate=True,
    )


def _plan_source_ids(validated_plan: ValidatedPlan) -> tuple[str, ...]:
    """Return deterministic de-duplicated source IDs for an atomic precondition."""
    return tuple(
        dict.fromkeys(
            source_id
            for proposal in validated_plan.plan.proposals
            for source_id in proposal.source_memory_ids
        )
    )


def _persist_plan_derived_relations(
    path: Path,
    scope: MemoryScope,
    records: Sequence[MemoryRecord],
    proposals: Sequence[ProposedMemory],
) -> None:
    """Persist ``derived_from`` lineage relations for plan proposals with sources."""
    with _connection_scope(path) as connection:
        connection.row_factory = sqlite3.Row
        # `write_tx` commits on an idle connection and switches to a savepoint
        # when one is already open; a raw BEGIN IMMEDIATE would raise "cannot
        # start a transaction within a transaction" in that case.
        with write_tx(connection, "mnemocore_plan_lineage"):
            for record, proposal in zip(records, proposals, strict=True):
                if not proposal.source_memory_ids:
                    continue
                ev_row = connection.execute(
                    "SELECT id, created_at FROM memory_events "
                    "WHERE scope_key = ? AND memory_id = ? AND event_type = ? "
                    "ORDER BY created_at ASC, id ASC LIMIT 1",
                    (scope.scope_key, record.id, MemoryEventType.REMEMBERED.value),
                ).fetchone()
                if ev_row is None:
                    continue
                event_id = str(ev_row["id"])
                created_ts = str(ev_row["created_at"])
                for source_id in dict.fromkeys(proposal.source_memory_ids):
                    relation_id = f"{record.id}:derived_from:{source_id}"
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO memory_relations (
                            id, scope_key, source_id, target_id, relation_type,
                            valid_from, valid_to, confidence, event_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            relation_id,
                            scope.scope_key,
                            record.id,
                            source_id,
                            "derived_from",
                            None,
                            None,
                            record.confidence,
                            event_id,
                            created_ts,
                        ),
                    )


async def _record_plan_lineage_async(
    memory: AgentMemory,
    scope: MemoryScope,
    records: Sequence[MemoryRecord],
    proposals: Sequence[ProposedMemory],
) -> None:
    if not any(proposal.source_memory_ids for proposal in proposals):
        return
    store = getattr(memory, "_store", None)
    run_op = getattr(store, "_run", None)
    if callable(run_op) and getattr(store, "_path", None) is not None:
        await run_op(_persist_plan_derived_relations, scope, records, proposals)


def _require_client_scope(memory: AgentMemory, scope: MemoryScope) -> None:
    """Reject an explicit runtime scope that is not the client's bound scope."""
    bound_scope = memory._scope
    if bound_scope != scope:
        raise ExactScopeError("runtime scope does not match the AgentMemory scope")


def _normalize_hidden_ids(
    hidden_memory_ids: AbstractSet[str] | None,
) -> frozenset[str]:
    if hidden_memory_ids is None:
        return frozenset()
    if isinstance(hidden_memory_ids, (str, bytes)) or not isinstance(
        hidden_memory_ids, AbstractSet
    ):
        raise TypeError("hidden_memory_ids must be a set of memory IDs or None")
    normalized: set[str] = set()
    for memory_id in hidden_memory_ids:
        if not isinstance(memory_id, str) or not memory_id:
            raise ValueError("hidden_memory_ids must contain non-empty strings")
        normalized.add(memory_id)
    return frozenset(normalized)


def _validate_optional_kind(kind: MemoryKind | None) -> MemoryKind | None:
    if kind is not None and not isinstance(kind, MemoryKind):
        raise TypeError("kind must be a MemoryKind or None")
    return kind


def _has_temporal_filter(plan: RetrievalPlan) -> bool:
    t = plan.temporal
    return bool(
        t.matched_phrases
        or t.valid_at is not None
        or t.window_start is not None
        or t.window_end is not None
    )


def _period_bounds(period: ParsedTemporalQuery) -> tuple[datetime | None, ...]:
    """Return what tells two periods apart: "today" and its date are the same."""
    if period.window_start is None and period.window_end is None:
        return (period.valid_at,)
    return period.window_start, period.window_end


def _words_beside_period(plan: RetrievalPlan) -> str:
    """Return the query of *plan* without its period, "" if it names nothing else."""
    words = plan.temporal.cleaned_query
    # The parser composes accents: "ga\u030ar" is "går" in its words.
    asked = unicodedata.normalize("NFC", plan.original_query).strip()
    if plan.temporal.matched_phrases and words == asked:
        return ""  # The parser leaves a query as it is rather than empty.
    return words


def _shares_a_word(words: str, memory: MemoryRecord, index: ScopedFTSIndex) -> bool:
    """Return whether *memory* holds an informative word of *words*."""
    nordic = is_nordic(index.language)
    evidence = coverage_evidence(memory)
    if not nordic:  # Such an index finds José for "Jose".
        words, evidence = (_fold(text, nordic=False) for text in (words, evidence))
    matched, _, _ = informative_query_coverage(
        words, evidence, stopwords=index.stopwords, stem_nordic=nordic
    )
    return matched > 0


def _blend_ppr_with_lateral_inhibition(
    *,
    stage1_results: Sequence[HybridRecallResult],
    ppr_hits: Sequence[AssociativeHit],
    records_by_id: Mapping[str, MemoryRecord],
    query: str,
    vector_cache: ScopedHDVCache,
    ppr_weight: float,
    limit: int,
    decay: DecayConfig | None = None,
    reference_time: datetime | None = None,
) -> tuple[HybridRecallResult, ...]:
    """Blend stage-1 hybrid scores with PPR activation + lateral inhibition.

    Applies SYNAPSE-inspired lateral inhibition to non-seed multi-hop nodes
    originating from the same seed branch so one dense hub does not crowd out
    complementary evidence chains. A record found only through the graph gets the
    *decay* that the stage-1 scores already carry.
    """
    if not ppr_hits or ppr_weight <= 0.0:
        return tuple(stage1_results[:limit])

    max_ppr = max((hit.ppr_score for hit in ppr_hits), default=0.0)
    if max_ppr <= 0.0:
        return tuple(stage1_results[:limit])

    stage1_by_id = {result.memory.id: result for result in stage1_results}
    query_hdv = BinaryHDV.encode(query)
    seed_branch_counts: dict[str, int] = defaultdict(int)
    ppr_norm_by_id: dict[str, float] = {}

    for hit in ppr_hits:
        if hit.memory_id not in records_by_id:
            continue
        norm = hit.ppr_score / max_ppr
        if hit.hop_distance >= 1 and hit.evidence_path:
            branch_root = hit.evidence_path[0]
            prior_siblings = seed_branch_counts[branch_root]
            if prior_siblings > 0:
                norm *= _PPR_INHIBITION_DECAY**prior_siblings
            seed_branch_counts[branch_root] = prior_siblings + 1
        ppr_norm_by_id[hit.memory_id] = norm

    merged: dict[str, HybridRecallResult] = {}
    for mid, base in stage1_by_id.items():
        ppr_val = ppr_norm_by_id.get(mid, 0.0)
        blended = (1.0 - ppr_weight) * base.score + ppr_weight * ppr_val
        merged[mid] = HybridRecallResult(
            memory=base.memory,
            lexical_score=base.lexical_score,
            hdv_score=base.hdv_score,
            score=max(0.0, min(1.0, blended)),
        )

    for mid, ppr_val in ppr_norm_by_id.items():
        if mid in merged:
            continue
        memory = records_by_id[mid]
        lex = lexical_similarity(query, memory.content)
        rec_hdv = vector_cache.get_or_encode(memory, encode=BinaryHDV.encode)
        hdv = BinaryHDV.similarity_from_vectors(query_hdv, rec_hdv)
        base_score = 0.5 * lex + 0.5 * hdv
        if decay is not None:
            base_score *= record_decay_factor(
                memory, decay, reference_time or utc_now()
            )
        blended = (1.0 - ppr_weight) * base_score + ppr_weight * ppr_val
        merged[mid] = HybridRecallResult(
            memory=memory,
            lexical_score=lex,
            hdv_score=hdv,
            score=max(0.0, min(1.0, blended)),
        )

    ranked = sorted(
        merged.values(),
        key=lambda result: (
            -result.score,
            -result.lexical_score,
            -result.hdv_score,
            newest_first(result.memory),
        ),
    )
    return tuple(ranked[:limit])


@dataclass(slots=True)
class _StoredMatches:
    """What the store's own index has returned since the scope last changed."""

    records: OrderedDict[tuple[Any, ...], Sequence[MemoryRecord]] = field(
        default_factory=OrderedDict
    )
    keyword_ids: dict[MemoryStatus, Sequence[str]] = field(default_factory=dict)

    def clear(self) -> None:
        self.records.clear()
        self.keyword_ids.clear()


class _PeriodIndex:
    """Bounded LRU of period-filtered FTS indexes for one runtime scope.

    A search inside a period cannot use the warm index when the period filters
    out records or includes historical (superseded) rows, and building a fresh
    FTS5 index on every query dominates dated-search latency. Entries are keyed
    by scope/watermark/bounds (or exact record revisions when called directly)
    and closed immediately whenever the runtime snapshot advances or closes.
    """

    def __init__(
        self,
        scope: MemoryScope,
        *,
        language: str,
        max_entries: int = _MAX_PERIOD_INDEXES,
    ) -> None:
        self._scope = scope
        self._language = language
        self._max_entries = max(1, max_entries)
        self._cache: OrderedDict[tuple[Any, ...], ScopedFTSIndex] = OrderedDict()
        self._pending_key: tuple[Any, ...] | None = None

    def over(self, records: Sequence[MemoryRecord]) -> ScopedFTSIndex:
        """Return an index of exactly *records*."""
        hint_key, self._pending_key = self._pending_key, None
        key: tuple[Any, ...] = (
            hint_key
            if hint_key is not None
            else tuple((record.id, record.updated_at) for record in records)
        )
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        index = ScopedFTSIndex(self._scope, language=self._language, contentless=True)
        try:
            index.rebuild(records, historical=True)
        except BaseException:
            index.close()
            raise
        self._cache[key] = index
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_entries:
            _, evicted = self._cache.popitem(last=False)
            evicted.close()
        return index

    def close(self) -> None:
        self._pending_key = None
        while self._cache:
            _, index = self._cache.popitem(last=False)
            index.close()


def _execute_planned_retrieval(
    *,
    scope: MemoryScope,
    plan: RetrievalPlan,
    limit: int,
    hidden_set: frozenset[str],
    kind_filter: MemoryKind | None,
    candidate_budget: int,
    active_records: tuple[MemoryRecord, ...],
    graph_active_records: tuple[MemoryRecord, ...],
    superseded_records: tuple[MemoryRecord, ...],
    overflow_records: tuple[MemoryRecord, ...],
    still_valid_records: tuple[MemoryRecord, ...],
    fts_index: ScopedFTSIndex,
    period_index: _PeriodIndex | None,
    temporal_pool_cache: (
        OrderedDict[tuple[Any, ...], tuple[MemoryRecord, ...]] | None
    ) = None,
    cache_epoch: int = 0,
    cached_records_by_id: Mapping[str, MemoryRecord] | None = None,
    cached_recent_fallback: Sequence[MemoryRecord] | None = None,
    vector_cache: ScopedHDVCache,
    embedding_cache: ScopedEmbeddingCache | None,
    retriever: HybridRetriever,
    decay: DecayConfig | None,
    enable_planning: bool,
    dropped_period: ParsedTemporalQuery | None,
    enable_ppr: bool,
    ppr_weight: float,
    graph_index: ScopedGraphIndex,
    watermark: tuple[int, int, str] | None,
    reference_time: datetime | None,
    utility_scores: Mapping[str, float] | None,
    utility_weight: float,
    abstention_override: AbstentionConfig | None,
) -> PlannedRetrievalResponse:
    if dropped_period is not None:
        now = reference_time or utc_now()
        hidden_set |= {
            record.id
            for record in (*active_records, *overflow_records, *still_valid_records)
            if dates_rule_out_period(record, dropped_period, now=now)
        }

    temporal_active = enable_planning and _has_temporal_filter(plan)
    pool_cache_key: tuple[Any, ...] | None = None
    visible_records: list[MemoryRecord] | tuple[MemoryRecord, ...]
    if temporal_active:
        if (
            temporal_pool_cache is not None
            and watermark is not None
            and not overflow_records
            and dropped_period is None
            and active_records is graph_active_records
        ):
            pool_cache_key = (
                scope.scope_key,
                watermark,
                cache_epoch,
                _period_bounds(plan.temporal),
                kind_filter,
                hidden_set,
            )
            cached_visible = temporal_pool_cache.get(pool_cache_key)
        else:
            cached_visible = None

        if cached_visible is not None:
            if temporal_pool_cache is not None and pool_cache_key is not None:
                temporal_pool_cache.move_to_end(pool_cache_key)
            visible_records = cached_visible
        else:
            if not superseded_records and not overflow_records:
                pool: Sequence[MemoryRecord] = filter_records_by_temporal_plan(
                    active_records, plan.temporal, deduplicated=True
                )
            else:
                combined: dict[str, MemoryRecord] = {r.id: r for r in active_records}
                for rec in (*superseded_records, *overflow_records):
                    combined.setdefault(rec.id, rec)
                pool = filter_records_by_temporal_plan(
                    tuple(combined.values()), plan.temporal, deduplicated=True
                )
            if not hidden_set and kind_filter is None:
                visible_records = tuple(pool)
            else:
                visible_records = tuple(
                    record
                    for record in pool
                    if (not hidden_set or record.id not in hidden_set)
                    and (kind_filter is None or record.kind == kind_filter)
                )
            if temporal_pool_cache is not None and pool_cache_key is not None:
                temporal_pool_cache[pool_cache_key] = visible_records
                temporal_pool_cache.move_to_end(pool_cache_key)
                while len(temporal_pool_cache) > _MAX_TEMPORAL_POOL_CACHE:
                    temporal_pool_cache.popitem(last=False)
        can_reuse_fts = False
    else:
        pool = (*active_records, *overflow_records, *still_valid_records)
        # A pool read again for one kind holds records that are not in the warm index.
        can_reuse_fts = kind_filter is None or active_records is graph_active_records
        if not hidden_set and kind_filter is None:
            visible_records = pool
        else:
            visible_records = [
                record
                for record in pool
                if (not hidden_set or record.id not in hidden_set)
                and (kind_filter is None or record.kind == kind_filter)
            ]

    # Candidate count reflects the full visible scope-budgeted pool before
    # query-specific pruning; overflow records are reported separately.
    if not overflow_records:
        candidate_count = len(visible_records)
    else:
        overflow_ids = {record.id for record in overflow_records}
        candidate_count = sum(1 for r in visible_records if r.id not in overflow_ids)
    effective_query = plan.effective_query if enable_planning else plan.original_query
    stage1_limit = max(limit * 3, 20) if (enable_ppr and plan.use_ppr) else limit
    request = RetrievalRequest(scope=scope, query=effective_query, limit=stage1_limit)

    effective_abstention = (
        retriever._abstention if abstention_override is None else abstention_override
    )
    defer_abstention = bool(
        effective_abstention.enabled
        and enable_planning
        and enable_ppr
        and plan.use_ppr
        and ppr_weight > 0.0
        and len(visible_records) >= 2
    )
    stage1_abstention = (
        AbstentionConfig(enabled=False) if defer_abstention else abstention_override
    )

    active_retriever = (
        retriever
        if stage1_abstention is None
        else HybridRetriever(
            fusion_mode=retriever._fusion_mode,
            fts_weight=retriever._fts_weight,
            lexical_weight=retriever._lexical_weight,
            hdv_weight=retriever._hdv_weight,
            rrf_k=retriever._rrf_k,
            hdv_min_similarity=retriever._hdv_min_similarity,
            use_fts5=retriever._use_fts5,
            abstention=stage1_abstention,
            prefilter_threshold=retriever._prefilter_threshold,
            prefilter_max_candidates=retriever._prefilter_max_candidates,
            prefilter_recent_fallback=retriever._prefilter_recent_fallback,
            embedder=retriever._embedder,
            semantic_weight=retriever._semantic_weight,
            semantic_screen_k=retriever._semantic_screen_k,
            language=retriever._language,
        )
    )

    active_decay = decay if (decay is not None and plan.use_decay) else None
    strategy_boosts = (
        plan.strategy_boosts
        if (enable_planning and active_retriever._fusion_mode == "rrf")
        else None
    )

    query_index = fts_index if can_reuse_fts else None
    prevalidated_by_id: Mapping[str, MemoryRecord] | None = None
    prevalidated_recent: Sequence[MemoryRecord] | None = None
    if (
        can_reuse_fts
        and cached_records_by_id is not None
        and not overflow_records
        and not still_valid_records
        and not hidden_set
        and kind_filter is None
        and active_records is graph_active_records
    ):
        prevalidated_by_id = cached_records_by_id
        prevalidated_recent = cached_recent_fallback
    if temporal_active:
        exact_active_match = (
            not superseded_records
            and not overflow_records
            and not hidden_set
            and kind_filter is None
            and active_records is graph_active_records
            and len(visible_records) == len(active_records)
            and len(active_records) >= _WARM_FTS_REUSE_MIN_RECORDS
        )
        if exact_active_match:
            query_index = fts_index
            if cached_records_by_id is not None:
                prevalidated_by_id = cached_records_by_id
        elif period_index is not None:
            if (
                watermark is not None
                and not overflow_records
                and dropped_period is None
                and active_records is graph_active_records
            ):
                period_index._pending_key = (
                    scope.scope_key,
                    watermark,
                    True,
                    _period_bounds(plan.temporal),
                    kind_filter,
                    hidden_set,
                )
            else:
                period_index._pending_key = None
            try:
                query_index = period_index.over(visible_records)
            finally:
                period_index._pending_key = None
    extra_records = (*overflow_records, *still_valid_records)
    with (
        fts_index.overlay(extra_records)
        if (can_reuse_fts and extra_records)
        else nullcontext()
    ):
        response = active_retriever.retrieve_with_abstention(
            request,
            visible_records,
            fts_index=query_index,
            vector_cache=vector_cache,
            utility_scores=utility_scores,
            hidden_memory_ids=hidden_set if hidden_set else None,
            utility_weight=utility_weight,
            decay=active_decay,
            reference_time=reference_time,
            strategy_boosts=strategy_boosts,
            embedding_cache=embedding_cache,
            historical=temporal_active or bool(still_valid_records),
            allow_prefilter=can_reuse_fts,
            _prevalidated_records_by_id=prevalidated_by_id,
            _prevalidated_recent_fallback=prevalidated_recent,
        )

    ppr_hits: tuple[AssociativeHit, ...] = ()
    final_results = response.results

    if (
        not response.abstained
        and enable_planning
        and enable_ppr
        and plan.use_ppr
        and ppr_weight > 0.0
        and len(visible_records) >= 2
        and response.results
    ):
        edges = graph_index.sync_records(
            graph_active_records,
            hdv_cache=vector_cache,
            watermark=watermark,
        )
        if temporal_active and superseded_records:
            # Historical overlay: the persistent graph stays active-only, and the
            # edges are reused until the scope changes. Edges to records outside
            # this query's window are ignored by the traversal below.
            overlay_edges = graph_index.historical_edges(
                (*graph_active_records, *superseded_records),
                hdv_cache=vector_cache,
                watermark=watermark,
            )
            if overlay_edges:
                edge_map = {
                    (e.source_id, e.target_id, e.relation_type): e for e in edges
                }
                for e in overlay_edges:
                    edge_map.setdefault((e.source_id, e.target_id, e.relation_type), e)
                edges = tuple(edge_map.values())

        if edges:
            seed_scores = {
                hit.memory.id: max(hit.score, 1e-6)
                for hit in response.results[: max(5, limit)]
            }
            ppr_list = bitemporal_ppr(
                seed_scores,
                visible_records,
                edges,
                scope=scope,
                valid_at=plan.temporal.valid_at,
                limit=max(limit * 3, 20),
            )
            ppr_hits = tuple(ppr_list)
            if ppr_hits:
                records_by_id = {record.id: record for record in visible_records}
                final_results = _blend_ppr_with_lateral_inhibition(
                    stage1_results=response.results,
                    ppr_hits=ppr_hits,
                    records_by_id=records_by_id,
                    query=effective_query,
                    vector_cache=vector_cache,
                    ppr_weight=ppr_weight,
                    limit=limit,
                    decay=active_decay,
                    reference_time=reference_time,
                )

    final_results = tuple(final_results[:limit])
    final_abstained = response.abstained
    final_abstention = response.abstention

    if defer_abstention:
        if not final_results:
            final_abstention = AbstentionDecision(
                abstained=True,
                reason="no_candidates",
                top_score=0.0,
                margin=0.0,
            )
            final_abstained = True
        else:
            top = final_results[0]
            second_score = final_results[1].score if len(final_results) > 1 else 0.0
            margin = round(max(0.0, top.score - second_score), 6)
            if top.lexical_score > 0.0:
                if top.score < effective_abstention.min_top_score:
                    final_abstention = AbstentionDecision(
                        abstained=True,
                        reason="below_score_floor",
                        top_score=top.score,
                        margin=margin,
                    )
                    final_abstained = True
                else:
                    combined_evidence = (
                        " ".join(coverage_evidence(r.memory) for r in final_results)
                        if bool(ppr_hits)
                        else coverage_evidence(top.memory)
                    )
                    matched, total, coverage = informative_query_coverage(
                        effective_query,
                        combined_evidence,
                        stopwords=fts_index.stopwords,
                        stem_nordic=is_nordic(fts_index.language),
                    )
                    if (
                        total >= 2
                        and effective_abstention.require_multi_term_match
                        and matched < 2
                    ) or (
                        total >= 1
                        and coverage < effective_abstention.min_query_term_coverage
                    ):
                        final_abstention = AbstentionDecision(
                            abstained=True,
                            reason="insufficient_query_coverage",
                            top_score=top.score,
                            margin=margin,
                        )
                        final_abstained = True
                    else:
                        final_abstention = AbstentionDecision(
                            abstained=False,
                            reason="confident",
                            top_score=top.score,
                            margin=margin,
                        )
                        final_abstained = False
            else:
                # Non-lexical (semantic/HDV-only) multi-hop query: rely on stage-1
                # raw semantic/HDV confidence gate.
                sem_check = evaluate_abstention(
                    response.results,
                    effective_abstention,
                    has_lexical_evidence=False,
                    query=effective_query,
                )
                # Note: if semantic embedder backed stage-1, check if stage-1
                # would have passed with semantic_scores by inspecting score floor.
                if (
                    retriever._embedder is not None
                    and retriever._semantic_weight > 0.0
                    and response.results
                    and response.results[0].score
                    >= effective_abstention.min_hdv_only_score
                    * retriever._semantic_weight
                ):
                    if (
                        len(response.results)
                        >= effective_abstention.min_flat_candidates
                    ):
                        med_score = statistics.median(r.score for r in response.results)
                        spread = response.results[0].score - med_score
                        if spread < effective_abstention.min_spread:
                            final_abstention = AbstentionDecision(
                                abstained=True,
                                reason="flat_score_distribution",
                                top_score=top.score,
                                margin=round(max(0.0, spread), 6),
                            )
                            final_abstained = True
                        else:
                            final_abstention = AbstentionDecision(
                                abstained=False,
                                reason="confident",
                                top_score=top.score,
                                margin=margin,
                            )
                            final_abstained = False
                    else:
                        final_abstention = AbstentionDecision(
                            abstained=False,
                            reason="confident",
                            top_score=top.score,
                            margin=margin,
                        )
                        final_abstained = False
                else:
                    final_abstention = sem_check
                    final_abstained = sem_check.abstained
        if final_abstained:
            final_results = ()

    # Evaluate each wording before rank fusion. An RRF score is not a
    # similarity, and a reformulation can be stronger than the original.
    weak_match = bool(
        final_results
        and not effective_abstention.enabled
        and not active_retriever._semantic_weight
        and evaluate_abstention(
            final_results,
            replace(effective_abstention, enabled=True),
            has_lexical_evidence=final_results[0].lexical_score > 0,
            query=effective_query,
            stopwords=fts_index.stopwords,
            stem_nordic=is_nordic(fts_index.language),
        ).abstained
    )
    return PlannedRetrievalResponse(
        results=final_results,
        weak_match=weak_match,
        plan=plan,
        abstained=final_abstained,
        abstention=final_abstention,
        fts_backend=response.fts_backend,
        candidate_count=candidate_count,
        ppr_hits=ppr_hits,
        _reference_time=reference_time,
        periods=(plan.temporal if temporal_active else None,),
        _pool=visible_records if temporal_active else (),
    )


class HybridMemoryRuntime:
    """An async exact-scope retrieval runtime backed solely by AgentMemory."""

    def __init__(
        self,
        memory: AgentMemory,
        *,
        scope: MemoryScope,
        candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
        fusion_mode: FusionMode = "convex",
        abstention: AbstentionConfig | None = None,
        decay: DecayConfig | None = None,
        enable_planning: bool = True,
        enable_ppr: bool = False,
        ppr_weight: float = 0.25,
        prefilter_threshold: int = DEFAULT_RUNTIME_PREFILTER_THRESHOLD,
        embedder: SemanticEmbedder | None = None,
        semantic_weight: float = 0.0,
        language: str = "default",
        projection_store: ScopedProjectionStore | None = None,
        persist_projections: bool = False,
        owns_projection_store: bool = False,
        time_zone: tzinfo | None = None,
    ) -> None:
        if not isinstance(memory, AgentMemory):
            raise TypeError("memory must be an AgentMemory")
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if not isinstance(owns_projection_store, bool):
            raise TypeError("owns_projection_store must be a bool")
        if time_zone is not None and not isinstance(time_zone, tzinfo):
            raise TypeError("time_zone must be a tzinfo or None")
        _require_client_scope(memory, scope)
        if projection_store is not None:
            if not isinstance(projection_store, ScopedProjectionStore):
                raise TypeError("projection_store must be a ScopedProjectionStore")
            if projection_store.scope != scope:
                raise ExactScopeError(
                    "projection_store scope does not match the runtime scope"
                )
        owned_projection_store: ScopedProjectionStore | None = None
        active_projection_store = projection_store
        if active_projection_store is None and persist_projections:
            store_path = getattr(memory._store, "_path", None)
            if isinstance(store_path, Path) and str(store_path) != ":memory:":
                owned_projection_store = ScopedProjectionStore.for_main_db(
                    store_path, scope=scope
                )
                active_projection_store = owned_projection_store

        try:
            self._memory = memory
            self._scope = scope
            self._time_zone = time_zone or timezone.utc
            self._candidate_budget = _validate_candidate_budget(candidate_budget)
            self._enable_planning = bool(enable_planning)
            self._enable_ppr = bool(enable_ppr)
            self._ppr_weight = _validate_ppr_weight(ppr_weight)
            self._decay = decay
            self._projection_store = active_projection_store
            self._owns_projection_store = owned_projection_store is not None or (
                active_projection_store is not None and owns_projection_store
            )
            self._vector_cache = ScopedHDVCache(scope)
            self._embedding_cache = (
                ScopedEmbeddingCache(scope, projection_store=active_projection_store)
                if embedder is not None
                else None
            )
            self._fts_index = ScopedFTSIndex(scope, language=language)
            self._period_index = _PeriodIndex(scope, language=language)
            self._temporal_pool_cache: OrderedDict[
                tuple[Any, ...], tuple[MemoryRecord, ...]
            ] = OrderedDict()
            self._stored_matches = _StoredMatches()
            self._graph_index = ScopedGraphIndex(
                scope, projection_store=active_projection_store
            )
            self._retriever = HybridRetriever(
                fusion_mode=fusion_mode,
                abstention=(
                    AbstentionConfig(enabled=False)
                    if abstention is None
                    else abstention
                ),
                prefilter_threshold=prefilter_threshold,
                embedder=embedder,
                semantic_weight=semantic_weight,
                language=language,
            )
            self._cached_watermark: tuple[int, int, str] | None = None
            self._cache_epoch: int = 0
            self._cached_active_records: tuple[MemoryRecord, ...] = ()
            self._cached_records_by_id: dict[str, MemoryRecord] = {}
            self._cached_recent_fallback: tuple[MemoryRecord, ...] = ()
            self._row_marks: dict[str, int] = {}
            self._cached_superseded_records: tuple[MemoryRecord, ...] = ()
            self._superseded_loaded: bool = False
            self._replaced_later: (
                tuple[
                    tuple[int, int, str],
                    datetime,
                    tuple[tuple[MemoryRecord, tuple[str, ...]], ...],
                ]
                | None
            ) = None
            self._pool_truncated: bool = False
            self._last_retrieval_observability = RetrievalObservability(
                candidate_count=0
            )
        except BaseException:
            if owned_projection_store is not None:
                owned_projection_store.close()
            raise

    @classmethod
    async def open(
        cls,
        path: str | Path,
        *,
        scope: MemoryScope,
        candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
        fusion_mode: FusionMode = "convex",
        abstention: AbstentionConfig | None = None,
        decay: DecayConfig | None = None,
        enable_planning: bool = True,
        enable_ppr: bool = False,
        ppr_weight: float = 0.25,
        prefilter_threshold: int = DEFAULT_RUNTIME_PREFILTER_THRESHOLD,
        embedder: SemanticEmbedder | None = None,
        semantic_weight: float = 0.0,
        language: str = "default",
        projection_store: ScopedProjectionStore | None = None,
        persist_projections: bool = False,
        owns_projection_store: bool = False,
        time_zone: tzinfo | None = None,
    ) -> "HybridMemoryRuntime":
        """Open a runtime around a single scope-bound AgentMemory client."""
        memory = await AgentMemory.open(path, scope=scope)
        try:
            return cls(
                memory,
                scope=scope,
                candidate_budget=candidate_budget,
                fusion_mode=fusion_mode,
                abstention=abstention,
                decay=decay,
                enable_planning=enable_planning,
                enable_ppr=enable_ppr,
                ppr_weight=ppr_weight,
                prefilter_threshold=prefilter_threshold,
                embedder=embedder,
                semantic_weight=semantic_weight,
                language=language,
                projection_store=projection_store,
                persist_projections=persist_projections,
                owns_projection_store=owns_projection_store,
                time_zone=time_zone,
            )
        except BaseException:
            await memory.close()
            raise

    @property
    def last_retrieval_observability(self) -> RetrievalObservability:
        """Return content-free metadata for the most recent recall."""
        return self._last_retrieval_observability

    @property
    def vector_cache(self) -> ScopedHDVCache:
        """Return this runtime's ephemeral exact-scope BinaryHDV vector cache."""
        return self._vector_cache

    @property
    def fts_index(self) -> ScopedFTSIndex:
        """Return this runtime's ephemeral exact-scope FTS5/BM25 projection."""
        return self._fts_index

    @property
    def graph_index(self) -> ScopedGraphIndex:
        """Return this runtime's incremental exact-scope associative graph index."""
        return self._graph_index

    @property
    def projection_store(self) -> ScopedProjectionStore | None:
        """Return this runtime's optional sidecar projection store."""
        return self._projection_store

    @property
    def time_zone(self) -> tzinfo:
        """Return the zone in which the days of a question begin and end."""
        return self._time_zone

    def _invalidate_projections(self) -> None:
        self._cached_watermark = None
        self._superseded_loaded = False
        self._replaced_later = None
        self._period_index.close()
        self._temporal_pool_cache.clear()
        self._stored_matches.clear()
        self._cache_epoch += 1

    async def _corrections_to_come(
        self, moment: datetime
    ) -> tuple[tuple[MemoryRecord, ...], frozenset[str]]:
        """Read :func:`~mnemocore._surface.split_corrections` of this scope."""
        read = store_read(self._memory._store, "replaced_after")
        if read is None:
            return (), frozenset()
        watermark, epoch, cached = (
            self._cached_watermark,
            self._cache_epoch,
            self._replaced_later,
        )
        if cached is None or cached[0] != watermark or moment < cached[1]:
            rows = tuple(await read(self._scope, moment))
            if (
                watermark is not None
                and self._cached_watermark == watermark
                and self._cache_epoch == epoch
            ):
                self._replaced_later = (watermark, moment, rows)
        else:
            rows = cached[2]
        return split_corrections(rows, moment)

    async def _page_records(
        self,
        *,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryRecord, ...]:
        return tuple(
            await list_all(
                self._memory,
                status=status,
                kind=kind,
                max_records=self._candidate_budget,
                page_size=_CANDIDATE_PAGE_SIZE,
            )
        )

    async def _read_active_snapshot(
        self,
    ) -> tuple[
        tuple[MemoryRecord, ...],
        list[tuple[str, int, MemoryRecord | None]] | None,
        bool,
        tuple[MemoryRecord, ...],
        dict[str, int],
    ]:
        """Read the current active records without mutating shared cache state."""
        read_changes = store_read(self._memory._store, "active_changes")
        if read_changes is None:
            records = await self._page_records(status=MemoryStatus.ACTIVE)
            return records, None, False, self._cached_active_records, {}

        pool = self._cached_active_records
        cached = {record.id: record for record in pool}
        known = {key: mark for key, mark in self._row_marks.items() if key in cached}
        rows = list(
            await read_changes(self._scope, known, limit=self._candidate_budget)
        )
        records = tuple(record or cached[key] for key, _, record in rows)
        return records, rows, True, pool, known

    def _commit_active_snapshot(
        self,
        records: tuple[MemoryRecord, ...],
        *,
        rows: list[tuple[str, int, MemoryRecord | None]] | None,
        used_delta: bool,
        pool: tuple[MemoryRecord, ...],
        known: dict[str, int],
        watermark: tuple[int, int, str] | None,
    ) -> None:
        """Synchronously commit an active snapshot and update all projections.

        Runs with zero awaits so ``_cached_active_records``, ``_fts_index``,
        ``_vector_cache``, ``_embedding_cache``, ``_graph_index``, and
        ``_cached_watermark`` always advance atomically under ``_cache_epoch``.
        """
        try:
            if not used_delta or rows is None:
                self._fts_index.rebuild(records)
                new_marks: dict[str, int] = {}
            else:
                cached_ids = {record.id for record in pool}
                changed = [record for _, _, record in rows if record is not None]
                removed = cached_ids - {key for key, _, _ in rows}
                replaced = self._cached_active_records is not pool
                if (
                    replaced
                    or not known
                    or len(changed) + len(removed) > len(records) // 4
                ):
                    self._fts_index.rebuild(records)
                else:
                    for memory_id in removed:
                        self._fts_index.delete(memory_id)
                    for record in changed:
                        self._fts_index.upsert(record)
                new_marks = {key: mark for key, mark, _ in rows}

            self._cached_active_records = records
            self._cached_records_by_id = {rec.id: rec for rec in records}
            recent_k = self._retriever._prefilter_recent_fallback
            self._cached_recent_fallback = (
                tuple(
                    heapq.nlargest(
                        recent_k,
                        records,
                        key=lambda rec: (rec.updated_at, arrival_key(rec)),
                    )
                )
                if recent_k > 0 and records
                else ()
            )
            self._row_marks = new_marks
            self._cached_superseded_records = ()
            self._superseded_loaded = False
            self._replaced_later = None
            self._period_index.close()
            self._temporal_pool_cache.clear()
            self._stored_matches.clear()
            self._vector_cache.sync_with(records)
            if self._embedding_cache is not None:
                self._embedding_cache.sync_with(records)
            self._graph_index.prune_missing({rec.id for rec in records})
            self._pool_truncated = (
                len(records) >= self._candidate_budget
                if watermark is None
                else watermark[1] > len(records)
            )
            self._cached_watermark = watermark
            self._cache_epoch += 1
        except BaseException:
            # A partial projection failure leaves the FTS index potentially
            # dirty; clear row marks and watermark so the next refresh rebuilds.
            self._row_marks = {}
            self._cached_watermark = None
            self._superseded_loaded = False
            self._replaced_later = None
            self._period_index.close()
            self._temporal_pool_cache.clear()
            self._stored_matches.clear()
            self._cache_epoch += 1
            raise

    async def _refresh_cache_if_needed(self) -> None:
        watermark_fn = getattr(self._memory._store, "scope_watermark", None)
        for _attempt in range(_MAX_READ_ATTEMPTS):
            wm_before: tuple[int, int, str] | None = (
                await watermark_fn(self._scope) if callable(watermark_fn) else None
            )
            if wm_before is not None and self._cached_watermark == wm_before:
                return

            # Capture epoch right before awaiting store I/O for lock-free CAS.
            start_epoch = self._cache_epoch
            records, rows, used_delta, pool, known = await self._read_active_snapshot()
            wm_after: tuple[int, int, str] | None = (
                await watermark_fn(self._scope) if callable(watermark_fn) else None
            )

            # CAS check: if another refresh committed while we awaited I/O, do
            # not overwrite newer state with our potentially stale snapshot.
            if self._cache_epoch != start_epoch:
                if wm_after is None or self._cached_watermark == wm_after:
                    return
                continue

            stable_wm = wm_before if wm_before == wm_after else None
            self._commit_active_snapshot(
                records,
                rows=rows,
                used_delta=used_delta,
                pool=pool,
                known=known,
                watermark=stable_wm,
            )
            if wm_before == wm_after:
                return

    async def _overflow_records(
        self,
        query: str,
        *,
        limit: int,
        kind: MemoryKind | None,
        pools: Mapping[MemoryStatus, Sequence[MemoryRecord]],
        temporal: bool,
    ) -> tuple[MemoryRecord, ...]:
        """Find matching records that the truncated *pools* left out.

        The warm pool holds the newest ``candidate_budget`` records. Older ones
        are looked up through the store's own full-text index, so a memory never
        becomes unfindable because newer ones were written.
        """
        search = store_read(self._memory._store, "lexical_candidates")
        # The store's own index holds unstemmed words, so other forms of a word
        # are looked up by the beginning they share.
        terms, beginnings = self._fts_index.lookup_words(query)
        if search is None or not terms:
            return ()
        terms += self._fts_index.lookup_phrases(query)
        per_channel = max(
            limit * 4,
            _OVERFLOW_CANDIDATES_TEMPORAL if temporal else _OVERFLOW_CANDIDATES,
        )
        found: dict[str, MemoryRecord] = {}
        for status, pool in pools.items():
            known = {record.id for record in pool}
            for record in await self._search_store(
                search, terms, beginnings, status, kind, per_channel
            ):
                if record.id not in known:
                    found.setdefault(record.id, record)
        return tuple(found.values())

    async def _search_store(
        self,
        search: Callable[..., Any],
        terms: tuple[str, ...],
        beginnings: tuple[str, ...],
        status: MemoryStatus,
        kind: MemoryKind | None,
        limit: int,
    ) -> Sequence[MemoryRecord]:
        """Search the store's own index once for each question and stored state.

        What was read is kept only while the watermark and epoch it was read
        under still hold, so a forgotten or erased text is never reused.
        """
        kept = self._stored_matches
        key = (terms, beginnings, status, kind, limit)
        if key in kept.records:
            return kept.records[key]
        watermark, epoch = self._cached_watermark, self._cache_epoch

        def unchanged() -> bool:
            return (
                watermark is not None
                and self._cached_watermark == watermark
                and self._cache_epoch == epoch
            )

        options: dict[str, Any] = {}
        read_ids = store_read(self._memory._store, "recall_keyword_ids")
        if (
            read_ids is not None
            and getattr(search, "__func__", None)
            is SQLiteMemoryStore.lexical_candidates
        ):
            ids = kept.keyword_ids.get(status)
            if ids is None:
                ids = await read_ids(self._scope, status, limit=_MAX_KEYWORD_IDS + 1)
                if unchanged():
                    kept.keyword_ids[status] = ids
            # With more of them, reading every record is the faster way.
            if len(ids) <= _MAX_KEYWORD_IDS:
                options["keyword_ids"] = ids
        found = await search(
            self._scope,
            terms,
            status=status,
            kind=kind,
            limit=limit,
            prefixes=beginnings,
            **options,
        )
        if unchanged():
            kept.records[key] = found
            while len(kept.records) > _MAX_STORED_MATCHES:
                kept.records.popitem(last=False)
        return found

    async def active_records_snapshot(self) -> tuple[MemoryRecord, ...]:
        """Return the cached exact-scope active records (refreshing if stale)."""
        await self._refresh_cache_if_needed()
        return self._cached_active_records

    async def recall_with_plan(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 10,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
        reference_time: datetime | None = None,
        utility_scores: Mapping[str, float] | None = None,
        utility_weight: float = 0.0,
        abstention: AbstentionConfig | None = None,
        drop_empty_time_window: bool = False,
    ) -> PlannedRetrievalResponse:
        """Retrieve scoped records with intent-aware planning, FTS5/HDV, and PPR.

        A period in *query* ("last week", "in March 2026") limits the search to it.
        With *drop_empty_time_window* a search that finds nothing there is repeated
        for all dates, and ``time_window_dropped`` says so; pass that on to whoever
        reads the results. The repeated search leaves out the words of the period and
        the records whose own dates say that they did not hold in it. If that finds
        nothing either, the memories that name the day or month are listed, newest
        first, as a ``weak_match`` if the query has other words.
        """
        reference_time = reference_time or utc_now()
        response = await self._recall_planned(
            scope,
            query,
            limit=limit,
            hidden_memory_ids=hidden_memory_ids,
            kind=kind,
            reference_time=reference_time,
            utility_scores=utility_scores,
            utility_weight=utility_weight,
            abstention=abstention,
        )
        if not drop_empty_time_window or response.results:
            return response
        observed = self._last_retrieval_observability
        for repeat in (self._recall_all_dates, self._recall_named):
            found = await repeat(
                scope,
                response.plan,
                limit=limit,
                hidden_memory_ids=hidden_memory_ids,
                kind=kind,
                reference_time=reference_time,
                utility_scores=utility_scores,
                utility_weight=utility_weight,
                abstention=abstention,
            )
            if found is not None:
                return found
        self._last_retrieval_observability = observed
        return response

    async def _recall_all_dates(
        self, scope: MemoryScope, plan: RetrievalPlan, **options: Any
    ) -> PlannedRetrievalResponse | None:
        """Repeat the search of *plan* without its period; None if that finds nothing.

        A question about a period alone ("what did we do today") has no words left
        to search for, so it is not repeated.
        """
        words = _words_beside_period(plan)
        index = self._fts_index
        if not _has_temporal_filter(plan) or not index.has_search_words(words):
            return None
        response = await self._recall_planned(
            scope, words, dropped_period=plan.temporal, **options
        )
        # Without an embedder, hits that share no word with the question are guesses.
        if not response.results or (
            self._retriever._embedder is None
            and not any(
                _shares_a_word(words, hit.memory, index) for hit in response.results
            )
        ):
            return None
        self._last_retrieval_observability = replace(
            self._last_retrieval_observability,
            intent=plan.intent,
            time_window_dropped=True,
        )
        return replace(response, plan=plan, time_window_dropped=True)

    async def _recall_named(
        self,
        scope: MemoryScope,
        plan: RetrievalPlan,
        *,
        limit: int,
        abstention: AbstentionConfig | None,
        **options: Any,
    ) -> PlannedRetrievalResponse | None:
        """List the memories that name the day or month of *plan*; None without any.

        "What happens on 2026-11-18?" can share no word with the memory that names
        that day. To find nothing would say that nothing is known about it.
        """
        phrases = plan.temporal.matched_phrases
        named = names_of_period(plan.temporal)
        weak = self._fts_index.has_search_words(_words_beside_period(plan))
        if (
            not phrases
            or named is None
            or (weak and (abstention or self._retriever._abstention).enabled)
        ):
            return None
        # Ask for the day alone: a large scope is then also searched for its name.
        response = await self._recall_planned(
            scope, " ".join(phrases), limit=limit, abstention=abstention, **options
        )
        records = sorted(
            (r for r in response._pool if _names_period(r, named, plan.temporal)),
            key=newest_first,
        )[:limit]
        if not records:
            return None
        decision = replace(response.abstention, abstained=False, reason="period_named")
        self._last_retrieval_observability = replace(
            self._last_retrieval_observability,
            intent=plan.intent,
            abstained=False,
            abstention_reason=decision.reason,
        )
        return replace(
            response,
            results=tuple(HybridRecallResult(r, 0.0, 0.0, 0.0) for r in records),
            plan=plan,
            abstained=False,
            abstention=decision,
            ppr_hits=(),
            weak_match=weak,
        )

    async def _recall_planned(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int,
        hidden_memory_ids: AbstractSet[str] | None,
        kind: MemoryKind | None,
        reference_time: datetime | None,
        abstention: AbstentionConfig | None,
        utility_scores: Mapping[str, float] | None = None,
        utility_weight: float = 0.0,
        dropped_period: ParsedTemporalQuery | None = None,
        inherit_period: ParsedTemporalQuery | None = None,
        period_index: _PeriodIndex | None = None,
        shared_snapshot: tuple[Any, ...] | None = None,
        snapshot_out: list[tuple[Any, ...]] | None = None,
    ) -> PlannedRetrievalResponse:
        """Run one planned search, inside the period that *query* names.

        *dropped_period* is the period of an earlier search that this one repeats
        for all dates.
        """
        request = RetrievalRequest(scope=scope, query=query, limit=limit)
        self._require_exact_scope(request.scope)
        hidden_set = _normalize_hidden_ids(hidden_memory_ids)
        kind_filter = _validate_optional_kind(kind)

        plan_preview = plan_retrieval(
            request.query,
            reference_time=reference_time,
            enable_ppr=self._enable_ppr,
            enable_temporal=self._enable_planning and dropped_period is None,
            enable_decay=self._decay is not None and self._decay.enabled,
            time_zone=self._time_zone,
        )
        if inherit_period is not None and not _has_temporal_filter(plan_preview):
            # Borrow the bounds, never the main question's words or matched spans.
            temporal_query = replace(
                inherit_period,
                original_query=request.query,
                cleaned_query=request.query.strip(),
                matched_phrases=(),
            )
            plan_preview = replace(
                plan_preview,
                temporal=temporal_query,
                use_decay=False,
                intent="associative_multihop" if plan_preview.use_ppr else "temporal",
            )
        temporal = self._enable_planning and _has_temporal_filter(plan_preview)
        # A replacement made just now may start within the same second.
        soon = _safe_add_timedelta(_normalize_utc(reference_time), timedelta(seconds=1))
        opens = plan_preview.temporal.window_start
        # "since May" reaches to today, "after 2040" further.
        until_now = (
            temporal
            and plan_preview.temporal.window_end is None
            and opens is not None
            and opens <= soon
        )

        async def read_snapshot() -> tuple[
            bool,
            tuple[int, int, str] | None,
            frozenset[str],
            tuple[MemoryRecord, ...],
            tuple[MemoryRecord, ...],
            tuple[MemoryRecord, ...],
            tuple[MemoryRecord, ...],
            tuple[MemoryRecord, ...],
            bool,
        ]:
            await self._refresh_cache_if_needed()
            watermark = self._cached_watermark
            epoch = self._cache_epoch
            hidden = hidden_set
            graph_active_records = self._cached_active_records
            active_pool = graph_active_records
            pool_truncated = self._pool_truncated
            superseded_records = self._cached_superseded_records
            if kind_filter is not None and len(active_pool) >= self._candidate_budget:
                active_pool = await self._page_records(
                    status=MemoryStatus.ACTIVE, kind=kind_filter
                )
            if temporal and not self._superseded_loaded:
                superseded_records = await self._page_records(
                    status=MemoryStatus.SUPERSEDED
                )
                # A concurrent search may have moved on to a newer state meanwhile.
                if self._cached_watermark == watermark and self._cache_epoch == epoch:
                    self._cached_superseded_records = superseded_records
                    self._superseded_loaded = True
            still_valid_records: tuple[MemoryRecord, ...] = ()
            if not temporal or until_now:
                still_valid, not_yet = await self._corrections_to_come(soon)
                hidden |= not_yet
                if not temporal:
                    still_valid_records = still_valid
            truncated_pools: dict[MemoryStatus, Sequence[MemoryRecord]] = {}
            if pool_truncated:
                truncated_pools[MemoryStatus.ACTIVE] = active_pool
            if temporal and len(superseded_records) >= self._candidate_budget:
                truncated_pools[MemoryStatus.SUPERSEDED] = superseded_records
            overflow_records: tuple[MemoryRecord, ...] = ()
            if truncated_pools:
                overflow_records = await self._overflow_records(
                    (
                        plan_preview.effective_query
                        if self._enable_planning
                        else request.query
                    ),
                    limit=request.limit,
                    kind=kind_filter,
                    pools=truncated_pools,
                    temporal=temporal,
                )
            consistent = (
                self._cached_watermark == watermark and self._cache_epoch == epoch
            )
            return (
                consistent,
                watermark,
                hidden,
                active_pool,
                graph_active_records,
                superseded_records,
                overflow_records,
                still_valid_records,
                bool(truncated_pools),
            )

        snapshot = None
        if (
            shared_snapshot is not None
            and shared_snapshot[0] == self._cache_epoch
            and shared_snapshot[1] == temporal
            and shared_snapshot[2] == until_now
            and not shared_snapshot[3][8]  # not has_truncated_pools
        ):
            snapshot = shared_snapshot[3]

        last_candidate = None
        has_replaced_records = True
        if snapshot is None:
            for _attempt in range(_MAX_READ_ATTEMPTS):
                candidate = await read_snapshot()
                last_candidate = candidate
                if candidate[0]:
                    snapshot = candidate
                    break
                # Another search on this runtime took in a newer write while this one
                # waited, and the index no longer matches what was read here.

        if snapshot is None:
            # Exhausted optimistic retries under sustained churn: refresh once
            # more, then bind the cached active pool and FTS index synchronously
            # (zero awaits) so they always match the same epoch without risking
            # returning a record that was just forgotten.
            await self._refresh_cache_if_needed()
            watermark = self._cached_watermark
            graph_active_records = self._cached_active_records
            active_pool = (
                tuple(r for r in graph_active_records if r.kind == kind_filter)
                if kind_filter is not None
                else graph_active_records
            )
            # Without them the answer can lack the old value, so it is not kept.
            has_replaced_records = not temporal or self._superseded_loaded
            superseded_records = (
                self._cached_superseded_records
                if temporal and self._superseded_loaded
                else ()
            )
            hidden = hidden_set
            still_valid_records: tuple[MemoryRecord, ...] = ()
            if (
                (not temporal or until_now)
                and self._replaced_later is not None
                and watermark is not None
                and self._replaced_later[0] == watermark
                and soon >= self._replaced_later[1]
            ):
                still_valid, not_yet = split_corrections(self._replaced_later[2], soon)
                hidden |= not_yet
                if not temporal:
                    still_valid_records = still_valid
            elif last_candidate is not None:
                # Preserve future-correction exclusions without re-introducing
                # stale superseded records that may have been forgotten.
                hidden = last_candidate[2]
            overflow_records: tuple[MemoryRecord, ...] = ()
            has_truncated_pools = self._pool_truncated or (
                temporal and len(superseded_records) >= self._candidate_budget
            )
            snapshot = (
                True,
                watermark,
                hidden,
                active_pool,
                graph_active_records,
                superseded_records,
                overflow_records,
                still_valid_records,
                has_truncated_pools,
            )

        (
            _,
            watermark,
            hidden,
            active_pool,
            graph_active_records,
            superseded_records,
            overflow_records,
            still_valid_records,
            has_truncated_pools,
        ) = snapshot

        if (
            snapshot_out is not None
            and not has_truncated_pools
            and has_replaced_records
        ):
            snapshot_out.append((self._cache_epoch, temporal, until_now, snapshot))

        active_period_index = (
            (self._period_index if period_index is None else period_index)
            if has_replaced_records
            else None
        )
        planned_response = _execute_planned_retrieval(
            scope=request.scope,
            plan=plan_preview,
            limit=request.limit,
            hidden_set=hidden,
            kind_filter=kind_filter,
            candidate_budget=self._candidate_budget,
            active_records=active_pool,
            graph_active_records=graph_active_records,
            superseded_records=superseded_records,
            overflow_records=overflow_records,
            still_valid_records=still_valid_records,
            period_index=active_period_index,
            temporal_pool_cache=(
                self._temporal_pool_cache if has_replaced_records else None
            ),
            cache_epoch=self._cache_epoch,
            cached_records_by_id=self._cached_records_by_id,
            cached_recent_fallback=self._cached_recent_fallback,
            fts_index=self._fts_index,
            vector_cache=self._vector_cache,
            embedding_cache=self._embedding_cache,
            retriever=self._retriever,
            decay=self._decay,
            enable_planning=self._enable_planning,
            dropped_period=dropped_period,
            enable_ppr=self._enable_ppr,
            ppr_weight=self._ppr_weight,
            graph_index=self._graph_index,
            watermark=watermark,
            reference_time=reference_time,
            utility_scores=utility_scores,
            utility_weight=utility_weight,
            abstention_override=abstention,
        )

        self._last_retrieval_observability = RetrievalObservability(
            candidate_count=planned_response.candidate_count,
            scoring_version=SCORING_VERSION,
            abstained=planned_response.abstained,
            abstention_reason=planned_response.abstention.reason,
            intent=planned_response.plan.intent,
            ppr_used=bool(planned_response.ppr_hits),
            fts_backend=planned_response.fts_backend,
            pool_truncated=has_truncated_pools,
            overflow_count=len(overflow_records),
        )
        return planned_response

    async def recall_multi_query(
        self,
        scope: MemoryScope,
        query: str,
        *,
        queries: Sequence[str] | None = None,
        limit: int = 10,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
        reference_time: datetime | None = None,
        abstention: AbstentionConfig | None = None,
        drop_empty_time_window: bool = False,
        inherit_primary_period: bool = False,
    ) -> PlannedRetrievalResponse:
        """Retrieve with agent-supplied reformulations fused by reciprocal rank fusion.

        ``query`` is the primary question; ``queries`` holds up to
        ``MAX_REFORMULATIONS`` paraphrases or keyword queries written by the
        calling agent.  Every query runs the normal :meth:`recall_with_plan`
        pipeline with the same scope and filters.  Without usable reformulations
        the call is exactly :meth:`recall_with_plan`.

        The fused response abstains only when every query abstained; otherwise
        abstaining queries are left out of the fusion.  Fused scores are
        normalized RRF values (``score_kind`` ``rrf_normalized``).

        With *inherit_primary_period*, undated reformulations use the primary
        question's period. Explicit periods always apply to their own wording.
        With *drop_empty_time_window* the periods named in the queries are dropped
        when no query found anything; see :meth:`recall_with_plan`.
        """
        extra = normalize_reformulations(query, queries)
        if not extra:
            return await self.recall_with_plan(
                scope,
                query,
                limit=limit,
                hidden_memory_ids=hidden_memory_ids,
                kind=kind,
                reference_time=reference_time,
                abstention=abstention,
                drop_empty_time_window=drop_empty_time_window,
            )
        per_query_limit = max(limit, min(limit * 3, 100))
        reference_time = reference_time or utc_now()
        primary_period = None
        responses: list[PlannedRetrievalResponse] = []
        observed: list[RetrievalObservability] = []
        captured_snapshot: list[tuple[Any, ...]] = []
        for text in (query, *extra):
            shared = captured_snapshot[0] if captured_snapshot else None
            responses.append(
                await self._recall_planned(
                    scope,
                    text,
                    inherit_period=primary_period,
                    period_index=self._period_index,
                    limit=per_query_limit,
                    hidden_memory_ids=hidden_memory_ids,
                    kind=kind,
                    reference_time=reference_time,
                    abstention=abstention,
                    shared_snapshot=shared,
                    snapshot_out=None if captured_snapshot else captured_snapshot,
                )
            )
            observed.append(self._last_retrieval_observability)
            if (
                len(responses) == 1
                and inherit_primary_period
                and _has_temporal_filter(responses[0].plan)
            ):
                primary_period = responses[0].plan.temporal
        # The periods go only when every query came back empty: one that answers
        # inside its period must not be mixed with hits from other dates.
        for repeat in (self._recall_all_dates, self._recall_named):
            if not drop_empty_time_window or any(r.results for r in responses):
                break
            for index, response in enumerate(responses):
                found_now = await repeat(
                    scope,
                    response.plan,
                    limit=per_query_limit,
                    hidden_memory_ids=hidden_memory_ids,
                    kind=kind,
                    reference_time=reference_time,
                    abstention=abstention,
                )
                if found_now is not None:
                    responses[index] = found_now
                    observed[index] = self._last_retrieval_observability
        primary = responses[0]
        answering = [r for r in responses if not r.abstained]
        candidate_count = sum(r.candidate_count for r in responses)
        found = [r for r in responses if r.results] or responses
        periods = tuple(period for r in found for period in r.periods)
        if not answering:
            fused_response = PlannedRetrievalResponse(
                results=primary.results[:limit],
                plan=primary.plan,
                abstained=True,
                abstention=primary.abstention,
                fts_backend=primary.fts_backend,
                candidate_count=candidate_count,
                ppr_hits=primary.ppr_hits,
                periods=periods,
            )
        else:
            lead = answering[0]
            fused_response = PlannedRetrievalResponse(
                results=fuse_ranked_lists([r.results for r in answering], limit=limit),
                plan=primary.plan,
                abstained=False,
                abstention=lead.abstention,
                fts_backend=primary.fts_backend,
                candidate_count=candidate_count,
                ppr_hits=primary.ppr_hits,
                time_window_dropped=any(r.time_window_dropped for r in responses),
                weak_match=all(r.weak_match for r in answering),
                _reference_time=reference_time,
                periods=periods,
            )
        self._last_retrieval_observability = RetrievalObservability(
            candidate_count=candidate_count,
            scoring_version=SCORING_VERSION,
            abstained=fused_response.abstained,
            abstention_reason=fused_response.abstention.reason,
            intent=primary.plan.intent,
            ppr_used=any(bool(r.ppr_hits) for r in responses),
            fts_backend=primary.fts_backend,
            pool_truncated=any(o.pool_truncated for o in observed),
            overflow_count=sum(o.overflow_count for o in observed),
            time_window_dropped=fused_response.time_window_dropped,
        )
        return fused_response

    async def find_later(
        self,
        scope: MemoryScope,
        query: str,
        response: PlannedRetrievalResponse,
        *,
        queries: Sequence[str] | None = None,
        limit: int = DEFAULT_LATER_RELATED,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[LaterRelated, ...]:
        """Return later memories that may hold a newer value than *response* shows.

        Pass the arguments that produced *response*. The hints come newest first
        and are never part of the response. Finding none proves nothing. An
        abstained response gets none, and neither does a search where the planner
        finds a date in any query, unless the response comes from all dates.
        """
        self._require_exact_scope(scope)
        validate_later_limit(limit)
        hidden = _normalize_hidden_ids(hidden_memory_ids)
        kind_filter = _validate_optional_kind(kind)
        extra = normalize_reformulations(query, queries)
        now = response._reference_time or utc_now()
        plans = (
            response.plan,
            *(
                plan_retrieval(
                    text,
                    reference_time=now,
                    enable_temporal=self._enable_planning,
                    time_zone=self._time_zone,
                )
                for text in extra
            ),
        )
        periods = tuple(plan.temporal for plan in plans if _has_temporal_filter(plan))
        texts: tuple[str, ...] = (query, *extra)
        if response.time_window_dropped:
            # A fused hit has no per-period provenance. Never attach a hint
            # to the wrong period when the user explicitly asked about several.
            if len({_period_bounds(period) for period in periods}) > 1:
                return ()
            texts = tuple(filter(None, map(_words_beside_period, plans)))
            temporal = False
        else:
            temporal = self._enable_planning and any(map(_has_temporal_filter, plans))
        if not limit or response.abstained or not response.results or temporal:
            return ()
        # A replacement made just now may start within the same second.
        soon = _safe_add_timedelta(_normalize_utc(now), timedelta(seconds=1))
        active_records: tuple[MemoryRecord, ...] | None = None
        not_yet: frozenset[str] = frozenset()
        last_not_yet: frozenset[str] = frozenset()
        extras: tuple[MemoryRecord, ...] = ()
        for _attempt in range(_MAX_READ_ATTEMPTS):
            await self._refresh_cache_if_needed()
            watermark, epoch = self._cached_watermark, self._cache_epoch
            candidate_records = self._cached_active_records
            # A correction may also have aged out of the warm index. What the
            # search itself read is reused only under the same watermark and
            # epoch, so never after a forget or an erase.
            outside: dict[str, MemoryRecord] = {}
            if self._pool_truncated:
                for text in dict.fromkeys(texts):
                    for record in await self._overflow_records(
                        text,
                        limit=len(response.results),
                        kind=kind_filter,
                        pools={MemoryStatus.ACTIVE: candidate_records},
                        temporal=False,
                    ):
                        outside.setdefault(record.id, record)
            _, candidate_not_yet = await self._corrections_to_come(soon)
            last_not_yet = candidate_not_yet
            if self._cached_watermark == watermark and self._cache_epoch == epoch:
                active_records = candidate_records
                not_yet = candidate_not_yet
                extras = tuple(outside.values())
                break
        if active_records is None:
            await self._refresh_cache_if_needed()
            active_records = self._cached_active_records
            not_yet = last_not_yet
        effective_hidden = hidden | not_yet

        def eligible(record: MemoryRecord) -> bool:
            return (
                record.id not in effective_hidden
                and (kind_filter is None or record.kind == kind_filter)
                and (record.valid_to is None or record.valid_to > now)
                and not any(dates_rule_out_period(record, p, now=now) for p in periods)
            )

        with self._fts_index.overlay(extras) if extras else nullcontext():
            return find_later_related(
                self._fts_index,
                texts,
                [hit.memory for hit in response.results],
                active_records + extras,
                limit=limit,
                eligible=eligible,
            )

    async def recall(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 10,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
        reference_time: datetime | None = None,
        utility_scores: Mapping[str, float] | None = None,
        utility_weight: float = 0.0,
    ) -> tuple[HybridRecallResult, ...]:
        """Retrieve only records whose scope is exactly ``scope``."""
        response = await self.recall_with_plan(
            scope,
            query,
            limit=limit,
            hidden_memory_ids=hidden_memory_ids,
            kind=kind,
            reference_time=reference_time,
            utility_scores=utility_scores,
            utility_weight=utility_weight,
        )
        return response.results

    async def remember(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: dict | None = None,
        confidence: float = 1.0,
    ) -> MemoryRecord:
        """Persist one record in this runtime's exact scope."""
        record = await self._memory.remember(
            content, kind=kind, metadata=metadata, confidence=confidence
        )
        # The next recall reads what changed. Patching the pool here would hide
        # writes that another client made in between.
        self._invalidate_projections()
        return record

    async def get(self, memory_id: str) -> MemoryRecord:
        """Get one active record from this runtime's exact scope."""
        return await self._memory.get(memory_id)

    async def forget(
        self, memory_id: str, *, reason: str | None = None
    ) -> MemoryRecord:
        """Forget one record in this runtime's exact scope."""
        record = await self._memory.forget(memory_id, reason=reason)
        self._vector_cache.invalidate(memory_id)
        if self._embedding_cache is not None:
            self._embedding_cache.invalidate(memory_id)
        self._graph_index.invalidate(memory_id)
        self._invalidate_projections()
        return record

    async def apply(self, plan: CognitivePlan | ValidatedPlan) -> PlanApplyReceipt:
        """Freshly validate and apply a remember-only cognitive plan.

        The memories are written in one store transaction; the ``derived_from``
        lineage edges for proposals that name sources are then written in a
        second, short transaction (the store API has no "write memories and
        relations" primitive). A lineage failure therefore raises after the
        memories committed: the receipt is not returned, and a retry with the
        same plan inserts the proposals again because they carry no idempotency
        key. Re-validate against the store before retrying.
        """
        validated_plan = _freshly_validate(self._scope, plan)
        records = await self._memory.remember_many_with_active_sources(
            _plan_writes(validated_plan),
            source_memory_ids=_plan_source_ids(validated_plan),
        )
        await _record_plan_lineage_async(
            self._memory, self._scope, records, validated_plan.plan.proposals
        )
        self._invalidate_projections()
        return PlanApplyReceipt(
            proposal_count=validated_plan.proposal_count,
            applied_count=len(records),
        )

    def _require_exact_scope(self, scope: MemoryScope) -> None:
        if scope != self._scope:
            raise ExactScopeError("requested scope does not match the runtime scope")

    def _release_projections(self) -> None:
        self._vector_cache.clear()
        if self._embedding_cache is not None:
            self._embedding_cache.clear()
        self._period_index.close()
        self._temporal_pool_cache.clear()
        self._stored_matches.clear()
        self._fts_index.close()
        if self._owns_projection_store and self._projection_store is not None:
            self._projection_store.close()

    async def close(self) -> None:
        self._release_projections()
        await self._memory.close()

    async def __aenter__(self) -> "HybridMemoryRuntime":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()


class SyncHybridMemoryRuntime:
    """Explicit synchronous facade with the same deterministic retrieval contract.

    A thin wrapper: every call drives the async :class:`HybridMemoryRuntime` on
    the private event loop owned by the supplied :class:`SyncAgentMemory`.
    """

    def __init__(
        self,
        memory: SyncAgentMemory,
        *,
        scope: MemoryScope,
        candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
        fusion_mode: FusionMode = "convex",
        abstention: AbstentionConfig | None = None,
        decay: DecayConfig | None = None,
        enable_planning: bool = True,
        enable_ppr: bool = False,
        ppr_weight: float = 0.25,
        prefilter_threshold: int = DEFAULT_RUNTIME_PREFILTER_THRESHOLD,
        embedder: SemanticEmbedder | None = None,
        semantic_weight: float = 0.0,
        language: str = "default",
        projection_store: ScopedProjectionStore | None = None,
        persist_projections: bool = False,
        owns_projection_store: bool = False,
        time_zone: tzinfo | None = None,
    ) -> None:
        if not isinstance(memory, SyncAgentMemory):
            raise TypeError("memory must be a SyncAgentMemory")
        self._memory = memory
        self._runtime = HybridMemoryRuntime(
            memory._client,
            scope=scope,
            candidate_budget=candidate_budget,
            fusion_mode=fusion_mode,
            abstention=abstention,
            decay=decay,
            enable_planning=enable_planning,
            enable_ppr=enable_ppr,
            ppr_weight=ppr_weight,
            prefilter_threshold=prefilter_threshold,
            embedder=embedder,
            semantic_weight=semantic_weight,
            language=language,
            projection_store=projection_store,
            persist_projections=persist_projections,
            owns_projection_store=owns_projection_store,
            time_zone=time_zone,
        )
        self._scope = scope

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        scope: MemoryScope,
        candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
        fusion_mode: FusionMode = "convex",
        abstention: AbstentionConfig | None = None,
        decay: DecayConfig | None = None,
        enable_planning: bool = True,
        enable_ppr: bool = False,
        ppr_weight: float = 0.25,
        prefilter_threshold: int = DEFAULT_RUNTIME_PREFILTER_THRESHOLD,
        embedder: SemanticEmbedder | None = None,
        semantic_weight: float = 0.0,
        language: str = "default",
        projection_store: ScopedProjectionStore | None = None,
        persist_projections: bool = False,
        owns_projection_store: bool = False,
        time_zone: tzinfo | None = None,
    ) -> "SyncHybridMemoryRuntime":
        memory = SyncAgentMemory.open(path, scope=scope)
        try:
            return cls(
                memory,
                scope=scope,
                candidate_budget=candidate_budget,
                fusion_mode=fusion_mode,
                abstention=abstention,
                decay=decay,
                enable_planning=enable_planning,
                enable_ppr=enable_ppr,
                ppr_weight=ppr_weight,
                prefilter_threshold=prefilter_threshold,
                embedder=embedder,
                semantic_weight=semantic_weight,
                language=language,
                projection_store=projection_store,
                persist_projections=persist_projections,
                owns_projection_store=owns_projection_store,
                time_zone=time_zone,
            )
        except BaseException:
            memory.close()
            raise

    @property
    def last_retrieval_observability(self) -> RetrievalObservability:
        """Return content-free metadata for the most recent recall."""
        return self._runtime.last_retrieval_observability

    @property
    def vector_cache(self) -> ScopedHDVCache:
        """Return this runtime's ephemeral exact-scope BinaryHDV vector cache."""
        return self._runtime.vector_cache

    @property
    def fts_index(self) -> ScopedFTSIndex:
        """Return this runtime's ephemeral exact-scope FTS5/BM25 projection."""
        return self._runtime.fts_index

    @property
    def graph_index(self) -> ScopedGraphIndex:
        """Return this runtime's incremental exact-scope associative graph index."""
        return self._runtime.graph_index

    @property
    def projection_store(self) -> ScopedProjectionStore | None:
        """Return this runtime's optional sidecar projection store."""
        return self._runtime.projection_store

    @property
    def _cached_watermark(self) -> tuple[int, int, str] | None:
        return self._runtime._cached_watermark

    @property
    def _candidate_budget(self) -> int:
        return self._runtime._candidate_budget

    def active_records_snapshot(self) -> tuple[MemoryRecord, ...]:
        """Return the cached exact-scope active records (refreshing if stale)."""
        return self._memory._run(self._runtime.active_records_snapshot)

    def recall_with_plan(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 10,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
        reference_time: datetime | None = None,
        utility_scores: Mapping[str, float] | None = None,
        utility_weight: float = 0.0,
        abstention: AbstentionConfig | None = None,
        drop_empty_time_window: bool = False,
    ) -> PlannedRetrievalResponse:
        """Sync facade for :meth:`HybridMemoryRuntime.recall_with_plan`."""
        return self._memory._run(
            lambda: self._runtime.recall_with_plan(
                scope,
                query,
                limit=limit,
                hidden_memory_ids=hidden_memory_ids,
                kind=kind,
                reference_time=reference_time,
                utility_scores=utility_scores,
                utility_weight=utility_weight,
                abstention=abstention,
                drop_empty_time_window=drop_empty_time_window,
            )
        )

    def recall_multi_query(
        self,
        scope: MemoryScope,
        query: str,
        *,
        queries: Sequence[str] | None = None,
        limit: int = 10,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
        reference_time: datetime | None = None,
        abstention: AbstentionConfig | None = None,
        drop_empty_time_window: bool = False,
        inherit_primary_period: bool = False,
    ) -> PlannedRetrievalResponse:
        """Sync facade for :meth:`HybridMemoryRuntime.recall_multi_query`."""
        return self._memory._run(
            lambda: self._runtime.recall_multi_query(
                scope,
                query,
                queries=queries,
                limit=limit,
                hidden_memory_ids=hidden_memory_ids,
                kind=kind,
                reference_time=reference_time,
                abstention=abstention,
                drop_empty_time_window=drop_empty_time_window,
                inherit_primary_period=inherit_primary_period,
            )
        )

    def find_later(
        self,
        scope: MemoryScope,
        query: str,
        response: PlannedRetrievalResponse,
        *,
        queries: Sequence[str] | None = None,
        limit: int = DEFAULT_LATER_RELATED,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[LaterRelated, ...]:
        """Sync facade for :meth:`HybridMemoryRuntime.find_later`."""
        return self._memory._run(
            lambda: self._runtime.find_later(
                scope,
                query,
                response,
                queries=queries,
                limit=limit,
                hidden_memory_ids=hidden_memory_ids,
                kind=kind,
            )
        )

    def recall(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 10,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
        reference_time: datetime | None = None,
        utility_scores: Mapping[str, float] | None = None,
        utility_weight: float = 0.0,
    ) -> tuple[HybridRecallResult, ...]:
        """Retrieve only records whose scope is exactly ``scope``."""
        return self._memory._run(
            lambda: self._runtime.recall(
                scope,
                query,
                limit=limit,
                hidden_memory_ids=hidden_memory_ids,
                kind=kind,
                reference_time=reference_time,
                utility_scores=utility_scores,
                utility_weight=utility_weight,
            )
        )

    def remember(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: dict | None = None,
        confidence: float = 1.0,
    ) -> MemoryRecord:
        """Persist one record in this runtime's exact scope."""
        return self._memory._run(
            lambda: self._runtime.remember(
                content, kind=kind, metadata=metadata, confidence=confidence
            )
        )

    def get(self, memory_id: str) -> MemoryRecord:
        """Get one active record from this runtime's exact scope."""
        return self._memory._run(lambda: self._runtime.get(memory_id))

    def forget(self, memory_id: str, *, reason: str | None = None) -> MemoryRecord:
        """Forget one record in this runtime's exact scope."""
        return self._memory._run(lambda: self._runtime.forget(memory_id, reason=reason))

    def apply(self, plan: CognitivePlan | ValidatedPlan) -> PlanApplyReceipt:
        """Synchronously validate and atomically apply a remember-only plan."""
        return self._memory._run(lambda: self._runtime.apply(plan))

    def close(self) -> None:
        try:
            with self._memory._lock:
                self._runtime._release_projections()
        finally:
            self._memory.close()

    def __enter__(self) -> "SyncHybridMemoryRuntime":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

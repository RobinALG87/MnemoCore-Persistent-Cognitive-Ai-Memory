"""Agent-assisted multi-query retrieval (reformulations fused with RRF)."""

from __future__ import annotations

import pytest

from mnemocore.agent_memory import MemoryRecord, MemoryScope, SyncAgentMemory
from mnemocore.hybrid import ExactScopeError, SyncHybridMemoryRuntime
from mnemocore.hybrid.contracts import HybridRecallResult
from mnemocore.hybrid.multi_query import (
    MAX_REFORMULATION_CHARS,
    MAX_REFORMULATIONS,
    MAX_TOTAL_REFORMULATION_CHARS,
    fuse_ranked_lists,
    normalize_reformulations,
)
from mnemocore.hybrid.retrieval import AbstentionConfig


def _scope(user_id: str = "local") -> MemoryScope:
    return MemoryScope(tenant_id="tenant", user_id=user_id, agent_id="agent")


_FACTS = (
    "I went fully vegan last spring, no animal products at all.",
    "My cat Miso hates the vet and hides under the bed.",
    "We migrated the analytics warehouse to Postgres in March.",
    "The quarterly offsite is in Lisbon this year.",
    "I prefer short answers without bullet points.",
)


def _runtime(tmp_path, scope=None) -> tuple[SyncAgentMemory, SyncHybridMemoryRuntime]:
    scope = scope or _scope()
    memory = SyncAgentMemory.open(tmp_path / "memory.db", scope=scope)
    for fact in _FACTS:
        memory.remember(fact)
    return memory, SyncHybridMemoryRuntime(memory, scope=scope)


def _ids(response) -> list[str]:
    return [hit.memory.id for hit in response.results]


def test_reformulation_recovers_a_zero_overlap_paraphrase(tmp_path) -> None:
    memory, runtime = _runtime(tmp_path)
    try:
        scope = _scope()
        question = "What kind of meals should you avoid suggesting to me?"
        alone = runtime.recall_with_plan(scope, question, limit=3)
        assert not any("vegan" in hit.memory.content for hit in alone.results)

        fused = runtime.recall_multi_query(
            scope,
            question,
            queries=["vegan vegetarian diet animal products", "I went vegan"],
            limit=3,
        )
        assert "vegan" in fused.results[0].memory.content
        for hit in fused.results:
            assert 0.0 <= hit.score <= 1.0
    finally:
        runtime.close()


def test_without_reformulations_the_call_equals_recall_with_plan(tmp_path) -> None:
    memory, runtime = _runtime(tmp_path)
    try:
        scope = _scope()
        single = runtime.recall_with_plan(scope, "Postgres analytics", limit=5)
        for extra in ([], ["Postgres analytics"], ["  postgres   ANALYTICS "]):
            multi = runtime.recall_multi_query(
                scope, "Postgres analytics", queries=extra, limit=5
            )
            assert _ids(multi) == _ids(single)
            assert [h.score for h in multi.results] == [h.score for h in single.results]
    finally:
        runtime.close()


def test_fusion_is_deterministic_and_respects_limit(tmp_path) -> None:
    memory, runtime = _runtime(tmp_path)
    try:
        scope = _scope()
        args = dict(queries=["cat vet", "Lisbon offsite", "Postgres"], limit=2)
        first = runtime.recall_multi_query(scope, "what do you remember", **args)
        second = runtime.recall_multi_query(scope, "what do you remember", **args)
        assert _ids(first) == _ids(second)
        assert len(first.results) <= 2
        assert len(set(_ids(first))) == len(first.results)
        observability = runtime.last_retrieval_observability
        assert observability.candidate_count >= len(first.results)
    finally:
        runtime.close()


def test_multi_query_never_crosses_scope(tmp_path) -> None:
    memory, runtime = _runtime(tmp_path)
    try:
        with SyncAgentMemory.open(
            tmp_path / "memory.db", scope=_scope("foreign")
        ) as foreign:
            foreign.remember("Foreign secret: the vegan bakery password ledger")
        hits = runtime.recall_multi_query(
            _scope(), "vegan", queries=["bakery password", "foreign secret"]
        ).results
        assert hits and all(hit.memory.scope == _scope() for hit in hits)
        with pytest.raises(ExactScopeError):
            runtime.recall_multi_query(_scope("foreign"), "vegan", queries=["x"])
    finally:
        runtime.close()


def test_fused_response_abstains_only_when_every_query_abstains(tmp_path) -> None:
    memory, runtime = _runtime(tmp_path)
    try:
        scope = _scope()
        strict = AbstentionConfig(enabled=True)
        nothing = runtime.recall_multi_query(
            scope,
            "zxqv quantum giraffe",
            queries=["plokta wibble", "frobnicate gizmo"],
            abstention=strict,
        )
        assert nothing.abstained

        mixed = runtime.recall_multi_query(
            scope,
            "zxqv quantum giraffe",
            queries=["cat Miso vet hides"],
            abstention=strict,
        )
        assert not mixed.abstained
        assert "Miso" in mixed.results[0].memory.content
    finally:
        runtime.close()


def test_normalize_reformulations_dedupes_and_enforces_caps() -> None:
    assert normalize_reformulations("Base query", None) == ()
    assert normalize_reformulations(
        "Base query", ["base  QUERY", "other", "Other ", "  "]
    ) == ("other",)

    with pytest.raises(ValueError, match="at most"):
        normalize_reformulations("q", [f"r{i}" for i in range(MAX_REFORMULATIONS + 1)])
    with pytest.raises(ValueError, match="characters"):
        normalize_reformulations("q", ["x" * (MAX_REFORMULATION_CHARS + 1)])
    per_item = MAX_REFORMULATION_CHARS
    too_many_chars = [
        f"{i}" + "y" * (per_item - 2)
        for i in range(MAX_TOTAL_REFORMULATION_CHARS // per_item + 1)
    ][:MAX_REFORMULATIONS]
    if sum(len(item) for item in too_many_chars) > MAX_TOTAL_REFORMULATION_CHARS:
        with pytest.raises(ValueError, match="total"):
            normalize_reformulations("q", too_many_chars)
    for bad in ("not a list", [1, 2], [None], ["ok", b"bytes"]):
        with pytest.raises(ValueError):
            normalize_reformulations("q", bad)  # type: ignore[arg-type]


def test_fuse_ranked_lists_breaks_equal_rrf_ties_by_score_not_uuid() -> None:
    from datetime import datetime, timezone

    from mnemocore.agent_memory import MemoryKind, MemoryRecord, MemoryStatus
    from mnemocore.hybrid.contracts import HybridRecallResult
    from mnemocore.hybrid.multi_query import fuse_ranked_lists

    scope = _scope()
    now = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    # "aaa_weak" sorts lexicographically BEFORE "zzz_strong", but has much lower relevance.
    weak = MemoryRecord(
        id="aaa_weak",
        scope=scope,
        kind=MemoryKind.FACT,
        content="weak match",
        status=MemoryStatus.ACTIVE,
        confidence=1.0,
        created_at=now,
        updated_at=now,
        observed_at=now,
    )
    strong = MemoryRecord(
        id="zzz_strong",
        scope=scope,
        kind=MemoryKind.FACT,
        content="strong match",
        status=MemoryStatus.ACTIVE,
        confidence=1.0,
        created_at=now,
        updated_at=now,
        observed_at=now,
    )
    list1 = [
        HybridRecallResult(memory=weak, lexical_score=0.2, hdv_score=0.2, score=0.25)
    ]
    list2 = [
        HybridRecallResult(memory=strong, lexical_score=0.9, hdv_score=0.8, score=0.92)
    ]
    fused = fuse_ranked_lists([list1, list2], limit=2)
    assert [h.memory.id for h in fused] == ["zzz_strong", "aaa_weak"]


def test_the_best_answer_to_each_question_beats_a_middling_record_for_all() -> None:
    """Agents ask for several things in one search. Each one must get its answer."""

    def hit(name: str) -> HybridRecallResult:
        memory = MemoryRecord(id=name, scope=_scope(), kind="fact", content=name)
        return HybridRecallResult(
            memory=memory, lexical_score=0.5, hdv_score=0.5, score=0.5
        )

    common = [hit(f"common-{i}") for i in range(6)]
    lists = [
        [hit(f"answer-{q}"), *(hit(f"other-{q}-{i}") for i in range(7)), *common]
        for q in range(3)
    ]

    shown = [result.memory.id for result in fuse_ranked_lists(lists, limit=3)]

    assert set(shown) == {"answer-0", "answer-1", "answer-2"}


def test_equal_sums_of_places_are_a_tie_that_the_score_decides() -> None:
    def hit(name: str, score: float) -> HybridRecallResult:
        memory = MemoryRecord(id=name, scope=_scope(), kind="fact", content=name)
        return HybridRecallResult(
            memory=memory, lexical_score=score, hdv_score=score, score=score
        )

    # Places 1, 2, 3 and 2, 3, 1: rounding must not tell them apart.
    good, poor = hit("good", 0.9), hit("poor", 0.2)
    lists = [
        [good, poor],
        [hit("first", 0.5), good, poor],
        [poor, hit("second", 0.5), good],
    ]

    for ranked in (lists, lists[::-1]):
        shown = [r.memory.id for r in fuse_ranked_lists(ranked, limit=2)]
        assert shown == ["good", "poor"]


def test_a_record_that_is_good_for_every_wording_still_comes_first() -> None:
    def hit(name: str) -> HybridRecallResult:
        memory = MemoryRecord(id=name, scope=_scope(), kind="fact", content=name)
        return HybridRecallResult(
            memory=memory, lexical_score=0.5, hdv_score=0.5, score=0.5
        )

    lists = [[hit(f"once-{q}"), hit("every-wording")] for q in range(3)]

    first = fuse_ranked_lists(lists, limit=1)[0]

    assert first.memory.id == "every-wording"


def test_several_questions_in_one_search_all_get_their_answer(tmp_path) -> None:
    scope = _scope()
    memory = SyncAgentMemory.open(tmp_path / "memory.db", scope=scope)
    answers = {
        "heating system boiler pressure": "The boiler runs at 1.8 bar pressure.",
        "garden gate lock code": "The gate opens with the lock code 7741.",
        "delivery van tyre size": "The van takes tyre size 215/65.",
    }
    for text in answers.values():
        memory.remember(text)
    parts = ("heating system", "boiler room", "garden", "gate", "delivery", "van")
    for day in range(24):
        first, second = parts[day % 6], parts[(day * 5 + 2) % 6]
        memory.remember(f"Day {day}: checked the {first} and then the {second}.")
    runtime = SyncHybridMemoryRuntime(memory, scope=scope)
    try:
        response = runtime.recall_multi_query(
            scope,
            "heating system, garden gate and delivery van",
            queries=list(answers),
        )
        shown = {hit.memory.content for hit in response.results}
        assert set(answers.values()) <= shown
    finally:
        runtime.close()
        memory.close()

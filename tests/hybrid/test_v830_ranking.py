"""Unit and regression tests for the ranking of MnemoCore v8.3.0:

- P1h: Conservative query-side singular/plural FTS5 & fallback supplement
  (non-Nordic only, exact-match deduped, code-token safe, cached-token safe)
- P3i: Smooth asymptotic decay (no 2.13-day cliff)
- Neither the length of a memory nor a small lead in age changes its place otherwise
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mnemocore.agent_memory.models import MemoryKind, MemoryRecord, MemoryScope
from mnemocore.hybrid.contracts import SCORING_VERSION, RetrievalRequest
from mnemocore.hybrid.fts_index import (
    ScopedFTSIndex,
    _conservative_plural_variants,
    _tokens,
)
from mnemocore.hybrid.retrieval import (
    AbstentionConfig,
    DecayConfig,
    HybridRetriever,
    compute_decay_factor,
)
from mnemocore.hybrid.vector_cache import ScopedHDVCache


def _scope(user: str = "u1") -> MemoryScope:
    return MemoryScope(user_id=user, agent_id="a1", project_id="v830")


def _rec(
    mid: str,
    content: str,
    *,
    kind: MemoryKind = MemoryKind.OBSERVATION,
    observed_at: datetime | None = None,
    scope: MemoryScope | None = None,
) -> MemoryRecord:
    ts = observed_at or datetime(2026, 6, 1, tzinfo=timezone.utc)
    return MemoryRecord(
        id=mid,
        scope=scope or _scope(),
        kind=kind,
        content=content,
        observed_at=ts,
        created_at=ts,
        updated_at=ts,
    )


def test_scoring_version_bumped_to_v3() -> None:
    assert SCORING_VERSION == "hybrid-lexical-binary-hdv-v3"


def test_conservative_plural_variants_handles_regular_forms_and_skips_code() -> None:
    assert _conservative_plural_variants("hotel") == ("hotel", "hotels")
    assert _conservative_plural_variants("hotels") == ("hotels", "hotel")
    assert _conservative_plural_variants("policy") == ("policy", "policies")
    assert "policy" in _conservative_plural_variants("policies")
    assert _conservative_plural_variants("class") == ("class", "classes")
    assert "class" in _conservative_plural_variants("classes")
    assert _conservative_plural_variants("status") == ("status", "statuses")
    # Short words, numbers, and code identifiers stay untouched.
    assert _conservative_plural_variants("api") == ("api",)
    assert _conservative_plural_variants("v2") == ("v2",)
    assert _conservative_plural_variants("port8443") == ("port8443",)


def test_conservative_plural_variants_blocks_english_tech_false_friends() -> None:
    from mnemocore.hybrid.fts_index import _plural_variant_groups

    assert "cas" not in _conservative_plural_variants("cases")
    assert "case" in _conservative_plural_variants("cases")
    assert "ros" not in _conservative_plural_variants("roses")
    assert "nos" not in _conservative_plural_variants("noses")
    assert "bas" not in _conservative_plural_variants("bases")
    assert "dos" not in _conservative_plural_variants("doses")
    assert "claus" not in _conservative_plural_variants("clauses")
    assert "clause" in _conservative_plural_variants("clauses")
    assert "trie" not in _conservative_plural_variants("tries")
    assert "try" in _conservative_plural_variants("tries")
    assert "passe" not in _conservative_plural_variants("passes")
    assert "pass" in _conservative_plural_variants("passes")
    assert "siz" not in _conservative_plural_variants("sizes")
    assert "size" in _conservative_plural_variants("sizes")
    # Valid -s/-es plurals remain intact.
    assert "bus" in _conservative_plural_variants("buses")
    assert "gas" in _conservative_plural_variants("gases")
    assert "status" in _conservative_plural_variants("statuses")
    assert "alias" in _conservative_plural_variants("aliases")
    # Stopword variants (e.g. theses -> these) are never queried as plural supplements.
    _, var_terms = _plural_variant_groups(["theses", "analysis"])
    assert "these" not in var_terms


@pytest.mark.parametrize("use_fts5", [True, False])
@pytest.mark.parametrize(
    ("query", "false_friend_doc"),
    [
        ("edge cases", "CAS authentication protocol overview"),
        ("retry tries", "A trie prefix tree structure"),
        ("old passes", "A passe visual layout"),
    ],
)
def test_plural_supplement_does_not_match_false_friend_acronym(
    use_fts5: bool, query: str, false_friend_doc: str
) -> None:
    scope = _scope()
    index = ScopedFTSIndex(scope, use_fts5=use_fts5)
    try:
        index.rebuild([_rec("trap", false_friend_doc, scope=scope)])
        assert index.search(scope, query, limit=5) == ()
    finally:
        index.close()


@pytest.mark.parametrize("use_fts5", [True, False])
def test_plural_supplement_recovers_plural_match_without_beating_exact(
    use_fts5: bool,
) -> None:
    scope = _scope()
    records = [
        _rec("exact", "Miami hotel with rooftop pool and ocean view", scope=scope),
        _rec(
            "plural",
            "Miami hotels with rooftop pool and ocean view",
            scope=scope,
        ),
        _rec(
            "both",
            "Miami hotel and luxury hotels with rooftop pool",
            scope=scope,
        ),
        _rec("noise", "Seattle coffee shop espresso menu", scope=scope),
    ]
    index = ScopedFTSIndex(scope, use_fts5=use_fts5)
    try:
        index.rebuild(records)
        tok_map = {r.id: frozenset(_tokens(r.content)) for r in records}
        hits = index.search(
            scope,
            "Miami hotel rooftop pool",
            limit=5,
            token_sets=tok_map.get,
        )
        by_id = {m.memory_id: m for m in hits}
        assert "plural" in by_id
        assert "exact" in by_id
        # Exact match outranks plural-only match.
        assert by_id["exact"].score > by_id["plural"].score
        # Record already containing exact 'hotel' must not get double-counted by 'hotels'.
        assert by_id["both"].score <= by_id["exact"].score + 1e-6
    finally:
        index.close()


@pytest.mark.parametrize("use_fts5", [True, False])
@pytest.mark.parametrize(
    ("one", "many"),
    [
        ("database", "databases"),
        ("release", "releases"),
        ("cache", "caches"),
        ("size", "sizes"),
        ("movie", "movies"),
        ("box", "boxes"),
        ("branch", "branches"),
        ("policy", "policies"),
        ("server", "servers"),
    ],
)
def test_a_plural_question_finds_the_singular(
    one: str, many: str, use_fts5: bool
) -> None:
    """``-es`` belongs to the word in "boxes" but only its ``s`` in "databases"."""
    scope = _scope()
    index = ScopedFTSIndex(scope, use_fts5=use_fts5)
    try:
        index.rebuild(
            [
                _rec("wanted", f"The {one} is in Oslo", scope=scope),
                _rec("noise", "Lunch menu for Tuesday", scope=scope),
            ]
        )
        assert [hit.memory_id for hit in index.search(scope, many)] == ["wanted"]
    finally:
        index.close()


def test_plural_supplement_skipped_for_nordic_profile() -> None:
    scope = _scope()
    records = [
        _rec("sv", "Värmepumpen har ny kurvlutning idag", scope=scope),
    ]
    index = ScopedFTSIndex(scope, language="sv")
    try:
        index.rebuild(records)
        hits = index.search(scope, "värmepump", limit=5)
        assert [h.memory_id for h in hits] == ["sv"]
    finally:
        index.close()


def test_asymptotic_decay_preserves_recency_gradient_past_two_days() -> None:
    cfg = DecayConfig.kind_aware()
    f_0 = compute_decay_factor(0.0, 0, cfg, kind=MemoryKind.OBSERVATION)
    f_5 = compute_decay_factor(5.0, 0, cfg, kind=MemoryKind.OBSERVATION)
    f_30 = compute_decay_factor(30.0, 0, cfg, kind=MemoryKind.OBSERVATION)
    f_90 = compute_decay_factor(90.0, 0, cfg, kind=MemoryKind.OBSERVATION)
    f_365 = compute_decay_factor(365.0, 0, cfg, kind=MemoryKind.OBSERVATION)

    assert f_0 == pytest.approx(1.0)
    assert f_0 > f_5 > f_30 > f_90 > f_365 >= 0.9
    # Halfway from 1.0 to 0.9 at the 30-day observation half-life.
    assert f_30 == pytest.approx(0.95)
    # Preferences remain exempt from decay.
    assert compute_decay_factor(3650.0, 0, cfg, kind=MemoryKind.PREFERENCE) == 1.0


def _search(
    query: str, *records: MemoryRecord, now: datetime, limit: int = 5
) -> list[tuple[str, float]]:
    """Search as the runtime does, among notes that make the words count."""
    scope = _scope()
    fillers = [
        _rec(
            f"filler-{i}",
            f"Ordered spare parts batch {i} and closed routine inventory tickets.",
            observed_at=now - timedelta(days=200, minutes=i),
            scope=scope,
        )
        for i in range(12)
    ]
    pool = [*fillers, *records]
    index = ScopedFTSIndex(scope)
    try:
        index.rebuild(pool)
        hits = HybridRetriever(abstention=AbstentionConfig(enabled=False)).retrieve(
            RetrievalRequest(scope=scope, query=query, limit=limit),
            pool,
            fts_index=index,
            vector_cache=ScopedHDVCache(scope),
            decay=DecayConfig.kind_aware(),
            reference_time=now,
        )
    finally:
        index.close()
    return [(hit.memory.id, hit.score) for hit in hits]


def test_a_few_more_characters_do_not_cost_a_long_answer_its_place() -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    page = "Kiln glaze firing schedule: raise the temperature in three steps. "
    page += "Every step below was checked by the team before the page was saved. " * 8
    shorter = page[:595]
    longer = page[:605]

    ((_, short_score),) = _search(
        "kiln glaze firing schedule", _rec("page", shorter, observed_at=now), now=now
    )[:1]
    ((_, long_score),) = _search(
        "kiln glaze firing schedule", _rec("page", longer, observed_at=now), now=now
    )[:1]

    assert long_score == pytest.approx(short_score, rel=0.03)


def test_a_newer_note_on_the_subject_does_not_pass_the_better_match() -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    answer = _rec(
        "answer",
        "The firing temperature of the kiln is 1040 C.",
        observed_at=now - timedelta(hours=6),
    )
    note = _rec(
        "note",
        "Asked Lena about the firing temperature of the kiln.",
        observed_at=now - timedelta(minutes=5),
    )

    hits = _search("What is the firing temperature of the kiln?", answer, note, now=now)

    assert [name for name, _ in hits[:2]] == ["answer", "note"]

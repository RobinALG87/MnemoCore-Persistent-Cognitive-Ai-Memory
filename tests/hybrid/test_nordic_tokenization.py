"""Regression and benchmark tests for Swedish & Norwegian tokenization (P1-3).

Verifies:
- ``language="nordic"`` (and aliases ``"sv"``, ``"no"``) preserves diacritics
  (``å/ä/ö/æ/ø``) in FTS5 via ``remove_diacritics 0`` with 0% false collisions
  on minimal pairs (e.g. ``får`` vs ``far``, ``lån`` vs ``lan``).
- Conservative pure-stdlib Nordic stemming recovers Swedish & Norwegian
  inflections identically across both FTS5 and the pure-Python BM25 fallback.
- Nordic stopwords preserve polarity/negation tokens (``inte``, ``ikke``,
  ``aldrig``, ``aldri``, ``ingen``, ``alltid``).
- Exact-scope isolation and calibrated abstention remain intact.
"""

from __future__ import annotations

import unicodedata
from datetime import datetime, timezone

import pytest

from benchmarks.nordic_tokenization_eval import evaluate_nordic
from mnemocore.agent_memory import MemoryKind, MemoryRecord, MemoryScope, MemoryStatus
from mnemocore.hybrid import HybridRetriever, RetrievalRequest, ScopedFTSIndex
from mnemocore.hybrid.fts_index import NORDIC_STOPWORDS, stem_nordic_token


def _scope(user: str = "u") -> MemoryScope:
    return MemoryScope(tenant_id="se", user_id=user, agent_id="a")


def _rec(mid: str, content: str, *, scope: MemoryScope | None = None) -> MemoryRecord:
    ts = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    return MemoryRecord(
        id=mid,
        scope=scope or _scope(),
        kind=MemoryKind.FACT,
        content=content,
        status=MemoryStatus.ACTIVE,
        confidence=1.0,
        created_at=ts,
        updated_at=ts,
        observed_at=ts,
    )


def test_nordic_stopwords_preserve_negation_and_polarity() -> None:
    for neg in (
        "inte",
        "ej",
        "aldrig",
        "ingen",
        "inget",
        "inga",
        "ikke",
        "aldri",
        "uten",
        "utan",
        "alltid",
    ):
        assert neg not in NORDIC_STOPWORDS
    for filler in ("och", "att", "som", "för", "med", "og", "hva", "hvor", "vilken"):
        assert filler in NORDIC_STOPWORDS


@pytest.mark.parametrize("use_fts5", [True, False])
def test_nordic_diacritic_minimal_pairs_do_not_collide(use_fts5: bool) -> None:
    scope = _scope()
    fts = ScopedFTSIndex(scope, use_fts5=use_fts5, language="nordic")
    try:
        fts.rebuild([_rec("m_far", "Min far bor i Uppsala och kör bil.")])
        # Querying "får" must NOT falsely match "far"!
        assert fts.search(scope, "får", limit=5) == ()
        # Querying "far" MUST match "far".
        hits = fts.search(scope, "far", limit=5)
        assert hits and hits[0].memory_id == "m_far"
    finally:
        fts.close()


@pytest.mark.parametrize("use_fts5", [True, False])
def test_nordic_inflections_match_and_respect_scope(use_fts5: bool) -> None:
    scope_a = _scope("alice")
    scope_b = _scope("bob")
    rec_a = _rec(
        "m_a", "Inställningarna för databaserna sparades lokalt.", scope=scope_a
    )
    rec_b = _rec("m_b", "Inställningarna i annan scope.", scope=scope_b)
    fts = ScopedFTSIndex(scope_a, use_fts5=use_fts5, language="nordic")
    try:
        fts.rebuild([rec_a])
        with pytest.raises(Exception):
            fts.upsert(rec_b)
        hits = fts.search(scope_a, "inställning databas", limit=5)
        assert hits and hits[0].memory_id == "m_a"
        with pytest.raises(Exception):
            fts.search(scope_b, "inställning", limit=5)
    finally:
        fts.close()


@pytest.mark.parametrize("use_fts5", [True, False])
@pytest.mark.parametrize("asked", ["NFC", "NFD"])
@pytest.mark.parametrize("written", ["NFC", "NFD"])
def test_letters_with_separate_marks_are_the_same_letters(
    written: str, asked: str, use_fts5: bool
) -> None:
    scope = _scope()
    fts = ScopedFTSIndex(scope, use_fts5=use_fts5, language="nordic")
    try:
        text = unicodedata.normalize(written, "Mötet är i Malmö.")
        fts.rebuild([_rec("met", text), _rec("not", "Mote i Malmo.")])
        query = unicodedata.normalize(asked, "möte malmö")
        assert [hit.memory_id for hit in fts.search(scope, query, limit=5)] == ["met"]
        assert fts.words(text)[0] == fts.informative_terms(query)[0]
    finally:
        fts.close()


def test_nordic_stemmer_preserves_diacritics_and_normalizes_inflections() -> None:
    assert stem_nordic_token("får") != stem_nordic_token("far")
    assert stem_nordic_token("lån") != stem_nordic_token("lan")
    assert stem_nordic_token("møte") != stem_nordic_token("mote")
    assert stem_nordic_token("katter") == stem_nordic_token("katt")
    assert stem_nordic_token("lösenorden") == stem_nordic_token("lösenord")
    assert stem_nordic_token("inställningarna") == stem_nordic_token("inställning")
    assert stem_nordic_token("sertifikatene") == stem_nordic_token("sertifikat")
    assert stem_nordic_token("brukerne") == stem_nordic_token("bruker")


@pytest.mark.parametrize("use_fts5", [True, False])
def test_nordic_benchmark_eliminates_collisions_and_recovers_morphology(
    use_fts5: bool,
) -> None:
    metrics = evaluate_nordic(use_fts5=use_fts5, language_profile="nordic")
    assert metrics.diacritic_false_collision_pct == 0.0
    assert metrics.minimal_pair_r1_pct == 100.0
    assert metrics.inflection_r1_pct == 100.0
    assert metrics.pure_morphology_r1_pct >= 90.0
    assert metrics.abstention_acc_pct == 100.0


def test_nordic_abstention_on_unanswerable_and_minimal_pair_miss() -> None:
    scope = _scope()
    records = [_rec("m1", "Min far bor i Uppsala och gillar kaffe.")]
    fts = ScopedFTSIndex(scope, use_fts5=True, language="nordic")
    try:
        fts.rebuild(records)
        retriever = HybridRetriever(fusion_mode="convex")
        resp = retriever.retrieve_with_abstention(
            RetrievalRequest(scope=scope, query="Vilka får finns i hagen?", limit=5),
            records,
            fts_index=fts,
        )
        assert resp.abstained is True
    finally:
        fts.close()

"""Contract tests for Wave 2 preference/paraphrase and Nordic tokenization evals."""

from __future__ import annotations

from benchmarks.preference_and_paraphrase_eval import (
    PREFERENCE_CASES,
    evaluate_preferences,
)


def test_preference_corpus_exceeds_legacy_n30_and_separates_modes() -> None:
    assert len(PREFERENCE_CASES) == 60
    assert len({c.case_id for c in PREFERENCE_CASES}) == 60
    report = evaluate_preferences(include_semantic=False)
    assert "retrieval-only, not QA accuracy" in report["metric_scope"]
    modes = report["modes"]
    assert set(modes) == {"plain", "keywords", "multi_query", "keywords+multi_query"}
    assert modes["keywords"]["r5_pct"] > modes["plain"]["r5_pct"]
    assert modes["multi_query"]["r5_pct"] > modes["plain"]["r5_pct"]
    assert modes["keywords+multi_query"]["r5_pct"] >= modes["multi_query"]["r5_pct"]

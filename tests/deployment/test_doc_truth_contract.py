"""Cross-document version, status, test-lane, and benchmark truth contracts.

Prevents the canonical docs (README, ROADMAP, PERFORMANCE, FEATURES, TEST_LANES,
BETA_POLICY) from drifting out of sync with package metadata, CI workflows, or
each other.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import mnemocore
import mnemocore.experimental as experimental

ROOT = Path(__file__).resolve().parents[2]


def _read(relative_path: str) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


def _extract_retrieval_eval_rows(markdown: str) -> dict[str, tuple[str, ...]]:
    """Extract (Recall@1, Recall@5, MRR, Scope, Abstention) per mode from Markdown."""
    rows: dict[str, tuple[str, ...]] = {}
    pattern = re.compile(
        r"^\|\s*`(lexical|hdv|hybrid|hybrid_fts5)`\s*\|"
        r"\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|"
        r"\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|",
        re.MULTILINE,
    )
    for match in pattern.finditer(markdown):
        mode = match.group(1)
        rows[mode] = tuple(match.group(i).strip() for i in range(2, 7))
    return rows


def test_canonical_docs_match_package_version() -> None:
    version = mnemocore.__version__
    readme = _read("README.md")
    roadmap = _read("docs/ROADMAP.md")

    assert f"Package version:** {version}" in readme
    assert f"Version: {version}" in roadmap
    assert f"## Current Status (`v{version}`)" in roadmap


def test_install_lines_name_this_version_and_no_database_in_the_project() -> None:
    """People copy these lines: an old pin reads another database than the plugins."""
    pages = (
        "README.md",
        "spaces/hf_demo/README.md",
        "spaces/hf_demo/app.py",
        "spaces/hf_static/README.md",
        "spaces/hf_static/index.html",
    )
    for page in pages:
        text = _read(page)
        pins = set(re.findall(r"mnemocore==([\w.]+)", text))
        assert pins == {mnemocore.__version__}, page
        assert "./memory.db" not in text, page
        assert "mnemocore_v3.db" not in text, page


def test_install_lines_in_the_guides_are_pinned_to_this_version() -> None:
    """Without a version, uvx can go on using a stored one that reads another database."""
    for page in (
        "docs/AGENT_MEMORY_INTEGRATIONS.md",
        "integrations/README.md",
        "examples/mnemocore_demo.py",
    ):
        text = _read(page)
        pins = set(re.findall(r"mnemocore==([\w.]+)", text))
        assert pins == {mnemocore.__version__}, page
        assert not re.search(r"""--from"?,? "?mnemocore[" ]""", text), page


def test_export_surface_counts_match_code() -> None:
    stable_count = len(mnemocore.__all__)
    exp_count = len(experimental.__all__)
    readme = _read("README.md")
    features = _read("docs/FEATURES.md")

    assert f"{stable_count} names exported from `mnemocore`" in readme
    assert f"len(mnemocore.__all__) == {stable_count}" in features
    assert f"{exp_count} names" in readme
    assert f"({exp_count} names)" in features
    assert f"len(mnemocore.experimental.__all__) == {exp_count}" in _read("docs/API.md")


def test_stability_policy_does_not_contradict_production_classifier() -> None:
    pyproject = _read("pyproject.toml")
    features = _read("docs/FEATURES.md")
    beta_policy = _read("docs/BETA_POLICY.md")

    assert "Development Status :: 5 - Production/Stable" in pyproject
    assert "The whole project is also covered by the [Beta Policy]" not in features
    assert "published as a **beta / development preview**" not in beta_policy
    assert "historical" in beta_policy.lower()


def test_performance_and_readme_agree_on_benchmarks_and_retrieval_only_scope() -> None:
    readme = _read("README.md")
    perf = _read("docs/PERFORMANCE.md")

    # PERFORMANCE.md must not contradict README/CHANGELOG by denying offline retrieval replays.
    assert "No public LongMemEval or LoCoMo numbers exist yet" not in perf
    assert "retrieval-only, not qa accuracy" in readme.lower()
    assert "retrieval-only, not qa accuracy" in perf.lower()
    assert "end-to-end qa" in perf.lower()

    # Deterministic synthetic retrieval_eval table must match between README and PERFORMANCE.
    readme_rows = _extract_retrieval_eval_rows(readme)
    perf_rows = _extract_retrieval_eval_rows(perf)
    expected_modes = {"lexical", "hdv", "hybrid", "hybrid_fts5"}
    assert set(readme_rows) == expected_modes
    assert set(perf_rows) == expected_modes
    assert readme_rows == perf_rows


def test_test_lanes_matches_ci_test_v3_selection() -> None:
    ci = _read(".github/workflows/ci.yml")
    lanes = _read("docs/TEST_LANES.md")
    readme = _read("README.md")

    # Every benchmark test module executed in CI test-v3 must be documented in TEST_LANES.
    ci_bench_tests = set(re.findall(r"benchmarks/test_[a-z0-9_]+\.py", ci))
    assert ci_bench_tests
    for mod in sorted(ci_bench_tests):
        assert mod in lanes, (
            f"{mod} runs in ci.yml but is missing from docs/TEST_LANES.md"
        )

    # Guard against stale pre-v7.1.0 count.
    assert "1,462" not in lanes
    assert "1,462" not in readme


def test_documented_synthetic_retrieval_table_matches_code() -> None:
    script = ROOT / "benchmarks" / "retrieval_eval.py"
    spec = importlib.util.spec_from_file_location("retrieval_eval_contract", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["retrieval_eval_contract"] = module
    try:
        spec.loader.exec_module(module)
        report = module.evaluate_retrieval(
            modes=("lexical", "hdv", "hybrid", "hybrid_fts5"),
            repeat=1,
        )
    finally:
        sys.modules.pop("retrieval_eval_contract", None)

    if not report.fts5_available:
        return

    actual = {
        m.mode: (
            f"{m.recall_at_1:.1f}%",
            f"{m.recall_at_5:.1f}%",
            f"{m.mrr:.3f}",
            f"{m.scope_isolation:.1f}%",
            f"{m.abstention_accuracy:.1f}%",
        )
        for m in report.mode_metrics
    }
    assert _extract_retrieval_eval_rows(_read("README.md")) == actual
    assert _extract_retrieval_eval_rows(_read("docs/PERFORMANCE.md")) == actual

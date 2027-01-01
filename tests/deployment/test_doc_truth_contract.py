"""Cross-document version, status, test-lane, and benchmark truth contracts.

Prevents the canonical docs (README, ROADMAP, PERFORMANCE, FEATURES, TEST_LANES,
BETA_POLICY) from drifting out of sync with package metadata, CI workflows, or
each other.
"""

from __future__ import annotations

import importlib.util
import json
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


def test_canonical_docs_and_manifests_match_package_version() -> None:
    version = mnemocore.__version__
    readme = _read("README.md")
    roadmap = _read("docs/ROADMAP.md")
    server = json.loads(_read("server.json"))

    assert f"Package version:** {version}" in readme
    assert f"Version: {version}" in roadmap
    assert f"## Current Status (`v{version}`)" in roadmap
    assert server["version"] == version
    assert server["packages"][0]["version"] == version
    arguments = server["packages"][0]["runtimeArguments"]
    assert [arg["value"] for arg in arguments if arg.get("name") == "--from"] == [
        f"mnemocore=={version}"
    ]


def test_extension_manifests_launch_the_matching_read_only_server() -> None:
    version = mnemocore.__version__
    for path in (
        ".claude-plugin/plugin.json",
        ".codex-plugin/plugin.json",
        "gemini-extension.json",
    ):
        manifest = json.loads(_read(path))
        assert manifest["version"] == version, path
        server = manifest["mcpServers"]["mnemocore"]
        assert server["command"] == "uvx", path
        args = server["args"]
        assert args[:3] == ["--from", f"mnemocore=={version}", "mnemocore-mcp"], path
        assert "--allow-write" not in args and "--allow-export" not in args, path


def test_export_surface_counts_match_code() -> None:
    stable_count = len(mnemocore.__all__)
    exp_count = len(experimental.__all__)
    readme = _read("README.md")
    features = _read("docs/FEATURES.md")

    assert f"{stable_count} names exported from `mnemocore`" in readme
    assert f"len(mnemocore.__all__) == {stable_count}" in features
    assert f"{exp_count} names" in readme
    assert f"({exp_count} names)" in features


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

"""Cross-document version, status, test-lane, and benchmark truth contracts.

Prevents the canonical docs (README, ROADMAP, PERFORMANCE, FEATURES, TEST_LANES,
BETA_POLICY) from drifting out of sync with package metadata, CI workflows, or
each other.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import re
import sys
from pathlib import Path

import mnemocore
import mnemocore.experimental as experimental
from mnemocore.cli.v3_cli import build_parser
from mnemocore.hybrid.retrieval import DEFAULT_KIND_HALF_LIVES_DAYS
from mnemocore.mcp import v3_stdio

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

    jobs = set(re.findall(r"^  ([a-z0-9-]+):$", ci.split("\njobs:\n")[1], re.MULTILINE))
    assert {"lint", "test-v3", "build-status"} <= jobs
    assert {job for job in jobs if f"(`{job}`)" not in lanes} == set()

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


def test_method_tables_name_every_parameter() -> None:
    api = _read("docs/API.md")
    table = api[api.index("| Category | Methods |") :].split("\n\n")[0]
    documented = re.findall(r"`([a-z_]+)\((.*?)\)(?: ->[^`]*)?`", table)
    assert len(documented) > 25
    for name, arguments in documented:
        # A comma inside brackets belongs to a default value.
        parts = re.split(r",(?![^(]*\))", arguments)
        names = [re.split(r"[=:]", part.strip())[0] for part in parts]
        names = [part for part in names if part not in ("", "*")]
        for owner in (mnemocore.AgentMemory, mnemocore.SyncAgentMemory):
            signature = inspect.signature(getattr(owner, name))
            actual = [part for part in signature.parameters if part != "self"]
            assert names == actual, f"{owner.__name__}.{name}"


def test_option_tables_of_the_cli_are_complete() -> None:
    root = build_parser()
    commands = next(
        action.choices
        for action in root._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    shared = {option for action in root._actions for option in action.option_strings}
    checked = 0
    for section in re.split(r"^##+ ", _read("docs/CLI.md"), flags=re.MULTILINE):
        heading = re.match(r"`([a-z-]+)`\n", section)
        # The options of the server stand in the generated command table.
        if heading is None or "| Option |" not in section or heading[1] == "mcp":
            continue
        for action in commands[heading[1]]._actions:
            if action.option_strings and not shared & set(action.option_strings):
                checked += 1
                assert action.option_strings[0] in section, heading[1]
    assert checked > 30


def test_every_environment_variable_is_documented() -> None:
    page = _read("docs/CONFIGURATION.md")
    names: set[str] = set()
    for source in (ROOT / "src").rglob("*.py"):
        names.update(
            re.findall(
                r'"(MNEMOCORE_[A-Z_]*[A-Z])"', source.read_text(encoding="utf-8")
            )
        )
    assert {"MNEMOCORE_DB", "MNEMOCORE_TIMEZONE"} <= names
    assert {name for name in names if f"| `{name}` |" not in page} == set()


def test_documented_limits_match_the_code() -> None:
    api = _read("docs/API.md")
    low, high = v3_stdio.MIN_TOTAL_CHARS, v3_stdio.MAX_CALLER_TOTAL_CHARS
    assert f"(default {v3_stdio.DEFAULT_MAX_TOTAL_CHARS:,}; {low:,} to {high:,})" in api

    table = _read("docs/V3_HYBRID_RUNTIME.md")
    for kind, days in DEFAULT_KIND_HALF_LIVES_DAYS.items():
        if days is not None:
            assert f"| `{kind}` | `{days}` days |" in table, kind


def test_commands_in_the_readme_can_be_typed() -> None:
    """A shortened id ends in an ellipsis, which no command accepts."""
    commands = re.findall(r"^\$ .+$", _read("README.md"), re.MULTILINE)
    assert len(commands) >= 5
    assert [command for command in commands if "…" in command] == []


def test_http_example_does_not_teach_a_token_that_can_be_guessed() -> None:
    guide = _read("docs/AGENT_MEMORY_INTEGRATIONS.md")
    assert "StaticTokenScopeAuthorizer(" in guide
    assert "tenant_id}:{" not in guide

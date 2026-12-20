"""Contract tests for the offline source-revision staleness eval (no network)."""

from __future__ import annotations

import io
import json
import re
from contextlib import redirect_stdout
from dataclasses import asdict
from typing import Any

import pytest

from benchmarks import source_revision_eval
from benchmarks.source_revision_eval import (
    STRATEGIES,
    Derive,
    Probe,
    Quarantine,
    Remember,
    Revalidate,
    SourceRevisionReport,
    Supersede,
    build_cases,
    dataset_rows,
    run_source_revision_eval,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
EXPECTED_CASES = (
    "fresh_chain_control",
    "aba_depth1_handoff",
    "aba_depth2_checklist",
    "bravo_control",
    "port_swap",
    "revalidate_sibling",
    "quarantined_ancestor",
    "repeat_consistency_control",
    "post_review_move_7070",
)


@pytest.fixture(scope="module")
def report() -> SourceRevisionReport:
    return run_source_revision_eval()


def _probes(report: SourceRevisionReport, case_id: str) -> list[Any]:
    [case] = [case for case in report.cases if case.case_id == case_id]
    return list(case.probes)


def _main(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    with redirect_stdout(out):
        code = source_revision_eval.main(list(argv))
    return code, out.getvalue()


def test_case_list_is_fixed_and_every_case_passes(report: SourceRevisionReport):
    assert tuple(case.case_id for case in report.cases) == EXPECTED_CASES
    assert report.passed is True
    assert report.cases_passed == report.cases_total == len(EXPECTED_CASES)
    assert all(case.probes for case in report.cases)


def test_mnemocore_is_exact_and_beats_both_text_only_strategies(
    report: SourceRevisionReport,
):
    total = sum(len(case.probes) for case in report.cases)
    assert set(report.scores) == set(STRATEGIES)
    assert report.scores["mnemocore"].correct == report.scores["mnemocore"].total
    assert report.scores["mnemocore"].accuracy == 1.0
    for baseline in ("text_diff", "value_presence", "latest_row_only"):
        assert report.scores[baseline].total == total
        assert report.scores[baseline].correct < total


def test_each_case_scores_its_baseline_defeating_property(
    report: SourceRevisionReport,
):
    # ABA returns the text to its original value: both text-only strategies
    # read the notes as fresh, only the id/revision verdict flags them.
    for case_id in ("aba_depth1_handoff", "aba_depth2_checklist"):
        [probe] = _probes(report, case_id)
        assert probe.expected_stale is True
        assert probe.mnemocore_correct is True
        assert probe.marker_rendered is True
        assert probe.stale_source_roles == ("atlas.fact",)
        assert probe.text_diff_correct is False
        assert probe.value_presence_correct is False

    # A port swap keeps every port in use: value lookups miss it, and the
    # verdict names each chain's own root, never the other service.
    for probe in _probes(report, "port_swap"):
        assert probe.mnemocore_correct is True
        assert probe.value_presence_correct is False
        service = probe.memory_role.split(".")[0]
        assert probe.stale_source_roles == (f"{service}.fact",)

    # Quarantine leaves the text unchanged.
    for probe in _probes(report, "quarantined_ancestor"):
        assert probe.mnemocore_correct is True
        assert probe.text_diff_correct is False

    # Revalidation is per note: identical text cannot tell the siblings apart.
    after_revalidate = {
        p.memory_role: p
        for p in _probes(report, "revalidate_sibling")
        if p.probe_id == "after_revalidate"
    }
    assert after_revalidate["atlas.checklist"].mnemocore_stale is False
    sibling = after_revalidate["atlas.checklist.sibling"]
    assert sibling.mnemocore_stale is True
    assert sibling.text_diff_correct is False
    assert sibling.value_presence_correct is False
    retriggered = [
        p
        for p in _probes(report, "revalidate_sibling")
        if p.probe_id == "after_new_revision"
    ]
    assert retriggered and all(p.mnemocore_stale is True for p in retriggered)

    # Cheater latest_row_only baseline fails ABA, port_swap, and quarantine.
    for case_id in ("aba_depth1_handoff", "aba_depth2_checklist"):
        [probe] = _probes(report, case_id)
        assert probe.latest_row_only_correct is False
    for probe in _probes(report, "quarantined_ancestor"):
        assert probe.latest_row_only_correct is False

    # Repeat consistency control: identical passes yield identical verdicts.
    repeat_probes = _probes(report, "repeat_consistency_control")
    pass1 = [
        (p.memory_role, p.mnemocore_stale, p.marker_rendered)
        for p in repeat_probes
        if p.probe_id == "repeat_pass_1"
    ]
    pass2 = [
        (p.memory_role, p.mnemocore_stale, p.marker_rendered)
        for p in repeat_probes
        if p.probe_id == "repeat_pass_2"
    ]
    assert pass1 and pass1 == pass2

    # Post-review move to 7070 flips both handoff and checklist back to stale (no / no).
    post_move = [
        p
        for p in _probes(report, "post_review_move_7070")
        if p.probe_id == "after_post_review_move_7070"
    ]
    assert len(post_move) == 2
    assert all(
        p.expected_stale is True and p.mnemocore_stale is True for p in post_move
    )


def test_controls_have_no_false_positives_for_any_strategy(
    report: SourceRevisionReport,
):
    controls = _probes(report, "fresh_chain_control") + [
        p for p in _probes(report, "bravo_control") if p.probe_id == "atlas_unaffected"
    ]
    assert controls
    for probe in controls:
        assert probe.expected_stale is False
        assert probe.mnemocore_stale is False
        assert probe.marker_rendered is False
        assert probe.text_diff_correct and probe.value_presence_correct


def test_aba_verdicts_do_not_depend_on_ancestors_being_in_the_pack(
    report: SourceRevisionReport,
):
    budgeted = {
        case.case_id: case
        for case in build_cases()
        if any(isinstance(op, Probe) and op.must_exclude for op in case.operations)
    }
    assert set(budgeted) == {"aba_depth1_handoff", "aba_depth2_checklist"}
    for case in report.cases:
        if case.case_id in budgeted:
            assert case.ancestors_excluded is True
            assert all(p.visible for p in case.probes)


def test_report_json_is_deterministic_and_free_of_memory_ids(
    report: SourceRevisionReport,
):
    first = json.dumps(asdict(report), sort_keys=True)
    second = json.dumps(asdict(run_source_revision_eval()), sort_keys=True)
    assert first == second
    assert not _UUID.search(first)


def test_dataset_rows_are_engine_agnostic_and_well_formed():
    rows = dataset_rows()
    assert [row["case_id"] for row in rows] == list(EXPECTED_CASES)
    allowed_ops = {
        cls.__name__.lower()
        for cls in (Remember, Derive, Supersede, Quarantine, Revalidate, Probe)
    }
    for row in rows:
        assert json.loads(json.dumps(row)) == row
        assert row["description"]
        defined: set[str] = set()
        for op in row["operations"]:
            assert op["op"] in allowed_ops
            referenced = [
                *op.get("sources", []),
                *op.get("budget_for", []),
                *op.get("must_exclude", []),
                *(e["role"] for e in op.get("expected", [])),
            ]
            if op["op"] in ("supersede",):
                referenced.append(op["predecessor"])
            if op["op"] in ("quarantine", "revalidate"):
                referenced.append(op["role"])
            assert set(referenced) <= defined, (row["case_id"], op)
            if op["op"] in ("remember", "derive", "supersede"):
                assert op["role"] not in defined
                defined.add(op["role"])
            assert "8080" not in json.dumps(op)


def test_main_emits_markdown_json_and_dataset_jsonl():
    code, markdown = _main()
    assert code == 0
    assert "Source-Revision Staleness Eval" in markdown
    assert "| `mnemocore` | 26/26 | 0 | 100.0% |" in markdown
    assert "Can't tell rule" in markdown
    assert "`latest_row_only`" in markdown

    code, out = _main("--json")
    assert code == 0
    payload = json.loads(out)
    assert payload["passed"] is True
    assert payload["suite_kind"] == "synthetic_deterministic_eval"

    code, out = _main("--dataset-jsonl")
    assert code == 0
    assert [json.loads(line) for line in out.splitlines()] == dataset_rows()


def test_main_fails_when_read_time_verdicts_are_unavailable(monkeypatch):
    """Without lineage verdicts the eval must fail, not silently pass."""

    async def no_verdicts(self, scope, memory_ids, **kwargs):
        return {}

    monkeypatch.setattr(SQLiteMemoryStore, "source_revisions", no_verdicts)
    report = run_source_revision_eval()
    assert report.passed is False
    assert report.scores["mnemocore"].accuracy < 1.0
    code, _ = _main()
    assert code == 1

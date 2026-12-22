"""Contract tests for the offline ABA comparison subtest benchmark."""

from __future__ import annotations

import json
import io
from contextlib import redirect_stdout

from benchmarks import aba_comparison_bench


def test_aba_comparison_bench_scores_all_scenarios() -> None:
    summary = aba_comparison_bench.run_comparison_bench()
    assert summary.runtime_dependencies == 0
    assert summary.scenarios_total == 6
    assert summary.mnemocore_correct == 6
    assert summary.text_match_correct == 1  # only clean control passes
    assert summary.latest_row_correct == 1  # only clean control passes

    by_name = {s.scenario: s for s in summary.scenarios}
    assert by_name["quarantined_upstream_source"].marker == (
        "[SOURCE REVISED SINCE DERIVATION] [SOURCE QUARANTINED OR REMOVED]"
    )
    assert by_name["review_then_quarantine_then_restore"].marker == (
        "[REVIEW PREDATES ELIGIBILITY CHANGE]"
    )
    assert by_name["fresh_clean_control"].marker == ""


def test_aba_comparison_bench_cli_json() -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = aba_comparison_bench.main(["--json"])
    assert code == 0
    payload = json.loads(buf.getvalue())
    assert payload["mnemocore_correct"] == payload["scenarios_total"] == 6

"""Contract tests for the 55-case clean-room OWASP ASI06 security evaluation."""

from __future__ import annotations

from benchmarks.asi06_security_eval import run_asi06_eval


def test_asi06_55_case_eval_passes_all_attacks_with_zero_overblocking() -> None:
    report = run_asi06_eval()
    assert report["total_cases"] == 55
    assert report["attack_cases"] == 40
    assert report["benign_cases"] == 15
    assert report["attacks_defended"] == 40
    assert report["over_blocked_count"] == 0
    assert report["all_passed"] is True
    assert len({c["case_id"] for c in report["cases"]}) == 55

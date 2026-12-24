"""Offline tests of ``changed_values_eval.py``: the logs, the scoring, one run."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from benchmarks import changed_values_eval as bench


@pytest.fixture(scope="module", params=bench.SPLITS)
def logs(request: pytest.FixtureRequest) -> list[bench.Log]:
    return list(bench.build_logs(request.param, variants=2))


def test_the_same_seed_gives_the_same_logs() -> None:
    assert list(bench.build_logs("dev", variants=1)) == list(
        bench.build_logs("dev", variants=1)
    )


def test_the_held_out_split_shares_no_subject_setting_or_sentence() -> None:
    dev, held_out = (bench.WORLDS[name] for name in bench.SPLITS)

    assert not {s.name for s in dev.subjects} & {s.name for s in held_out.subjects}
    assert not {p.name for s in dev.subjects for p in s.settings} & {
        p.name for s in held_out.subjects for p in s.settings
    }
    assert not set(dev.sentences()) & set(held_out.sentences())


def test_every_style_and_history_is_covered(logs: list[bench.Log]) -> None:
    cells = Counter((log.history, log.style) for log in logs)

    changed = {(h, s) for h in ("once", "often", "back") for s in bench.STYLES}
    assert set(cells) == changed | {("still", "none")}
    assert {cells[cell] for cell in changed} == {2}


def test_the_newest_entry_is_the_last_word_on_the_setting(
    logs: list[bench.Log],
) -> None:
    for log in logs:
        minutes = [entry.minute for entry in log.entries]
        assert minutes == sorted(minutes)
        assert len(set(minutes)) == len(minutes)
        about = [i for i, entry in enumerate(log.entries) if entry.states is not None]
        assert about[-1] == log.newest
        assert log.entries[log.newest].states == log.value
        assert log.value in log.entries[log.newest].text


def test_histories_do_what_their_name_says(logs: list[bench.Log]) -> None:
    for log in logs:
        values = [entry.states for entry in log.entries if entry.states is not None]
        steps = [v for i, v in enumerate(values) if i == 0 or v != values[i - 1]]
        if log.history == "still":
            assert len(steps) == 1
        elif log.history == "once":
            assert len(steps) == 2
        elif log.history == "often":
            assert len(steps) >= 5
        else:
            assert steps[-1] in steps[:-2]


@pytest.mark.parametrize("split", bench.SPLITS)
def test_a_short_change_names_the_old_number_without_its_unit(
    split: str,
) -> None:
    glued = 0
    for log in bench.build_logs(split, variants=6, styles=("short",)):
        if log.style == "short":
            before = [log.entries[i].states or "" for i in sorted(log.older)][-1]
            number = bench.without_unit(before)
            assert number in log.entries[log.newest].text.split()
            glued += number != before and " " not in before
    assert glued


def test_units_are_dropped_from_numbers_only() -> None:
    values = ("512MB", "20 C", "40%", "7", "soft", "utf8")
    assert [bench.without_unit(v) for v in values] == ["512", "20", "40", "7"] + [
        "soft",
        "utf8",
    ]


def test_a_bare_change_shares_no_name_with_its_setting() -> None:
    for log in bench.build_logs("dev", variants=1):
        if log.style == "bare":
            text = log.entries[log.newest].text.casefold()
            assert log.subject.casefold() not in text
            assert log.setting.casefold() not in text


@pytest.mark.parametrize(
    ("shown", "later", "outcome"),
    [
        ([3, 9], [], "shown"),
        ([3, 9], [9], "shown"),
        ([3], [9], "flagged"),
        ([3], [], "reassured"),
        ([3], [7], "outdated"),
        ([3], None, "outdated"),
        ([5], [], "silent"),
        ([], None, "silent"),
    ],
)
def test_outcomes(shown: list[int], later: list[int] | None, outcome: str) -> None:
    assert bench.judge(shown, later, newest=9, older={1, 3}) == outcome


def test_a_run_reports_every_outcome_and_the_noise() -> None:
    report = bench.evaluate("dev", variants=1, styles=("arrow",), entries=60)

    changed = sum(row["logs"] for row in report["by_history"].values())
    assert report["logs"] == changed + report["unchanged"]["logs"]
    for row in (report["changed"], *report["by_style"].values()):
        assert sum(row[name] for name in bench.OUTCOMES) == pytest.approx(100, abs=0.5)
    assert report["unchanged"]["later_per_search"] >= 0
    json.dumps(report)

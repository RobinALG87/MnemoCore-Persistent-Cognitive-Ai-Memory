"""Excerpts of long texts: bounded, verbatim, around the match, no split values."""

from __future__ import annotations

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mnemocore.hybrid.snippets import ELLIPSIS, excerpt, share_budget

_FILLER = "nothing of interest happened during this step of the run. " * 60


@pytest.mark.parametrize("before, after", [(1, 9), (5, 5), (9, 1)])
def test_the_match_is_kept_wherever_it_stands(before: int, after: int) -> None:
    fact = "The staging database listens on port 54321 behind the proxy. "
    text = _FILLER * before + fact + _FILLER * after
    shown = excerpt(text, ["staging database port"], 300)
    assert "listens on port 54321 behind" in shown
    assert len(shown) <= 300


def test_a_short_text_is_returned_unchanged() -> None:
    assert excerpt("port 5432", ["nothing"], 80) == "port 5432"


def test_a_later_correction_is_shown_next_to_the_first_value() -> None:
    text = (
        "The retry limit is 3. " + _FILLER + "The retry limit is 5 from now on. "
    ) + _FILLER
    shown = excerpt(text, ["retry limit"], 400)
    assert "limit is 3" in shown
    assert "limit is 5" in shown
    assert shown.index("limit is 3") < shown.index("limit is 5")


def test_a_cut_never_leaves_part_of_a_number() -> None:
    text = " ".join(str(10_000 + n) for n in range(2_000))
    whole = set(text.split())
    for cap in range(80, 200):
        shown = excerpt(text, ["11000"], cap)
        assert set(re.findall(r"\d+", shown)) <= whole


def test_minified_json_is_cut_between_its_parts() -> None:
    rows = [f'{{"service":"s{n}","port":"{20_000 + n}"}}' for n in range(900)]
    shown = excerpt("[" + ",".join(rows) + "]", ["s451 port"], 200)
    assert '"service":"s451","port":"20451"' in shown
    assert set(re.findall(r"\d{4,}", shown)) <= {str(20_000 + n) for n in range(900)}


def test_word_forms_marks_and_identifiers_are_found() -> None:
    nordic = _FILLER + "Nycklarna roteras var 45:e dag. " + _FILLER
    assert "45:e dag" in excerpt(nordic, ["nyckel"], 200, language="nordic")
    marked = _FILLER + "The café closes at 17:45 sharp. " + _FILLER
    assert "17:45" in excerpt(marked, ["cafe"], 200)
    code = _FILLER + "retryLimit = 17; " + _FILLER
    assert "= 17;" in excerpt(code, ["retry"], 200)


@settings(max_examples=200, deadline=None)
@given(
    words=st.lists(
        st.sampled_from(
            ["port", "5432", "1,234.56", '{"port":5432}', "\n", "é", "İ", "x" * 90]
            + ["foo_bar", "--flag=7", "日本語", ELLIPSIS]
        ),
        min_size=1,
        max_size=120,
    ),
    glue=st.sampled_from([" ", ""]),
    query=st.sampled_from(["port", "flag foo", "é", "missing", "the"]),
    cap=st.integers(80, 700),
    language=st.sampled_from(["default", "nordic"]),
)
def test_every_passage_is_verbatim_and_the_cap_holds(
    words: list[str], glue: str, query: str, cap: int, language: str
) -> None:
    text = glue.join(words)
    shown = excerpt(text, [query], cap, language=language)
    assert len(shown) <= max(cap, 0) or shown == text
    for passage in shown.split(f" {ELLIPSIS} "):
        assert passage.strip(f"{ELLIPSIS} ") in text


def test_a_shared_budget_favours_the_best_matches_and_wastes_nothing() -> None:
    caps = share_budget([5_000, 100, 5_000, 5_000], 6_000, floor=200)
    assert caps[1] == 100
    assert caps[0] > caps[2] > caps[3] >= 200
    assert 5_990 <= sum(caps) <= 6_000
    assert share_budget([10, 20], 6_000, floor=200) == [10, 20]

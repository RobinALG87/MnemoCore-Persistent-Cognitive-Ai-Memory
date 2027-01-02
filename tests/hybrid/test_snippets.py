"""Excerpts of long texts: bounded, verbatim, around the match, no split values."""

from __future__ import annotations

import re
import time
import unicodedata
from decimal import Decimal
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mnemocore.hybrid.snippets import (
    ELLIPSIS,
    excerpt,
    focus_passages,
    page_end,
    query_terms,
    share_passages,
    telling_words,
)

_FILLER = "nothing of interest happened during this step of the run. " * 60


@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\\n"])
def test_excerpt_of_removed_call_includes_its_replacement(line_break: str) -> None:
    old = "- send_now(queue, backoff=with_retry)"
    new = "+ dispatch(queue, channel=primary_queue)"
    pair = line_break.join((old, new))
    text = line_break.join(("@@ -19 +19 @@", pair, _FILLER))
    query = "send_now backoff with_retry"
    [shown] = share_passages([text], [query], 89, guarantee_top=1)
    assert pair in shown
    assert len(shown) <= 89
    spans, _ = focus_passages(text, query, 174)
    assert any(pair in text[start:end] for start, end in spans)
    assert sum(end - start for start, end in spans) <= 174


def test_replacement_at_end_is_not_confused_with_a_later_revert() -> None:
    removed = "- route(job, retry=3)\n+ route(job)"
    restored = "- route(job)\n+ route(job, retry=1)"
    log = f"@@ -10 +10 @@\n{removed}\n{_FILLER}\n@@ -12 +12 @@\n{restored}"
    spans, _ = focus_passages(log, "route job retry", 180)
    evidence = [log[start:end] for start, end in spans]
    assert any(removed in part for part in evidence)
    assert any(restored in part for part in evidence)


@pytest.mark.parametrize(
    "lines", ["- a\n- b\n+ c", "- a\n+ b\n+ c", "- a\n+ " + _FILLER]
)
def test_no_single_replacement_for_partial_or_oversized_hunks(lines: str) -> None:
    from mnemocore.hybrid.snippets import _replacements

    assert not list(_replacements("@@ -1,2 +1,2 @@\n" + lines, 95))
    assert not list(_replacements("- plain list\n+ more text", 95))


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


FILLER = "Nothing of interest happened during this step of the day. "


def _shares(texts: list[str], query: str, total: int, **options: Any) -> list[str]:
    return share_passages(texts, [query], total, **options)


def test_a_long_text_with_many_answers_gets_the_room_a_poor_one_leaves() -> None:
    poor = "Atlas was mentioned. " + FILLER * 60
    rich = "".join(f"{FILLER * 8}Atlas port {47_000 + n} is open. " for n in range(6))
    first, second = _shares([poor, rich], "Atlas port", 2_000)
    assert "Atlas was mentioned" in first
    assert all(str(47_000 + n) in second for n in range(6))
    assert len(second) > 2 * len(first)
    assert len(first) + len(second) <= 2_000


def test_every_text_shows_something_even_without_a_match() -> None:
    texts = [FILLER * 50, *(f"Atlas port {n}. {FILLER * 50}" for n in range(30))]
    shares = _shares(texts, "Atlas port", 1_500)
    assert all(shares)
    assert shares[0].startswith("Nothing of interest")
    assert all(f"port {n}." in share for n, share in enumerate(shares[1:]))
    assert max(map(len, shares)) <= 120


def test_room_is_left_empty_rather_than_filled_with_what_does_not_match() -> None:
    text = f"{FILLER * 20}Atlas port 47001 is open. {FILLER * 20}"
    (shown,) = _shares([text], "Atlas port", 2_000)
    assert "47001" in shown
    assert len(shown) < 400


def test_between_equal_passages_the_higher_ranked_text_comes_first() -> None:
    text = f"Atlas port 1. {FILLER * 20}Atlas port 2. {FILLER * 20}Atlas port 3."
    shares = _shares([text] * 4, "Atlas port", 800)
    assert [len(share) for share in shares] == sorted(map(len, shares), reverse=True)
    assert len(shares[0]) > len(shares[-1])


def test_a_slightly_better_passage_far_down_does_not_outweigh_the_first_text() -> None:
    lone = "".join(f"Atlas port {n}. {FILLER * 12}" for n in range(6))
    pairs = "".join(
        f"Atlas port {n}. {FILLER * 2}Atlas port. {FILLER * 9}" for n in range(6)
    )
    first, *_, last = _shares([lone, FILLER, FILLER, pairs], "Atlas port", 1_000)
    assert len(first) > len(last)


def test_each_of_several_questions_gets_room() -> None:
    busy = "".join(
        f"The billing gateway retry limit policy was changed in round {n}. {FILLER * 4}"
        for n in range(40)
    )
    text = f"{busy}{FILLER * 10}Invoices are sent by Hermes. {FILLER * 10}{busy}"
    asked = ["billing gateway retry limit policy", "who sends invoices"]
    (shown,) = share_passages([text], asked, 1_000)
    assert "Hermes" in shown
    assert "billing gateway retry limit policy" in shown


def test_a_question_with_few_words_is_not_crowded_out_by_one_with_many() -> None:
    busy = "".join(
        f"The billing gateway retry limit was {n} in the {n}th policy. {FILLER * 4}"
        for n in range(30)
    )
    notes = "".join(
        f"Invoices note {n}: sent by Hermes{n}. {FILLER * 4}" for n in range(4)
    )
    asked = ["billing gateway retry limit policy", "invoices sent"]
    # The first passage about billing says little; the measure is the best one.
    text = f"The billing desk is open. {FILLER * 6}{busy}{notes}"
    shown = "".join(share_passages([text], asked, 2_400))
    assert sum(f"Hermes{n}" in shown for n in range(4)) >= 3


def test_a_rare_word_of_the_question_counts_more_than_a_common_one() -> None:
    common = "".join(f"{FILLER * 6}The port was checked, round {n}. " for n in range(8))
    text = f"{common}{FILLER * 6}Atlas moved to 47001. {FILLER * 6}{common}"
    (shown,) = _shares([text], "Atlas port", 170)
    assert "47001" in shown


def test_a_match_at_the_end_of_one_text_says_nothing_about_the_next() -> None:
    texts = [f"{FILLER * 20}Atlas port 1.", f"{FILLER * 20}Atlas port 2. {FILLER * 20}"]
    _, second = _shares(texts, "Atlas port", 2_000)
    assert "port 2" in second
    assert second.startswith(ELLIPSIS)


def test_a_passage_next_to_another_match_is_preferred() -> None:
    lone = f"Atlas port seen. {FILLER * 12}"
    pair = f"Atlas port: {FILLER * 3}Atlas port 47001. {FILLER * 12}"
    (shown,) = _shares([pair + lone * 3], "Atlas port", 340)
    assert "47001" in shown


@pytest.mark.parametrize("language", ["default", "nordic"])
def test_the_middle_of_a_text_that_says_the_words_often_is_seen(language: str) -> None:
    talk = "".join(f"The port was up in round {n}. {FILLER * 2}" for n in range(60))
    text = f"{talk}The Atlas port is 47001, not the port of old. {talk}"
    (shown,) = _shares([text], "port of Atlas", 400, language=language)
    assert "47001" in shown
    often = "".join(f"{FILLER}The port in round {n} was open. " for n in range(100))
    (shown,) = _shares([often], "port", 6_000, language=language)
    assert len(shown) > 4_000


def test_short_texts_stay_whole_and_passages_are_verbatim() -> None:
    short = "Atlas port is 8080."
    long = "\n".join(f"Line {n}: Atlas step {n} uses port {n + 100}" for n in range(99))
    kept, cut = _shares([short, long], "Atlas port", 1_000)
    assert kept == short
    for piece in cut.strip(ELLIPSIS).split(f" {ELLIPSIS} "):
        assert piece in long


def test_no_value_is_cut_in_half_between_passages() -> None:
    values = [f"{n}{n + 1}{n + 2}-{'abcdef' * 4}" for n in range(100, 400)]
    text = " ".join(f"atlas {value}" for value in values)
    [share] = _shares([text], "atlas", 900)
    words = share.replace(ELLIPSIS, " ").split()
    assert len(words) > 20
    assert set(words) <= {"atlas", *values}


def test_a_limit_per_text_holds_together_with_the_shared_budget() -> None:
    text = "".join(f"Atlas port {n} is open. {FILLER}" for n in range(200))
    first, second = _shares([text, text], "Atlas port", 5_000, limit=600)
    assert 300 < len(first) <= 600 and 300 < len(second) <= 600


def test_a_later_passage_wins_between_equals() -> None:
    text = f"Atlas port 8080. {FILLER * 20}Atlas port 9090. {FILLER * 20}"
    [share] = _shares([text], "Atlas port", 260)
    assert "9090" in share


FOUR_QUESTIONS = (
    "Which supplier delivers porcelain clay and what does one bag cost",
    "How does the packing team label fragile parcels before courier pickup",
    "Who approved the changed holiday schedule for studio assistants",
    "guest wifi passphrase",
)
FOUR_ANSWERS = (
    "Porcelain clay: supplier Sibelco delivers, one bag cost 14 euro. ",
    "Packing team: label fragile parcels red before courier pickup. ",
    "Ida approved the changed holiday schedule for studio assistants. ",
    "The guest wifi passphrase is heron-42. ",
)


@pytest.mark.parametrize("cut", ["shared", "one"])
def test_every_question_is_looked_for_however_many_words_the_others_have(
    cut: str,
) -> None:
    text = "".join(FILLER * 40 + answer for answer in FOUR_ANSWERS) + FILLER * 40
    if cut == "shared":
        (shown,) = share_passages([text], FOUR_QUESTIONS, 8_000)
    else:
        shown = excerpt(text, FOUR_QUESTIONS, 4_000)
    for word in ("Sibelco", "parcels red", "Ida approved", "heron-42"):
        assert word in shown


def test_a_question_after_many_long_ones_still_counts() -> None:
    long = [" ".join(f"topic{q}word{n}" for n in range(12)) for q in range(5)]
    text = f"{FILLER * 40}The guest wifi passphrase is heron-42. {FILLER * 40}"
    (shown,) = share_passages([text], [*long, "guest wifi passphrase"], 2_000)
    assert "heron-42" in shown


def test_a_word_with_marks_counts_next_to_plain_words() -> None:
    texts = [
        f"{FILLER * 9}Lampan lyser. {FILLER * 9}Lampan i köket är 40 watt. {FILLER * 9}",
        f"{FILLER * 9}The lamp is on. {FILLER * 9}The café lamp uses 40 watt. {FILLER * 9}",
    ]
    assert "40 watt" in excerpt(texts[0], ["lampan köket"], 100)
    assert "40 watt" in excerpt(texts[1], ["lamp cafe"], 100)


SHORT_NOTE = (
    "The kiln was repaired on Monday by Ida. Both elements and the lid gasket are "
    "new, and the draft was measured again. The bill of 4200 kronor is to be paid "
    "before 30 June. Another visit is planned for November, when the glaze course "
    "is over, and until then all shelves should stay in the back room."
)


def test_a_text_is_not_cut_to_save_a_few_words() -> None:
    long = f"{FILLER * 60}The kiln is warm. {FILLER * 60}"
    outer = "  Kiln key is in drawer 3.\n"
    shares = _shares([long, SHORT_NOTE, outer], "kiln", 2_000)
    assert shares[1:] == [SHORT_NOTE, outer]


def test_a_text_with_more_than_a_few_words_beside_the_point_is_cut() -> None:
    long = f"{FILLER * 60}The kiln is warm. {FILLER * 60}"
    medium = f"The kiln is cold. {FILLER * 12}"
    assert len(_shares([long, medium], "kiln", 8_000)[1]) < 400


_WORDS = ["kiln", "shelf", "1040", "a", "\n", ". ", "x" * 63, "y" * 90, "é", "日本語"]


@settings(max_examples=300, deadline=None)
@given(
    texts=st.lists(
        st.lists(st.sampled_from(_WORDS), min_size=1, max_size=90).map(" ".join),
        min_size=1,
        max_size=14,
    ),
    queries=st.lists(
        st.sampled_from(["kiln", "kiln shelf", "1040", "e", "none"]), max_size=3
    ),
    total=st.integers(1_000, 2_500),
    limit=st.one_of(st.none(), st.integers(80, 400)),
)
def test_shares_are_verbatim_marked_and_within_the_limits(
    texts: list[str], queries: list[str], total: int, limit: int | None
) -> None:
    shares = share_passages(texts, ["kiln", *queries], total, limit=limit)
    assert sum(map(len, shares)) <= max(total, 80 * len(texts))
    for text, shown in zip(texts, shares, strict=True):
        assert limit is None or len(shown) <= limit
        assert shown == text or ELLIPSIS in shown
        for passage in shown.split(f" {ELLIPSIS} "):
            assert passage.strip(f"{ELLIPSIS} \n") in text


def test_text_without_spaces_keeps_the_limit_too() -> None:
    assert sum(map(len, _shares(["x" * 500] * 100, "alpha", 8_000))) <= 8_000


def test_a_word_inside_another_word_is_not_the_match() -> None:
    fact, other = "The port is 8080. ", "An important report. "
    for parts in ((fact, other), (other, fact)):
        text = FILLER * 9 + (FILLER * 9).join(parts) + FILLER * 9
        assert "8080" in excerpt(text, ["port"], 100)
        (shown,) = _shares([text], "port", 1_000)
        assert "8080" in shown
        assert "important" not in shown


def test_two_words_between_long_values_are_both_shown() -> None:
    match = "port which is not above the limit"
    text = f"{FILLER * 9}{'a' * 58}/{match}/{'b' * 50} {FILLER * 9}"
    assert match in excerpt(text, ["port limit"], 80)


def test_a_value_is_never_cut_in_small_passages() -> None:
    value = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
    texts = [
        f"Build {n} {'z' * (n % 40)} sha256 {value} is the kiln image. {FILLER * 5}"
        for n in range(100)
    ]
    for shown in _shares(texts, "sha256 of the kiln image", 8_000):
        assert set(re.findall(r"[0-9a-f]{12,}", shown)) <= {value}


@pytest.mark.parametrize("place", ["before", "after"])
def test_a_match_inside_a_path_keeps_the_path(place: str) -> None:
    path = "/srv/studio/ovens/kiln/profiles/night-1040.toml"
    word = "ovens" if place == "after" else "night"
    text = f"{FILLER * 9}Loaded {path} today. {FILLER * 9}"
    for cap in range(80, 140):
        shown = excerpt(text, [word], cap)
        assert path in shown
        assert len(shown) <= cap


@pytest.mark.parametrize("limit", [80, 81, 82, 90, 100])
def test_the_limits_hold_with_the_marks_counted(limit: int) -> None:
    texts = ["y" * n + " alpha. " + "abcdefg hi " * 30 for n in range(1, 101)]
    assert max(map(len, _shares(texts[:20], "alpha", 1_000, limit=limit))) <= limit
    assert sum(map(len, _shares(texts, "alpha", 8_000))) <= 8_000


@pytest.mark.parametrize(
    "written, asked",
    [
        ("Straße", "straße"),
        ("Straße", "strasse"),
        ("\ufb01lter", "filter"),
        ("ko\u0308k", "kök"),
        ("kök", "ko\u0308k"),
        ("ko\u0308ks", "köks"),
    ],
)
def test_other_spellings_are_found_next_to_plain_words(
    written: str, asked: str
) -> None:
    text = f"{FILLER * 9}Lamp on. {FILLER * 9}The {written} lamp: 40 W. {FILLER * 9}"
    assert "40 W" in excerpt(text, [f"lamp {asked}"], 100)
    assert "40 W" in excerpt(text, [asked], 100)


def test_two_spellings_of_a_word_in_one_text_are_both_found() -> None:
    text = f"The strasse is long. {FILLER * 9}The Straße is 40 m. {FILLER * 9}"
    shown = excerpt(text, ["strasse"], 300)
    assert "strasse is long" in shown
    assert "40 m" in shown


def test_a_text_that_starts_with_blank_space_shows_words() -> None:
    text = "\n" + " " * 300 + "| Fuse | Box | " + FILLER * 9
    assert "Fuse" in excerpt(text, ["lamp"], 80)
    assert "Fuse" in _shares([text, FILLER * 40], "lamp", 1_000)[0]


def test_one_whole_path_is_shown_when_two_do_not_fit() -> None:
    first = "/srv/data/archive/2026/kiln-logs/firing"
    second = "cone-report/2026/november/final/version-7.csv"
    text = f"{FILLER * 9}Copy {first} to the shelf {second} now. {FILLER * 9}"
    shown = excerpt(text, ["firing cone"], 80)
    assert first in shown or second in shown
    assert "firing to the shelf cone" in shown

    text = f"{FILLER * 9}Copy {first} {FILLER}to {second} now. {FILLER * 9}"
    for cap in range(80, 100):
        assert second in excerpt(text, ["cone"], cap)

    longer = f"cone-report/{'x' * 40}/{'y' * 9}"
    text = f"{FILLER * 9}Copy {longer} now. {FILLER * 9}"
    assert longer in excerpt(text, ["cone"], 80)
    text = f"{FILLER * 9}Copy {first} to the shelf {longer} now. {FILLER * 9}"
    assert excerpt(text, ["firing cone"], 80).endswith(
        f"{first} to the shelf cone{ELLIPSIS}"
    )


def _parts(text: str, size: int) -> list[str]:
    parts, start = [], 0
    while start < len(text):
        end = page_end(text, start, size)
        parts.append(text[start:end])
        start = end
    return parts


def _cuts(text: str, query: str) -> list[str]:
    """Everything the three ways to shorten a text make of it."""
    shown = [excerpt(text, [query], cap) for cap in range(80, 200)]
    shown += _shares([text] * 4, query, 2_000)
    return shown + _parts(text, 100)


@pytest.mark.parametrize(
    "line, query, value",
    [
        (
            "kiln {n} fetched https://files.eu-north-1.example.com/releases/2026/12/"
            "linux-x86-64/kilnController_v2/config/port/{v}/settings/active.yaml ok\n",
            "kiln port",
            r"\w+",
        ),
        ("/oven/{n}/low/-{v}.5/high/{v}.25", "oven low", r"-?\d+(?:\.\d+)?"),
        ("{v}.5,", "1041", r"\d+(?:\.\d+)?"),
        ("kilnController_max_{v}_", "max", r"[^\W_]+"),
        ("9f86d081884c7d659a2feaa0c55a{v}.", "1041", r"\w+"),
        ("第{n}窑炉温度从今天开始设为{v}度现在正常", "1041", r"\d+"),
    ],
)
def test_long_unbroken_runs_are_cut_between_values(
    line: str, query: str, value: str
) -> None:
    text = "".join(line.format(n=n, v=1_000 + n) for n in range(90))
    whole = set(re.findall(value, text))
    for shown in _cuts(text, query):
        assert set(re.findall(value, shown)) <= whole


@pytest.mark.parametrize(
    "text, query",
    [
        ("defaultHttpClientMaxRetryLimit applies to all workers, timeout 30.", "retry"),
        (
            "defaultHttpClientConnectionMaxRetryLimit applies to all of the workers, "
            "timeout 30.",
            "retry timeout",
        ),
        (
            "Order 2026-1187-0042-7719-5530-8841-9926 was moved to the second of the "
            "three warehouses.",
            "9926 warehouses",
        ),
    ],
)
def test_a_match_of_several_words_does_not_cut_the_first_or_last(
    text: str, query: str
) -> None:
    text = f"{FILLER * 9}{text} {FILLER * 9}"
    whole = set(text.split())
    for cap in range(80, 200):
        shown = excerpt(text, [query], cap)
        assert set(shown.strip(ELLIPSIS).split()) - {ELLIPSIS} <= whole
        assert len(shown) <= cap


def test_a_word_is_found_behind_many_longer_words_that_contain_it() -> None:
    around = "login logger catalog. " * 200
    text = f"{around}The log is at /var/x.txt now. {around}"
    assert "/var/x.txt" in excerpt(text, ["log"], 240)


def test_a_question_of_only_common_words_shows_where_they_stand() -> None:
    text = f"{FILLER * 9}Guidance from WHO says 38.5 degrees. {FILLER * 9}"
    assert "38.5" in excerpt(text, ["WHO"], 200)
    (shown,) = _shares([text], "WHO", 1_000)
    assert "38.5" in shown


def test_common_words_do_not_say_what_a_query_is_about() -> None:
    assert telling_words("who is it") == set()
    assert telling_words("who has the kiln key") == {"kiln", "key"}


@pytest.mark.parametrize("asked", ["NFC", "NFD"])
@pytest.mark.parametrize("written", ["NFC", "NFD"])
def test_letters_with_separate_marks_are_found_in_nordic(
    written: str, asked: str
) -> None:
    text = f"{FILLER * 9}Nästa möte är 14:30. {FILLER * 9}"
    text = unicodedata.normalize(written, text)
    query = unicodedata.normalize(asked, "När är mötet?")
    assert "14:30" in excerpt(text, [query], 200, language="nordic")


def _marked_words(text: str) -> set[str]:
    kinds = ((char, unicodedata.category(char)[0]) for char in text)
    return set("".join(c if kind in "LMN" else " " for c, kind in kinds).split())


@pytest.mark.parametrize(
    "slug",
    [
        "\u05de\u05d3\u05e8\u05d9\u05da-\u05d4\u05e4\u05e2\u05dc\u05d4-"
        "\u05dc\u05ea\u05e0\u05d5\u05e8-\u05e9\u05e8\u05d9\u05e4\u05d4-"
        "\u05e7\u05e8\u05de\u05d9\u05e7\u05d4-\u05d8\u05de\u05e4\u05e8\u05d8"
        "\u05d5\u05e8\u05d4",
        "\u062f\u0644\u064a\u0644_\u062a\u0634\u063a\u064a\u0644_"
        "\u0641\u0631\u0646_\u0627\u0644\u062d\u0631\u0642_\u0644\u0644"
        "\u0633\u064a\u0631\u0627\u0645\u064a\u0643",
        "\u092d\u091f\u094d\u0920\u0940_\u0938\u0902\u091a\u093e\u0932\u0928_"
        "\u0905\u0927\u093f\u0915\u0924\u092e_\u0924\u093e\u092a\u092e\u093e"
        "\u0928",
        "\uac00\ub9c8-\uc6b4\uc601-\uc548\ub0b4\uc11c-\ucd5c\uace0-"
        "\uc628\ub3c4-\uc791\uc5c5-\uc548\uc804-\uc218\uce59",
    ],
    ids=["hebrew", "arabic", "hindi", "korean"],
)
def test_words_of_any_alphabet_are_kept_whole(slug: str) -> None:
    url = f"https://example.org/wiki/{slug}-{slug}"
    text = f"{FILLER * 6}The kiln guide is at {url} and was checked. {FILLER * 9}"
    whole = _marked_words(text)
    for cap in range(100, 500):
        assert _marked_words(excerpt(text, ["kiln guide"], cap)) <= whole, cap
    for size in range(100, 300):
        start = 0
        while start < len(text):
            end = page_end(text, start, size)
            assert _marked_words(text[start:end]) <= whole, size
            start = end


def test_a_letter_is_not_cut_from_its_vowel_sign() -> None:
    thai = "\u0e2d\u0e38\u0e13\u0e2b\u0e20\u0e39\u0e21\u0e34\u0e40\u0e15\u0e32" * 40
    for size in range(100, 200):
        end = page_end(thai, 0, size)
        assert unicodedata.category(thai[end])[0] != "M"


def test_a_name_longer_than_the_excerpt_is_cut_between_its_words() -> None:
    name = (
        "test_recall_returns_nothing_when_the_database_is_missing_and_the_prompt_"
        "contains_only_common_words_or_letters"
    )
    text = f"{FILLER * 9}The flaky test was {name} and it passes. {FILLER * 9}"
    whole = _marked_words(text)
    for cap in range(80, 401):
        shown = excerpt(text, ["flaky database prompt"], cap)
        assert _marked_words(shown) <= whole, cap
        assert len(shown) <= cap


def test_a_match_that_cannot_be_cut_well_still_fills_the_excerpt() -> None:
    digest = "9f86d081884c7d65" * 16
    text = f"{FILLER * 9}The digest is {digest} now. {FILLER * 9}"
    assert len(excerpt(text, [digest], 100)) > 90


def test_share_passages_empty_texts_returns_empty_list() -> None:
    assert share_passages([], ["Atlas port"], 1_000) == []
    assert share_passages([], [], 0) == []


@pytest.mark.parametrize("total", [-5, 0, 1, 2, 3])
def test_share_passages_handles_tiny_or_non_positive_total_cleanly(total: int) -> None:
    texts = [f"Atlas port 8080. {FILLER * 10}", "ok"]
    shares = share_passages(texts, ["Atlas port"], total)
    assert len(shares) == len(texts)
    for text, shown in zip(texts, shares, strict=True):
        assert len(shown) <= max(0, total)
        if shown:
            assert shown == text or ELLIPSIS in shown
            assert shown.strip(f"{ELLIPSIS} ") in text


@pytest.mark.parametrize("limit", [0, 1, 2, 3])
def test_share_passages_handles_tiny_limit_cleanly(limit: int) -> None:
    texts = [f"Atlas port 8080. {FILLER * 10}", "ok"]
    shares = share_passages(texts, ["Atlas port"], 1_000, limit=limit)
    assert len(shares) == len(texts)
    for shown in shares:
        assert len(shown) <= limit


def test_hindi_devanagari_matras_keep_words_intact() -> None:
    query = "नमस्ते डेटाबेस"
    assert len(query_terms([query])[0]) == 2
    assert len(telling_words(query)) == 2
    filler = "यह एक सामान्य परीक्षण वाक्य है। " * 20
    text = f"{filler}नमस्ते डेटाबेस पोर्ट 5432 पर चलता है। {filler}"
    assert "5432" in excerpt(text, [query], 160)
    (shown,) = share_passages([text], [query], 400)
    assert "5432" in shown


def test_vocalized_hebrew_and_arabic_match_plain_text_both_ways() -> None:
    he_voc = "שָׁלוֹם מַסַּד נְתוּנִים"
    he_plain = "שלום מסד נתונים"
    assert query_terms([he_voc]) == query_terms([he_plain])
    he_filler = "שורה רגילה ללא מידע מיוחד כאן. " * 20
    he_text_voc = f"{he_filler}{he_voc} פורט 8080. {he_filler}"
    he_text_plain = f"{he_filler}{he_plain} פורט 8080. {he_filler}"
    assert "8080" in excerpt(he_text_voc, [he_plain], 160)
    assert "8080" in excerpt(he_text_plain, [he_voc], 160)
    assert "8080" in share_passages([he_text_voc], [he_plain], 400)[0]
    assert "8080" in share_passages([he_text_plain], [he_voc], 400)[0]

    ar_voc = "مَرْحَبًا قَاعِدَةُ الْبَيَانَاتِ"
    ar_plain = "مرحبا قاعدة البيانات"
    assert query_terms([ar_voc]) == query_terms([ar_plain])
    ar_filler = "هذا نص عادي للاختبار فقط هنا. " * 20
    ar_text_voc = f"{ar_filler}قَاعِدَةُ الْبَيَانَاتِ منفذ 9090. {ar_filler}"
    ar_text_plain = f"{ar_filler}قاعدة البيانات منفذ 9090. {ar_filler}"
    assert "9090" in excerpt(ar_text_voc, [ar_plain], 160)
    assert "9090" in excerpt(ar_text_plain, [ar_voc], 160)
    assert "9090" in share_passages([ar_text_voc], [ar_plain], 400)[0]
    assert "9090" in share_passages([ar_text_plain], [ar_voc], 400)[0]


_PADDING = "".join(
    f"Routine entry {n}: nothing of note was seen by the crew.\n" for n in range(60)
)


@pytest.mark.parametrize("lines_before", range(0, 12))
@pytest.mark.parametrize(
    "note",
    [
        "## Retry limit\n\n{} attempts\n\n",
        "User: which retry limit do we use here?\n\nAssistant: {} attempts.\n\n",
        "| Retry limit | Region |\n|---|---|\n| {} | eu |\n\n",
        "retry_limit:\n    dev: 1\n    prod: {}\n",
        '"retry_limit": {{\n    "unit": "attempts",\n    "value": {}\n}},\n',
        "Changing the retry limit for all of the services in this region without a "
        "review by the team\nis not allowed ({}).\n",
        "{} attempts.\n\nThat is the retry limit we agreed on.\n\n",
        "Retry limit\nfor dev\n3\nfor prod\n{}\n",
    ],
)
def test_a_value_on_another_line_is_shown_with_its_label(
    note: str, lines_before: int
) -> None:
    before = _PADDING[: 58 * lines_before + 7 * (lines_before > 0)]
    before = before[: before.rfind("\n") + 1]
    values = [str(700 + n) for n in range(10)]
    texts = [before + note.format(value) + _PADDING for value in values]

    shares = share_passages(
        texts,
        ["what is the retry limit"],
        6_000,
        scores=[1 / (1 + 0.15 * n) for n in range(10)],
        guarantee_top=5,
    )

    assert [value in shown for value, shown in zip(values, shares)] == [True] * 10


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Output power\n5 MW\n", "Output power\n5 mW\n"),
        ("Kiln A program\nhold time: 60 min\n", "Kiln B program\nhold time: 60 min\n"),
        ("Program\ndev\n3\nprod\n9\n", "Program\ndev\n9\nprod\n3\n"),
    ],
)
def test_a_text_is_shown_whatever_a_similar_one_says(first: str, second: str) -> None:
    query = "output power of the kiln program"

    shares = _shares([first + _PADDING, second + _PADDING], query, 2_000)

    assert first.strip() in shares[0] and second.strip() in shares[1]


@pytest.mark.parametrize("space", [" ", "\u00a0", "\u202f", "\u2009"])
@pytest.mark.parametrize("before", range(0, 40, 3))
def test_a_number_in_groups_of_three_is_not_cut(space: str, before: int) -> None:
    number = space.join(("1", "250", "000"))
    text = f"{FILLER * 6}Atlas cost {'so ' * before}{number} kr. {FILLER * 6}"

    for size in range(60, 200, 7):
        shown = excerpt(text, ["atlas cost"], size)
        shown += _shares([text, text], "atlas cost", 2 * size)[0]
        assert set(re.findall(rf"\d[\d{space}]*\d|\d", shown)) <= {number}


def test_numbers_beside_each_other_are_cut_between_them() -> None:
    row = " ".join(str(100 + n) for n in range(400))

    for size in range(100, 200):
        shown = excerpt(f"atlas {row}", ["atlas"], size)
        numbers = shown.rstrip(ELLIPSIS).split()[1:]
        assert numbers == row.split()[: len(numbers)]
        assert len(shown) > size - 5


@pytest.mark.parametrize(
    "text, asked",
    [
        (
            "so Budget: https://example.com/verkstad/ugnar/offert?belopp-i-kronor="
            "1 250 000 SEK",
            "budget SEK",
        ),
        (
            "Budget 1 250 000kr/ar-for-verkstadens-nya-ugn-enligt-avtal-med-"
            "leverantoren",
            "budget",
        ),
    ],
)
def test_a_number_next_to_a_long_word_is_not_a_reason_to_cut_either(
    text: str, asked: str
) -> None:
    words = set(re.findall(r"\w+", f"{FILLER} {text}"))
    for before in range(30):
        whole = f"{FILLER * 4}{'so ' * before}{text} {FILLER * 6}"
        for size in range(80, 200, 7):
            for shown in (
                excerpt(whole, [asked], size),
                share_passages([whole, whole], [asked], 2 * size)[0],
            ):
                assert set(re.findall(r"\w+", shown)) <= words | {"so"}, (before, size)


def test_a_long_word_that_grows_when_taken_apart_takes_little_time() -> None:
    # Compare 4N vs N instead of a fixed wall-clock cap: O(n) scales ~4x and
    # stays immune to slow CI runners and coverage line tracing, while O(n^2)
    # scales ~16x and still fails decisively.
    def _run(repeats: int) -> float:
        text = "kiln firing " + "\ufdfa" * repeats
        start = time.perf_counter()
        spans, _ = focus_passages(text, "the firing temperature of the kiln", 400)
        elapsed = time.perf_counter() - start
        assert spans[0][0] == 0
        return elapsed

    _run(200)
    elapsed_small = _run(24_500)
    elapsed_large = _run(98_000)
    assert elapsed_large <= 8.0 * max(elapsed_small, 0.05), (
        f"expected linear scaling (4N <= 8x N), got "
        f"{elapsed_large:.3f}s vs {elapsed_small:.3f}s"
    )


def test_the_better_score_gets_the_room_that_is_left() -> None:
    texts = [f"{name} kiln. " + "Nothing else here. " * 40 for name in "ABC"]

    def shown(scores: list[float] | None) -> list[bool]:
        parts = share_passages(
            texts, ["kiln"], 360, guarantee_top=1, scores=scores, limit=170
        )
        return ["kiln" in part for part in parts]

    assert shown(None) == shown([0.9, 0.8, 0.1]) == [True, True, False]
    assert shown([0.9, 0.1, 0.8]) == [True, False, True]


def test_guarantee_top_and_scores_allocate_competitively() -> None:
    top_docs = [f"Atlas port {8000 + i}. {FILLER * 10}" for i in range(2)]
    unmatched_tail = [f"{FILLER * 10}No match in doc {i}." for i in range(4)]
    shares = share_passages(
        [*top_docs, *unmatched_tail],
        ["Atlas port"],
        600,
        guarantee_top=2,
    )
    assert all(shares[:2])
    assert "8000" in shares[0] and "8001" in shares[1]
    assert shares[2:] == ["", "", "", ""]

    # Tail hit with strong match can still win room when budget permits.
    rich_tail = f"{FILLER * 8}Atlas port 9999 is active. {FILLER * 8}"
    shares_open = share_passages(
        [*top_docs, unmatched_tail[0], rich_tail],
        ["Atlas port"],
        1_200,
        guarantee_top=2,
    )
    assert shares_open[2] == ""
    assert "9999" in shares_open[3]

    # Score weighting boosts a higher-scored hit over a lower-scored hit.
    doc_low = doc_high = "".join(f"Atlas port {n}. {FILLER * 4}" for n in range(6))
    scored = share_passages(
        [doc_low, doc_high],
        ["Atlas port"],
        600,
        scores=[0.1, 0.95],
    )
    assert len(scored[1]) > len(scored[0])

    with pytest.raises(ValueError, match="scores"):
        share_passages(top_docs, ["Atlas"], 500, scores=[1.0])


@settings(max_examples=150, deadline=None)
@given(
    texts=st.lists(
        st.lists(st.sampled_from(_WORDS), min_size=1, max_size=60).map(" ".join),
        min_size=1,
        max_size=10,
    ),
    guarantee_top=st.integers(0, 6),
    total=st.integers(400, 1_500),
    limit=st.one_of(st.none(), st.integers(80, 300)),
)
def test_guarantee_top_preserves_verbatim_and_limit_invariants(
    texts: list[str], guarantee_top: int, total: int, limit: int | None
) -> None:
    scores = [1.0 / (1 + i) for i in range(len(texts))]
    shares = share_passages(
        texts,
        ["kiln", "shelf"],
        total,
        limit=limit,
        scores=scores,
        guarantee_top=guarantee_top,
    )
    assert len(shares) == len(texts)
    for text, shown in zip(texts, shares, strict=True):
        assert limit is None or len(shown) <= limit
        if not shown:
            continue
        assert shown == text or ELLIPSIS in shown
        for passage in shown.split(f" {ELLIPSIS} "):
            assert passage.strip(f"{ELLIPSIS} \n") in text


def test_share_passages_ignores_non_finite_scores() -> None:
    filler = "Unrelated background log entry. " * 25
    texts = [
        f"{filler}Atlas listens on port 8080.{filler}",
        f"{filler}Other note about shelves.{filler}",
    ]
    for bad in (float("inf"), float("-inf"), float("nan")):
        shown = share_passages(texts, ["Atlas port"], 300, scores=[bad, 1.0])
        assert "8080" in shown[0], bad


def test_indic_spacing_vowel_mark_matches_in_excerpt() -> None:
    filler = "unrelated ascii padding sentence here. " * 20
    word = "\u0995\u09cb\u09a1"  # Bengali কোড containing Mc vowel sign U+09CB
    text = f"{filler}{word} 8080 {filler}"
    assert "8080" in excerpt(text, [word], 160)


def test_a_list_goes_on_after_a_match_near_the_end_of_a_passage() -> None:
    items = "".join(f"{n}. Hall number {n} on street {n}.\n" for n in range(1, 10))
    text = f"{FILLER * 6}\nPopular venues for concerts in town\n{items}{FILLER * 6}"

    (shown,) = _shares([text], "popular venues concerts", 1_200)

    assert "Hall number 1" in shown and "Hall number 2" in shown


#: A sentence with a value, and words of it to ask for.
_SCRIPTS = {
    "bengali": (
        "\u09ad\u09be\u099f\u09bf\u09b0 \u09a4\u09be\u09aa\u09ae\u09be\u09a4\u09cd\u09b0\u09be \u09e7\u09e6\u09e7\u09e6 \u09a1\u09bf\u0997\u09cd\u09b0\u09bf\u0964",
        "\u09ad\u09be\u099f\u09bf\u09b0 \u09a4\u09be\u09aa\u09ae\u09be\u09a4\u09cd\u09b0\u09be",
    ),
    "hindi": (
        "\u092d\u091f\u094d\u0920\u0940 \u0915\u093e \u0924\u093e\u092a\u092e\u093e\u0928 1010 \u0921\u093f\u0917\u094d\u0930\u0940 \u0939\u0948\u0964",
        "\u092d\u091f\u094d\u0920\u0940 \u0924\u093e\u092a\u092e\u093e\u0928",
    ),
    "tamil": (
        "\u0b9a\u0bc2\u0bb3\u0bc8\u0baf\u0bbf\u0ba9\u0bcd \u0bb5\u0bc6\u0baa\u0bcd\u0baa\u0ba8\u0bbf\u0bb2\u0bc8 1010 \u0b9f\u0bbf\u0b95\u0bbf\u0bb0\u0bbf.",
        "\u0bb5\u0bc6\u0baa\u0bcd\u0baa\u0ba8\u0bbf\u0bb2\u0bc8",
    ),
    "thai": (
        "\u0e2d\u0e38\u0e13\u0e2b\u0e20\u0e39\u0e21\u0e34\u0e40\u0e15\u0e32 1010 \u0e2d\u0e07\u0e28\u0e32",
        "\u0e2d\u0e38\u0e13\u0e2b\u0e20\u0e39\u0e21\u0e34\u0e40\u0e15\u0e32",
    ),
    "hebrew": (
        "\u05d8\u05b6\u05de\u05b0\u05e4\u05bc\u05b5\u05e8\u05b8\u05d8\u05d5\u05bc\u05e8\u05b7\u05ea \u05d4\u05ea\u05e0\u05d5\u05e8 1010 \u05de\u05e2\u05dc\u05d5\u05ea.",
        "\u05d8\u05de\u05e4\u05e8\u05d8\u05d5\u05e8\u05ea \u05d4\u05ea\u05e0\u05d5\u05e8",
    ),
    "arabic": (
        "\u062f\u064e\u0631\u064e\u062c\u064e\u0629 \u062d\u0631\u0627\u0631\u0629 \u0627\u0644\u0641\u0631\u0646 1010 \u0645\u0626\u0648\u064a\u0629.",
        "\u062f\u0631\u062c\u0629 \u0627\u0644\u0641\u0631\u0646",
    ),
    "chinese": (
        "\u7a91\u7089 \u6e29\u5ea6 1010 \u5ea6\u3002",
        "\u7a91\u7089 \u6e29\u5ea6",
    ),
    "japanese": (
        "\u7aaf\u306e\u6e29\u5ea6 \u30ab\u3099\u30b9 1010 \u5ea6\u3002",
        "\u30ac\u30b9",
    ),
    "korean": (
        "\uac00\ub9c8 \uc628\ub3c4\ub294 1010 \ub3c4\uc785\ub2c8\ub2e4.",
        "\uac00\ub9c8 \uc628\ub3c4\ub294",
    ),
    "vietnamese": (
        "Nhi\u1ec7t \u0111\u1ed9 l\u00f2 nung 1010 \u0111\u1ed9 C.",
        "nhi\u1ec7t \u0111\u1ed9",
    ),
    "greek": (
        "\u0398\u03b5\u03c1\u03bc\u03bf\u03ba\u03c1\u03b1\u03c3\u03af\u03b1 \u03ba\u03b1\u03bc\u03b9\u03bd\u03b9\u03bf\u03cd 1010 C.",
        "\u03b8\u03b5\u03c1\u03bc\u03bf\u03ba\u03c1\u03b1\u03c3\u03b9\u03b1",
    ),
    "turkish": (
        "\u0130\u015flem f\u0131r\u0131n s\u0131cakl\u0131\u011f\u0131 1010 derece.",
        "f\u0131r\u0131n s\u0131cakl\u0131\u011f\u0131",
    ),
}


@pytest.mark.parametrize("stored", ["NFC", "NFD"])
@pytest.mark.parametrize("asked", ["NFC", "NFD"])
@pytest.mark.parametrize("script", _SCRIPTS)
def test_a_value_is_found_in_every_script_and_form(
    script: str, stored: Any, asked: Any
) -> None:
    fact, question = _SCRIPTS[script]
    value = "\u09e7\u09e6\u09e7\u09e6" if script == "bengali" else "1010"
    fact = unicodedata.normalize(stored, fact)
    question = unicodedata.normalize(asked, question)
    text = f"{FILLER * 9}\n{fact}\n{FILLER * 9}"

    first, _ = _shares([text, FILLER * 9], question, 700)
    for shown in (first, excerpt(text, [question], 200)):
        assert value in shown
        assert _marked_words(shown) <= _marked_words(text)


_FAMILY = "\U0001f468\u200d\U0001f469\u200d\U0001f467"
_MIXED = [
    *(fact for fact, _ in _SCRIPTS.values()),
    *(unicodedata.normalize("NFD", fact) for fact, _ in _SCRIPTS.values()),
    _FAMILY,
    "\U0001f1f8\U0001f1ea",
    "e" + "\u0301" * 40,
    "\u0301",
    "\u200d",
    "9" * 80,
    "-1.234.567,89",
    "https://example.org/a/" + "b" * 70 + "?q=1&r=" + "c" * 70,
    "kiln",
    ":",
    "\n",
    "\r\n",
    "\u2028",
    "\x00",
]


@settings(max_examples=300, deadline=None)
@given(
    texts=st.lists(
        st.lists(st.sampled_from(_MIXED), max_size=60).map(" ".join),
        min_size=1,
        max_size=8,
    ),
    queries=st.lists(st.sampled_from(_MIXED), max_size=3),
    scores=st.lists(st.floats() | st.integers(-3, 3), min_size=8),
    total=st.integers(1, 2_000),
    limit=st.none() | st.integers(1, 400),
    top=st.none() | st.integers(0, 9),
    language=st.sampled_from(["default", "nordic"]),
)
def test_no_text_or_score_breaks_the_passages(
    texts: list[str],
    queries: list[str],
    scores: list[float],
    total: int,
    limit: int | None,
    top: int | None,
    language: str,
) -> None:
    options: dict[str, Any] = {
        "limit": limit,
        "scores": scores[: len(texts)],
        "guarantee_top": top,
        "language": language,
    }

    shares = share_passages(texts, queries, total, **options)

    assert shares == share_passages(texts, queries, total, **options)
    assert len(shares) == len(texts)
    for text, shown in zip(texts, shares, strict=True):
        assert limit is None or len(shown) <= limit
        assert len(shown) <= max(total, 80)
        for passage in shown.split(f" {ELLIPSIS} "):
            assert passage.strip(f"{ELLIPSIS} \n") in text


def test_scores_of_any_number_type_give_the_same_passages() -> None:
    texts = [
        f"{FILLER * 6}Atlas port {n}. {FILLER * 6}" * 3 for n in (8080, 9090, 7070)
    ]

    def shares(scores: Any) -> list[str]:
        return share_passages(texts, ["Atlas port"], 900, scores=scores)

    unscored = share_passages(texts, ["Atlas port"], 900)
    tiny = 5e-324
    for nothing in ([0, 0, 0], [-1, -2.5, -tiny], [float("nan")] * 3):
        assert shares(nothing) == unscored
    assert shares([0.9, 0.5, 0.0]) == shares(tuple(map(Decimal, ("0.9", "0.5", "0"))))
    assert shares([tiny, 0, 0]) == shares([1e308, 0, float("nan")])
    for bad in ([True, False, False], [False, False, False]):
        with pytest.raises(TypeError, match="bool"):
            shares(bad)


@pytest.mark.parametrize("max_chars", [-5, 0, 1, 2, 3])
def test_excerpt_terms_handles_tiny_max_chars(max_chars: int) -> None:
    from mnemocore.hybrid.snippets import excerpt_terms

    text = "The kiln firing temperature is 1010 C."
    for passages in (None, 1, 5):
        shown = excerpt_terms(text, [["kiln"]], max_chars, passages=passages)
        assert len(shown) <= max(0, max_chars)
        assert shown != text[:-1]
    assert excerpt_terms(text, [], 1) == ""
    assert excerpt_terms("a", [], 1) == "a"


def test_share_passages_rejected_limit_passage_does_not_demote_identical_peer() -> None:
    # Hit 0 fills its per-hit limit with its best passage; its second passage
    # (shared verbatim with hit 1) is rejected by hit 0's per-hit limit and
    # must NOT poison `seen` to demote hit 1 behind a lower-scoring hit 2.
    best_a = "Alpha zebra primary specification details " + ("word " * 14) + "endA."
    shared = (
        "Alpha shared calibration checklist entry "
        + ("note " * 12)
        + "value=4200 confirmed."
    )
    weaker = "Alpha generic background summary paragraph " + ("info " * 14) + "endC."
    filler = "Unrelated padding line without matches " + ("pad " * 18) + "stop."
    texts = [
        f"{best_a}\n{shared}\n{filler}",
        f"{filler}\n{shared}\n{filler}",
        f"{filler}\n{weaker}\n{filler}",
    ]
    out = share_passages(
        texts,
        ["Alpha zebra calibration"],
        total=320,
        limit=175,
        scores=[1.0, 0.9, 0.4],
        guarantee_top=1,
    )
    assert "value=4200" in out[1]
    assert out[2] == ""


def test_compound_path_survives_length_changing_lowercase_characters() -> None:
    from mnemocore.hybrid.snippets import _locate

    text = "İstanbul note. Check src/billing.py for retry. " + "filler words " * 25
    marks, _ = _locate(
        text, [["src billing py", "src", "billing", "py", "retry"]], nordic=False
    )
    assert any(term == "src billing py" for _, _, term in marks)
    shown = excerpt(text, "src/billing.py retry", 120)
    assert "src/billing.py" in shown

"""Excerpts of long texts: bounded, verbatim, around the match, no split values."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mnemocore.hybrid.snippets import (
    ELLIPSIS,
    excerpt,
    page_end,
    share_passages,
    shared_words,
)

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


def test_common_words_are_not_counted_as_shared() -> None:
    assert shared_words("Who is it? It is what it is.", "who is it") == 0
    assert shared_words("Who has the kiln key?", "who has the kiln key") == 2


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

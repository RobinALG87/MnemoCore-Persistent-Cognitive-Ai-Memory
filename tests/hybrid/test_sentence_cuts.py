"""An excerpt must not part a statement from the words that limit it."""

from __future__ import annotations

import time

import pytest

from mnemocore.hybrid.later import split_sentences
from mnemocore.hybrid.snippets import excerpt, share_passages

FILLER = "The nightly job copies the files and writes one line to the log. "


def _share(text: str, query: str, budget: int) -> str:
    other = FILLER * 20
    texts = [text, other, other]
    return share_passages(
        texts, [query], budget, guarantee_top=1, scores=[1.0, 0.2, 0.1]
    )[0]


FACTS = [
    "The centre title of the niches page is always visible and keeps its place "
    "while the page scrolls, except while a niche is open on a phone.",
    "Retries of the nightly import are allowed at any time of the day for every "
    "customer, but only when the previous run ended without a lock.",
    "Centrumtiteln på nischsidan är alltid synlig och ligger kvar på samma plats "
    "när sidan rullas, utom när en nisch är öppen på en telefon.",
]


@pytest.mark.parametrize("fact", FACTS)
@pytest.mark.parametrize("lead", range(1, 160, 13))
@pytest.mark.parametrize("budget", [160, 300])
def test_an_excerpt_keeps_the_limiting_words(fact: str, lead: int, budget: int) -> None:
    text = FILLER * 4 + "x" * lead + ". " + fact + " " + FILLER * 6
    assert fact in excerpt(text, [" ".join(fact.split()[:4])], budget)


@pytest.mark.parametrize("fact", FACTS)
@pytest.mark.parametrize("lead", range(1, 160, 13))
def test_a_shared_budget_keeps_the_limiting_words(fact: str, lead: int) -> None:
    text = FILLER * 4 + "x" * lead + ". " + fact + " " + FILLER * 6
    assert fact in _share(text, " ".join(fact.split()[:4]), 300)


def test_a_list_label_is_not_left_hanging() -> None:
    lines = [
        f"{n}. Step number {n} moves the files to shelf {n * 7}." for n in range(40)
    ]
    shown = _share("\n".join(lines), "step number 17 shelf", 700)
    for part in shown.split("\u2026"):
        assert not part.rstrip().endswith(tuple(f"\n{n}." for n in range(40)))


def test_an_abbreviation_does_not_end_a_sentence() -> None:
    fact = (
        "Use the small model for short texts, e.g. titles and labels, but not for code."
    )
    text = FILLER * 5 + fact + " " + FILLER * 5
    assert fact in excerpt(text, ["small model short texts"], 240)


def test_japanese_and_chinese_sentences_end_without_a_space() -> None:
    assert split_sentences(
        "ポートは何番？「はい。」と言った。数据库在哪里？！备份呢"
    ) == [
        "ポートは何番？",
        "「はい。」と言った。",
        "数据库在哪里？！",
        "备份呢",
    ]


@pytest.mark.parametrize("budget", [80, 160, 240, 300, 600])
def test_a_longer_sentence_never_breaks_the_limit(budget: int) -> None:
    text = ("alpha " * 30 + "retry limit " + "omega " * 30).strip() + ". "
    assert len(excerpt(text * 6, ["retry limit"], budget)) <= budget


@pytest.mark.parametrize(
    "unit", [".", "b. c", "Foo etc. bar ", ". * ", "\n", " \n", "\t"]
)
def test_cutting_takes_linear_time(unit: str) -> None:
    def seconds(size: int) -> float:
        text = unit * (size // len(unit))
        taken = []
        for _ in range(3):  # The machine can be busy with something else.
            begun = time.perf_counter()
            share_passages([text, text], ["retry limit"], 2_000, guarantee_top=1)
            split_sentences(text)
            taken.append(time.perf_counter() - begun)
        return min(taken)

    assert seconds(80_000) < 40 * max(seconds(8_000), 0.002)

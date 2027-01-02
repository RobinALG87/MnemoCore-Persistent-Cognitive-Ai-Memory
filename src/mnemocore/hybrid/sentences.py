"""Where sentences and lines end, without word lists or language models."""

from __future__ import annotations

import re

#: Japanese and Chinese put no space after a sentence.
_SENTENCE_BOUNDARY_RE = re.compile(
    r"(?<=[.!?;])[ \t]+|\r?\n+"
    "|(?<=[\u3002\uff01\uff1f\uff1b])(?![\u3002\uff01\uff1f\u300d\u300f\u201d])"
)
_LIST_START_RE = re.compile(r"^\d{1,2}[.)]\s")
_VOWELS = frozenset("aeiouyåäöæøàáâãèéêëìíîïòóôõùúûüýÿ")


def is_abbreviation_dot(text: str, dot_pos: int, next_pos: int, seg_start: int) -> bool:
    """Return True when the ``.`` at *dot_pos* is an abbreviation, not a sentence end.

    Purely structural (zero language word lists): keeps multi-period abbreviations
    (``t.ex.``, ``bl.a.``, ``e.g.``, ``i.e.``, ``d.v.s.``, ``a.m.``), initials,
    vowelless short abbreviations (``kl.``, ``nr.``, ``Dr.``, ``vs.``), short
    abbreviations before a non-list digit (``fig. 2``, ``ca. 10``), and mid-sentence
    abbreviations followed by a lowercase word inside a capitalized sentence
    (``... etc. for errors?``) intact, while still splitting after dotted identifiers
    or version numbers at sentence end (``app.config. Next``, ``v2.4.1. Next``).
    """
    # Slices of fixed size: a copy of the rest for every full stop takes quadratic time.
    rest = text[next_pos : next_pos + 8]
    if not rest:
        return False
    tok_start = dot_pos
    while (
        tok_start > max(seg_start, dot_pos - 64)
        and not text[tok_start - 1].isspace()
        and text[tok_start - 1] not in "([\"'«“‘"
    ):
        tok_start -= 1
    token = text[tok_start : dot_pos + 1]
    if len(token) < 2 or not token.endswith("."):
        return False

    # 1. Multi-period short abbreviation (t.ex., bl.a., e.g., i.e., d.v.s., fr.o.m.)
    if token.count(".") >= 2:
        pieces = token[:-1].split(".")
        if all(1 <= len(p) <= 3 and p.isalpha() for p in pieces):
            if len(pieces) >= 3 or (
                any(len(p) <= 2 for p in pieces) and sum(len(p) for p in pieces) <= 4
            ):
                return True
        return False

    stem = token[:-1]
    if not stem.isalpha():
        return False

    first_after = rest[0]
    if not first_after.isalnum():
        return False

    # 2. Single-letter abbreviation / initial (p. 42, s. 12, J. K. Rowling)
    if len(stem) == 1:
        return stem.islower() or first_after.isupper()

    # 3. Vowelless short abbreviation (kl. 14, nr. 5, Dr. Smith, Mrs. Jones, vs. old)
    folded = stem.casefold()
    # Not an acronym or a unit at the end of a sentence (SSH., SQL., kWh.).
    if len(folded) <= 4 and _VOWELS.isdisjoint(folded) and stem[1:].islower():
        return True

    if _LIST_START_RE.match(rest):
        return False

    # 4. Short alphabetic abbreviation before a non-list digit (fig. 2, ca. 10, no. 5)
    if (
        first_after.isdigit()
        and len(folded) <= 6
        and (stem.islower() or len(folded) <= 3)
    ):
        return True

    # 5. Mid-sentence abbreviation before a lowercase word inside a capitalized sentence
    if first_after.islower():
        seg_first = text[seg_start : min(dot_pos, seg_start + 16)].lstrip("([\"'«“‘ \t")
        if seg_first and seg_first[0].isupper():
            return True

    return False


def split_sentences(text: str) -> list[str]:
    """Split *text* into sentences/lines without breaking abbreviations or dotted tokens."""
    if not text:
        return []
    parts: list[str] = []
    seg_start = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(text):
        sep = match.group(0)
        if "\n" not in sep:
            punct_pos = match.start() - 1
            if (
                punct_pos >= seg_start
                and text[punct_pos] == "."
                and is_abbreviation_dot(text, punct_pos, match.end(), seg_start)
            ):
                continue
        part = text[seg_start : match.start()].strip()
        if part:
            parts.append(part)
        seg_start = match.end()
    tail = text[seg_start:].strip()
    if tail:
        parts.append(tail)
    return parts


__all__ = ["is_abbreviation_dot", "split_sentences"]

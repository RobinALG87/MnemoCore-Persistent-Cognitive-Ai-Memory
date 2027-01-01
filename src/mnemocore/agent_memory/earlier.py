"""Find the stored value that a memory just saved probably replaces.

Deterministic and read-only. A statement is read as the words it is about plus
its values: numbers, dates and other typed values (``value_slots.py``), or the
one or two words that end a clause after "is", "=", ":", "to" or an arrow. Two
memories are about the same thing when they share at least ``MIN_SHARED_WORDS``
such words and ``MIN_COVERAGE`` of the shorter one's. Of those that match best,
the newest decides: another value is a hint, the same value is silence.

It is a hint, never a reason to refuse or change a write. It reads what is
stated and not what is meant, so finding nothing proves nothing.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .models import MemoryRecord
from .stopwords import DEFAULT_STOPWORDS, NORDIC_STOPWORDS
from .value_slots import _extract_value_slots

#: How many of the best matches for the new text are worth comparing with it.
EARLIER_CANDIDATES = 16
#: A longer text is a note, not a statement of one value.
MAX_STATEMENT_CHARS = 600
#: How the review commands name a find.
EARLIER_VALUE_REASON = "different_value"
MIN_SHARED_WORDS = 2
MIN_COVERAGE = 0.75

_STOP = DEFAULT_STOPWORDS | NORDIC_STOPWORDS
# Like the stop words, these say nothing about which thing a statement is about.
_TIME = frozenset(
    "now today currently presently updated update nu idag numera uppdaterad".split()
)
_TOKEN_RE = re.compile(r"[^\W_]+(?:[./@:-][^\W_]+)*")
_NAME_RE = re.compile(r"[A-ZÅÄÖ]|\d|[./@:-]")
_CLAUSE_END = r"\s*(?=$|[,;!?)\n]|\.(?:\s|$))"
_WORD = r"[^\s,;:=.!?()]+"
_AFTER_IS_RE = re.compile(
    r"(?:\b(?:is|are|was|were|är|=)\s+|[:=]\s*)"
    rf"(?:(?:{'|'.join(sorted(_TIME))})\s+)*"
    rf"(?P<new>{_WORD}(?:[.@/:-][^\s,;:=!?()]*[^\s,;:=.!?()])?(?:\s+{_WORD})?)"
    rf"{_CLAUSE_END}",
    re.IGNORECASE,
)
_FROM_TO_RE = re.compile(
    r"\b(?:from|från)\s+(?P<old>[^\s,;()]+(?:\s+[^\s,;()]+){0,2}?)\s+(?:to|till)\s+"
    rf"(?P<new>[^\s,;:=!?()]+(?:\s+[^\s,;:=.!?()]+){{0,2}}){_CLAUSE_END}",
    re.IGNORECASE,
)
_ARROW_RE = re.compile(
    r"(?P<old>[^\s,;:=()*]+(?:\s+[^\s,;:=()*]+)?)\s*(?:->|→|=>)\s*"
    r"(?P<new>[^\s,;:=!?()*]+(?:\s+[^\s,;:=.!?()*]+)?)"
)

_Span = tuple[int, int]


@dataclass(frozen=True, slots=True)
class _Statement:
    """What a text is about, and the values it gives."""

    about: frozenset[str]
    #: The words of *about* that look like names, paths or numbers.
    names: frozenset[str]
    #: The last value of each shape.
    values: dict[str, str]
    one_value: bool


def _fold(word: str) -> str:
    plural = len(word) > 3 and word.isalpha() and word.endswith("s")
    return word[:-1] if plural and not word.endswith(("ss", "us", "is")) else word


def _overlaps(span: _Span, others: Iterable[_Span]) -> bool:
    return any(start < span[1] and end > span[0] for start, end in others)


def _read_values(
    text: str, tokens: Sequence[re.Match[str]]
) -> tuple[dict[_Span, tuple[str, str]], list[_Span]]:
    """Return ``(shape, value)`` by place, and where values that are gone stand."""
    found = {
        (slot.start, slot.end): (slot.shape, slot.value)
        for slot in _extract_value_slots(text, _STOP)
        # "us-east-1" is one name, not the number 1.
        if not any(token.start() < slot.start < token.end() for token in tokens)
    }
    gone: list[_Span] = []
    for match in (*_FROM_TO_RE.finditer(text), *_ARROW_RE.finditer(text)):
        gone.append(match.span("old"))
        words = [w.casefold() for w in _TOKEN_RE.findall(match["new"])]
        words = [_fold(word) for word in words if word not in _STOP]
        if words and not _overlaps(match.span("new"), found):
            found[match.span("new")] = ("word", " ".join(words))
    found = {span: value for span, value in found.items() if not _overlaps(span, gone)}
    for match in _AFTER_IS_RE.finditer(text):
        words = [w.casefold() for w in _TOKEN_RE.findall(match["new"])]
        if (
            words
            and not any(word in _STOP for word in words)
            and not _overlaps(match.span("new"), (*gone, *found))
        ):
            found[match.span("new")] = ("word", " ".join(map(_fold, words)))
    return dict(sorted(found.items())), gone


def _read(text: str) -> _Statement:
    tokens = list(_TOKEN_RE.finditer(text))
    values, gone = _read_values(text, tokens)
    about: set[str] = set()
    names: set[str] = set()
    for position, token in enumerate(tokens):
        raw = token[0]
        word = raw.casefold()
        if word in _STOP or word in _TIME or _overlaps(token.span(), (*values, *gone)):
            continue
        word = _fold(word)
        about.add(word)
        starts_sentence = (
            not position or text[: token.start()].rstrip()[-1:] in ".!?:;\n"
        )
        if _NAME_RE.search(raw[1:]) or (raw[0].isupper() and not starts_sentence):
            names.add(word)
    return _Statement(
        frozenset(about), frozenset(names), dict(values.values()), len(values) == 1
    )


def _coverage(new: _Statement, old: _Statement) -> float:
    return len(new.about & old.about) / min(len(new.about), len(old.about))


def _are_siblings(new: _Statement, old: _Statement) -> bool:
    """Whether both have such a value, and each a name that the other has not."""
    return bool(
        new.values.keys() & old.values.keys()
        and new.names - old.about
        and old.names - new.about
    )


def _compare(new: _Statement, old: _Statement) -> tuple[float, bool] | None:
    """Return how much they share and whether the value differs.

    ``None``: they are not about the same thing, or their values do not compare.
    """
    shared = new.about & old.about
    if len(shared) < MIN_SHARED_WORDS:
        return None
    coverage = _coverage(new, old)
    both = new.values.keys() & old.values.keys()
    if not both and new.about == old.about and new.one_value and old.one_value:
        return coverage, True  # "5 minutes" and then "60 seconds"
    if coverage < MIN_COVERAGE:
        return None
    if both:
        if _are_siblings(new, old):
            return None
        changed = [shape for shape in both if new.values[shape] != old.values[shape]]
        return None if len(changed) > 1 else (coverage, bool(changed))
    for one, other in ((new, old), (old, new)):
        said = {word for value in one.values.values() for word in value.split()}
        if said and said <= other.about:
            return coverage, False
    return None


def states_value(content: str) -> bool:
    """Whether *content* is a short statement that gives a value."""
    return len(content) <= MAX_STATEMENT_CHARS and bool(_read(content).values)


def says_otherwise(content: str, stored: str) -> bool | None:
    """Whether *stored* says something else than *content* about the same thing.

    ``None``: it is about something else. In doubt, texts that share most of their
    words count as different: each may hold a value that is not read as one.
    """
    if max(len(content), len(stored)) > MAX_STATEMENT_CHARS:
        return None
    new, old = _read(content), _read(stored)
    shared = new.about & old.about
    if (
        len(shared) < MIN_SHARED_WORDS
        or _coverage(new, old) < MIN_COVERAGE
        or _are_siblings(new, old)
    ):
        return None
    found = _compare(new, old)
    same_value = found is not None and not found[1]
    return not (same_value and shared in (new.about, old.about))


def find_earlier_value(
    content: str, candidates: Iterable[MemoryRecord]
) -> MemoryRecord | None:
    """Return the candidate whose value *content* probably replaces, if any."""
    if len(content) > MAX_STATEMENT_CHARS:
        return None
    new = _read(content)
    if not new.values:
        return None
    related = [
        (*found, record)
        for record in candidates
        if len(record.content) <= MAX_STATEMENT_CHARS
        and (found := _compare(new, _read(record.content))) is not None
    ]
    if not related:
        return None
    best = max(coverage for coverage, _, _ in related)
    _, changed, newest = max(
        (item for item in related if item[0] == best),
        key=lambda item: (item[2].observed_at, item[2].created_at, item[2].id),
    )
    return newest if changed else None

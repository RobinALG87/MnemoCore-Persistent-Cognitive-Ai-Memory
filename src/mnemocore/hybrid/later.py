"""Point to later entries that may hold a changed value.

A value that is discussed at length and then changed in one short line ("Kiln:
1010 -> 1040") ranks by its old value: the talk shares many words with the
question, the change hardly any. The ranking is left alone. Instead this looks at
the newest result that answers the question and at the words that stand next to
the question's words in it, which is where a value stands. A later entry in which
a word of the question again stands close to one of those words is reported.

That is a hint, not a verdict. An entry that only says "make it 1040 instead"
shares no word and is never found, so finding nothing proves nothing.

Pure standard library, deterministic, and no model calls.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime

from mnemocore.agent_memory import MemoryRecord

from .fts_index import ScopedFTSIndex
from .snippets import excerpt_terms, query_terms

DEFAULT_LATER_RELATED = 2
MAX_LATER_RELATED = 5
#: How many words from a question word a carried-over word may stand.
_REACH = 4
#: How many words apart the two may stand in the later entry.
_NEAR = 8
#: A result answers the question if it holds this much of what the best one holds.
_COVERAGE = 0.8
#: A word in more entries than this links nothing.
_COMMON_SHARE = 0.1
_COMMON_FLOOR = 10
#: Work limits: words that link, and entries looked at.
_MAX_LINKS = 32
_MAX_CHECKED = 50
#: Of a longer text only the passage that matches the question best is read.
_LONG_TEXT_CHARS = 4_000
_PASSAGE_CHARS = 800
_NUMBER_WITH_UNIT = re.compile(r"(\d+)[^\W\d_]{1,4}")


@dataclass(frozen=True, slots=True)
class LaterRelated:
    """A memory observed after the result *later_than*, which it may update."""

    memory: MemoryRecord
    later_than: str
    #: The words that link the two, in the order the memory uses them.
    words: tuple[str, ...]


def validate_later_limit(value: object, label: str = "limit") -> int:
    """Validate how many later entries to report: ``0..MAX_LATER_RELATED``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= MAX_LATER_RELATED
    ):
        raise ValueError(
            f"{label} must be an integer between 0 and {MAX_LATER_RELATED}"
        )
    return value


def _moment(record: MemoryRecord) -> tuple[datetime, datetime]:
    return record.observed_at, record.created_at


def _links(words: Sequence[str], asked: AbstractSet[str]) -> dict[str, None]:
    """Words next to the places where most of the question's words meet.

    A change often drops the unit of the old value: ``30 -> 45s`` after ``30s``.
    """
    places = [i for i, word in enumerate(words) if word in asked]
    met = {i: {words[j] for j in places if abs(i - j) <= _NEAR} for i in places}
    most = max((len(found) for found in met.values()), default=0)
    found: dict[str, None] = {}
    for i in places:
        if len(met[i]) == most:
            for word in words[max(0, i - _REACH) : i + _REACH + 1]:
                if word and word not in asked:
                    found.setdefault(word)
                    if number := _NUMBER_WITH_UNIT.fullmatch(word):
                        found.setdefault(number.group(1))
    return found


def _meeting_words(
    words: Sequence[str], asked: AbstractSet[str], links: AbstractSet[str]
) -> tuple[str, ...]:
    """The question words and links that stand close to one another."""
    ours = [i for i, word in enumerate(words) if word in asked]
    theirs = [i for i, word in enumerate(words) if word in links]
    met = {i for i in ours if any(abs(i - j) <= _NEAR for j in theirs)}
    met |= {j for j in theirs if any(abs(i - j) <= _NEAR for i in ours)}
    return tuple(dict.fromkeys(words[i] for i in sorted(met)))


def find_later_related(
    index: ScopedFTSIndex,
    questions: Sequence[str],
    shown: Sequence[MemoryRecord],
    pool: Sequence[MemoryRecord],
    *,
    limit: int,
    eligible: Callable[[MemoryRecord], bool],
) -> tuple[LaterRelated, ...]:
    """Return up to *limit* records of *pool*, newest first, that may update *shown*.

    *index* must hold the records of *pool*, which *eligible* narrows down.
    """
    asked = dict.fromkeys(t for q in questions for t in index.informative_terms(q))
    if not asked or not shown or limit < 1:
        return ()
    total = max(1, index.document_count)
    wanted = query_terms(questions, language=index.language)

    def read(record: MemoryRecord) -> tuple[str, ...]:
        text = record.content
        if len(text) > _LONG_TEXT_CHARS:
            text = excerpt_terms(
                text, wanted, _PASSAGE_CHARS, language=index.language, passages=1
            )
        return index.words(text)

    weight = {
        word: math.log(1.0 + (total - count + 0.5) / (count + 0.5))
        for word, count in index.document_counts(list(asked)).items()
    }
    texts = {record.id: read(record) for record in shown}
    held = {
        key: sum(weight[word] for word in asked.keys() & set(words))
        for key, words in texts.items()
    }
    best = max(held.values())
    if best <= 0.0:
        return ()
    newest = max((r for r in shown if held[r.id] >= _COVERAGE * best), key=_moment)
    counts = index.document_counts(list(_links(texts[newest.id], asked.keys())))
    common = max(_COMMON_FLOOR, _COMMON_SHARE * total)
    rare = sorted((n, word) for word, n in counts.items() if n <= common)
    links = {word for _, word in rare[:_MAX_LINKS]}
    linked = index.documents_with(list(asked), list(links)) - texts.keys()
    later = [
        record
        for record in pool
        if record.id in linked
        and _moment(record) > _moment(newest)
        and eligible(record)
    ]
    later.sort(key=lambda record: (_moment(record), record.id), reverse=True)
    found: list[LaterRelated] = []
    for record in later[:_MAX_CHECKED]:
        words = _meeting_words(read(record), asked.keys(), links)
        if words:
            found.append(LaterRelated(record, newest.id, words))
            if len(found) == limit:
                break
    return tuple(found)


__all__ = [
    "DEFAULT_LATER_RELATED",
    "MAX_LATER_RELATED",
    "LaterRelated",
    "find_later_related",
    "validate_later_limit",
]

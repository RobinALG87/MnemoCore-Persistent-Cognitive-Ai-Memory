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
from collections.abc import Callable, Mapping, Sequence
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


def _order(record: MemoryRecord) -> tuple[tuple[datetime, datetime], str, str]:
    """Order by time. Ids are random, so they decide only between equal texts."""
    return _moment(record), record.content, record.id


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


def _find_for_query(
    index: ScopedFTSIndex,
    question: str,
    asked: Mapping[str, None],
    shown: Sequence[MemoryRecord],
    shown_ids: AbstractSet[str],
    pool: Sequence[MemoryRecord],
    *,
    limit: int,
    eligible: Callable[[MemoryRecord], bool],
    weight: Mapping[str, float],
    common: float,
    doc_count_cache: dict[str, int],
    short_words: dict[str, tuple[str, ...]],
) -> list[LaterRelated]:
    wanted: list[list[str]] | None = None

    def read(record: MemoryRecord) -> tuple[str, ...]:
        nonlocal wanted
        text = record.content
        if len(text) <= _LONG_TEXT_CHARS:
            cached = short_words.get(record.id)
            if cached is None:
                cached = index.words(text)
                short_words[record.id] = cached
            return cached
        if wanted is None:
            wanted = query_terms((question,), language=index.language)
        excerpt = excerpt_terms(
            text, wanted, _PASSAGE_CHARS, language=index.language, passages=1
        )
        return index.words(excerpt)

    asked_keys = asked.keys()
    texts = {record.id: read(record) for record in shown}
    held = {
        key: math.fsum(weight[word] for word in asked_keys & set(words))
        for key, words in texts.items()
    }
    best = max(held.values())
    if best <= 0.0:
        return []
    newest = max((r for r in shown if held[r.id] >= _COVERAGE * best), key=_moment)
    link_words = list(_links(texts[newest.id], asked_keys))
    missing = [word for word in link_words if word not in doc_count_cache]
    if missing:
        doc_count_cache.update(index.document_counts(missing))
    rare = sorted(
        (doc_count_cache[word], word)
        for word in link_words
        if doc_count_cache[word] <= common
    )
    links = {word for _, word in rare[:_MAX_LINKS]}
    if not links:
        return []
    linked = index.documents_with(list(asked), list(links)) - shown_ids
    if not linked:
        return []
    later = [
        record
        for record in pool
        if record.id in linked
        and _moment(record) > _moment(newest)
        and eligible(record)
    ]
    later.sort(key=_order, reverse=True)
    found: list[LaterRelated] = []
    for record in later[:_MAX_CHECKED]:
        words = _meeting_words(read(record), asked_keys, links)
        if words:
            found.append(LaterRelated(record, newest.id, words))
            if len(found) == limit:
                break
    return found


def _merge_per_query(
    per_query: Sequence[Sequence[LaterRelated]], limit: int
) -> tuple[LaterRelated, ...]:
    """Merge per-sub-query hints fairly up to *limit*, deduplicated and newest first."""
    if not per_query or limit < 1:
        return ()
    if len(per_query) == 1:
        return tuple(per_query[0][:limit])
    chosen: list[LaterRelated] = []
    seen_ids: set[str] = set()
    depth = max(len(items) for items in per_query)
    for rank in range(depth):
        tier: dict[str, tuple[int, LaterRelated]] = {}
        for q_idx, items in enumerate(per_query):
            if rank >= len(items):
                continue
            item = items[rank]
            rec_id = item.memory.id
            if rec_id in seen_ids:
                continue
            prev = tier.get(rec_id)
            if prev is None or len(item.words) > len(prev[1].words):
                tier[rec_id] = (q_idx, item)
        ranked_tier = sorted(
            tier.values(),
            key=lambda pair: (
                _order(pair[1].memory),
                len(pair[1].words),
                -pair[0],
            ),
            reverse=True,
        )
        for _, item in ranked_tier:
            chosen.append(item)
            seen_ids.add(item.memory.id)
            if len(chosen) == limit:
                break
        if len(chosen) == limit:
            break
    chosen.sort(key=lambda item: _order(item.memory), reverse=True)
    return tuple(chosen)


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
    Each question selects its own anchor, so that one with rarer words does not hide
    the updates for another. Leave out this step for a search about a point in time.
    """
    if not questions or not shown or not pool or limit < 1:
        return ()

    active_queries: list[tuple[str, dict[str, None]]] = []
    seen: set[frozenset[str]] = set()
    for question in questions:
        words = dict.fromkeys(index.informative_terms(question))
        if words and frozenset(words) not in seen:
            seen.add(frozenset(words))
            active_queries.append((question, words))
    if not active_queries:
        return ()

    total = max(1, index.document_count)
    all_asked = dict.fromkeys(word for _, q_asked in active_queries for word in q_asked)
    doc_count_cache = index.document_counts(list(all_asked))
    weight = {
        word: math.log(1.0 + (total - count + 0.5) / (count + 0.5))
        for word, count in doc_count_cache.items()
    }
    common = max(_COMMON_FLOOR, _COMMON_SHARE * total)
    shown_ids = {record.id for record in shown}
    short_words: dict[str, tuple[str, ...]] = {}

    per_query: list[list[LaterRelated]] = []
    for question, q_asked in active_queries:
        found = _find_for_query(
            index,
            question,
            q_asked,
            shown,
            shown_ids,
            pool,
            limit=limit,
            eligible=eligible,
            weight=weight,
            common=common,
            doc_count_cache=doc_count_cache,
            short_words=short_words,
        )
        if found:
            per_query.append(found)

    return _merge_per_query(per_query, limit)


__all__ = [
    "DEFAULT_LATER_RELATED",
    "MAX_LATER_RELATED",
    "LaterRelated",
    "find_later_related",
    "validate_later_limit",
]

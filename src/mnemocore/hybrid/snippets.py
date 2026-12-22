"""Match-centred excerpts of long stored texts, for bounded search results.

A cap that keeps the first *n* characters drops whatever a long record says
further down, and can cut a number in half: ``5432`` becomes ``54``. The excerpt
built here keeps the passages around the query's words instead. Every passage is
a verbatim slice of the stored text, passages are joined by an ellipsis so text
that was apart never reads as one sentence, and a cut never lands inside a value
unless the value itself is longer than ``_MAX_VALUE_CHARS``.

Pure standard library, deterministic, and no model calls.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet

from .fts_index import is_nordic, language_stopwords, stem_nordic_token

ELLIPSIS = "\u2026"
_JOINT = f" {ELLIPSIS} "
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
#: Longest unbroken run that is kept whole or left out, never cut.
_MAX_VALUE_CHARS = 64
#: Places where a longer run (minified JSON, a URL query) may be cut.
_STRUCTURE = frozenset("{}[]()<>\"'`;,&|")
_MAX_QUERY_TERMS = 48
#: Work limits per text: the rarest words, and their first and last places.
_MAX_LOCATED_TERMS = 16
_MAX_PLACES_PER_END = 16
_MAX_STEPS_PER_END = 200
#: A term already shown elsewhere in the excerpt counts this much again.
_REPEAT_WEIGHT = 0.25
#: Share of a passage's free space placed before the match. Values usually
#: follow the word that names them.
_LEAD = 1 / 3

Span = tuple[int, int]


def _fold(token: str, *, nordic: bool) -> str:
    """Normalize one token the way the search index does."""
    if nordic:
        return stem_nordic_token(token)
    folded = token.casefold()
    if folded.isascii():
        return folded
    decomposed = unicodedata.normalize("NFKD", folded)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def query_terms(queries: Iterable[str], *, language: str = "default") -> list[str]:
    """Return the distinct informative words of *queries*, in order."""
    nordic = is_nordic(language)
    stopwords = language_stopwords(language)
    terms: dict[str, None] = {}
    for query in queries:
        for token in _TOKEN_RE.findall(query):
            if token.casefold() not in stopwords:
                terms.setdefault(_fold(token, nordic=nordic))
                if len(terms) >= _MAX_QUERY_TERMS:
                    return list(terms)
    return list(terms)


def _ends(spans: list[Span]) -> list[Span]:
    if len(spans) <= 2 * _MAX_PLACES_PER_END:
        return spans
    return spans[:_MAX_PLACES_PER_END] + spans[-_MAX_PLACES_PER_END:]


def _places(text: str, term: str, *, whole: bool) -> list[Span]:
    """Return the first and last places of *term* in lowercased *text*."""
    size = len(term)
    found: set[Span] = set()
    for step in (text.find, text.rfind):
        low, high, kept = 0, len(text), 0
        for _ in range(_MAX_STEPS_PER_END):
            at = step(term, low, high)
            if at == -1 or kept == _MAX_PLACES_PER_END:
                break
            end = at + size
            if step == text.find:
                low = end
            else:
                high = at
            if whole and (
                (at > 0 and text[at - 1].isalnum())
                or (end < len(text) and text[end].isalnum())
            ):
                continue
            found.add((at, end))
            kept += 1
    return sorted(found)


def _locate(
    text: str, terms: Sequence[str], *, nordic: bool
) -> tuple[list[tuple[int, int, str]], dict[str, float]]:
    """Return where *terms* occur in *text* and how much each one says.

    A word that is everywhere in the text says little about any one place.
    """
    lowered = text.lower()
    spans: dict[str, list[Span]] = {}
    counts: dict[str, int] = {}
    if len(lowered) == len(text) and not nordic:
        counts = {term: count for term in terms if (count := lowered.count(term))}
        for term in sorted(counts, key=counts.__getitem__)[:_MAX_LOCATED_TERMS]:
            places = _places(lowered, term, whole=True)
            if not places and len(term) >= 4:
                # ``retry`` in ``retryLimit``: not a word of its own, but the place.
                places = _places(lowered, term, whole=False)
            if places:
                spans[term] = places
    if not spans and not text.isascii() or nordic:
        # Other word forms, or letters written with and without marks.
        wanted = set(terms)
        folds: dict[str, str] = {}
        every: dict[str, list[Span]] = {}
        for match in _TOKEN_RE.finditer(text):
            token = match.group()
            term = folds.get(token) or folds.setdefault(
                token, _fold(token, nordic=nordic)
            )
            if term in wanted:
                every.setdefault(term, []).append(match.span())
        counts = {term: len(found) for term, found in every.items()}
        rarest = sorted(counts, key=counts.__getitem__)[:_MAX_LOCATED_TERMS]
        spans = {term: _ends(every[term]) for term in rarest}
    marks = sorted(
        (start, end, term) for term, places in spans.items() for start, end in places
    )
    return marks, {term: 1.0 / (1.0 + math.log2(counts[term])) for term in spans}


def _is_break(text: str, index: int) -> bool:
    """Whether *text* may be cut just before *index* inside a long run."""
    left, right = text[index - 1], text[index]
    if left.isspace() or right.isspace():
        return True
    if left == "," and right.isdigit() and index > 1 and text[index - 2].isdigit():
        return False
    if right == "," and left.isdigit():
        return False
    return left in _STRUCTURE or right in _STRUCTURE


def _run_is_short(text: str, index: int) -> bool:
    """Whether the unbroken run around *index* is a value to keep whole."""
    start = index
    while start > 0 and not text[start - 1].isspace():
        start -= 1
        if index - start > _MAX_VALUE_CHARS:
            return False
    end = index
    while end < len(text) and not text[end].isspace():
        end += 1
        if end - start > _MAX_VALUE_CHARS:
            return False
    return True


def _snap(text: str, index: int, *, step: int, stop: int) -> int:
    """Move a cut from *index* towards *stop* until it splits no value."""
    if index <= 0 or index >= len(text):
        return max(0, min(index, len(text)))
    spaces_only = _run_is_short(text, index)
    at = index
    for _ in range(_MAX_VALUE_CHARS + 1):
        if at == stop or at <= 0 or at >= len(text):
            return at
        if spaces_only:
            if text[at - 1].isspace() or text[at].isspace():
                return at
        elif _is_break(text, at):
            return at
        at += step
    return index


def _passage(text: str, match: Span, size: int) -> Span:
    """Return at most *size* characters around *match*, cut between values."""
    first, last = match
    spare = max(0, size - (last - first))
    start = max(0, first - int(spare * _LEAD))
    end = min(len(text), start + size)
    start = max(0, min(start, end - size))
    start = _snap(text, start, step=1, stop=first)
    end = _snap(text, end, step=-1, stop=min(last, end))
    return start, end


def _best_match(
    marks: Sequence[tuple[int, int, str]],
    weights: Mapping[str, float],
    *,
    reach: int,
    taken: Sequence[Span],
    shown: AbstractSet[str],
    latest: bool,
) -> Span | None:
    """Return the stretch of at most *reach* characters that covers the most.

    Among equal coverage the closest words win: words in one sentence say more
    than the same words spread over a page.
    """
    free = [
        mark
        for mark in marks
        if not any(mark[0] < stop and mark[1] > begin for begin, stop in taken)
    ]
    worth = {
        term: weight * (_REPEAT_WEIGHT if term in shown else 1.0)
        for term, weight in weights.items()
    }
    best: Span | None = None
    best_gain = 0.0
    counts = dict.fromkeys(weights, 0)
    gain = 0.0
    right = 0
    for left, (start, _, term) in enumerate(free):
        while right < len(free) and (free[right][1] - start <= reach or right == left):
            name = free[right][2]
            if not counts[name]:
                gain += worth[name]
            counts[name] += 1
            right += 1
        if gain > best_gain - 1e-9:
            missing = {name for name, count in counts.items() if count}
            last = start
            for _, end, name in free[left:right]:
                if name in missing:
                    missing.discard(name)
                    last = max(last, end)
                    if not missing:
                        break
            wider = best is None or gain > best_gain + 1e-9
            size = 0 if best is None else best[1] - best[0]
            if wider or last - start < size or (latest and last - start == size):
                best = (start, last)
                best_gain = max(gain, best_gain)
        counts[term] -= 1
        if not counts[term]:
            gain -= worth[term]
    return best


def _join(text: str, passages: Sequence[Span]) -> str:
    merged: list[Span] = []
    for start, end in sorted(passages):
        if merged and start <= merged[-1][1] + len(_JOINT):
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    body = _JOINT.join(text[start:end].strip() for start, end in merged)
    lead = ELLIPSIS if merged[0][0] > 0 else ""
    tail = ELLIPSIS if merged[-1][1] < len(text) else ""
    return f"{lead}{body}{tail}"


def default_passages(max_chars: int) -> int:
    """How many passages fit in *max_chars* and still leave each one readable."""
    if max_chars < 240:
        return 1
    if max_chars < 600:
        return 2
    return max(3, min(6, max_chars // 300))


def excerpt(
    text: str,
    queries: Iterable[str],
    max_chars: int,
    *,
    language: str = "default",
    passages: int | None = None,
) -> str:
    """Return *text*, or at most *max_chars* characters of it around the matches.

    See :func:`excerpt_terms`, which takes the words of the queries ready made.
    """
    terms = query_terms(queries, language=language)
    return excerpt_terms(text, terms, max_chars, language=language, passages=passages)


def excerpt_terms(
    text: str,
    terms: Sequence[str],
    max_chars: int,
    *,
    language: str = "default",
    passages: int | None = None,
) -> str:
    """Return *text*, or at most *max_chars* characters of it around *terms*.

    Up to *passages* passages are kept: first the one that covers the most, and
    the rarest, query words; then those that add words not shown yet, preferring
    the last of equally good places, because a text that corrects itself does so
    further down. Without any match the beginning is returned.
    """
    if len(text) <= max_chars:
        return text
    count = default_passages(max_chars) if passages is None else max(1, passages)
    marks, weights = _locate(text, terms, nordic=is_nordic(language))
    room = max_chars - 2 * len(ELLIPSIS)
    if not marks:
        return _join(text, [(0, _snap(text, room, step=-1, stop=0) or room)])

    size = (room - (count - 1) * len(_JOINT)) // count
    matches: list[Span] = []
    chosen: list[Span] = []
    shown: set[str] = set()
    for index in range(count):
        match = _best_match(
            marks,
            weights,
            reach=max(1, int(size * (1 - _LEAD))),
            taken=chosen,
            shown=shown,
            latest=index > 0,
        )
        if match is None:
            break
        matches.append(match)
        span = _passage(text, match, size)
        chosen.append(span)
        shown |= {
            term for start, end, term in marks if start < span[1] and end > span[0]
        }
    if len(chosen) < count:
        size = (room - (len(chosen) - 1) * len(_JOINT)) // len(chosen)
        chosen = [_passage(text, match, size) for match in matches]
    return _join(text, chosen)


def share_budget(lengths: Sequence[int], total: int, *, floor: int) -> list[int]:
    """Split *total* characters over ranked texts of the given *lengths*.

    A text never gets more than it needs, and what it leaves goes to the others.
    Every text gets *floor* characters first (more than *total* together, if there
    are that many texts); the rest is shared in proportion to ``1 / rank``.
    """
    caps = [min(length, floor) for length in lengths]
    left = total - sum(caps)
    unmet = [rank for rank, length in enumerate(lengths) if length > caps[rank]]
    while unmet and left > 0:
        weight = sum(1.0 / (rank + 1) for rank in unmet)
        parts = {rank: int(left / (rank + 1) / weight) for rank in unmet}
        filled = [r for r in unmet if lengths[r] - caps[r] <= parts[r]]
        for rank in filled or unmet:
            extra = min(parts[rank], lengths[rank] - caps[rank])
            caps[rank] += extra
            left -= extra
        if not filled:
            break
        unmet = [rank for rank in unmet if rank not in filled]
    return caps


__all__ = [
    "ELLIPSIS",
    "default_passages",
    "excerpt",
    "excerpt_terms",
    "query_terms",
    "share_budget",
]

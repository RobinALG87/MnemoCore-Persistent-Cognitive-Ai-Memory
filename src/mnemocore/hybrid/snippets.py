"""Match-centred excerpts of long stored texts, for bounded search results.

A cap that keeps the first *n* characters drops whatever a long record says
further down, and can cut a number in half: ``5432`` becomes ``54``. The excerpt
built here keeps the passages around the query's words instead. Every passage is
a verbatim slice of the stored text, passages are joined by an ellipsis so text
that was apart never reads as one sentence, and a cut never lands inside a number
or word unless that is itself longer than ``_MAX_VALUE_CHARS``.

Pure standard library, deterministic, and no model calls.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from itertools import islice

from mnemocore.agent_memory.untrusted import normalize_text

from .fts_index import is_nordic, language_stopwords, stem_nordic_token

ELLIPSIS = "\u2026"
_JOINT = f" {ELLIPSIS} "
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
#: Longest number, word or other unbroken run that is kept whole or left out.
_MAX_VALUE_CHARS = 64
#: ``1 250 000``, but not the numbers of a longer row.
_DIGIT_SPACES = " \u00a0\u2009\u202f"
_GROUPED_NUMBER_RE = re.compile(
    rf"(?<!\d)(?<!\d[{_DIGIT_SPACES}])\d{{1,3}}(?:[{_DIGIT_SPACES}]\d{{3}}){{1,4}}"
    rf"(?!\d|[{_DIGIT_SPACES}]\d)"
)
#: Places where a longer run (minified JSON, a URL query) may be cut.
_STRUCTURE = frozenset("{}[]()<>\"'`;,&|")
#: Characters that can belong to the number next to them: ``-40``, ``10.5``.
_IN_NUMBERS = frozenset("+-\u2212.,:%\u00b0")
#: Thai, Lao, Tibetan, Burmese, Khmer, Japanese and Chinese: no spaces between words.
_UNSPACED_RE = re.compile(
    "[\u0e00-\u109f\u1780-\u17ff\u3040-\u312f\u31f0-\u31ff"
    "\u3400-\u9fff\uf900-\ufaff\uff66-\uff9f\U00020000-\U0003ffff]"
)
_UNSPACED_RUN_RE = re.compile(f"(?:{_UNSPACED_RE.pattern})+")
#: Work limits, for each query: its words, and the rarest of them in one text;
#: for each word: its first and last places.
_MAX_QUERY_TERMS = 48
_MAX_LOCATED_TERMS = 16
_MAX_PLACES_PER_END = 16
_MAX_STEPS_PER_END = 200
#: A term already shown elsewhere in the excerpt counts this much again.
_REPEAT_WEIGHT = 0.25
#: Share of a passage's free space placed before the match. Values usually
#: follow the word that names them.
_LEAD = 1 / 3
#: Sharing one budget: the size of a passage, the least size of one with its mark,
#: what a match next door adds to it, and how much the rank of its text counts.
_PASSAGE_CHARS = 160
_MIN_PASSAGE_CHARS = 80
_NEIGHBOUR_WEIGHT = 0.35
_RANK_POWER = 0.25
_SCORE_FLOOR = 0.05
#: The size of a passage when one text is read for a question.
_FOCUS_CHARS = 240

Span = tuple[int, int]


def _fold(token: str, *, nordic: bool) -> str:
    """Normalize one token the way the search index does."""
    if nordic:
        return stem_nordic_token(normalize_text("NFC", token))
    folded = token.casefold()
    if folded.isascii():
        return folded
    # Not all at once: taking a long word apart takes quadratic time.
    return "".join(
        part
        for ch in folded
        for part in unicodedata.normalize("NFKD", ch)
        if not unicodedata.combining(part)
    )


def query_terms(
    queries: Iterable[str], *, language: str = "default"
) -> list[list[str]]:
    """Return the distinct words to look for, of each query that has any.

    Those are its informative words or, as in the index, all of them if it has
    only common ones: ``WHO``.
    """
    asked = [
        _informative(query, language) or _informative(query, language, frozenset())
        for query in queries
    ]
    return [terms[:_MAX_QUERY_TERMS] for terms in asked if terms]


def _is_combining_mark(char: str) -> bool:
    """Whether *char* is a Unicode combining mark (Mn, Mc, Me)."""
    return char > "\u02ff" and unicodedata.category(char)[0] == "M"


def _iter_marked_tokens(text: str) -> Iterator[tuple[int, int, str]]:
    """Yield ``(start, end, token)`` for each word including Unicode combining marks."""
    if text.isascii():
        for match in _TOKEN_RE.finditer(text):
            yield match.start(), match.end(), match.group()
        return
    length = len(text)
    matches = _TOKEN_RE.finditer(text)
    first = next(matches, None)
    if first is None:
        return
    start, end = first.span()
    while end < length and _is_combining_mark(text[end]):
        end += 1
    for match in matches:
        m_start, m_end = match.span()
        if m_start == end:
            end = m_end
            while end < length and _is_combining_mark(text[end]):
                end += 1
        else:
            yield start, end, text[start:end]
            start, end = m_start, m_end
            while end < length and _is_combining_mark(text[end]):
                end += 1
    yield start, end, text[start:end]


def _informative(
    query: str, language: str, stopwords: AbstractSet[str] | None = None
) -> list[str]:
    nordic = is_nordic(language)
    common = language_stopwords(language) if stopwords is None else stopwords
    words = (
        _fold(token, nordic=nordic)
        for _, _, token in _iter_marked_tokens(normalize_text("NFC", query))
        if token.casefold() not in common
    )
    return list(dict.fromkeys(word for word in words if word))


def _ends(spans: list[Span]) -> list[Span]:
    if len(spans) <= 2 * _MAX_PLACES_PER_END:
        return spans
    return spans[:_MAX_PLACES_PER_END] + spans[-_MAX_PLACES_PER_END:]


def _stands_alone(text: str, start: int, end: int) -> bool:
    before = start > 0 and (
        text[start - 1].isalnum() or _is_combining_mark(text[start - 1])
    )
    after = end < len(text) and (text[end].isalnum() or _is_combining_mark(text[end]))
    return not (before or after)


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
            if whole and not _stands_alone(text, at, end):
                continue
            found.add((at, end))
            kept += 1
        else:
            # Many longer words contain it: ``log`` among ``login`` and ``catalog``.
            return _ends(_all_places(text, term, whole=whole))
    return sorted(found)


def _all_places(text: str, term: str, *, whole: bool) -> list[Span]:
    """Return every place of *term* in lowercased *text*."""
    found = []
    at = text.find(term)
    while at != -1:
        end = at + len(term)
        if not whole or _stands_alone(text, at, end):
            found.append((at, end))
        at = text.find(term, end)
    return found


def _plain(text: str) -> tuple[str, bool]:
    """Lowercase *text* without marks, letter by letter: ``Kök`` is ``kok``.

    Also return whether that covers every letter. ``ß`` is two letters without
    marks, and in ``o`` followed by a separate mark one letter is two characters.
    """
    lowered = text.lower()
    if lowered.isascii():
        return lowered, True
    plain = {}
    complete = len(lowered) == len(text)
    for letter in set(lowered):
        if letter.isascii():
            continue
        base = _fold(letter, nordic=False)
        if len(base) == 1:
            plain[ord(letter)] = base
        elif letter.isalnum() or _is_combining_mark(letter):
            complete = False
    return lowered.translate(plain), complete


def _rarest(counts: Mapping[str, int], asked: Sequence[Sequence[str]]) -> list[str]:
    """Return the words to look for: of every query, those that say the most."""
    rarest: dict[str, None] = {}
    for terms in asked:
        met = sorted((t for t in terms if t in counts), key=counts.__getitem__)
        rarest.update(dict.fromkeys(met[:_MAX_LOCATED_TERMS]))
    return list(rarest)


def _locate(
    text: str, asked: Sequence[Sequence[str]], *, nordic: bool, every: bool = False
) -> tuple[list[tuple[int, int, str]], dict[str, float]]:
    """Return where the words of *asked* occur in *text* and how much each one says.

    A word that is everywhere in the text says little about any one place, so
    only its first and last places are returned, unless *every* is set.
    """
    find = _all_places if every else _places
    if not nordic:
        asked = [[_fold(term, nordic=False) for term in terms] for terms in asked]
    wanted = dict.fromkeys(term for terms in asked for term in terms)
    plain, complete = _plain(text)
    spans: dict[str, list[Span]] = {}
    counts: dict[str, int] = {}
    if len(plain) == len(text) and not nordic:
        counts = {term: count for term in wanted if (count := plain.count(term))}
        for term in _rarest(counts, asked):
            places = find(plain, term, whole=True)
            if not places and len(term) >= 4:
                # ``retry`` in ``retryLimit``: not a word of its own, but the place.
                places = find(plain, term, whole=False)
            if places:
                spans[term] = places
    if nordic or not complete:
        # Other word forms, or letters that are written with several characters.
        folds: dict[str, str] = {}
        met: dict[str, list[Span]] = {}
        for m_start, m_end, token in _iter_marked_tokens(text):
            term = folds.get(token)
            if term is None:
                term = _fold(token, nordic=nordic)
                folds[token] = term
            if term in wanted:
                met.setdefault(term, []).append((m_start, m_end))
        found = {term: len(places) for term, places in met.items()}
        counts.update(found)
        for term in _rarest(found, asked):
            spans[term] = met[term] if every else _ends(met[term])
    marks = sorted(
        (start, end, term) for term, places in spans.items() for start, end in places
    )
    return marks, {term: 1.0 / (1.0 + math.log2(counts[term])) for term in spans}


def telling_words(query: str, *, language: str = "default") -> set[str]:
    """Return the words of *query* that say what it is about.

    Common words do not, nor do single letters and digits as in ``do 1 and 2``.
    """
    return {word for word in _informative(query, language) if len(word) > 1}


def shared_words(text: str, query: str, *, language: str = "default") -> int:
    """Return how many :func:`telling_words` of *query* are whole words of *text*."""
    nordic = is_nordic(language)
    asked = {_fold(w, nordic=nordic) for w in telling_words(query, language=language)}
    tokens = {token for _, _, token in _iter_marked_tokens(text)}
    words = {_fold(token, nordic=nordic) for token in tokens}
    return len(asked & words)


def _is_blank(text: str, index: int) -> bool:
    return text[index - 1].isspace() or text[index].isspace()


def _is_space(text: str, index: int) -> bool:
    """Whether *index* is next to a space that does not belong to a number."""
    if not _is_blank(text, index):
        return False
    reach = range(max(0, index - 1), min(len(text), index + 1))
    if not any(text[at] in _DIGIT_SPACES for at in reach):
        return True
    near = _GROUPED_NUMBER_RE.finditer(text, max(0, index - 24), index + 24)
    return not any(number.start() < index < number.end() for number in near)


def _is_break(text: str, index: int) -> bool:
    """Whether a long run has its structure just before *index*."""
    left, right = text[index - 1], text[index]
    if _is_space(text, index):
        return True
    if left == "," and right.isdigit() and index > 1 and text[index - 2].isdigit():
        return False
    if right == "," and left.isdigit():
        return False
    return left in _STRUCTURE or right in _STRUCTURE


def _is_mark(char: str) -> bool:
    """Whether *char* belongs to the letter before it: an accent or a vowel sign."""
    return char > "\u02ff" and (
        char in "\u200c\u200d" or unicodedata.category(char)[0] == "M"
    )


def _in_word(char: str) -> bool:
    return char.isalnum() or char == "_" or _is_mark(char)


def _is_word_end(text: str, index: int) -> bool:
    """Whether a word or number ends or begins at *index*, signs and decimals kept."""
    left, right = text[index - 1], text[index]
    if _in_word(left) and _in_word(right):
        return bool(_UNSPACED_RE.search(left + right)) and not _is_mark(right)
    if right.isdigit():
        return left not in _IN_NUMBERS
    return not (left.isdigit() and right in _IN_NUMBERS)


def _is_separator(text: str, index: int) -> bool:
    """Whether *index* is next to a separator in ``1.5,2.5,...`` or ``one_two_...``."""
    left, right = text[index - 1], text[index]
    if "." in (left, right) or (left in "+-\u2212" and right.isdigit()):
        return False
    return "_" in (left, right) or not (_in_word(left) and _in_word(right))


def _short_run(text: str, index: int) -> Span | None:
    """Return the unbroken run around *index* if it is a value to keep whole."""
    start = index
    while start > 0 and not text[start - 1].isspace():
        start -= 1
        if index - start > _MAX_VALUE_CHARS:
            return None
    end = index
    while end < len(text) and not text[end].isspace():
        end += 1
        if end - start > _MAX_VALUE_CHARS:
            return None
    return start, end


def _is_edge(text: str, index: int) -> bool:
    left, right = text[index - 1], text[index]
    return "_" in (left, right) or not (_in_word(left) and _in_word(right))


def _whole_word(text: str, start: int, end: int) -> Span:
    """Widen a match to all of its word: ``retry`` to ``maxRetryLimit``."""
    return _word_edge(text, start, -1), _word_edge(text, end, 1)


def _word_edge(text: str, index: int, step: int) -> int:
    for ends in (_is_word_end, _is_separator, _is_edge):
        at = index
        while abs(at - index) <= _MAX_VALUE_CHARS:
            if at in (0, len(text)) or ends(text, at):
                return at
            at += step
    return index


def _snap(text: str, index: int, *, step: int, stop: int) -> int:
    """Move a cut from *index* towards *stop* until it splits no value."""
    if index <= 0 or index >= len(text):
        return max(0, min(index, len(text)))
    far = min(abs(stop - index), _MAX_VALUE_CHARS + 1)
    whole = _short_run(text, index) is not None
    rules = (_is_break, _is_word_end, _is_separator, _is_edge)
    for fits in (_is_space, _is_blank) if whole else rules:
        for at in range(index, index + step * far, step):
            if fits(text, at):
                return at
    return stop if far <= _MAX_VALUE_CHARS else index


def _passage(text: str, match: Span, size: int) -> Span:
    """Return at most *size* characters around *match*, cut between values."""
    first, last = match
    # A match inside a path brings all of it, if there is room.
    before, after = _short_run(text, first), _short_run(text, last - 1)
    if after and after[1] - first <= size:
        last = after[1]
    if before and last - before[0] <= size:
        first = before[0]
    spare = max(0, size - (last - first))
    start = max(0, first - int(spare * _LEAD))
    end = min(len(text), start + size)
    start = max(0, min(start, end - size))
    start = _snap(text, start, step=1, stop=first)
    if last < end:
        return start, _snap(text, end, step=-1, stop=last)
    # The match itself is longer than the passage.
    cut = _snap(text, end, step=-1, stop=start)
    return start, cut if cut > start else end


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
        # Two matches in one word go together, however long it is.
        until = max(start + reach, free[left][1])
        while right < len(free) and free[right][1] <= until:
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
    if not passages:
        return ""
    merged: list[Span] = []
    for start, end in sorted(passages):
        if merged and start <= merged[-1][1] + len(_JOINT):
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    if merged == [(0, len(text))]:
        return text
    body = _JOINT.join(text[start:end].strip() for start, end in merged)
    lead = ELLIPSIS if merged[0][0] > 0 else ""
    tail = ELLIPSIS if merged[-1][1] < len(text) else ""
    return f"{lead}{body}{tail}"


def _first_word(text: str) -> int:
    return len(text) - len(text.lstrip())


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
    asked = query_terms(queries, language=language)
    return excerpt_terms(text, asked, max_chars, language=language, passages=passages)


def excerpt_terms(
    text: str,
    asked: Sequence[Sequence[str]],
    max_chars: int,
    *,
    language: str = "default",
    passages: int | None = None,
) -> str:
    """Return *text*, or at most *max_chars* characters of it around the matches.

    *asked* holds the words of each query, as :func:`query_terms` returns them.

    Up to *passages* passages are kept: first the one that covers the most, and
    the rarest, query words; then those that add words not shown yet, preferring
    the last of equally good places, because a text that corrects itself does so
    further down. Without any match the beginning is returned.
    """
    if len(text) <= max_chars:
        return text
    if max_chars <= 0:
        return ""
    if max_chars < 2 * len(ELLIPSIS):
        return ""
    if max_chars == 2 * len(ELLIPSIS):
        start = _first_word(text)
        piece = text[start : start + max_chars - len(ELLIPSIS)].strip()
        return f"{piece}{ELLIPSIS}" if piece else ""
    count = default_passages(max_chars) if passages is None else max(1, passages)
    located, weights = _locate(text, asked, nordic=is_nordic(language))
    marks = [(*_whole_word(text, start, end), term) for start, end, term in located]
    room = max_chars - 2 * len(ELLIPSIS)
    while count > 1 and room - (count - 1) * len(_JOINT) < count:
        count -= 1
    if not marks:
        start = _first_word(text)
        end = _snap(text, start + room, step=-1, stop=start)
        return _join(text, [(start, end if end > start else start + room)])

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


def _pieces(text: str, size: int) -> list[Span]:
    """Cut *text* into pieces of at most *size*, after a line or sentence if possible."""
    size = max(1, size)
    pieces: list[Span] = []
    start = 0
    while len(text) - start > size:
        end = start + size
        half = start + size // 2
        cut = max(text.rfind("\n", half, end), text.rfind(". ", half, end)) + 1
        end = cut if cut > start else _snap(text, end, step=-1, stop=start + 1)
        if end <= start:
            end = start + 1
        pieces.append((start, end))
        start = end
    pieces.append((start, len(text)))
    return pieces


def page_end(text: str, start: int, size: int) -> int:
    """Return where a part of at most *size* characters from *start* ends.

    Parts that follow each other join to the text, and none ends inside a value.
    """
    if len(text) - start <= size:
        return len(text)
    return _snap(text, start + size, step=-1, stop=start + 1)


def _rank_weights(count: int, scores: Sequence[float] | None) -> list[float]:
    """Return per-rank multiplicative weights from optional retrieval *scores*."""
    base = [1.0 / ((1 + rank) ** _RANK_POWER) for rank in range(count)]
    if scores is None:
        return base
    if len(scores) != count:
        raise ValueError(f"scores length ({len(scores)}) must match texts ({count})")
    pos: list[float] = []
    for score in scores:
        if isinstance(score, bool):
            raise TypeError("scores must contain numbers, not bool")
        val = float(score)
        pos.append(val if math.isfinite(val) and val > 0.0 else 0.0)
    top = max(pos, default=0.0)
    if top <= 0.0:
        return base
    return [
        (_SCORE_FLOOR + (1.0 - _SCORE_FLOOR) * (score / top)) * weight
        for score, weight in zip(pos, base)
    ]


def _passage_worths(
    found: Sequence[AbstractSet[str]],
    ranks: Sequence[int],
    says: Mapping[str, float],
    asked: AbstractSet[str],
    rank_weights: Sequence[float],
) -> list[float]:
    """Return how well each passage, with those next to it, answers *asked*.

    A neighbour counts even if it says none of the words: the value of a heading, a
    question or a table header stands in the next passage as often as in its own.
    """
    # ``fsum``: the last digits must not depend on the order of a set.
    own = [
        math.fsum(map(says.__getitem__, words & asked)) if words else 0.0
        for words in found
    ]
    worth = []
    last = len(own) - 1
    for index, (rank, gain) in enumerate(zip(ranks, own)):
        before = own[index - 1] if index and ranks[index - 1] == rank else 0.0
        after = own[index + 1] if index < last and ranks[index + 1] == rank else 0.0
        gain += _NEIGHBOUR_WEIGHT * max(before, after)
        worth.append(gain * rank_weights[rank])
    return worth


def share_passages(
    texts: Sequence[str],
    queries: Sequence[str],
    total: int,
    *,
    limit: int | None = None,
    language: str = "default",
    scores: Sequence[float] | None = None,
    guarantee_top: int | None = None,
) -> list[str]:
    """Cut ranked *texts* down to the passages, of all of them, that match best.

    Every text first gets its own best passage (more than *total* characters
    together, if there are that many texts), and then every query. The rest goes
    to the best passages left, wherever they are, so a long text that mentions a
    query word once does not take the room of one that answers. A passage counts
    for the one query it answers best, so that a question with many words does not
    take the room of another in the same search. No text gets more than *limit*,
    and none is cut to leave out less than a passage if there is room for it.

    Optional *scores* weight passages by retrieval score in addition to rank.
    When *guarantee_top* is set, only the top *guarantee_top* texts receive an
    unconditional slot; lower-ranked texts compete in the remaining budget and
    return ``""`` if they win no passages.
    """
    if not texts:
        return []
    rank_weights = _rank_weights(len(texts), scores)
    guaranteed = (
        len(texts) if guarantee_top is None else max(0, min(len(texts), guarantee_top))
    )
    if total <= 0 or (limit is not None and limit <= 0):
        return ["" for _ in texts]
    cap = total if limit is None else min(total, limit)
    if cap <= len(_JOINT):
        out: list[str] = []
        for rank, text in enumerate(texts):
            if rank >= guaranteed:
                out.append("")
            elif len(text) <= cap:
                out.append(text)
            elif cap > len(ELLIPSIS):
                start = _first_word(text)
                piece = text[start : start + cap - len(ELLIPSIS)].strip()
                out.append(f"{piece}{ELLIPSIS}" if piece else "")
            else:
                out.append("")
        return out

    most = cap - len(_JOINT)
    room = max(_MIN_PASSAGE_CHARS, total // max(1, guaranteed)) - len(_JOINT)
    size = max(1, min(_PASSAGE_CHARS, room, most))
    nordic = is_nordic(language)
    asked = query_terms(queries, language=language)
    ranks: list[int] = []
    spans: list[Span] = []
    found: list[set[str]] = []
    for rank, text in enumerate(texts):
        marks, _ = _locate(text, asked, nordic=nordic, every=True)
        at = 0
        for span in _pieces(text, size):
            ranks.append(rank)
            spans.append(span)
            words: set[str] = set()
            while at < len(marks) and marks[at][0] < span[1]:
                words.add(marks[at][2])
                at += 1
            found.append(words)

    spread = Counter(word for words in found for word in words)
    says = {word: math.log(1 + len(found) / count) for word, count in spread.items()}
    overall = _passage_worths(found, ranks, says, says.keys(), rank_weights)
    best: dict[int, int] = {}
    for index, rank in enumerate(ranks):
        if rank not in best or 0 < overall[index] >= overall[best[rank]]:
            best[rank] = index
    for rank, index in best.items():
        # Without a match the text begins with its first words, not blank space.
        blank = _first_word(texts[rank]) if overall[index] <= 0 else 0
        while spans[index][1] <= blank < len(texts[rank]):
            index += 1
        best[rank] = index
    of_texts = {index for rank, index in best.items() if rank < guaranteed}

    # How close to the best answer to a query, and how many answers to it are
    # better. The second lets queries take turns between equally good passages.
    answers = [(0.0, 0)] * len(spans)
    for terms in asked:
        worth = _passage_worths(found, ranks, says, set(terms), rank_weights)
        matching = [index for index in range(len(spans)) if worth[index] > 0]
        matching.sort(key=lambda k: (-worth[k], -overall[k]))
        for better, index in enumerate(matching):
            answer = worth[index] / worth[matching[0]], -better
            answers[index] = max(answers[index], answer)

    def order(index: int) -> tuple[bool, float, int, float]:
        share, better = answers[index]
        return index not in of_texts, -share, -better, -overall[index]

    chosen: list[list[Span]] = [[] for _ in texts]
    used = [0] * len(texts)
    total_used = 0
    ranked = sorted(range(len(spans)), key=order)
    if guarantee_top is not None:
        # Repeated logs can exhaust the allowance before a different value
        # is shown. Prefer distinct passages, retaining each guaranteed hit
        # and trying repeats last in their original rank order if room remains.
        seen: set[str] = set()
        repeats: list[int] = []
        for index in ranked:
            rank, span = ranks[index], spans[index]
            cost = span[1] - span[0] + len(_JOINT)
            fits = total_used + cost <= total and used[rank] + cost <= most + len(
                _JOINT
            )
            if not (index in of_texts or (answers[index][0] > 0 and fits)):
                continue
            piece = texts[rank][span[0] : span[1]].strip()
            if (
                index not in of_texts
                and len(piece) >= _MIN_PASSAGE_CHARS
                and piece in seen
            ):
                repeats.append(index)
                continue
            chosen[rank].append(span)
            used[rank] += cost
            total_used += cost
            seen.add(piece)
        for index in repeats:
            rank, span = ranks[index], spans[index]
            cost = span[1] - span[0] + len(_JOINT)
            if (
                answers[index][0] > 0
                and total_used + cost <= total
                and used[rank] + cost <= most + len(_JOINT)
            ):
                chosen[rank].append(span)
                used[rank] += cost
                total_used += cost
    else:
        for index in ranked:
            rank, span = ranks[index], spans[index]
            cost = span[1] - span[0] + len(_JOINT)
            fits = total_used + cost <= total and used[rank] + cost <= most + len(
                _JOINT
            )
            if index in of_texts or (answers[index][0] > 0 and fits):
                chosen[rank].append(span)
                used[rank] += cost
                total_used += cost
    for rank, text in enumerate(texts):
        # Leaving out a few words saves nothing: the reader has to ask for them.
        whole = len(text) + len(_JOINT)
        fits = total_used - used[rank] + whole <= total and len(text) <= most
        if chosen[rank] and fits and whole - used[rank] <= size:
            total_used += whole - used[rank]
            chosen[rank] = [(0, len(text))]
            used[rank] = whole
    return [_join(text, parts) for text, parts in zip(texts, chosen)]


def _unspaced_places(text: str, query: str) -> list[tuple[int, int, str]]:
    """Return where *text* has two letters in a row that *query* has too.

    Only for scripts without spaces. Nothing shows where a word ends in them, and
    the whole clause that was asked seldom stands in the text. A letter that stands
    alone in the query is looked for alone.
    """
    runs = _UNSPACED_RUN_RE.findall(normalize_text("NFC", query))
    pairs = dict.fromkeys(
        run[at : at + 2] for run in runs for at in range(max(1, len(run) - 1))
    )
    counts = {
        pair: count
        for pair in islice(pairs, _MAX_QUERY_TERMS)
        if (count := text.count(pair))
    }
    return [
        (*place, pair)
        for pair in _rarest(counts, [list(counts)])
        for place in _all_places(text, pair, whole=False)
    ]


def focus_passages(
    text: str, query: str, max_chars: int, *, language: str = "default"
) -> tuple[list[Span], int]:
    """Return where the passages of *text* that answer *query* start and end.

    They come in the order of the text, never overlap and hold at most
    *max_chars* characters together. The second value is how many passages were
    left out that say at least half as much as the best one. Nothing is returned
    if no word of the query occurs.

    A long log says one thing many times, and what it says last usually holds. So
    the last of those passages is always among them, next to the best one.
    """
    # ``Redis端口`` is two words, but no space says so. Each script is read alone.
    asked = query_terms([_UNSPACED_RUN_RE.sub(r" \g<0> ", query)], language=language)
    spaced = _UNSPACED_RE.sub(" ", text)
    marks, _ = _locate(spaced, asked, nordic=is_nordic(language), every=True)
    marks = sorted([*marks, *_unspaced_places(text, query)])
    if not marks:
        return [], 0
    # At most half of the room, so that the best and the last one both fit.
    spans = _pieces(text, min(_FOCUS_CHARS, max_chars // 2))
    found: list[set[str]] = []
    at = 0
    for _, end in spans:
        words: set[str] = set()
        while at < len(marks) and marks[at][0] < end:
            words.add(marks[at][2])
            at += 1
        found.append(words)

    spread = Counter(word for words in found for word in words)
    says = {word: math.log(1 + len(found) / count) for word, count in spread.items()}
    # ``fsum``: the last digits must not depend on the order of a set.
    own = [math.fsum(says[word] for word in words) for words in found]
    # As in ``_passage_worths``: a value often stands next to the word that names it.
    worth = [
        gain + _NEIGHBOUR_WEIGHT * max(before, after)
        for before, gain, after in zip([0.0, *own], own, [*own[1:], 0.0])
    ]
    ranked = sorted(
        (index for index, gain in enumerate(worth) if gain > 0),
        key=lambda index: (-worth[index], -index),
    )
    most = max(own)
    strong = [index for index, gain in enumerate(own) if 2 * gain >= most]
    chosen: set[int] = set()
    used = 0
    for index in dict.fromkeys([ranked[0], strong[-1], *ranked]):
        size = spans[index][1] - spans[index][0]
        if used + size <= max_chars:
            chosen.add(index)
            used += size

    shown: list[Span] = []
    for index in sorted(chosen):
        start, end = spans[index]
        if shown and shown[-1][1] == start:
            start = shown.pop()[0]
        shown.append((start, end))
    return shown, sum(index not in chosen for index in strong)


__all__ = [
    "ELLIPSIS",
    "default_passages",
    "excerpt",
    "excerpt_terms",
    "focus_passages",
    "page_end",
    "query_terms",
    "share_passages",
    "shared_words",
    "telling_words",
]

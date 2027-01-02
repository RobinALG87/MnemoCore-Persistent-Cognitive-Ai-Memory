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
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet

from mnemocore.agent_memory.untrusted import normalize_text

from .fts_index import (
    _TOKEN_RE,
    _compounds,
    is_nordic,
    language_stopwords,
    stem_nordic_token,
)
from .sentences import is_abbreviation_dot

ELLIPSIS = "\u2026"
_JOINT = f" {ELLIPSIS} "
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
    "[\u0e00-\u109f\u1780-\u17ff\u3005-\u3007\u3040-\u312f\u31f0-\u31ff"
    "\u3400-\u9fff\uf900-\ufaff\uff66-\uff9f\U00020000-\U0003ffff]"
)
#: A run of such letters, or of any others.
_SCRIPT_RE = re.compile(
    f"(?:{_UNSPACED_RE.pattern})+|(?:(?!{_UNSPACED_RE.pattern}).)+", re.DOTALL
)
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
#: How much longer than its size a passage may be to end with its sentence.
_STRETCH = 1.5
#: When results share a budget, a longer line than this is a passage of its own: in
#: a log, a list or a table the lines next to a match are about something else.
_LINE_CHARS = 20
#: A line of at least this length can be folded: its sentence goes on in the next.
_FOLDED_CHARS = 60
#: How far from such a line to look for the longest one of its paragraph.
_FOLDED_REACH = 600
_BLANK_LINE_RE = re.compile(r"\n\s*\n")
#: The end of a sentence, with its closing quotes or marks, or line breaks.
_STOP_RE = re.compile(
    "(?<![.!?\u2026])[.!?\u2026]+[\"'\u201d\u2019\u00bb)\\]*_`]*(?=[ \\t])"
    "|[\u3002\uff01\uff1f]+[\u300d\u300f\u201d]*"
    "|\\r?\\n(?:[ \\t]*\\r?\\n)*"
)
#: ``2.`` or ``b.`` at the start of a line: a label, not a sentence.
_LABEL_RE = re.compile(r"(?:^|\n)[ \t>#*-]*(?:\d{1,3}|[^\W\d_])\.$")
#: How a line begins: its indentation, and the mark of a list item or a table row.
_LINE_START_RE = re.compile(r"([ \t]*)(?:([-*+\u2022]|\d{1,3}[.)])[ \t]|(\|))?")
#: The newest answer to a query: how much of the best match it must have, among how
#: many later passages to look for its updates, and in what share of those the word
#: that links two of them may stand.
_NEWEST_SHARE = 0.6
_MAX_NEWER = 400
_LINK_COMMON = 0.1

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
    only common ones: ``WHO``. A name that is written together comes first, as its
    words with a space between them.
    """
    asked = [
        [
            *_names(query, language),
            *(
                _informative(query, language)
                or _informative(query, language, frozenset())
            ),
        ]
        for query in queries
    ]
    return [terms[:_MAX_QUERY_TERMS] for terms in asked if terms]


def _names(query: str, language: str) -> list[str]:
    """Return the names in *query*: ``src billing py`` for ``src/billing.py``."""
    return [
        " ".join(
            word.casefold() if is_nordic(language) else _fold(word, nordic=False)
            for _, _, word in _iter_words(name)
        )
        for name in _compounds(query, language_stopwords(language)).values()
    ]


def _is_combining_mark(char: str) -> bool:
    """Whether *char* is a Unicode combining mark (Mn, Mc, Me)."""
    return char > "\u02ff" and unicodedata.category(char)[0] == "M"


def _iter_marked_tokens(text: str) -> Iterator[tuple[int, int, str]]:
    """Yield ``(start, end, token)`` for each word including Unicode combining marks.

    Nothing shows where a word ends in a script without spaces, and the whole clause
    that was asked seldom stands in a text. So each two letters in a row are a word,
    and a letter that stands alone is one: ``端口是`` is ``端口`` and ``口是``.
    """
    for start, end, token in _iter_words(text):
        if token.isascii() or not _UNSPACED_RE.search(token):
            yield start, end, token
            continue
        for part in _SCRIPT_RE.finditer(token):
            first, last = part.span()
            if not _UNSPACED_RE.match(token, first):
                yield start + first, start + last, part.group()
                continue
            # A letter brings its marks: ``カ`` and a separate voicing mark are one.
            letters = [
                at
                for at in range(first, last)
                if at == first or not _is_combining_mark(token[at])
            ]
            for begin, finish in zip(letters, [*letters[2:], last]):
                yield start + begin, start + finish, token[begin:finish]


def _iter_words(text: str) -> Iterator[tuple[int, int, str]]:
    """Yield ``(start, end, word)`` for each unbroken run of letters and digits."""
    if text.isascii():
        for match in _TOKEN_RE.finditer(text):
            yield match.start(), match.end(), match.group()
        return
    start = end = 0
    for match in _TOKEN_RE.finditer(text):
        if match.start() != end:
            if end:
                yield start, end, text[start:end]
            start = match.start()
        end = match.end()
        while end < len(text) and _is_combining_mark(text[end]):
            end += 1
    if end:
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


def _joins(char: str) -> bool:
    """Whether *char* makes one word of it and a spaced word next to it."""
    if char.isascii():
        return char.isalnum()
    return (char.isalnum() or _is_combining_mark(char)) and not _UNSPACED_RE.match(char)


def _stands_alone(text: str, start: int, end: int) -> bool:
    before = start > 0 and _joins(text[start - 1])
    return not (before or (end < len(text) and _joins(text[end])))


def _places(text: str, term: str, *, whole: bool) -> list[Span]:
    """Return the first and last places of *term* in lowercased *text*."""
    if " " in term:
        return _ends(_all_places(text, term, whole=whole))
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
    """Return every place of *term*, a word or a name, in lowercased *text*."""
    if " " in term:
        words = r"[_./\\:@-]+".join(map(re.escape, term.split()))
        spans = (match.span() for match in re.finditer(words, text))
        return [span for span in spans if _stands_alone(text, *span)]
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
        counts = {
            term: count
            for term in wanted
            if (
                count := len(_all_places(plain, term, whole=True))
                if " " in term
                else plain.count(term)
            )
        }
        for term in _rarest(counts, asked):
            places = find(plain, term, whole=not _UNSPACED_RE.match(term))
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
        lowered = text.lower()
        if len(lowered) != len(text):
            # Length-changing lowercase (e.g. Turkish ``İ``) skips the fast path;
            # match compound paths and long substrings directly against *text*.
            for term in wanted:
                if term in met:
                    continue
                if " " in term:
                    words = r"[_./\\:@-]+".join(map(re.escape, term.split()))
                    places = [
                        match.span()
                        for match in re.finditer(words, text, re.IGNORECASE)
                        if _stands_alone(text, *match.span())
                    ]
                    if places:
                        met[term] = places
                elif len(term) >= 4:
                    places = [
                        match.span()
                        for match in re.finditer(re.escape(term), text, re.IGNORECASE)
                    ]
                    if places:
                        met[term] = places
        for term in wanted if nordic and len(lowered) == len(text) else ():
            # ``timeout`` in ``uploadTimeoutMs``, as above.
            if term not in met and len(term) >= 4:
                if places := _all_places(lowered, term, whole=False):
                    met[term] = places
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
    return char in "\u200c\u200d" or _is_combining_mark(char)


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


def _is_edge(text: str, index: int) -> bool:
    left, right = text[index - 1], text[index]
    return "_" in (left, right) or not (_in_word(left) and _in_word(right))


def _is_separator(text: str, index: int) -> bool:
    """Whether *index* is next to a separator in ``1.5,2.5,...`` or ``one_two_...``."""
    left, right = text[index - 1], text[index]
    if "." in (left, right) or (left in "+-\u2212" and right.isdigit()):
        return False
    return _is_edge(text, index)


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


def _is_folded(text: str, at: int, stop: int) -> bool:
    """Whether the line break ``text[at:stop]`` stands inside a sentence.

    So it does in text with lines of equal length, as in commit messages: the next
    word had no room in the line. In a log or a list of settings it mostly had.
    """
    if at < _FOLDED_CHARS or "\n" in text[at - _FOLDED_CHARS : at]:
        return False
    if text.count("\n", at, stop) > 1 or text[at - 1] in ".!?:;":
        return False
    above = _BLANK_LINE_RE.split(text[max(0, at - _FOLDED_REACH) : at])[-1]
    below = _BLANK_LINE_RE.split(text[stop : stop + _FOLDED_REACH])[0]
    word = below.split(None, 1)[:1]
    if not word or not word[0][0].islower():
        return False
    lines = above.splitlines()
    width = len(lines[-1]) + 1 + len(word[0])
    return width >= max(map(len, lines + below.splitlines()))


def _stops(text: str, start: int = 0, end: int | None = None) -> list[int]:
    """Return where the sentences and lines of ``text[start:end]`` end, in order."""
    stops: list[int] = []
    begin = start
    for found in _STOP_RE.finditer(text, start, len(text) if end is None else end):
        at, stop = found.span()
        if text[at] == "." and stop - at == 1:
            if _LABEL_RE.search(text, max(0, at - 12), stop):
                continue
            after = stop
            while after < len(text) and text[after] in " \t":
                after += 1
            if is_abbreviation_dot(text, at, after, begin):
                continue
        elif text[stop - 1] == "\n" and _is_folded(text, at, stop):
            continue
        stops.append(stop)
        begin = stop
    return stops


def _sentences_around(text: str, match: Span, size: int) -> Span | None:
    """Return the whole sentences around *match* that fit in *size*.

    Of one that is longer the end is kept rather than the start: ``only if`` and
    ``except`` follow what they limit more often than not.
    """
    first, last = match
    # Nothing further away than this can fit; the margin is for abbreviations.
    reach = size + 32
    near = _stops(text, max(0, first - reach), min(len(text), last + reach))
    edges = [0, *near, len(text)]
    begin = bisect_right(edges, first, hi=len(edges) - 1) - 1
    finish = bisect_left(edges, last, lo=begin + 1)
    if edges[finish] - edges[begin] > size:
        if edges[finish] - first > size:
            return None
        return _snap(text, edges[finish] - size, step=1, stop=first), edges[finish]
    while finish + 1 < len(edges) and edges[finish + 1] - edges[begin] <= size:
        finish += 1
    while begin and edges[finish] - edges[begin - 1] <= size:
        begin -= 1
    return edges[begin], edges[finish]


def _passage(text: str, match: Span, size: int) -> Span:
    """Return at most *size* characters around *match*, of whole sentences if they fit."""
    first, last = match
    # A match inside a path brings all of it, if there is room.
    before, after = _short_run(text, first), _short_run(text, last - 1)
    if after and after[1] - first <= size:
        last = after[1]
    if before and last - before[0] <= size:
        first = before[0]
    if last - first <= size:
        whole = _sentences_around(text, (first, last), size)
        if whole is not None:
            return whole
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


def _beginning(text: str, size: int) -> str:
    """Return the start of *text* where there is no room for a passage."""
    piece = text.lstrip()[: max(0, size - len(ELLIPSIS))].rstrip()
    return f"{piece}{ELLIPSIS}" if piece else ""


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
    if max_chars <= 2 * len(ELLIPSIS):
        return _beginning(text, max_chars)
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

    used = 0
    matches: list[Span] = []
    chosen: list[Span] = []
    shown: set[str] = set()
    for index in range(count):
        # A passage of short sentences leaves room for the next ones.
        later = count - index - 1
        size = (room - used - later * len(_JOINT)) // (later + 1)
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
        used += span[1] - span[0] + len(_JOINT)
        shown |= {
            term for start, end, term in marks if start < span[1] and end > span[0]
        }
    if len(chosen) < count:
        size = (room - (len(chosen) - 1) * len(_JOINT)) // len(chosen)
        chosen = [_passage(text, match, size) for match in matches]
    return _join(text, chosen)


def _piece_end(
    text: str, stops: Sequence[int], start: int, size: int, most: int, line: int
) -> int:
    """Return where a piece of about *size* from *start* ends, after a sentence if any."""
    at = bisect_right(stops, start + size)
    for stop in stops[bisect_right(stops, start + line, hi=at) : at]:
        if text[stop - 1] == "\n":
            return stop
    if len(text) - start <= size:
        return len(text)
    before = stops[at - 1] if at else 0
    if before > start + size // 2:
        return before
    if at < len(stops) and stops[at] <= start + most:
        return stops[at]
    if before > start:
        return before
    end = _snap(text, start + size, step=-1, stop=start + 1)
    # A longer unbroken value is cut where the room ends, not after one character.
    return end if end > start + 1 else start + size


_DIFF_BREAK = re.compile(r"\r?\n|\\(?:r\\)?n")
_HUNK = re.compile(r"@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")


def _replacements(text: str, most: int) -> Iterator[Span]:
    """Keep short one-for-one edits together, including diffs in JSON logs."""
    header = _HUNK.search(text)
    if header is None:
        return
    current = header.end()
    before_minus = False
    for boundary in _DIFF_BREAK.finditer(text, header.end()):
        following = boundary.end()
        if (
            not before_minus
            and text.startswith("-", current)
            and text.startswith("+", following)
        ):
            stop = _DIFF_BREAK.search(text, following, current + most + 1)
            end = stop.end() if stop else len(text)
            if end - current <= most and not text.startswith("+", end):
                yield current, end
        before_minus = text.startswith("-", current)
        current = following


def _pieces(text: str, size: int, most: int, *, line: int) -> list[Span]:
    """Cut *text* into pieces of about *size*, each to the end of a sentence or line.

    A sentence or a replacement may extend beyond *size*, never beyond *most*.
    A line of more than *line* characters ends its piece.
    """
    size = max(1, size)
    pieces: list[Span] = []
    start = 0
    stops = _stops(text) if len(text) > size else []
    pairs = _replacements(text, most)
    pair = next(pairs, None)
    while start < len(text):
        end = _piece_end(text, stops, start, size, max(size, most), line)
        if pair is not None:
            if start == pair[0]:
                end = pair[1]
                pair = next(pairs, None)
            elif end > pair[0]:
                end = pair[0]
        pieces.append((start, end))
        start = end
    return pieces or [(0, 0)]


def _words_in(
    spans: Sequence[Span], marks: Sequence[tuple[int, int, str]]
) -> list[set[str]]:
    """Return which of the words of *marks* start in each of the pieces of a text."""
    found: list[set[str]] = []
    at = 0
    for _, end in spans:
        words: set[str] = set()
        while at < len(marks) and marks[at][0] < end:
            words.add(marks[at][2])
            at += 1
        found.append(words)
    return found


def _says(found: Sequence[AbstractSet[str]]) -> dict[str, float]:
    """Return how much each word says: most of all one that is in few passages."""
    spread = Counter(word for words in found for word in words)
    return {word: math.log(1 + len(found) / count) for word, count in spread.items()}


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


def _leads(
    texts: Sequence[str], spans: Sequence[Span], ranks: Sequence[int]
) -> list[int]:
    """Return, for each passage, the one that introduces it, or the one before it.

    What introduces it is the line above a list, the header of a table, the line with
    less indentation above a block, and for other lines the first of their paragraph.
    The first passage of a text has only itself.
    """
    leads: list[int] = []
    depths: list[int] = []
    for index, (rank, (start, _)) in enumerate(zip(ranks, spans)):
        text = texts[rank]
        if not start:
            leads.append(index)
            depths.append(0)
            continue
        before = spans[index - 1][0]
        if text[start - 1] != "\n":  # The rest of a long line.
            depth = depths[-1] + 1
        else:
            line = _LINE_START_RE.match(text, start)
            indent, item, row = line.groups() if line else ("", None, None)
            depth = 1 + len(indent) + bool(item or row)
            if row and text.startswith("|", before):
                depth += 1
            gap = text[before + len(text[before:start].rstrip()) : start]
            if depth == 1 and gap.count("\n") > 1:
                depth = 0
        lead = index - 1
        while depth and depths[lead] >= depth:
            lead = leads[lead]
        leads.append(lead)
        depths.append(depth)
    return leads


def _passage_worths(
    found: Sequence[AbstractSet[str]],
    ranks: Sequence[int],
    leads: Sequence[int],
    says: Mapping[str, float],
    asked: AbstractSet[str],
) -> list[float]:
    """Return how well each passage, with those next to it, answers *asked*.

    A passage counts even if it says none of the words: the value of a heading, a
    question or a table header stands below it as often as in the same line.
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
        if leads[index] != index:
            # Less with each line in between, so that a list takes no room from others.
            before = max(before, own[leads[index]] / (index - leads[index]))
        after = own[index + 1] if index < last and ranks[index + 1] == rank else 0.0
        worth.append(gain + _NEIGHBOUR_WEIGHT * max(before, after))
    return worth


def _newest_passages(
    texts: Sequence[str],
    spans: Sequence[Span],
    ranks: Sequence[int],
    found: Sequence[AbstractSet[str]],
    asked: Sequence[Sequence[str]],
    worths: Sequence[Sequence[float]],
    times: Sequence[float],
    *,
    language: str,
) -> set[int]:
    """Return, for each query, the newest passage that answers it and its last update.

    Old values are often repeated at length while the change is one short line, so
    the best matches alone can fill a small budget with what no longer holds. An
    update may name only the subject and the value it replaces, ``pump: 30 -> 45``:
    it is found from the newest answer through a rare word that is not in the query,
    and the next update from that one.
    """
    # Further down in one text is later. Of texts from the same moment neither is,
    # and the better match comes first.
    when = [(times[rank], -rank, index) for index, rank in enumerate(ranks)]
    spoken: dict[int, set[str]] = {}

    def words(index: int) -> set[str]:
        if index not in spoken:
            start, end = spans[index]
            spoken[index] = set(_informative(texts[ranks[index]][start:end], language))
        return spoken[index]

    newest: set[int] = set()
    for terms, worth in zip(map(set, asked), worths):
        least = _NEWEST_SHARE * max(worth, default=0.0)
        if least <= 0:
            continue
        last = max(
            (index for index, gain in enumerate(worth) if gain >= least),
            key=when.__getitem__,
        )
        newest.add(last)
        # What stands below the answer can name its subject again and no value.
        same = [index for index, rank in enumerate(ranks) if rank == ranks[last]]
        newest.add(max(same, key=lambda index: (worth[index], index)))
        near = sorted(
            (
                index
                for index, met in enumerate(found)
                if when[index] > when[last]
                and (when[index][0] > when[last][0] or ranks[index] == ranks[last])
                and met & terms
            ),
            key=when.__getitem__,
        )[-_MAX_NEWER:]
        if not near:
            continue
        spread = Counter(word for k in near for word in words(k))
        common = max(2, _LINK_COMMON * len(near))
        for index in near:
            link = (words(index) & words(last)) - terms
            if any(spread[word] <= common for word in link):
                last = index
        newest.add(last)
    return newest


def share_passages(
    texts: Sequence[str],
    queries: Sequence[str],
    total: int,
    *,
    limit: int | None = None,
    language: str = "default",
    scores: Sequence[float] | None = None,
    guarantee_top: int | None = None,
    times: Sequence[float] | None = None,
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

    With *times*, when each text is from, the newest passage that answers a query
    comes before the other matches: see :func:`_newest_passages`.
    """
    if not texts:
        return []
    rank_weights = _rank_weights(len(texts), scores)
    guaranteed = (
        len(texts) if guarantee_top is None else max(0, min(len(texts), guarantee_top))
    )
    cap = total if limit is None else min(total, limit)
    if cap <= len(_JOINT):
        shown = (t if len(t) <= cap else _beginning(t, cap) for t in texts)
        return [t if rank < guaranteed else "" for rank, t in enumerate(shown)]

    most = cap - len(_JOINT)
    room = max(_MIN_PASSAGE_CHARS, total // max(1, guaranteed)) - len(_JOINT)
    size = max(1, min(_PASSAGE_CHARS, room, most))
    longest = min(int(size * _STRETCH), room, most)
    nordic = is_nordic(language)
    asked = query_terms(queries, language=language)
    ranks: list[int] = []
    spans: list[Span] = []
    found: list[set[str]] = []
    for rank, text in enumerate(texts):
        marks, _ = _locate(text, asked, nordic=nordic, every=True)
        pieces = _pieces(text, size, longest, line=_LINE_CHARS)
        ranks += [rank] * len(pieces)
        spans += pieces
        found += _words_in(pieces, marks)

    says = _says(found)
    leads = _leads(texts, spans, ranks)

    def weighted(worth: Sequence[float]) -> list[float]:
        return [gain * rank_weights[rank] for rank, gain in zip(ranks, worth)]

    overall = weighted(_passage_worths(found, ranks, leads, says, says.keys()))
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
    worths = [_passage_worths(found, ranks, leads, says, set(t)) for t in asked]
    for worth in map(weighted, worths):
        matching = [index for index in range(len(spans)) if worth[index] > 0]
        matching.sort(key=lambda k: (-worth[k], -overall[k]))
        for better, index in enumerate(matching):
            answer = worth[index] / worth[matching[0]], -better
            answers[index] = max(answers[index], answer)

    newest: set[int] = set()
    if times is not None:
        newest = _newest_passages(
            texts, spans, ranks, found, asked, worths, times, language=language
        )

    def order(index: int) -> tuple[int, float, int, float]:
        share, better = answers[index]
        turn = 0 if index in of_texts else 1 if index in newest else 2
        return turn, -share, -better, -overall[index]

    chosen: list[list[Span]] = [[] for _ in texts]
    used = [0] * len(texts)

    def take(index: int) -> bool:
        """Show a passage if it is the best of its text, or an answer that fits."""
        rank, (start, end) = ranks[index], spans[index]
        cost = end - start + len(_JOINT)
        fits = sum(used) + cost <= total and used[rank] + cost <= cap
        if index in of_texts or (answers[index][0] > 0 and fits):
            chosen[rank].append((start, end))
            used[rank] += cost
            return True
        return False

    seen: set[str] = set()
    repeats: list[int] = []
    for index in sorted(range(len(spans)), key=order):
        start, end = spans[index]
        piece = texts[ranks[index]][start:end].strip()
        if (
            guarantee_top is not None
            and piece in seen
            and len(piece) > _LINE_CHARS
            and index not in of_texts
            and index not in newest
        ):
            # Repeated lines of a log would fill the room before another value.
            repeats.append(index)
        elif take(index):
            seen.add(piece)
    for index in repeats:
        take(index)
    for rank, text in enumerate(texts):
        # Leaving out a few words saves nothing: the reader has to ask for them.
        whole = len(text) + len(_JOINT)
        fits = sum(used) - used[rank] + whole <= total and len(text) <= most
        if chosen[rank] and fits and whole - used[rank] <= size:
            chosen[rank] = [(0, len(text))]
            used[rank] = whole
    return [_join(text, parts) for text, parts in zip(texts, chosen)]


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
    asked = query_terms([query], language=language)
    marks, _ = _locate(text, asked, nordic=is_nordic(language), every=True)
    if not marks:
        return [], 0
    # At most half of the room, so that the best and the last one both fit.
    half = max_chars // 2
    size = min(_FOCUS_CHARS, half)
    # There is room for the lines around a match, so none is a passage of its own.
    spans = _pieces(text, size, min(int(size * _STRETCH), half), line=size)
    found = _words_in(spans, marks)
    says = _says(found)
    own = [math.fsum(says[word] for word in words) for words in found]
    ranks = [0] * len(spans)
    leads = _leads([text], spans, ranks)
    worth = _passage_worths(found, ranks, leads, says, says.keys())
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
    "telling_words",
]

"""Point to later entries that may hold a changed value.

A value that is discussed at length and then changed in one short line ("Kiln:
1010 -> 1040") or implicit request ("Can you put the 3d printer at 215C?") ranks
by its old value: the talk shares many words with the question, the change hardly
any. The ranking is left alone. Instead this looks at the newest result that
answers the question, its neighboring words, and any structurally typed value slot
standing next to the query match. A strictly later entry is reported when it
carries over the old value, pairs the anchor's subject/entity with a differing
value of the same structural shape, or reuses a previously observed categorical
domain value for the same subject.

That is a hint, not a verdict. An entry that only says "make it 1040 instead"
shares no subject or value anchor and is never found, so finding nothing proves
nothing.

Pure standard library, deterministic, zero phrase rules, zero word/unit tables,
and no model calls.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime

from mnemocore.agent_memory import MemoryRecord
from mnemocore.agent_memory.untrusted import normalize_text

from .fts_index import ScopedFTSIndex, _tokens
from .snippets import excerpt_terms, query_terms

#: The most hints of a search for several things at once.
_MAX_TOTAL = 8
DEFAULT_LATER_RELATED = 2
MAX_LATER_RELATED = 5
#: How many words from a question word a carried-over word or value slot may stand.
_REACH = 4
#: How many words apart linked words may stand in a later entry.
_NEAR = 8
#: How far from the query match anchor-only entity tokens are collected.
_ANCHOR_REACH = 8
#: A result answers the question if it holds this much of what the best one holds.
_COVERAGE = 0.8
#: A word in more entries than this links nothing.
_COMMON_SHARE = 0.1
_COMMON_FLOOR = 10
#: Work limits: words that link, entries looked at, and split sub-queries.
_MAX_LINKS = 32
_MAX_CHECKED = 60
_MAX_ACTIVE_QUERIES = 16
#: Of a longer text only the passage that matches the question best is read.
_LONG_TEXT_CHARS = 4_000
_PASSAGE_CHARS = 800
_NUMBER_WITH_UNIT = re.compile(r"(\d+)[^\W\d_]{1,4}")

# Purely structural value-slot scanner (linear-time, no word/unit/phrase tables).
_VALUE_SLOT_RE = re.compile(
    r"""
    (?P<date>\b\d{4}-\d{2}-\d{2}\b)
    | (?P<time>\b\d{1,2}:\d{2}(?::\d{2})?\b)
    | (?P<sym>(?:[$€£¥])[ \t]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?))
    | (?P<ver>\b[vV]?\d+\.\d+(?:\.\d+)+\b|\b[vV]\d+\.\d+\b)
    | (?P<prefid>\b[A-Za-z]{2,16}[-_]\d+(?:\.\d+)*\b)
    | (?P<slash>\b\d+(?:\.\d+)?[ \t]+[A-Za-z]{1,4}/[A-Za-z]{1,4}\b)
    | (?P<glued>\b\d+(?:\.\d+)?(?:%(?![^\W\d_])|[^\W\d_]{1,6}\b))
    | (?P<num>\b\d+(?:\.\d+)?\b)
    """,
    re.VERBOSE | re.UNICODE,
)
_NEXT_WORD_RE = re.compile(r"^[ \t]+([^\W\d_]{1,10})(?![^\W\d_]|/)", re.UNICODE)
_TOKEN_SPAN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_GLUED_SPLIT_RE = re.compile(r"^(\d+(?:\.\d+)?)(%|[^\W\d_]{1,6})$", re.UNICODE)
_UNCLEAR = -1  # another word stands between the subject and the value
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?;])[ \t]+|\r?\n+")
_LIST_START_RE = re.compile(r"^\d{1,2}[.)]\s")
_VOWELS = frozenset("aeiouyåäöæøàáâãèéêëìíîïòóôõùúûüýÿ")


def _is_abbreviation_dot(
    text: str, dot_pos: int, next_pos: int, seg_start: int
) -> bool:
    """Return True when the ``.`` at *dot_pos* is an abbreviation, not a sentence end.

    Purely structural (zero language word lists): keeps multi-period abbreviations
    (``t.ex.``, ``bl.a.``, ``e.g.``, ``i.e.``, ``d.v.s.``, ``a.m.``), initials,
    vowelless short abbreviations (``kl.``, ``nr.``, ``Dr.``, ``vs.``), short
    abbreviations before a non-list digit (``fig. 2``, ``ca. 10``), and mid-sentence
    abbreviations followed by a lowercase word inside a capitalized sentence
    (``... etc. for errors?``) intact, while still splitting after dotted identifiers
    or version numbers at sentence end (``app.config. Next``, ``v2.4.1. Next``).
    """
    rest = text[next_pos:]
    if not rest:
        return False
    tok_start = dot_pos
    while (
        tok_start > seg_start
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
        seg_first = text[seg_start:dot_pos].lstrip("([\"'«“‘ \t")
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
                and _is_abbreviation_dot(text, punct_pos, match.end(), seg_start)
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


@dataclass(frozen=True, slots=True)
class LaterRelated:
    """A memory observed after the result *later_than*, which it may update."""

    memory: MemoryRecord
    later_than: str
    #: The words that link the two, in the order the memory uses them.
    words: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ValueSlot:
    """One structurally typed value occurrence with character and word offsets."""

    shape: str
    value: str
    start: int
    end: int
    word_index: int
    raw_token: str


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


def _norm_number(text: str) -> str:
    return text.strip().lower()


def _token_starts(text: str) -> list[int]:
    return [match.start() for match in _TOKEN_SPAN_RE.finditer(text)]


def _word_idx_at(tok_starts: Sequence[int], pos: int) -> int:
    lo, hi = 0, len(tok_starts)
    while lo < hi:
        mid = (lo + hi) // 2
        if tok_starts[mid] <= pos:
            lo = mid + 1
        else:
            hi = mid
    return max(0, lo - 1)


def _same_line(text: str, pos_a: int, pos_b: int) -> bool:
    lo, hi = (pos_a, pos_b) if pos_a <= pos_b else (pos_b, pos_a)
    return "\n" not in text[lo:hi]


def _extract_value_slots(
    text: str,
    stopwords: AbstractSet[str],
    *,
    excluded_units: AbstractSet[str] = frozenset(),
    tok_starts: Sequence[int] | None = None,
) -> list[_ValueSlot]:
    """Extract structural value slots with character and token offsets."""
    starts = _token_starts(text) if tok_starts is None else tok_starts
    slots: list[_ValueSlot] = []
    for match in _VALUE_SLOT_RE.finditer(text):
        kind = match.lastgroup
        raw = match.group(0)
        start, end = match.start(), match.end()
        widx = _word_idx_at(starts, start)
        if kind == "date":
            slots.append(_ValueSlot("date", raw, start, end, widx, raw))
        elif kind == "time":
            slots.append(_ValueSlot("time", raw, start, end, widx, raw))
        elif kind == "sym":
            sym = raw[0]
            num = _norm_number(raw[1:].replace(",", ""))
            slots.append(_ValueSlot(f"sym:{sym}", num, start, end, widx, raw))
        elif kind == "ver":
            val = raw.lstrip("vV")
            slots.append(_ValueSlot("ver", val, start, end, widx, raw))
        elif kind == "prefid":
            prefix, num = re.split(r"[-_]", raw, maxsplit=1)
            slots.append(
                _ValueSlot(f"id:{prefix.casefold()}", num, start, end, widx, raw)
            )
        elif kind == "slash":
            num_part, unit_part = raw.split(None, 1)
            slots.append(
                _ValueSlot(
                    f"u:{unit_part.casefold()}",
                    _norm_number(num_part),
                    start,
                    end,
                    widx,
                    raw,
                )
            )
        elif kind == "glued":
            glued = _GLUED_SPLIT_RE.match(raw)
            if glued is not None:
                num_part, unit_part = glued.group(1), glued.group(2).casefold()
                slots.append(
                    _ValueSlot(
                        f"u:{unit_part}",
                        _norm_number(num_part),
                        start,
                        end,
                        widx,
                        raw,
                    )
                )
        elif kind == "num":
            tail = text[end : end + 16]
            next_word = _NEXT_WORD_RE.match(tail)
            unit: str | None = None
            unit_end = end
            if next_word is not None:
                cand_unit = next_word.group(1).casefold()
                if cand_unit not in stopwords and cand_unit not in excluded_units:
                    unit = cand_unit
                    unit_end = end + next_word.end()
            if unit is not None:
                slots.append(
                    _ValueSlot(
                        f"u:{unit}",
                        _norm_number(raw),
                        start,
                        unit_end,
                        widx,
                        text[start:unit_end],
                    )
                )
            else:
                slots.append(
                    _ValueSlot("num", _norm_number(raw), start, end, widx, raw)
                )
    return slots


def _same_paragraph(text: str, pos_a: int, pos_b: int) -> bool:
    lo, hi = (pos_a, pos_b) if pos_a <= pos_b else (pos_b, pos_a)
    return "\n\n" not in text[lo:hi]


def _best_meeting_places(
    words: Sequence[str],
    asked: AbstractSet[str],
    *,
    text: str | None = None,
    tok_starts: Sequence[int] | None = None,
) -> list[int]:
    places = [i for i, word in enumerate(words) if word in asked]
    if not places:
        return []
    if text is not None and tok_starts is not None and "\n\n" in text:
        met = {
            i: {
                words[j]
                for j in places
                if abs(i - j) <= _NEAR
                and i < len(tok_starts)
                and j < len(tok_starts)
                and _same_paragraph(text, tok_starts[i], tok_starts[j])
            }
            for i in places
        }
    else:
        met = {i: {words[j] for j in places if abs(i - j) <= _NEAR} for i in places}
    most = max(len(found) for found in met.values())
    return [i for i in places if len(met[i]) == most]


def _value_sentence_asked(
    text: str,
    words: Sequence[str],
    slot_widxs: AbstractSet[int],
    asked: AbstractSet[str],
    tok_starts: Sequence[int],
    doc_counts: Mapping[str, int],
) -> set[str]:
    """Return the *asked* terms in the sentence holding the anchor's value slots.

    Returns a non-empty subset only when that sentence holds at least two asked
    terms and every other asked term in *words* is strictly more common in the
    corpus (e.g. a framing word in a neighboring sentence), so a subject term
    stated in an earlier sentence is never discarded.
    """
    if not slot_widxs or not asked:
        return set()
    all_in_doc = {w for w in words if w in asked}
    if len(all_in_doc) <= 2:
        return all_in_doc
    # Locate sentence spans via split_sentences boundaries.
    sent_spans: list[tuple[int, int]] = []
    pos = 0
    for sent in split_sentences(text):
        idx = text.find(sent, pos)
        if idx >= 0:
            sent_spans.append((idx, idx + len(sent)))
            pos = idx + len(sent)
    if len(sent_spans) <= 1:
        return all_in_doc
    val_asked: set[str] = set()
    for s_start, s_end in sent_spans:
        has_slot = any(
            0 <= wi < len(tok_starts) and s_start <= tok_starts[wi] < s_end
            for wi in slot_widxs
        )
        if not has_slot:
            continue
        for wi, w in enumerate(words):
            if (
                w in asked
                and wi < len(tok_starts)
                and s_start <= tok_starts[wi] < s_end
            ):
                val_asked.add(w)
    if len(val_asked) < 2:
        return set()
    min_val_df = min(doc_counts.get(w, 0) for w in val_asked)
    omitted = all_in_doc - val_asked
    if omitted and all(doc_counts.get(w, 0) > min_val_df for w in omitted):
        return val_asked
    return set()


def _links(words: Sequence[str], asked: AbstractSet[str]) -> dict[str, None]:
    """Words next to the places where most of the question's words meet.

    A change often drops the unit of the old value: ``30 -> 45s`` after ``30s``.
    """
    best_places = _best_meeting_places(words, asked)
    found: dict[str, None] = {}
    for i in best_places:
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


def _nonstop_gap(
    words: Sequence[str],
    idx_a: int,
    idx_b: int,
    *,
    ignore: AbstractSet[str] = frozenset(),
    ignore_indices: AbstractSet[int] = frozenset(),
) -> int:
    lo, hi = (idx_a, idx_b) if idx_a <= idx_b else (idx_b, idx_a)
    count = 0
    for idx in range(lo + 1, hi):
        if idx in ignore_indices:
            continue
        word = words[idx]
        if word and word not in ignore:
            count += 1
    return count


def _slot_word_indices(
    slot: _ValueSlot, tok_starts: Sequence[int], n_words: int
) -> tuple[int, ...]:
    """Return every token index in *tok_starts* that falls inside *slot*'s span."""
    idxs: list[int] = []
    idx = max(0, slot.word_index)
    while idx < n_words and idx < len(tok_starts) and tok_starts[idx] < slot.start:
        idx += 1
    while idx < n_words and idx < len(tok_starts) and tok_starts[idx] < slot.end:
        idxs.append(idx)
        idx += 1
    return tuple(idxs)


def _line_neighbor_words(
    text: str,
    words: Sequence[str],
    best_places: Sequence[int],
    asked: AbstractSet[str],
    tok_starts: Sequence[int],
) -> set[str]:
    """Return non-asked words on the same line within ``_REACH`` of *best_places*."""
    out: set[str] = set()
    for pos in best_places:
        if pos >= len(tok_starts):
            continue
        for idx in range(max(0, pos - _REACH), min(len(words), pos + _REACH + 1)):
            word = words[idx]
            if (
                word
                and word not in asked
                and idx < len(tok_starts)
                and _same_line(text, tok_starts[pos], tok_starts[idx])
            ):
                out.add(word)
    return out


def _anchor_slots_in_window(
    text: str,
    best_places: Sequence[int],
    asked: AbstractSet[str],
    stopwords: AbstractSet[str],
    *,
    excluded_units: AbstractSet[str],
    tok_starts: Sequence[int],
    n_words: int | None = None,
) -> tuple[dict[str, str], dict[str, set[str]], set[int]]:
    """Return ``(current_by_shape, all_by_shape, slot_word_indices)`` on the same line.

    When a single anchor states a transition (``28 min -> 40 min`` or
    ``old: 72 h, new: 78 h``), the rightmost value of each shape is treated as
    the resulting value, while all values remain in ``all_by_shape`` for
    old-value carryover matching.
    """
    slots = _extract_value_slots(
        text, stopwords, excluded_units=excluded_units, tok_starts=tok_starts
    )
    if not slots or not best_places:
        return {}, {}, set()
    word_count = len(tok_starts) if n_words is None else n_words
    current_by_shape: dict[str, str] = {}
    all_by_shape: dict[str, set[str]] = {}
    slot_indices: set[int] = set()
    for slot in slots:
        # Skip slots whose tokens are all in `asked` (e.g. '3d' in '3d printer'),
        # while keeping prefixed IDs where only the prefix is asked ('node-20').
        raw_toks = _tokens(slot.raw_token)
        if raw_toks and all(tok in asked for tok in raw_toks):
            continue
        if any(
            abs(slot.word_index - pos) <= _REACH
            and pos < len(tok_starts)
            and _same_line(text, tok_starts[pos], slot.start)
            for pos in best_places
        ):
            current_by_shape[slot.shape] = slot.value
            all_by_shape.setdefault(slot.shape, set()).add(slot.value)
            slot_indices.update(_slot_word_indices(slot, tok_starts, word_count))
    return current_by_shape, all_by_shape, slot_indices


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
    total: int,
    doc_count_cache: dict[str, int],
    short_words: dict[str, tuple[str, ...]],
) -> list[LaterRelated]:
    wanted: list[list[str]] | None = None

    def read_text(record: MemoryRecord) -> str:
        nonlocal wanted
        text = record.content
        if len(text) > _LONG_TEXT_CHARS:
            if wanted is None:
                wanted = query_terms((question,), language=index.language)
            text = excerpt_terms(
                text, wanted, _PASSAGE_CHARS, language=index.language, passages=1
            )
        if not text.isascii():
            text = normalize_text("NFC", text)
        return text

    def read(record: MemoryRecord) -> tuple[str, ...]:
        text = record.content
        if len(text) <= _LONG_TEXT_CHARS:
            cached = short_words.get(record.id)
            if cached is None:
                cached = index.words(text)
                short_words[record.id] = cached
            return cached
        return index.words(read_text(record))

    def ensure_doc_counts(terms: Sequence[str]) -> None:
        missing = [word for word in terms if word and word not in doc_count_cache]
        if missing:
            doc_count_cache.update(index.document_counts(missing))

    asked_keys = asked.keys()
    texts = {record.id: read(record) for record in shown}
    held = {
        key: math.fsum(weight[word] for word in asked_keys & set(words))
        for key, words in texts.items()
    }
    best = max(held.values())
    if best <= 0.0:
        return []
    answering = [record for record in shown if held[record.id] >= _COVERAGE * best]
    newest = max(answering, key=_moment)
    shown_newest = newest
    shown_newest_words = texts[shown_newest.id]
    shown_newest_text = read_text(shown_newest)
    shown_newest_starts = _token_starts(shown_newest_text)
    shown_best_places = _best_meeting_places(
        shown_newest_words,
        asked_keys,
        text=shown_newest_text,
        tok_starts=shown_newest_starts,
    )
    shown_slots, shown_all, shown_slot_widxs = _anchor_slots_in_window(
        shown_newest_text,
        shown_best_places,
        asked_keys,
        index.stopwords,
        excluded_units=asked_keys,
        tok_starts=shown_newest_starts,
        n_words=len(shown_newest_words),
    )

    direct: LaterRelated | None = None
    # The newest entry that answers the question as well as the best match in pool.
    scores: dict[str, float] = {}
    matched_by_rec: dict[str, set[str]] = {}
    for word in asked_keys:
        if weight[word] > 0.0:
            for key in index.documents_with([word], [word]):
                scores[key] = scores.get(key, 0.0) + weight[word]
                matched_by_rec.setdefault(key, set()).add(word)
    top_pool_rec = max(
        (record for record in pool if eligible(record)),
        key=lambda r: (scores.get(r.id, 0.0), _order(r)),
        default=None,
    )
    pool_best = scores.get(top_pool_rec.id, 0.0) if top_pool_rec is not None else 0.0
    target_best = max(best, pool_best)
    # Identify the core value-sentence asked terms of the best pool record so a
    # multi-sentence doc containing an extra framing word does not block shorter
    # full-field updates (e.g. "server port 8080 -> 9090").
    pool_core_asked: set[str] = set()
    if top_pool_rec is not None and pool_best > 0.0:
        tp_words = read(top_pool_rec)
        tp_text = read_text(top_pool_rec)
        tp_starts = _token_starts(tp_text)
        tp_places = _best_meeting_places(
            tp_words, asked_keys, text=tp_text, tok_starts=tp_starts
        )
        _, _, tp_slot_widxs = _anchor_slots_in_window(
            tp_text,
            tp_places,
            asked_keys,
            index.stopwords,
            excluded_units=asked_keys,
            tok_starts=tp_starts,
            n_words=len(tp_words),
        )
        pool_core_asked = _value_sentence_asked(
            tp_text, tp_words, tp_slot_widxs, asked_keys, tp_starts, doc_count_cache
        )

    def _matches_core(rec_id: str, rec_score: float) -> bool:
        if rec_score >= _COVERAGE * target_best:
            return True
        if pool_core_asked and pool_core_asked <= matched_by_rec.get(rec_id, set()):
            return True
        return False

    shown_strongly_answers = _matches_core(shown_newest.id, best)
    newer = max(
        (
            record
            for record in pool
            if _matches_core(record.id, scores.get(record.id, 0.0))
            and record.id not in shown_ids
            and _moment(record) > _moment(newest)
            and eligible(record)
        ),
        key=_order,
        default=None,
    )

    newest_words = shown_newest_words
    newest_text = shown_newest_text
    newest_tok_starts = shown_newest_starts
    best_places = shown_best_places
    anchor_slots, anchor_all, anchor_slot_widxs = (
        shown_slots,
        shown_all,
        shown_slot_widxs,
    )

    if newer is not None:
        newer_words = read(newer)
        newer_text = read_text(newer)
        newer_starts = _token_starts(newer_text)
        newer_places = _best_meeting_places(
            newer_words, asked_keys, text=newer_text, tok_starts=newer_starts
        )
        newer_slots, newer_all, newer_slot_widxs = _anchor_slots_in_window(
            newer_text,
            newer_places,
            asked_keys,
            index.stopwords,
            excluded_units=asked_keys,
            tok_starts=newer_starts,
            n_words=len(newer_words),
        )
        # Advance the anchor when shown didn't cover the topic, or when newer carries
        # value slots (or categorical info when shown has no value slots).
        should_advance = (
            not shown_strongly_answers or bool(newer_slots) or not shown_slots
        )
        if should_advance:
            newest = newer
            texts[newer.id] = newer_words
            answering.append(newer)
            newest_words = newer_words
            newest_text = newer_text
            newest_tok_starts = newer_starts
            best_places = newer_places
            anchor_slots, anchor_all, anchor_slot_widxs = (
                newer_slots,
                newer_all,
                newer_slot_widxs,
            )
            # Only emit *direct* when shown didn't strongly answer, or when *newer*
            # actually changes the value / introduces new categorical context (avoids
            # emitting unchanged config snapshots in "still" logs). If an intermediate
            # answering record in *pool* held a different value (a "back" reversal),
            # still emit *direct*.
            if not shown_strongly_answers:
                emit_direct = True
            elif shown_slots:
                emit_direct = any(
                    shown_slots.get(shape) != val for shape, val in newer_slots.items()
                )
                if not emit_direct:
                    # Check whether any strictly-between core record had another value
                    # (a value changed and then reverted back to shown_slots).
                    for mid_rec in pool:
                        if (
                            mid_rec.id not in shown_ids
                            and mid_rec.id != newer.id
                            and _moment(shown_newest)
                            < _moment(mid_rec)
                            < _moment(newer)
                            and _matches_core(mid_rec.id, scores.get(mid_rec.id, 0.0))
                            and eligible(mid_rec)
                        ):
                            m_words = read(mid_rec)
                            m_text = read_text(mid_rec)
                            m_starts = _token_starts(m_text)
                            m_places = _best_meeting_places(
                                m_words, asked_keys, text=m_text, tok_starts=m_starts
                            )
                            m_slots, _, _ = _anchor_slots_in_window(
                                m_text,
                                m_places,
                                asked_keys,
                                index.stopwords,
                                excluded_units=asked_keys,
                                tok_starts=m_starts,
                                n_words=len(m_words),
                            )
                            if any(shown_slots.get(s) != v for s, v in m_slots.items()):
                                emit_direct = True
                                break
            else:
                newer_neighbors = _line_neighbor_words(
                    newer_text, newer_words, newer_places, asked_keys, newer_starts
                )
                shown_word_set = set(shown_newest_words)
                emit_direct = bool(newer_neighbors - shown_word_set)
            if emit_direct:
                direct = LaterRelated(
                    newer,
                    shown_newest.id,
                    tuple(dict.fromkeys(w for w in newer_words if w in asked)),
                )

    anchor_slot_words = {
        newest_words[idx]
        for idx in anchor_slot_widxs
        if 0 <= idx < len(newest_words) and newest_words[idx]
    }
    anchor_all_values = {val for vals in anchor_all.values() for val in vals}

    # 2. Channel A: old-value carryover links from newest.
    link_words = list(_links(newest_words, asked_keys))
    ensure_doc_counts(link_words)
    rare = sorted(
        (doc_count_cache[word], word)
        for word in link_words
        if doc_count_cache[word] <= common
    )
    links = {word for _, word in rare[:_MAX_LINKS]}

    # 2b. Channel C: corpus-derived categorical domain values from earlier answering hits.
    domain_values: set[str] = set()
    if not anchor_slots and len(answering) >= 2:
        newest_word_set = set(newest_words)
        cand_domain: dict[str, None] = {}
        for rec in answering:
            if rec.id == newest.id:
                continue
            rtext = read_text(rec)
            rwords = texts[rec.id]
            rstarts = _token_starts(rtext)
            rplaces = _best_meeting_places(rwords, asked_keys)
            for pos in rplaces:
                for idx in range(
                    max(0, pos - _REACH), min(len(rwords), pos + _REACH + 1)
                ):
                    word = rwords[idx]
                    if (
                        word
                        and word not in asked_keys
                        and word not in newest_word_set
                        and not any(ch.isdigit() for ch in word)
                        and pos < len(rstarts)
                        and idx < len(rstarts)
                        and _same_line(rtext, rstarts[pos], rstarts[idx])
                    ):
                        cand_domain.setdefault(word)
        if cand_domain:
            ensure_doc_counts(list(cand_domain))
            domain_values = {
                word
                for word in cand_domain
                if 1 <= doc_count_cache.get(word, 0) <= common
            }

    # 3. Anchor subject & entity tokens for Channel B (implicit updates).
    newest_word_set = set(newest_words)
    anchor_asked_words = (
        newest_word_set | set(shown_newest_words)
        if shown_strongly_answers
        else newest_word_set
    )
    asked_in_newest = [word for word in asked if word in anchor_asked_words]
    ensure_doc_counts(asked_in_newest)
    q_cap = max(16, 0.55 * total)
    q_subject = {
        word for word in asked_in_newest if doc_count_cache.get(word, 0) <= q_cap
    }
    if not q_subject:
        q_subject = set(asked_in_newest)
    anchor_asked_set = set(asked_in_newest)
    anchor_held = math.fsum(weight[word] for word in anchor_asked_set)

    entity_subject: set[str] = set()
    if anchor_slots:
        reach = _ANCHOR_REACH if len(answering) >= 2 else _REACH
        anchor_only_cands: list[str] = []
        for pos in best_places:
            for idx in range(
                max(0, pos - reach), min(len(newest_words), pos + reach + 1)
            ):
                word = newest_words[idx]
                if (
                    word
                    and len(word) >= 2
                    and word not in asked_keys
                    and idx not in anchor_slot_widxs
                    and word not in anchor_slot_words
                    and not word.isdigit()
                    and pos < len(newest_tok_starts)
                    and idx < len(newest_tok_starts)
                    and _same_line(
                        newest_text, newest_tok_starts[pos], newest_tok_starts[idx]
                    )
                ):
                    anchor_only_cands.append(word)
        anchor_only_cands = list(dict.fromkeys(anchor_only_cands))
        if anchor_only_cands:
            ensure_doc_counts(anchor_only_cands)
            ent_cap = max(16, 0.50 * total) if total < 100 else max(12, 0.15 * total)
            if len(answering) >= 2:
                ans_sets = [set(texts[rec.id]) for rec in answering]
                min_support = max(2, math.ceil(0.6 * len(answering)))
                counts = Counter(
                    word
                    for word in anchor_only_cands
                    for words in ans_sets
                    if word in words
                )
                entity_subject = {
                    word
                    for word, cnt in counts.items()
                    if cnt >= min_support
                    and 1 <= doc_count_cache.get(word, 0) <= ent_cap
                }
            else:
                entity_subject = {
                    word
                    for word in anchor_only_cands
                    if len(word) >= 3 and 1 <= doc_count_cache.get(word, 0) <= ent_cap
                }

    all_subject = q_subject | entity_subject

    # 4. Candidate lookup via index (union of Channels A, B, and C).
    cand_ids: set[str] = set()
    if links:
        cand_ids |= index.documents_with(list(asked), list(links))
    if anchor_slots and all_subject:
        subj_list = list(all_subject)
        cand_ids |= index.documents_with(subj_list, subj_list)
    if domain_values and q_subject:
        cand_ids |= index.documents_with(list(q_subject), list(domain_values))
    cand_ids -= shown_ids
    if direct is not None:
        cand_ids.discard(direct.memory.id)
    if not cand_ids:
        return [direct] if direct else []

    later = [
        record
        for record in pool
        if record.id in cand_ids
        and _moment(record) > _moment(newest)
        and eligible(record)
    ]
    later.sort(key=_order, reverse=True)

    # 5. Evaluate strictly newer candidates with priority tiering:
    #    Tier 4: explicit full-field match + differing typed value (Channels A/B)
    #    Tier 3: query-subject + differing typed value (Channels A/B) or domain value (C)
    #    Tier 2: anchor-only entity + differing typed value (Channel B, subject omitted in query)
    #    Tier 1: categorical old-value carryover (Channel A when anchor has no numeric slot)
    anchor_core_asked = _value_sentence_asked(
        newest_text,
        newest_words,
        anchor_slot_widxs,
        asked_keys,
        newest_tok_starts,
        doc_count_cache,
    )
    found_items: list[tuple[int, LaterRelated]] = []
    allowed_between = asked_keys | all_subject | anchor_slot_words | anchor_all_values

    for record in later[:_MAX_CHECKED]:
        rec_text = read_text(record)
        rec_words = read(record)
        rec_word_set = set(rec_words)
        rec_starts = _token_starts(rec_text)

        missing_asked = anchor_asked_set - rec_word_set
        cand_held = math.fsum(weight[w] for w in anchor_asked_set & rec_word_set)
        explicit_field_match = (
            not missing_asked
            or (bool(anchor_core_asked) and anchor_core_asked <= rec_word_set)
            or (
                anchor_held > 0.0
                and cand_held >= _COVERAGE * anchor_held
                and not any(
                    doc_count_cache.get(w, 0) <= common
                    and weight.get(w, 0.0) >= 0.25 * anchor_held
                    for w in missing_asked
                )
            )
        )

        ch_a_words = _meeting_words(rec_words, asked_keys, links) if links else ()
        raw_cand_slots = _extract_value_slots(
            rec_text,
            index.stopwords,
            excluded_units=all_subject | asked_keys,
            tok_starts=rec_starts,
        )
        # Never treat digit-bearing query/subject tokens (e.g. '3d', 's3', 'q3') as numeric values.
        cand_slots = [
            slot
            for slot in raw_cand_slots
            if not (
                (rt := _tokens(slot.raw_token)) and all(tok in asked_keys for tok in rt)
            )
        ]
        cand_slot_widxs: set[int] = set()
        for slot in cand_slots:
            cand_slot_widxs.update(_slot_word_indices(slot, rec_starts, len(rec_words)))

        diff_slots = (
            [
                slot
                for slot in cand_slots
                if slot.shape in anchor_slots and slot.value != anchor_slots[slot.shape]
            ]
            if anchor_slots
            else []
        )

        # Anchor positions of the matched subject in this candidate (prefer rarer
        # query-subject terms over high-DF function words when both appear).
        matched_q_subj = q_subject & rec_word_set
        rare_q_subj = {
            w for w in matched_q_subj if doc_count_cache.get(w, 0) <= 0.35 * total
        }
        cand_subj_words = rare_q_subj or matched_q_subj or (asked_keys & rec_word_set)
        cand_subj_pos = [
            i for i, word in enumerate(rec_words) if word in cand_subj_words
        ]

        def _clean_link_to(
            target_pos: int, target_start: int, *, allow_post_val_gap: int = 0
        ) -> bool:
            """Return True when the link is either an explicit field match or has no
            competing attribute token sitting between the matched subject and value."""
            if explicit_field_match:
                return True
            for spos in cand_subj_pos:
                if abs(spos - target_pos) > _NEAR or spos >= len(rec_starts):
                    continue
                if not _same_line(rec_text, rec_starts[spos], target_start):
                    continue
                gap = _nonstop_gap(
                    rec_words,
                    spos,
                    target_pos,
                    ignore=allowed_between,
                    ignore_indices=cand_slot_widxs,
                )
                # When subject precedes value (e.g. "server retries 8080"), zero
                # foreign tokens are allowed. When a categorical old value precedes
                # the subject ("Changed ascii to utf16 for the export"), the new
                # categorical value sits between old_val and subject.
                allowed_gap = allow_post_val_gap if target_pos < spos else 0
                if gap <= allowed_gap:
                    return True
            return False

        # --- Channel A (old-value carryover) ---
        ch_a_tier = 0
        if ch_a_words:
            ch_a_set = set(ch_a_words)
            ch_a_pos = [i for i, word in enumerate(rec_words) if word in ch_a_set]
            if not anchor_slots:
                link_pos = [
                    i
                    for i, word in enumerate(rec_words)
                    if word in ch_a_set and word in links
                ]
                has_numeric_near = any(
                    abs(slot.word_index - pos) <= _NEAR
                    and pos < len(rec_starts)
                    and _same_line(rec_text, rec_starts[pos], slot.start)
                    for slot in cand_slots
                    for pos in ch_a_pos
                )
                if not has_numeric_near:
                    clear = any(
                        lpos < len(rec_starts)
                        and _clean_link_to(lpos, rec_starts[lpos], allow_post_val_gap=1)
                        for lpos in link_pos
                    )
                    ch_a_tier = 4 if explicit_field_match else 1 if clear else _UNCLEAR
            else:
                # When the anchor holds a typed/numeric value, Channel A requires an
                # actual old-value carryover token (never a random non-value neighbor
                # word paired with an unrelated number).
                val_word_hits = {
                    word
                    for word in ch_a_words
                    if word in anchor_slot_words or word in anchor_all_values
                }
                if val_word_hits:
                    val_pos = [
                        i for i, word in enumerate(rec_words) if word in val_word_hits
                    ]
                    clean_val_pos = [
                        vpos
                        for vpos in val_pos
                        if vpos < len(rec_starts)
                        and _clean_link_to(vpos, rec_starts[vpos])
                    ]
                    if not clean_val_pos and any(
                        abs(slot.word_index - vpos) <= _NEAR
                        and vpos < len(rec_starts)
                        and _same_line(rec_text, rec_starts[vpos], slot.start)
                        and slot.value not in anchor_slots.values()
                        for slot in cand_slots
                        for vpos in val_pos
                    ):
                        ch_a_tier = _UNCLEAR
                    if clean_val_pos:
                        cur_vals = set(anchor_slots.values())
                        any_diff_num = [
                            slot for slot in cand_slots if slot.value not in cur_vals
                        ]
                        target_diffs = diff_slots or any_diff_num
                        if any(
                            abs(ds.word_index - vpos) <= _NEAR
                            and _same_line(rec_text, rec_starts[vpos], ds.start)
                            and _clean_link_to(ds.word_index, ds.start)
                            for ds in target_diffs
                            for vpos in clean_val_pos
                        ):
                            ch_a_tier = 4 if explicit_field_match else 3
                        elif any(
                            abs(ds.word_index - vpos) <= _NEAR
                            and _same_line(rec_text, rec_starts[vpos], ds.start)
                            for ds in target_diffs
                            for vpos in clean_val_pos
                        ):
                            ch_a_tier = _UNCLEAR
                        elif "\n" not in rec_text:
                            # A short single-line note referencing the exact anchor value
                            # without restating the full anchor query (e.g. a caveat or
                            # status change on that value) is kept at Tier 1 so it never
                            # crowds out differing-value updates (Tier 2/3/4) or config dumps.
                            rec_held = math.fsum(
                                weight[word] for word in asked_keys & rec_word_set
                            )
                            if rec_held < _COVERAGE * best:
                                ch_a_tier = 1

        if ch_a_tier != 0:
            found_items.append(
                (ch_a_tier, LaterRelated(record, shown_newest.id, ch_a_words))
            )
            continue

        # --- Channel B (anchor-entity + value-slot implicit update) ---
        if anchor_slots and diff_slots:
            q_hits = q_subject & rec_word_set
            ent_hits = entity_subject & rec_word_set
            active_hits: set[str] = set()
            tier = 0
            if q_hits:
                active_hits = q_hits
                tier = 4 if explicit_field_match else 3
            elif ent_hits:
                very_rare_cap = (
                    max(16, 0.45 * total) if total < 100 else max(8, 0.08 * total)
                )
                if len(ent_hits) >= 2 or any(
                    doc_count_cache.get(word, total) <= very_rare_cap
                    for word in ent_hits
                ):
                    active_hits = ent_hits
                    tier = 2

            if active_hits:
                subj_positions = [
                    i for i, word in enumerate(rec_words) if word in active_hits
                ]
                matched_slot: _ValueSlot | None = None
                unclear_slot: _ValueSlot | None = None
                for ds in diff_slots:
                    is_bare = ds.shape == "num"
                    # Require zero foreign tokens between subject and value whenever
                    # an asked field term is missing, preventing competing-attribute
                    # collisions ("Prusa printer bed 65C" vs "nozzle temperature").
                    max_gap = 0 if (is_bare or not explicit_field_match) else 1
                    if is_bare and len(rec_text) > 350:
                        continue
                    for spos in subj_positions:
                        if spos < len(rec_starts) and not _same_line(
                            rec_text, rec_starts[spos], ds.start
                        ):
                            continue
                        gap = _nonstop_gap(
                            rec_words,
                            spos,
                            ds.word_index,
                            ignore=active_hits | asked_keys,
                            ignore_indices=cand_slot_widxs,
                        )
                        if gap <= max_gap and abs(spos - ds.word_index) <= 4:
                            matched_slot = ds
                            break
                        if not is_bare and gap <= 1 and abs(spos - ds.word_index) <= 4:
                            unclear_slot = unclear_slot or ds
                    if matched_slot is not None:
                        break

                if matched_slot is None and unclear_slot is not None:
                    matched_slot, tier = unclear_slot, _UNCLEAR
                if matched_slot is not None:
                    val_toks = _tokens(matched_slot.raw_token)
                    link_idxs = sorted(
                        {
                            i
                            for i, word in enumerate(rec_words)
                            if word in active_hits
                            and abs(i - matched_slot.word_index) <= _NEAR
                        }
                    )
                    out_words = list(dict.fromkeys(rec_words[i] for i in link_idxs))
                    for vt in val_toks:
                        if vt not in out_words:
                            out_words.append(vt)
                    found_items.append(
                        (tier, LaterRelated(record, shown_newest.id, tuple(out_words)))
                    )
                    continue

        # --- Channel C (corpus-derived categorical domain value) ---
        if domain_values and not anchor_slots:
            dom_hits = domain_values & rec_word_set
            q_hits = q_subject & rec_word_set
            if dom_hits and q_hits:
                dom_pos = [i for i, word in enumerate(rec_words) if word in dom_hits]
                q_pos = [i for i, word in enumerate(rec_words) if word in q_hits]
                has_numeric_near = any(
                    abs(slot.word_index - qpos) <= _NEAR
                    and qpos < len(rec_starts)
                    and _same_line(rec_text, rec_starts[qpos], slot.start)
                    for slot in cand_slots
                    for qpos in q_pos
                )
                if not has_numeric_near and any(
                    _nonstop_gap(rec_words, qpos, dpos, ignore=q_hits) == 0
                    and abs(qpos - dpos) <= 4
                    and qpos < len(rec_starts)
                    and dpos < len(rec_starts)
                    and _same_line(rec_text, rec_starts[qpos], rec_starts[dpos])
                    for qpos in q_pos
                    for dpos in dom_pos
                ):
                    words = _meeting_words(rec_words, q_hits, dom_hits)
                    if words:
                        found_items.append(
                            (3, LaterRelated(record, shown_newest.id, words))
                        )

    if not found_items:
        return [direct] if direct else []
    clear_items = [pair for pair in found_items if pair[0] > 0]
    ranked = clear_items if (clear_items or direct is not None) else found_items
    ranked.sort(key=lambda pair: (pair[0], _order(pair[1].memory)), reverse=True)
    chosen = [item for _, item in ranked[:limit]]
    if direct is not None:
        chosen.append(direct)
    chosen.sort(key=lambda item: _order(item.memory), reverse=True)
    return chosen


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
    parts = [part for question in questions for part in split_sentences(question)]
    for question in parts:
        words = dict.fromkeys(index.informative_terms(question))
        if words and frozenset(words) not in seen:
            seen.add(frozenset(words))
            active_queries.append((question, words))
            if len(active_queries) >= _MAX_ACTIVE_QUERIES:
                break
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
            total=total,
            doc_count_cache=doc_count_cache,
            short_words=short_words,
        )
        if found:
            per_query.append(found)

    # One more than *limit* has room for the newest answer itself. Questions do not
    # share one small limit: each keeps its own hints.
    return _merge_per_query(per_query, min(_MAX_TOTAL, (limit + 1) * len(per_query)))


__all__ = [
    "DEFAULT_LATER_RELATED",
    "MAX_LATER_RELATED",
    "LaterRelated",
    "find_later_related",
    "split_sentences",
    "validate_later_limit",
]

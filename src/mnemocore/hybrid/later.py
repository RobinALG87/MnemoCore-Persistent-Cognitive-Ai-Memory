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
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime
from itertools import zip_longest

from mnemocore.agent_memory import MemoryRecord
from mnemocore.agent_memory.untrusted import normalize_text
from mnemocore.agent_memory.value_slots import _extract_value_slots, _ValueSlot

from .fts_index import ScopedFTSIndex, _token_starts, _tokens
from .sentences import split_sentences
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

_UNCLEAR = -1  # another word stands between the subject and the value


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


def _newness(item: LaterRelated) -> tuple[tuple[datetime, datetime], str, str]:
    return _order(item.memory)


@dataclass(frozen=True, slots=True)
class _Entry:
    """The part of a memory that is read: its words, and where each one starts."""

    text: str
    words: tuple[str, ...]
    starts: Sequence[int]

    def same_line(self, start: int, stop: int) -> bool:
        return "\n" not in self.text[min(start, stop) : max(start, stop)]

    def is_near(self, slot: _ValueSlot, place: int, reach: int = _NEAR) -> bool:
        """Whether the value *slot* is at most *reach* words from *place* in its line."""
        return abs(slot.word_index - place) <= reach and self.same_line(
            self.starts[place], slot.start
        )

    def around(self, places: Sequence[int], reach: int) -> list[int]:
        """Return the words that stand within *reach* of *places*, in the same line."""
        return [
            i
            for place in places
            for i in range(
                max(0, place - reach), min(len(self.words), place + reach + 1)
            )
            if self.same_line(self.starts[place], self.starts[i])
        ]

    def places_of(self, wanted: AbstractSet[str]) -> list[int]:
        return [i for i, word in enumerate(self.words) if word in wanted]

    def values(
        self, asked: frozenset[str], units: AbstractSet[str], stop: AbstractSet[str]
    ) -> list[_ValueSlot]:
        """Return the values in the text, without those that the question names: ``3d``."""
        slots = _extract_value_slots(
            self.text, stop, excluded_units=units, tok_starts=self.starts
        )
        return [s for s in slots if not asked.issuperset(_tokens(s.raw_token))]

    def words_of(self, slot: _ValueSlot) -> range:
        """Return which words the value *slot* covers."""
        return range(
            bisect_left(self.starts, slot.start), bisect_left(self.starts, slot.end)
        )


def _meeting_places(
    entry: _Entry, asked: AbstractSet[str], *, paragraphs: bool = False
) -> list[int]:
    """Return the places of *asked* with the most of its words close by.

    With *paragraphs*, words of another paragraph are not close.
    """
    places = entry.places_of(asked)
    split = paragraphs and "\n\n" in entry.text

    def together(i: int, j: int) -> bool:
        low, high = sorted((entry.starts[i], entry.starts[j]))
        return "\n\n" not in entry.text[low:high]

    met = {
        i: len(
            {
                entry.words[j]
                for j in places
                if abs(i - j) <= _NEAR and (not split or together(i, j))
            }
        )
        for i in places
    }
    most = max(met.values(), default=0)
    return [i for i in places if met[i] == most]


@dataclass(frozen=True, slots=True)
class _Answer:
    """An entry that answers the question, and the values next to the asked words."""

    entry: _Entry
    places: list[int]
    #: The value of each shape. Of ``28 min -> 40 min`` it is the last one.
    current: dict[str, str]
    #: All values per shape in order, so multi-property edits are not overwritten.
    shape_values: dict[str, tuple[str, ...]]
    #: All of them, to recognize an old value that a later entry repeats.
    values: set[str]
    #: Which words of the entry they are.
    value_places: set[int]


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    pos = 0
    for sentence in split_sentences(text):
        at = text.find(sentence, pos)
        if at >= 0:
            pos = at + len(sentence)
            spans.append((at, pos))
    return spans


def _answer(entry: _Entry, asked: frozenset[str], stop: AbstractSet[str]) -> _Answer:
    places = _meeting_places(entry, asked, paragraphs=True)
    slots = [
        slot
        for slot in (entry.values(asked, asked, stop) if places else ())
        if any(entry.is_near(slot, place, _REACH) for place in places)
    ]
    spans = _sentence_spans(entry.text) if len(slots) > 1 else []
    if len(spans) > 1:
        same_sent = [
            slot
            for slot in slots
            if any(
                begin <= entry.starts[place] < end
                and begin <= slot.start < end
                and entry.is_near(slot, place, _REACH)
                for begin, end in spans
                for place in places
            )
        ]
    else:
        same_sent = slots
    by_shape: dict[str, list[str]] = {}
    for slot in same_sent or slots:
        by_shape.setdefault(slot.shape, []).append(slot.value)
    return _Answer(
        entry,
        places,
        {slot.shape: slot.value for slot in slots},
        {shape: tuple(vals) for shape, vals in by_shape.items()},
        {slot.value for slot in slots},
        {i for slot in slots for i in entry.words_of(slot)},
    )


def _value_sentence_asked(
    answer: _Answer, asked: AbstractSet[str], doc_counts: Mapping[str, int]
) -> set[str]:
    """Return the *asked* terms in the sentence holding the answer's values.

    Returns a non-empty subset only when that sentence holds at least two asked
    terms and every other asked term in the entry is strictly more common in the
    corpus (e.g. a framing word in a neighboring sentence), so a subject term
    stated in an earlier sentence is never discarded.
    """
    text, words, starts = answer.entry.text, answer.entry.words, answer.entry.starts
    if not answer.value_places:
        return set()
    everywhere = set(words) & asked
    if len(everywhere) <= 2:
        return everywhere
    spans = _sentence_spans(text)
    if len(spans) <= 1:
        return everywhere
    with_value = {
        words[i]
        for begin, end in spans
        if any(begin <= starts[i] < end for i in answer.value_places)
        for i in answer.entry.places_of(asked)
        if begin <= starts[i] < end
    }
    omitted = everywhere - with_value
    if len(with_value) < 2 or not omitted:
        return set()
    rarest = min(doc_counts.get(word, 0) for word in with_value)
    if all(doc_counts.get(word, 0) > rarest for word in omitted):
        return with_value
    return set()


def _links(entry: _Entry, asked: AbstractSet[str]) -> dict[str, None]:
    """Words next to the places where most of the question's words meet.

    A change often drops the unit of the old value: ``30 -> 45s`` after ``30s``.
    """
    found: dict[str, None] = {}
    for i in _meeting_places(entry, asked):
        for word in entry.words[max(0, i - _REACH) : i + _REACH + 1]:
            if word and word not in asked:
                found.setdefault(word)
                if number := _NUMBER_WITH_UNIT.fullmatch(word):
                    found.setdefault(number.group(1))
    return found


def _meeting_words(
    entry: _Entry, asked: AbstractSet[str], links: AbstractSet[str]
) -> tuple[str, ...]:
    """The question words and links that stand close to one another."""
    ours, theirs = entry.places_of(asked), entry.places_of(links)
    met = {i for i in ours if any(abs(i - j) <= _NEAR for j in theirs)}
    met |= {j for j in theirs if any(abs(i - j) <= _NEAR for i in ours)}
    return tuple(dict.fromkeys(entry.words[i] for i in sorted(met)))


def _nonstop_gap(
    words: Sequence[str],
    idx_a: int,
    idx_b: int,
    *,
    ignore: AbstractSet[str],
    ignore_indices: AbstractSet[int] = frozenset(),
) -> int:
    """Count the words between two places that are neither common nor ignored."""
    between = range(min(idx_a, idx_b) + 1, max(idx_a, idx_b))
    return sum(
        bool(words[i]) and words[i] not in ignore
        for i in between
        if i not in ignore_indices
    )


def _find_for_query(
    index: ScopedFTSIndex,
    question: str,
    terms: Sequence[str],
    shown: Sequence[MemoryRecord],
    pool: Sequence[MemoryRecord],
    *,
    limit: int,
    eligible: Callable[[MemoryRecord], bool],
    weight: Mapping[str, float],
    common: float,
    total: int,
    doc_counts: dict[str, int],
    entries: dict[str, _Entry],
) -> list[LaterRelated]:
    asked = frozenset(terms)
    wanted = query_terms((question,), language=index.language)
    passages: dict[str, _Entry] = {}

    def read(record: MemoryRecord) -> _Entry:
        text = record.content
        long = len(text) > _LONG_TEXT_CHARS
        known = passages if long else entries  # A passage is for this question only.
        if record.id not in known:
            if long:
                text = excerpt_terms(
                    text, wanted, _PASSAGE_CHARS, language=index.language, passages=1
                )
            if not text.isascii():
                text = normalize_text("NFC", text)
            known[record.id] = _Entry(text, index.words(text), _token_starts(text))
        return known[record.id]

    def count(words: Iterable[str]) -> None:
        if missing := [word for word in words if word not in doc_counts]:
            doc_counts.update(index.document_counts(missing))

    def says(words: Iterable[str]) -> float:
        return math.fsum(weight[word] for word in asked & set(words))

    shown_ids = {record.id for record in shown}
    held = {record.id: says(read(record).words) for record in shown}
    best = max(held.values())
    if best <= 0.0:
        return []
    answering = [record for record in shown if held[record.id] >= _COVERAGE * best]
    newest = shown_newest = max(answering, key=_moment)
    answer = shown_answer = _answer(read(newest), asked, index.stopwords)

    direct: LaterRelated | None = None
    # The newest entry that answers the question as well as the best match in pool.
    scores: dict[str, float] = {}
    matched: dict[str, set[str]] = {}
    for word in terms:
        if weight[word] > 0.0:
            for key in index.documents_with([word], [word]):
                scores[key] = scores.get(key, 0.0) + weight[word]
                matched.setdefault(key, set()).add(word)
    top = max(
        (record for record in pool if eligible(record)),
        key=lambda r: (scores.get(r.id, 0.0), _order(r)),
        default=None,
    )
    pool_best = scores.get(top.id, 0.0) if top is not None else 0.0
    # Identify the core value-sentence asked terms of the best pool record so a
    # multi-sentence doc containing an extra framing word does not block shorter
    # full-field updates (e.g. "server port 8080 -> 9090").
    pool_core: set[str] = set()
    if top is not None and pool_best > 0.0:
        top_answer = _answer(read(top), asked, index.stopwords)
        pool_core = _value_sentence_asked(top_answer, asked, doc_counts)

    def answers(key: str, score: float) -> bool:
        if score >= _COVERAGE * max(best, pool_best):
            return True
        return bool(pool_core) and pool_core <= matched.get(key, set())

    shown_strongly_answers = answers(newest.id, best)
    better = [
        record
        for record in pool
        if answers(record.id, scores.get(record.id, 0.0))
        and record.id not in shown_ids
        and _moment(record) > _moment(newest)
        and eligible(record)
    ]
    newer = max(better, key=_order, default=None)
    if newer is not None:
        new = _answer(read(newer), asked, index.stopwords)
        # Advance the anchor when shown didn't cover the topic, or when newer carries
        # value slots (or categorical info when shown has no value slots).
        if not shown_strongly_answers or new.current or not shown_answer.current:
            newest, answer = newer, new
            answering.append(newer)

            def differs(other: _Answer) -> bool:
                was = shown_answer.current
                if any(was.get(shape) != v for shape, v in other.current.items()):
                    return True
                for shape, now_seq in other.shape_values.items():
                    was_seq = shown_answer.shape_values.get(shape, ())
                    if (
                        len(now_seq) >= 2
                        and len(was_seq) >= 2
                        and Counter(now_seq) != Counter(was_seq)
                    ):
                        return True
                return False

            # Only emit *direct* when shown didn't strongly answer, or when *newer*
            # actually changes the value / introduces new categorical context (avoids
            # emitting unchanged config snapshots in "still" logs). If an intermediate
            # answering record in *pool* held a different value (a "back" reversal),
            # still emit *direct*.
            if not shown_strongly_answers:
                emit_direct = True
            elif shown_answer.current:
                emit_direct = differs(new) or any(
                    differs(_answer(read(record), asked, index.stopwords))
                    for record in better
                    if record.id != newer.id and _moment(record) < _moment(newer)
                )
            else:
                near = new.entry.around(new.places, _REACH)
                beside = {new.entry.words[i] for i in near} - asked - {""}
                emit_direct = not beside <= set(shown_answer.entry.words)
            if emit_direct:
                direct = LaterRelated(
                    newer,
                    shown_newest.id,
                    tuple(dict.fromkeys(w for w in new.entry.words if w in asked)),
                )

    newest_words = set(answer.entry.words)
    value_words = {answer.entry.words[i] for i in answer.value_places} - {""}

    # Channel A: old-value carryover links from newest.
    link_words = _links(answer.entry, asked)
    count(link_words)
    rare = sorted((doc_counts[w], w) for w in link_words if doc_counts[w] <= common)
    links = {word for _, word in rare[:_MAX_LINKS]}

    # Channel C: corpus-derived categorical domain values from earlier answering hits.
    domain_values: set[str] = set()
    if not answer.current:
        for record in answering:
            if record.id != newest.id:
                entry = read(record)
                near = entry.around(_meeting_places(entry, asked), _REACH)
                domain_values |= {entry.words[i] for i in near}
        domain_values -= asked | newest_words | {""}
        domain_values = {
            word for word in domain_values if not any(ch.isdigit() for ch in word)
        }
        count(domain_values)
        domain_values = {w for w in domain_values if 1 <= doc_counts[w] <= common}

    # Anchor subject & entity tokens for Channel B (implicit updates).
    anchor_asked = asked & newest_words
    if shown_strongly_answers:
        anchor_asked |= asked & set(shown_answer.entry.words)
    q_cap = max(16, 0.55 * total)
    q_subject = {w for w in anchor_asked if doc_counts[w] <= q_cap} or anchor_asked
    anchor_held = says(anchor_asked)

    entity_subject: set[str] = set()
    if answer.current:
        several = len(answering) >= 2
        entry = answer.entry
        near = entry.around(answer.places, _ANCHOR_REACH if several else _REACH)
        beside = {entry.words[i] for i in near if i not in answer.value_places}
        entity_subject = {
            word
            for word in beside - asked - value_words
            if len(word) >= (2 if several else 3) and not word.isdigit()
        }
        count(entity_subject)
        ent_cap = max(16, 0.50 * total) if total < 100 else max(12, 0.15 * total)
        entity_subject = {w for w in entity_subject if 1 <= doc_counts[w] <= ent_cap}
        if several:
            support = Counter(
                w for record in answering for w in set(read(record).words)
            )
            least = max(2, math.ceil(0.6 * len(answering)))
            entity_subject = {w for w in entity_subject if support[w] >= least}

    all_subject = q_subject | entity_subject

    # Candidate lookup via index (union of Channels A, B, and C).
    cand_ids: set[str] = set()
    if links:
        cand_ids |= index.documents_with(list(asked), list(links))
    if answer.current and all_subject:
        cand_ids |= index.documents_with(list(all_subject), list(all_subject))
    if domain_values and q_subject:
        cand_ids |= index.documents_with(list(q_subject), list(domain_values))
    cand_ids -= shown_ids
    if direct is not None:
        cand_ids.discard(direct.memory.id)

    later = [
        record
        for record in pool
        if record.id in cand_ids
        and _moment(record) > _moment(newest)
        and eligible(record)
    ]
    later.sort(key=_order, reverse=True)

    # Evaluate strictly newer candidates with priority tiering:
    #    Tier 4: explicit full-field match + differing typed value (Channels A/B)
    #    Tier 3: query-subject + differing typed value (Channels A/B) or domain value (C)
    #    Tier 2: anchor-only entity + differing typed value (Channel B, subject omitted in query)
    #    Tier 1: categorical old-value carryover (Channel A when anchor has no numeric slot)
    anchor_core = _value_sentence_asked(answer, asked, doc_counts)
    found_items: list[tuple[int, LaterRelated]] = []
    allowed_between = asked | all_subject | value_words | answer.values

    for record in later[:_MAX_CHECKED]:
        entry = read(record)
        words, starts = entry.words, entry.starts
        word_set = set(words)

        missing = anchor_asked - word_set
        explicit = (
            not missing
            or (bool(anchor_core) and anchor_core <= word_set)
            or (
                anchor_held > 0.0
                and says(anchor_asked & word_set) >= _COVERAGE * anchor_held
                and not any(
                    doc_counts[w] <= common and weight[w] >= 0.25 * anchor_held
                    for w in missing
                )
            )
        )

        slots = entry.values(asked, all_subject | asked, index.stopwords)
        slot_places = {i for slot in slots for i in entry.words_of(slot)}
        changed = [
            slot
            for slot in slots
            if slot.shape in answer.current and slot.value != answer.current[slot.shape]
        ]

        # Places of the matched subject in this candidate (prefer rarer
        # query-subject terms over high-DF function words when both appear).
        met_subject = q_subject & word_set
        rarer = {w for w in met_subject if doc_counts[w] <= 0.35 * total}
        subject_places = entry.places_of(rarer or met_subject or asked)

        def is_clear(place: int, start: int, *, after_value: int = 0) -> bool:
            """Whether no other word stands between the subject and the value at *place*.

            When the subject precedes the value ("server retries 8080"), zero
            foreign tokens are allowed. When a categorical old value precedes
            the subject ("Changed ascii to utf16 for the export"), the new
            categorical value sits between old_val and subject.
            """
            return explicit or any(
                abs(at - place) <= _NEAR
                and entry.same_line(starts[at], start)
                and _nonstop_gap(
                    words,
                    at,
                    place,
                    ignore=allowed_between,
                    ignore_indices=slot_places,
                )
                <= (after_value if place < at else 0)
                for at in subject_places
            )

        # --- Channel A (old-value carryover) ---
        tier = 0
        carried = _meeting_words(entry, asked, links) if links else ()
        if carried and not answer.current:
            near = entry.places_of(set(carried))
            if not any(entry.is_near(slot, at) for slot in slots for at in near):
                clear = any(
                    is_clear(at, starts[at], after_value=1)
                    for at in near
                    if words[at] in links
                )
                tier = 4 if explicit else 1 if clear else _UNCLEAR
        elif carried:
            # When the anchor holds a typed/numeric value, Channel A requires an
            # actual old-value carryover token (never a random non-value neighbor
            # word paired with an unrelated number).
            old = entry.places_of(set(carried) & (value_words | answer.values))
            clear_old = [at for at in old if is_clear(at, starts[at])]
            held_now = set(answer.current.values())
            others = [slot for slot in slots if slot.value not in held_now]
            beside_old = [
                slot
                for slot in (clear_old and changed) or others
                if any(entry.is_near(slot, at) for at in clear_old or old)
            ]
            if beside_old:
                clear = bool(clear_old) and any(
                    is_clear(slot.word_index, slot.start) for slot in beside_old
                )
                tier = _UNCLEAR if not clear else 4 if explicit else 3
            elif clear_old and "\n" not in entry.text:
                # A short single-line note referencing the exact anchor value
                # without restating the full anchor query (e.g. a caveat or
                # status change on that value) is kept at Tier 1 so it never
                # crowds out differing-value updates (Tier 2/3/4) or config dumps.
                tier = 1 if says(words) < _COVERAGE * best else 0
        if tier:
            found_items.append((tier, LaterRelated(record, shown_newest.id, carried)))
            continue

        # --- Channel B (anchor-entity + value-slot implicit update) ---
        if changed:
            hits = met_subject
            tier = 4 if explicit else 3
            if not hits:
                hits = entity_subject & word_set
                tier = 2
                cap = max(16, 0.45 * total) if total < 100 else max(8, 0.08 * total)
                if len(hits) < 2 and not any(doc_counts[w] <= cap for w in hits):
                    continue
            matched_slot: _ValueSlot | None = None
            unclear_slot: _ValueSlot | None = None
            hit_places = entry.places_of(hits)
            for slot in changed:
                is_bare = slot.shape == "num"
                if is_bare and len(entry.text) > 350:
                    continue
                gaps = [
                    _nonstop_gap(
                        words,
                        at,
                        slot.word_index,
                        ignore=hits | asked,
                        ignore_indices=slot_places,
                    )
                    for at in hit_places
                    if entry.is_near(slot, at, _REACH)
                ]
                # Require zero foreign tokens between subject and value whenever
                # an asked field term is missing, preventing competing-attribute
                # collisions ("Prusa printer bed 65C" vs "nozzle temperature").
                gap = min(gaps, default=2)
                if gap == 0 or (gap == 1 and explicit and not is_bare):
                    matched_slot = slot
                    break
                if gap == 1 and not is_bare:
                    unclear_slot = unclear_slot or slot
            if matched_slot is None and unclear_slot is not None:
                matched_slot, tier = unclear_slot, _UNCLEAR
            if matched_slot is not None:
                named = [
                    words[at]
                    for at in hit_places
                    if abs(at - matched_slot.word_index) <= _NEAR
                ]
                linked = dict.fromkeys([*named, *_tokens(matched_slot.raw_token)])
                found_items.append(
                    (tier, LaterRelated(record, shown_newest.id, tuple(linked)))
                )

        # --- Channel C (corpus-derived categorical domain value) ---
        domain_places = entry.places_of(domain_values)
        hit_places = entry.places_of(q_subject)
        if (
            domain_places
            and not any(entry.is_near(slot, at) for slot in slots for at in hit_places)
            and any(
                abs(at - place) <= _REACH
                and _nonstop_gap(words, at, place, ignore=met_subject) == 0
                and entry.same_line(starts[at], starts[place])
                for at in hit_places
                for place in domain_places
            )
        ):
            met = _meeting_words(entry, q_subject, domain_values)
            found_items.append((3, LaterRelated(record, shown_newest.id, met)))

    clear_items = [pair for pair in found_items if pair[0] > 0]
    ranked = clear_items if (clear_items or direct is not None) else found_items
    ranked.sort(key=lambda pair: (pair[0], _order(pair[1].memory)), reverse=True)
    chosen = [item for _, item in ranked[:limit]]
    if direct is not None:
        chosen.append(direct)
    return sorted(chosen, key=_newness, reverse=True)


def _merge_per_query(
    per_query: Sequence[Sequence[LaterRelated]], limit: int
) -> tuple[LaterRelated, ...]:
    """Merge the hints for each question fairly up to *limit*, newest first."""
    chosen: dict[str, LaterRelated] = {}
    for items in zip_longest(*per_query):
        turn: dict[str, LaterRelated] = {}
        for item in items:
            if item is None or item.memory.id in chosen:
                continue
            kept = turn.get(item.memory.id)
            if kept is None or len(item.words) > len(kept.words):
                turn[item.memory.id] = item
        for item in sorted(turn.values(), key=_newness, reverse=True):
            chosen[item.memory.id] = item
    return tuple(
        sorted(list(chosen.values())[: max(0, limit)], key=_newness, reverse=True)
    )


_CHANGE = re.compile(
    r"(?<![\w.+-])(\d{1,12})([a-zA-Z]{0,5})[ \t]*(?:→|->)[ \t]*"
    r"(\d{1,12})([a-zA-Z]{1,5})(?!\w)"
)


def _short_change(
    index: ScopedFTSIndex,
    asked: set[str],
    shown: Sequence[MemoryRecord],
    pool: Sequence[MemoryRecord],
    eligible: Callable[[MemoryRecord], bool],
) -> LaterRelated | None:
    """Find a short, explicit change to a quantity in a longer result.

    The latest broad match may discuss another aspect of the same subject.
    Compare against the result containing the old measurement instead.
    """
    subjects = {w for w in asked if w.isalpha() and len(w) >= 3}
    if not subjects:
        return None
    ids = {r.id for r in shown}
    earliest = min(map(_moment, shown))
    candidates = [
        r
        for r in pool
        if r.id not in ids
        and len(r.content) <= 240
        and ("→" in r.content or "->" in r.content)
        and _moment(r) > earliest
        and eligible(r)
    ]
    for update in sorted(candidates, key=_order, reverse=True)[:_MAX_CHECKED]:
        change = _CHANGE.search(update.content)
        if not change or _CHANGE.search(update.content, change.end()):
            continue
        old, before, new, unit = change.groups()
        if old == new or (before and before != unit):
            continue
        # A shared entity alone does not distinguish its different settings.
        # Require the word next to the measurement to match as well.
        prefix = update.content[: change.start()].rsplit("\n", 1)[-1]
        words = _tokens(prefix)
        if not words:
            continue
        topic = subjects.intersection(index.informative_terms(words[-1]))
        if not topic:
            continue
        value = old + unit
        for hit in shown:
            if _moment(hit) >= _moment(update) or value not in hit.content:
                continue
            for match in re.finditer(r"(?<![\w.+-])" + value + r"(?!\w)", hit.content):
                nearby = hit.content[max(0, match.start() - 180) : match.end() + 100]
                shared = topic.intersection(index.informative_terms(nearby))
                if shared:
                    return LaterRelated(update, hit.id, (*sorted(shared), value))
    return None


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

    asked: dict[frozenset[str], tuple[str, tuple[str, ...]]] = {}
    for question in (part for q in questions for part in split_sentences(q)):
        if terms := index.informative_terms(question):
            asked.setdefault(frozenset(terms), (question, terms))
    active = list(asked.values())[:_MAX_ACTIVE_QUERIES]

    total = max(1, index.document_count)
    doc_counts = index.document_counts(
        list(dict.fromkeys(word for _, terms in active for word in terms))
    )
    weight = {
        word: math.log(1.0 + (total - count + 0.5) / (count + 0.5))
        for word, count in doc_counts.items()
    }
    entries: dict[str, _Entry] = {}
    per_query = [
        found
        for question, terms in active
        if (
            found := _find_for_query(
                index,
                question,
                terms,
                shown,
                pool,
                limit=limit,
                eligible=eligible,
                weight=weight,
                common=max(_COMMON_FLOOR, _COMMON_SHARE * total),
                total=total,
                doc_counts=doc_counts,
                entries=entries,
            )
        )
    ]

    # One more than *limit* has room for the newest answer itself. Questions do not
    # share one small limit: each keeps its own hints.
    hints = _merge_per_query(per_query, min(_MAX_TOTAL, (limit + 1) * len(per_query)))
    # A pointer for one subject must not hide a change to another. Only use
    # spare room, never displace a stronger hint or duplicate its memory.
    if active and len(hints) < min(limit, _MAX_TOTAL):
        change = _short_change(index, set(weight), shown, pool, eligible)
        if change and all(h.memory.id != change.memory.id for h in hints):
            return tuple(sorted((*hints, change), key=_newness, reverse=True))
    return hints


__all__ = [
    "DEFAULT_LATER_RELATED",
    "MAX_LATER_RELATED",
    "LaterRelated",
    "find_later_related",
    "split_sentences",
    "validate_later_limit",
]

"""Deterministic, dependency-free context compilation for agent memory."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence

from .errors import ValidationError
from .models import (
    ContextItem,
    ContextPack,
    MemoryKind,
    MemoryReceipt,
    MemoryRecord,
    MemoryStatus,
    RecallResult,
    SourceRevision,
    utc_now,
)

_ASCII_SYMBOLS = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
_ASCII_SYMBOL_SET = frozenset(_ASCII_SYMBOLS)
_STRIP_ASCII_SYMBOLS = str.maketrans("", "", _ASCII_SYMBOLS)

# Prefixed to the rendered text of a derived memory whose sources were revised
# after it was written, so a model reading the context cannot mistake a stale
# handoff for a current fact.
SOURCE_REVISED_MARKER = "[SOURCE REVISED SINCE DERIVATION]"

# Follows SOURCE_REVISED_MARKER when a stale source was quarantined, forgotten
# or removed rather than routinely superseded. It never replaces the main
# marker, so anything that detects SOURCE_REVISED_MARKER keeps working.
SOURCE_UNAVAILABLE_MARKER = "[SOURCE QUARANTINED OR REMOVED]"

# Emitted when a live native review predates a quarantine, restore or forget
# event on the memory itself or one of its transitive sources or their heads.
REVIEW_STALE_MARKER = "[REVIEW PREDATES ELIGIBILITY CHANGE]"

# Stored text never carries a trusted marker: marker-like runs become these.
SOURCE_REVISED_PLACEHOLDER = "[ESCAPED_SOURCE_REVISED_MARKER]"
SOURCE_UNAVAILABLE_PLACEHOLDER = "[ESCAPED_SOURCE_UNAVAILABLE_MARKER]"
REVIEW_STALE_PLACEHOLDER = "[ESCAPED_REVIEW_STALE_MARKER]"

_MARKER_WORD_SEPARATOR = r"[\s_-]*"


def _marker_pattern(*words: str) -> str:
    return (
        r"\[\s*"
        + _MARKER_WORD_SEPARATOR.join(r"\s*".join(word) for word in words)
        + r"\s*\]"
    )


_MARKER_PATTERN = (
    f"(?P<revised>{_marker_pattern('source', 'revised', 'since', 'derivation')})"
    f"|(?P<unavailable>{_marker_pattern('source', 'quarantined', 'or', 'removed')})"
    f"|(?P<review_stale>{_marker_pattern('review', 'predates', 'eligibility', 'change')})"
)
_PLACEHOLDERS = {
    "revised": SOURCE_REVISED_PLACEHOLDER,
    "unavailable": SOURCE_UNAVAILABLE_PLACEHOLDER,
    "review_stale": REVIEW_STALE_PLACEHOLDER,
}
# Matched against folded text (see ``_fold_for_marker``), so it is lowercase.
_FOLDED_MARKER_RE = re.compile(_MARKER_PATTERN)
_ASCII_MARKER_RE = re.compile(_MARKER_PATTERN, re.IGNORECASE)


def _placeholder_for(match: re.Match[str]) -> str:
    return _PLACEHOLDERS[match.lastgroup or "revised"]


def source_revision_marker(
    unavailable_source_ids: Sequence[str] = (),
    *,
    source_revised: bool = True,
    eligibility_changed_since_review: bool = False,
) -> str:
    """Return the trusted marker text for a stale or review-invalidated memory.

    When *source_revised* is true, starts with :data:`SOURCE_REVISED_MARKER`,
    followed by :data:`SOURCE_UNAVAILABLE_MARKER` when any stale source is
    unavailable (quarantined, forgotten or removed). When
    *eligibility_changed_since_review* is true, :data:`REVIEW_STALE_MARKER` is
    appended (or returned alone when *source_revised* is false). Returns
    ``""`` when neither flag is set.
    """
    parts: list[str] = []
    if source_revised:
        parts.append(SOURCE_REVISED_MARKER)
        if unavailable_source_ids:
            parts.append(SOURCE_UNAVAILABLE_MARKER)
    if eligibility_changed_since_review:
        parts.append(REVIEW_STALE_MARKER)
    return " ".join(parts)


def _fold_for_marker(text: str) -> tuple[str, list[int]]:
    """Fold *text* for marker matching and map each folded char to its source.

    Each character is NFKD-decomposed, stripped of combining marks (``Mn``) and
    invisible format characters (``Cf``), and case-folded; ``index[i]`` is the
    position in *text* that produced folded character ``i``.
    """
    folded: list[str] = []
    index: list[int] = []
    for position, char in enumerate(text):
        for part in unicodedata.normalize("NFKD", char):
            if unicodedata.category(part) in ("Mn", "Cf"):
                continue
            for folded_char in part.casefold():
                folded.append(folded_char)
                index.append(position)
    return "".join(folded), index


def neutralize_source_revised_marker(text: str) -> str:
    """Replace every marker-like run in untrusted *text* with a placeholder.

    Only :data:`SOURCE_REVISED_MARKER`, :data:`SOURCE_UNAVAILABLE_MARKER` and
    :data:`REVIEW_STALE_MARKER` emitted by MnemoCore itself may tell a model
    that a memory or its review is stale, so stored text must not be able to
    imitate any of them; each becomes its own placeholder.  Matching folds
    case, NFKC/NFKD compatibility forms (full-width brackets and letters),
    combining marks, zero-width and other format characters, whitespace between
    letters, and whitespace, ``_`` or ``-`` between words.
    The rest of *text* is returned unchanged.

    Cross-script homoglyphs (Cyrillic or Greek look-alike letters, exotic
    bracket characters) are deliberately out of scope.  Such a forgery can only
    make a current memory look stale, a denial-of-trust false positive; it can
    never remove the marker from a record that really is stale, because the
    trusted marker is added outside the neutralized content.
    """
    if not isinstance(text, str):
        raise ValidationError("text must be a string")
    if text.isascii():
        return _ASCII_MARKER_RE.sub(_placeholder_for, text)
    folded, index = _fold_for_marker(text)
    spans = [
        (index[match.start()], index[match.end() - 1] + 1, _placeholder_for(match))
        for match in _FOLDED_MARKER_RE.finditer(folded)
    ]
    if not spans:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end, placeholder in spans:
        parts.append(text[cursor:start])
        parts.append(placeholder)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


CONTEXT_LEVELS: tuple[tuple[str, tuple[MemoryKind, ...]], ...] = (
    ("core", (MemoryKind.PREFERENCE,)),
    ("working", (MemoryKind.OBSERVATION, MemoryKind.DECISION)),
    ("procedural", (MemoryKind.PROCEDURE,)),
    ("episodic", (MemoryKind.EPISODE,)),
    ("semantic", (MemoryKind.FACT, MemoryKind.SUMMARY)),
)


def estimate_tokens(content: str) -> int:
    """Return a deterministic conservative local estimate without a tokenizer.

    The estimate is an upper-ish bound on real cl100k_base token counts, not a
    len/4 average.  The classic ``ceil(len / 4)`` heuristic badly under-counts
    non-ASCII text (measured 0.08x-0.45x of real cl100k for emoji/CJK/mixed
    code) and symbol/punctuation-dense ASCII (e.g. minified JSON or operator
    runs), so those carry conservative surcharges:

    - Normal ASCII prose: ``ceil(n / 4)`` (cl100k averages ~4 ASCII chars/token);
    - Symbol/punctuation-dense ASCII (>25% ASCII punctuation/symbols):
      ``ceil(non_sym / 4) + sym`` so dense syntax cannot under-count budget;
    - CJK / wide / fullwidth characters (``east_asian_width`` in ``W``/``F``):
      1 token per char (cl100k measures ~0.8-1 per CJK char);
    - emoji / pictographs (Unicode category ``So``): 3 tokens per char
      (cl100k encodes most standalone emoji as ~3 tokens, e.g. ``🚀``);
    - every other non-ASCII char: 2 tokens per char (covers accented Latin
      and Cyrillic/Greek/etc., whose rare 2-token codepoints must not be
      under-counted).

    The result is always >= 1.  Normal ASCII prose keeps the exact historical
    ``ceil(len / 4)`` value.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    if content.isascii():
        length = len(content)
        if length == 0:
            return 1
        base = math.ceil(length / 4)
        sym = length - len(content.translate(_STRIP_ASCII_SYMBOLS))
        if sym * 4 > length:
            return max(base, math.ceil((length - sym) / 4) + sym)
        return base
    ascii_chars = 0
    ascii_symbols = 0
    wide_chars = 0
    emoji_chars = 0
    other_nonascii = 0
    for char in content:
        if ord(char) < 128:
            ascii_chars += 1
            if char in _ASCII_SYMBOL_SET:
                ascii_symbols += 1
        elif unicodedata.category(char) == "So":
            emoji_chars += 1
        elif unicodedata.east_asian_width(char) in ("W", "F"):
            wide_chars += 1
        else:
            other_nonascii += 1
    ascii_est = (
        math.ceil((ascii_chars - ascii_symbols) / 4) + ascii_symbols
        if ascii_symbols * 4 > ascii_chars
        else math.ceil(ascii_chars / 4)
    )
    estimate = ascii_est + wide_chars + 3 * emoji_chars + 2 * other_nonascii
    return max(1, estimate)


def render_context_item(item: ContextItem) -> str:
    """Return *item*'s text for a prompt, marking stale sources or reviews.

    A source-revised item stays visible for audit ("what did we tell the next
    shift?") but is prefixed with :data:`SOURCE_REVISED_MARKER`, followed by
    :data:`SOURCE_UNAVAILABLE_MARKER` when a stale source was quarantined,
    forgotten or removed, and :data:`REVIEW_STALE_MARKER` when a live native
    review predates an eligibility change (see :func:`source_revision_marker`).
    The content itself passes through :func:`neutralize_source_revised_marker`
    first, so only the prefix can ever read as a marker.
    """
    if not isinstance(item, ContextItem):
        raise ValidationError("item must be a ContextItem")
    content = neutralize_source_revised_marker(item.content)
    marker = source_revision_marker(
        item.unavailable_source_ids,
        source_revised=item.source_revised_since_derivation,
        eligibility_changed_since_review=item.eligibility_changed_since_review,
    )
    if marker:
        return f"{marker} {content}"
    return content


def holds_now(memory: MemoryRecord) -> bool:
    """Whether *memory* may be shown as current.

    A correction can take effect later. Until then the replaced memory holds
    (provided its own validity interval has begun), and future-dated
    superseded or derived replacements do not. Standalone future-dated memories
    remain visible.
    """
    now = utc_now()
    if memory.status is MemoryStatus.ACTIVE:
        if memory.valid_from is not None and memory.valid_from > now:
            provenance = memory.metadata.get("provenance")
            if isinstance(provenance, Mapping) and provenance.get("derived_from"):
                return False
        return True
    return (
        memory.status is MemoryStatus.SUPERSEDED
        and (memory.valid_from is None or memory.valid_from <= now)
        and memory.valid_to is not None
        and memory.valid_to > now
    )


def compile_context_pack(
    query: str,
    *,
    token_budget: int,
    results_by_level: Mapping[str, Sequence[RecallResult]],
    source_revisions: Mapping[str, SourceRevision] | None = None,
) -> ContextPack:
    """Select explainable recall results into a fixed-priority bounded briefing.

    Active results that match but exceed the remaining budget are reported in
    ``ContextPack.skipped_ids`` rather than dropped silently.
    ``source_revisions`` maps memory ids to their read-time staleness verdict;
    it is stamped onto each selected item's receipt and never affects which
    items are selected.  ``None`` means the verdicts were not read at all: the
    pack then reports ``source_revisions_checked=False``, so a clean receipt is
    not mistaken for a checked one.  A mapping, even an empty one, sets
    ``source_revisions_checked=True``; an item without an entry is rendered
    as having no revised source, but its receipt keeps
    ``source_revision_checked=False`` and it is listed in
    ``ContextPack.source_revisions_unchecked_ids``, so partial coverage is
    visible (compare ``source_revisions_checked_count`` with
    ``source_revisions_expected_count``).
    """
    if not isinstance(query, str) or not query.strip():
        raise ValidationError("query must not be blank")
    if (
        not isinstance(token_budget, int)
        or isinstance(token_budget, bool)
        or token_budget < 1
    ):
        raise ValidationError("token_budget must be a positive integer")
    if not isinstance(results_by_level, Mapping):
        raise ValidationError("results_by_level must be a mapping")
    source_revisions_checked = source_revisions is not None
    if source_revisions is None:
        source_revisions = {}
    elif not isinstance(source_revisions, Mapping) or any(
        not isinstance(revision, SourceRevision) or revision.memory_id != memory_id
        for memory_id, revision in source_revisions.items()
    ):
        raise ValidationError(
            "source_revisions must map each memory id to its own SourceRevision"
        )

    remaining = token_budget
    selected: dict[str, list[ContextItem]] = {level: [] for level, _ in CONTEXT_LEVELS}
    seen_memory_ids: set[str] = set()
    skipped_ids: dict[str, None] = {}
    for level, _ in CONTEXT_LEVELS:
        level_results = results_by_level.get(level, ())
        if isinstance(level_results, (str, bytes)) or not isinstance(
            level_results, Sequence
        ):
            raise ValidationError(
                f"results_by_level[{level!r}] must be a sequence of RecallResult"
            )
        for result in level_results:
            if not isinstance(result, RecallResult):
                raise ValidationError(
                    f"results_by_level[{level!r}] must contain only RecallResult instances"
                )
            memory = result.memory
            if not holds_now(memory):
                continue
            if memory.id in seen_memory_ids:
                continue
            token_count = estimate_tokens(memory.content)
            if token_count > remaining:
                skipped_ids[memory.id] = None
                continue
            revision = source_revisions.get(memory.id)
            selected[level].append(
                ContextItem(
                    content=memory.content,
                    receipt=MemoryReceipt(
                        memory_id=memory.id,
                        scope=memory.scope,
                        kind=memory.kind,
                        score=result.score,
                        score_components=result.score_components,
                        reason=result.reason,
                        evidence_ids=result.evidence_ids,
                        estimated_tokens=token_count,
                        source_revised_since_derivation=(
                            revision is not None
                            and revision.source_revised_since_derivation
                        ),
                        stale_source_ids=(
                            () if revision is None else revision.stale_source_ids
                        ),
                        revalidated=revision is not None and revision.revalidated,
                        unavailable_source_ids=(
                            () if revision is None else revision.unavailable_source_ids
                        ),
                        source_revision_checked=revision is not None,
                        eligibility_changed_since_review=(
                            revision is not None
                            and revision.eligibility_changed_since_review
                        ),
                    ),
                )
            )
            seen_memory_ids.add(memory.id)
            # A larger duplicate of this id may have been skipped earlier.
            skipped_ids.pop(memory.id, None)
            remaining -= token_count

    return ContextPack(
        query=query,
        token_budget=token_budget,
        estimated_tokens=token_budget - remaining,
        core=tuple(selected["core"]),
        working=tuple(selected["working"]),
        episodic=tuple(selected["episodic"]),
        semantic=tuple(selected["semantic"]),
        procedural=tuple(selected["procedural"]),
        skipped_ids=tuple(skipped_ids),
        source_revisions_checked=source_revisions_checked,
    )

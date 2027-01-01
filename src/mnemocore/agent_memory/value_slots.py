"""Read typed values, such as numbers, dates and versions, out of a statement.

Shared by the search signal for later entries (``hybrid/later.py``) and the
check for an earlier value after a write (``earlier.py``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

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


@dataclass(frozen=True, slots=True)
class _ValueSlot:
    """One structurally typed value occurrence with character and word offsets."""

    shape: str
    value: str
    start: int
    end: int
    word_index: int
    raw_token: str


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

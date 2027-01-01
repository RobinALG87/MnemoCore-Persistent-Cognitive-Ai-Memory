"""Intent-aware retrieval planning for MnemoCore hybrid retrieval.

Pure-stdlib deterministic query planner inspired by SimpleMem (2026),
HippoRAG 2 (ICML 2025), and SYNAPSE (ACL 2026):

- Extracts bitemporal constraints via :func:`parse_temporal_query` and strips
  matched temporal boilerplate into ``effective_query`` so FTS5/HDV scoring
  is not diluted by calendar words.
- Extracts structured entities via :func:`extract_entities` and detects
  multi-hop / relational cues to decide when to activate associative
  :func:`bitemporal_ppr` graph traversal, if the runtime has it on.
- Automatically disables recency decay on explicit historical temporal
  queries so older memories inside the requested time window are not
  penalized behind unrelated recent records.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone, tzinfo
from types import MappingProxyType
from typing import Literal

from mnemocore.agent_memory import MemoryKind, MemoryRecord, MemoryStatus

from .contracts import MAX_QUERY_LENGTH
from .eligibility import dedupe_latest_revisions
from .graph_builder import extract_entities
from .query_parser import (
    _MONTHS,
    ParsedTemporalQuery,
    _in_utc,
    _midnight,
    parse_temporal_query,
)

RetrievalIntent = Literal["exact_lookup", "temporal", "associative_multihop"]

_RELATIONAL_CUE_RE = re.compile(
    r"\b(?:why|how|cause|caused|causes|because|impact|impacted|affect|affected|"
    r"depend|depends|dependent|related|between|connect|connected|connection|"
    r"chain|led\s+to|root\s+cause|origin|linked|downstream|upstream|through)\b",
    re.IGNORECASE,
)

_TECH_IDENT_RE = re.compile(
    r"(?:`[^`\r\n]{2,120}`|"
    r"\b(?:CVE-\d{4}-\d{4,7}|(?:PR|GH|ISSUE|RFC|ADR|INC|BUG|TICKET|JIRA|[A-Z]{2,8})(?:-|#[ ]?)\d+)\b|"
    r"\b[^\W\d_][^\W_]*(?:_+[^\W_]+)+\b|"
    r"\b[^\W\d_][\w]*(?:-[^\W_]+)+\b|"
    r"(?<![A-Za-z0-9_.:/-])(?:\.{1,2}/)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,10}\b)",
    re.UNICODE,
)

_SWEDISH_MONTHS = (
    "januari februari mars april maj juni juli augusti september oktober november "
    "december"
).split()
# "18th", "18:e" and "18." in front of or after the name of a month.
_DAY_ENDING = r"(?:st|nd|rd|th|:?e|:a|\.)?"

_STATEFUL_KINDS = frozenset(
    {
        MemoryKind.FACT,
        MemoryKind.DECISION,
        MemoryKind.PROCEDURE,
        MemoryKind.PREFERENCE,
        MemoryKind.SUMMARY,
    }
)


@dataclass(frozen=True, slots=True)
class RetrievalPlan:
    """Deterministic execution plan produced by :func:`plan_retrieval`."""

    original_query: str
    effective_query: str
    intent: RetrievalIntent
    temporal: ParsedTemporalQuery
    entities: tuple[str, ...]
    use_ppr: bool
    use_decay: bool
    has_technical_identifiers: bool
    strategy_boosts: Mapping[str, str] | None = None


def _normalize_optional_utc(dt: datetime | None) -> datetime | None:
    if dt is None or dt.tzinfo is timezone.utc:
        return dt
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _has_temporal_constraint(temporal: ParsedTemporalQuery) -> bool:
    return bool(
        temporal.matched_phrases
        or temporal.valid_at is not None
        or temporal.window_start is not None
        or temporal.window_end is not None
    )


def plan_retrieval(
    query: str,
    *,
    reference_time: datetime | None = None,
    enable_ppr: bool = True,
    enable_temporal: bool = True,
    enable_decay: bool = True,
    time_zone: tzinfo | None = None,
) -> RetrievalPlan:
    """Analyze *query* and choose an optimal, deterministic retrieval plan.

    Days in *query* begin at midnight in *time_zone*, which is UTC unless given.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must not be blank")
    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError(f"query must be at most {MAX_QUERY_LENGTH} characters")

    if enable_temporal:
        temporal = parse_temporal_query(
            query, reference_time=reference_time, time_zone=time_zone
        )
    else:
        temporal = ParsedTemporalQuery(
            original_query=query,
            cleaned_query=query.strip(),
            valid_at=None,
            window_start=None,
            window_end=None,
            matched_phrases=(),
            confidence=0.0,
        )

    effective_query = (
        temporal.cleaned_query.strip()
        if temporal.cleaned_query and temporal.cleaned_query.strip()
        else query.strip()
    )

    # Extract entities from the temporally-cleaned query so stripped calendar
    # tokens (e.g. month names) do not falsely trigger multi-hop PPR.
    entities = extract_entities(effective_query)

    has_temporal = enable_temporal and _has_temporal_constraint(temporal)
    has_relational_cue = bool(_RELATIONAL_CUE_RE.search(effective_query))
    has_multihop_signal = len(entities) >= 2 or has_relational_cue
    use_ppr = bool(enable_ppr and has_multihop_signal)

    has_tech = bool(_TECH_IDENT_RE.search(effective_query))
    strategy_boosts: Mapping[str, str] | None = (
        MappingProxyType({"lexical": "high"}) if has_tech else None
    )

    if has_temporal and not use_ppr:
        intent: RetrievalIntent = "temporal"
    elif use_ppr:
        intent = "associative_multihop"
    else:
        intent = "exact_lookup"

    # Never penalize historical records with recency decay on explicit temporal queries.
    use_decay = bool(enable_decay and not has_temporal)

    return RetrievalPlan(
        original_query=query,
        effective_query=effective_query,
        intent=intent,
        temporal=temporal,
        entities=entities,
        use_ppr=use_ppr,
        use_decay=use_decay,
        has_technical_identifiers=has_tech,
        strategy_boosts=strategy_boosts,
    )


def _day_beginning_at(moment: datetime, zone: tzinfo) -> date | None:
    """Return the day in *zone* that begins at *moment*, or None if none does.

    Where the clock changes at midnight, a day can begin at one o'clock.
    """
    there = moment.astimezone(zone)
    return there.date() if _in_utc(_midnight(there)) == moment else None


def names_of_period(temporal: ParsedTemporalQuery) -> Callable[[str], bool] | None:
    """Return a test for texts that name the day or month that *temporal* covers.

    "The conference is on 2026-11-18" was noted weeks before that day, and is still
    what a question about it asks for. Only a date with its year counts, in digits
    or with an English or Swedish name of the month. None for any other period.
    """
    if temporal.window_start is None or temporal.window_end is None:
        return None
    try:
        first = _day_beginning_at(temporal.window_start, temporal.time_zone)
        after = _day_beginning_at(temporal.window_end, temporal.time_zone)
    except OverflowError:
        return None
    if first is None or after is None:
        return None
    year, month = str(first.year), first.month
    names = {list(_MONTHS)[month - 1], _SWEDISH_MONTHS[month - 1]}
    names |= {name[:3] for name in names} | ({"sept"} if month == 9 else set())
    name = rf"(?:{'|'.join(sorted(names, key=len, reverse=True))})\.?"
    if after - first == timedelta(days=1):
        day = rf"0?{first.day}"
        forms: tuple[str, ...] = (
            rf"(?<!\d){year}(?P<sep>[-/.])0?{month}(?P=sep){day}(?!\d)",
            rf"(?<!\d){day}{_DAY_ENDING}\s+(?:of\s+)?{name},?\s+{year}(?!\d)",
            rf"\b{name}\s+{day}{_DAY_ENDING},?\s+{year}(?!\d)",
        )
    elif first.day == after.day == 1 and (after - first).days < 32:
        forms = (
            rf"(?<!\d){year}[-/]0?{month}(?!\d)",
            rf"\b{name},?\s+(?:\d{{1,2}}{_DAY_ENDING},?\s+)?{year}(?!\d)",
        )
    else:
        return None
    search = re.compile("|".join(forms), re.IGNORECASE).search
    return lambda text: year in text and search(text) is not None


def period_text(temporal: ParsedTemporalQuery, *, now: datetime) -> str:
    """Write the period as ``from..to``, its last day included, in its own zone.

    An end is a plain date where it is a midnight or *now*, and otherwise a time with
    its offset. A period without a beginning or an end leaves that side empty.
    """

    def side(moment: datetime | None, *, last: bool) -> str:
        if moment is None:
            return ""
        try:
            there = moment.astimezone(temporal.time_zone)
            day = _day_beginning_at(moment, temporal.time_zone)
            if day is not None:
                return str(day - timedelta(days=last))
        except OverflowError:
            return ""
        if last and timedelta(0) <= now - moment < timedelta(minutes=1):
            return str(there.date())
        return there.isoformat(timespec="seconds").replace("+00:00", "Z")

    opens, closes = temporal.window_start, temporal.window_end
    return f"{side(opens, last=False)}..{side(closes, last=True)}"


def _names_period(
    record: MemoryRecord,
    named: Callable[[str], bool] | None,
    temporal: ParsedTemporalQuery,
) -> bool:
    """Return whether *record* names the period and its own dates do not rule it out."""
    if (
        named is None
        or record.status is not MemoryStatus.ACTIVE
        or not named(record.content)
    ):
        return False
    begins = _normalize_optional_utc(record.valid_from)
    ends = _normalize_optional_utc(record.valid_to)
    opens = _normalize_optional_utc(temporal.window_start)
    closes = _normalize_optional_utc(temporal.window_end)
    return not (
        (ends is not None and opens is not None and ends <= opens)
        or (begins is not None and closes is not None and begins >= closes)
    )


def record_matches_temporal_plan(
    record: MemoryRecord,
    temporal: ParsedTemporalQuery,
) -> bool:
    """Return True when *record* satisfies the bitemporal window in *temporal*.

    A record that names the day or month asked about satisfies it too, whenever it
    was noted; see :func:`names_of_period`.
    """
    if not _has_temporal_constraint(temporal):
        return record.status is MemoryStatus.ACTIVE

    if record.status not in (MemoryStatus.ACTIVE, MemoryStatus.SUPERSEDED):
        return False
    if _names_period(record, names_of_period(temporal), temporal):
        return True

    rec_start = _normalize_optional_utc(record.valid_from or record.observed_at)
    rec_end = _normalize_optional_utc(record.valid_to)
    win_start = _normalize_optional_utc(temporal.window_start)
    win_end = _normalize_optional_utc(temporal.window_end)
    valid_at = _normalize_optional_utc(temporal.valid_at)

    # Window query: [window_start, window_end)
    if win_start is not None or win_end is not None:
        if rec_end is not None and record.kind in _STATEFUL_KINDS:
            # Explicit closed/half-open validity interval: test interval overlap.
            if win_start is not None and rec_end <= win_start:
                return False
            if win_end is not None and rec_start is not None and rec_start >= win_end:
                return False
            return True

        # Open-ended stateful record or point-in-time episodic/observation record.
        if win_start is not None and win_end is not None:
            if rec_start is None:
                return False
            if record.kind in _STATEFUL_KINDS and rec_end is None:
                # Still-valid stateful records cover [rec_start, infinity), so
                # they overlap every window that ends after they started even
                # when they began before the window opened.
                return record.status is MemoryStatus.ACTIVE and rec_start < win_end
            return win_start <= rec_start < win_end
        if win_start is not None:
            # "since X": either started at/after X or still active across X.
            if record.kind in _STATEFUL_KINDS and rec_end is None:
                return record.status is MemoryStatus.ACTIVE
            return rec_start is not None and rec_start >= win_start
        if win_end is not None:
            # "before X": started strictly before X.
            return rec_start is not None and rec_start < win_end

    # Point-in-time valid_at check
    if valid_at is not None:
        if rec_start is not None and rec_start > valid_at:
            return False
        if rec_end is not None and rec_end <= valid_at:
            return False
        if rec_end is None and record.status is MemoryStatus.SUPERSEDED:
            return False
        return True

    return record.status is MemoryStatus.ACTIVE


def dates_rule_out_period(
    record: MemoryRecord, period: ParsedTemporalQuery, *, now: datetime
) -> bool:
    """Return True when the dates of *record* say that it did not hold in *period*.

    The day a record was noted tells nothing about the time before, so only a
    ``valid_from`` of its own counts as its beginning.
    """
    noted = _normalize_optional_utc(record.observed_at)
    start = _normalize_optional_utc(record.valid_from)
    end = _normalize_optional_utc(record.valid_to)
    opens = _normalize_optional_utc(period.window_start)
    closes = _normalize_optional_utc(period.window_end)
    if closes is None and (opens is None or opens <= now):
        closes = now  # "since May" reaches to today, "after 2040" further.
    return (
        (noted is not None and noted > now)
        or (end is not None and opens is not None and end <= opens)
        or (start is not None and closes is not None and start >= closes)
    )


def filter_records_by_temporal_plan(
    records: Sequence[MemoryRecord],
    temporal: ParsedTemporalQuery,
    *,
    deduplicated: bool = False,
) -> tuple[MemoryRecord, ...]:
    """Filter *records* as :func:`record_matches_temporal_plan` does."""
    deduped = (
        records if deduplicated else tuple(dedupe_latest_revisions(records).values())
    )
    if not _has_temporal_constraint(temporal):
        return tuple(r for r in deduped if r.status is MemoryStatus.ACTIVE)

    win_start = _normalize_optional_utc(temporal.window_start)
    win_end = _normalize_optional_utc(temporal.window_end)
    valid_at = _normalize_optional_utc(temporal.valid_at)
    has_window = win_start is not None or win_end is not None
    active_status = MemoryStatus.ACTIVE
    superseded_status = MemoryStatus.SUPERSEDED
    stateful_kinds = _STATEFUL_KINDS
    named = names_of_period(temporal)

    matched: list[MemoryRecord] = []
    for record in deduped:
        status = record.status
        if status is not active_status and status is not superseded_status:
            continue
        if _names_period(record, named, temporal):
            matched.append(record)
            continue
        raw_start = (
            record.valid_from if record.valid_from is not None else record.observed_at
        )
        rec_start = _normalize_optional_utc(raw_start)
        rec_end = _normalize_optional_utc(record.valid_to)

        if has_window:
            is_stateful = record.kind in stateful_kinds
            if rec_end is not None and is_stateful:
                if win_start is not None and rec_end <= win_start:
                    continue
                if (
                    win_end is not None
                    and rec_start is not None
                    and rec_start >= win_end
                ):
                    continue
                matched.append(record)
                continue
            if win_start is not None and win_end is not None:
                if rec_start is None:
                    continue
                if is_stateful and rec_end is None:
                    if status is active_status and rec_start < win_end:
                        matched.append(record)
                elif win_start <= rec_start < win_end:
                    matched.append(record)
                continue
            if win_start is not None:
                if is_stateful and rec_end is None:
                    if status is active_status:
                        matched.append(record)
                elif rec_start is not None and rec_start >= win_start:
                    matched.append(record)
                continue
            if win_end is not None:
                if rec_start is not None and rec_start < win_end:
                    matched.append(record)
                continue

        if valid_at is not None:
            if rec_start is not None and rec_start > valid_at:
                continue
            if rec_end is not None and rec_end <= valid_at:
                continue
            if rec_end is None and status is superseded_status:
                continue
            matched.append(record)
            continue

        if status is active_status:
            matched.append(record)
    return tuple(matched)


__all__ = [
    "RetrievalIntent",
    "RetrievalPlan",
    "dates_rule_out_period",
    "filter_records_by_temporal_plan",
    "names_of_period",
    "period_text",
    "plan_retrieval",
    "record_matches_temporal_plan",
]

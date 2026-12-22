"""Time phrases: prepositions bound periods, and dates inside names are not time."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mnemocore.agent_memory import AgentMemory, MemoryKind, MemoryScope
from mnemocore.hybrid.query_parser import parse_temporal_query
from mnemocore.hybrid.runtime import HybridMemoryRuntime

_REF = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)


def _utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("query", "start", "end", "cleaned"),
    [
        ("Config before March 2026", None, _utc(2026, 3, 1), "Config"),
        ("Config until March 2026", None, _utc(2026, 4, 1), "Config"),
        ("Outages since Q1 2026", _utc(2026, 1, 1), None, "Outages"),
        ("Outages after Q1 2026", _utc(2026, 4, 1), None, "Outages"),
        ("Outages since yesterday", _utc(2026, 6, 14), None, "Outages"),
        ("Alerts since 3 days ago", _utc(2026, 6, 12), None, "Alerts"),
        ("Alerts before last week", None, _utc(2026, 6, 8, 12), "Alerts"),
        # The period runs up to now, so nothing could be later than it.
        ("Notes after last week", _utc(2026, 6, 8, 12), None, "Notes"),
        ("Notes before today", None, _utc(2026, 6, 15), "Notes"),
    ],
)
def test_a_preposition_bounds_the_period_that_follows(
    query: str, start: datetime | None, end: datetime | None, cleaned: str
) -> None:
    parsed = parse_temporal_query(query, reference_time=_REF)
    assert (parsed.window_start, parsed.window_end) == (start, end)
    assert parsed.cleaned_query == cleaned
    assert parsed.valid_at is not None


@pytest.mark.parametrize(
    "query",
    [
        "anthropic-version 2023-06-01 header",
        "docs/reviews/2026-12-15-full-system-review.md",
        "columns in report-2026-01-02.csv",
        "on 2026-01-02-rc1 the build failed",
        "release 2026-03-15 notes",
    ],
)
def test_a_date_inside_a_name_or_version_is_not_a_filter(query: str) -> None:
    parsed = parse_temporal_query(query, reference_time=_REF)
    assert parsed.matched_phrases == ()
    assert parsed.window_start is parsed.window_end is parsed.valid_at is None
    assert parsed.cleaned_query == query


def test_a_range_ending_on_the_day_it_starts_covers_the_rest_of_that_day() -> None:
    parsed = parse_temporal_query(
        "Logs between 2026-03-15 08:00 and 2026-03-15", reference_time=_REF
    )
    assert parsed.window_start == _utc(2026, 3, 15, 8)
    assert parsed.window_end == _utc(2026, 3, 16)


@pytest.mark.asyncio
async def test_recall_finds_memories_named_after_a_date(tmp_path) -> None:
    scope = MemoryScope(tenant_id="t", user_id="u", agent_id="a")
    async with await AgentMemory.open(tmp_path / "m.db", scope=scope) as memory:
        wanted = await memory.remember(
            "Send the anthropic-version 2023-06-01 header with every request",
            kind=MemoryKind.PROCEDURE,
        )
        runtime = HybridMemoryRuntime(memory, scope=scope)
        hits = await runtime.recall(scope, "anthropic-version 2023-06-01 header")
    assert [hit.memory.id for hit in hits] == [wanted.id]

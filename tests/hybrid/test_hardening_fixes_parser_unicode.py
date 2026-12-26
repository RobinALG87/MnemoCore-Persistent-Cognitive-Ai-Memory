"""Regression tests for Unicode folding, Windows timestamps, and temporal parsing."""

from __future__ import annotations

import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
)
from mnemocore.hybrid import ScopedFTSIndex, SyncHybridMemoryRuntime
from mnemocore.hybrid.planner import record_matches_temporal_plan
from mnemocore.hybrid.query_parser import parse_temporal_query

_SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a")
_REF = datetime(2026, 6, 15, 14, 30, 0, tzinfo=timezone.utc)  # Monday


def _utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)  # type: ignore[arg-type]


def _rec(
    memory_id: str,
    content: str,
    *,
    observed_at: datetime | None = None,
    created_at: datetime | None = None,
) -> MemoryRecord:
    ts = observed_at or _REF
    cts = created_at or ts
    return MemoryRecord(
        id=memory_id,
        scope=_SCOPE,
        kind=MemoryKind.OBSERVATION,
        content=content,
        metadata={},
        status=MemoryStatus.ACTIVE,
        confidence=1.0,
        observed_at=ts,
        valid_from=ts,
        valid_to=None,
        created_at=cts,
        updated_at=cts,
    )


# -- H4: German ß / ẞ folding in ScopedFTSIndex -------------------------------


@pytest.mark.parametrize("language", ["default", "nordic"])
@pytest.mark.parametrize("use_fts5", [True, False], ids=["fts5", "bm25_fallback"])
def test_german_sharp_s_matches_all_forms(language: str, use_fts5: bool) -> None:
    records = [
        _rec("m1", "Die Straße ist gesperrt"),
        _rec("m2", "Die strasse ist offen"),
        _rec("m3", "Treffen an der Hauptstraße"),
        _rec("m4", "Treffen an der hauptstrasse"),
    ]
    with ScopedFTSIndex(_SCOPE, language=language, use_fts5=use_fts5) as index:
        index.rebuild(records)
        for query, expected in (
            ("Straße", {"m1", "m2"}),
            ("strasse", {"m1", "m2"}),
            ("STRAẞE", {"m1", "m2"}),
            ("Hauptstraße", {"m3", "m4"}),
            ("hauptstrasse", {"m3", "m4"}),
        ):
            found = {m.memory_id for m in index.search(_SCOPE, query, limit=10)}
            assert found == expected, (language, use_fts5, query, found)


@pytest.mark.parametrize("use_fts5", [True, False], ids=["fts5", "bm25_fallback"])
def test_pre_1970_arrival_timestamps_do_not_crash_on_windows(use_fts5: bool) -> None:
    ancient = datetime(1, 1, 1, tzinfo=timezone.utc)
    modern = datetime(2026, 6, 15, tzinfo=timezone.utc)
    records = [
        _rec("old", "Shared archival phrase", observed_at=ancient, created_at=ancient),
        _rec("new", "Shared archival phrase", observed_at=modern, created_at=modern),
    ]
    with ScopedFTSIndex(_SCOPE, use_fts5=use_fts5) as index:
        index.rebuild(records)
        hits = [m.memory_id for m in index.search(_SCOPE, "shared archival phrase")]
    assert hits == ["new", "old"]


# -- H5: macOS NFD accents in core AgentMemory.recall() -----------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "query_nfc"),
    [
        ("Mötet hålls i Göteborg nästa vecka.", "Göteborg"),
        ("Måttet mäts i Ångström.", "Ångström"),
        ("Projektet går framåt.", "går"),
    ],
)
async def test_core_recall_matches_nfd_queries(
    tmp_path: Path, stored: str, query_nfc: str
) -> None:
    nfd_query = unicodedata.normalize("NFD", query_nfc)
    assert nfd_query != query_nfc
    async with await AgentMemory.open(tmp_path / "m.db", scope=_SCOPE) as memory:
        saved = await memory.remember(stored)
        hits = await memory.recall(nfd_query)
    assert [h.memory.id for h in hits] == [saved.id]


# -- M4: Swedish "förra veckan" valid_at --------------------------------------


def test_forra_veckan_valid_at_is_end_of_previous_week() -> None:
    parsed = parse_temporal_query("port förra veckan", reference_time=_REF)
    assert parsed.window_start == _utc(2026, 6, 8)
    assert parsed.window_end == _utc(2026, 6, 15)
    assert parsed.valid_at == _utc(2026, 6, 14, 23, 59, 59)
    assert parsed.cleaned_query == "port"

    # A fact created Wednesday of last week matches the window and valid_at.
    wed = _rec("wed", "port 5432", observed_at=_utc(2026, 6, 10, 12, 0))
    wed = MemoryRecord(
        id=wed.id,
        scope=wed.scope,
        kind=MemoryKind.FACT,
        content=wed.content,
        metadata=wed.metadata,
        status=wed.status,
        confidence=wed.confidence,
        observed_at=wed.observed_at,
        valid_from=wed.observed_at,
        valid_to=None,
        created_at=wed.created_at,
        updated_at=wed.updated_at,
    )
    assert record_matches_temporal_plan(wed, parsed)
    assert wed.valid_from is not None and wed.valid_from <= parsed.valid_at


# -- M5: Reversed Swedish/English relative ranges -----------------------------


@pytest.mark.parametrize(
    ("query", "start", "end"),
    [
        ("port från idag till igår", _utc(2026, 6, 14), _utc(2026, 6, 16)),
        ("port from today to yesterday", _utc(2026, 6, 14), _utc(2026, 6, 16)),
    ],
)
def test_reversed_relative_range_does_not_collapse_to_microsecond(
    query: str, start: datetime, end: datetime
) -> None:
    parsed = parse_temporal_query(query, reference_time=_REF)
    assert parsed.window_start == start
    assert parsed.window_end == end
    assert parsed.window_end - parsed.window_start >= timedelta(days=1)
    assert parsed.valid_at is not None
    assert parsed.window_start <= parsed.valid_at < parsed.window_end
    assert parsed.cleaned_query == "port"


# -- M6: Overlapping period merging -------------------------------------------


def test_overlapping_periods_merge_without_dropping_earlier_days() -> None:
    sv = parse_temporal_query("port förra veckan, i går och i dag", reference_time=_REF)
    assert sv.window_start == _utc(2026, 6, 8)
    assert sv.window_end == _utc(2026, 6, 16)
    assert sv.cleaned_query == "port"
    assert sv.valid_at == _REF

    en = parse_temporal_query("port last week and this week", reference_time=_REF)
    assert en.window_start == _utc(2026, 6, 8)
    assert en.window_end == _REF
    assert en.cleaned_query == "port"
    assert en.valid_at is not None
    assert en.window_start <= en.valid_at < en.window_end


def test_nested_periods_without_conjunction_still_narrow() -> None:
    parsed = parse_temporal_query(
        "Incidents in March 2026 on 2026-03-15", reference_time=_REF
    )
    assert parsed.window_start == _utc(2026, 3, 15)
    assert parsed.window_end == _utc(2026, 3, 16)
    assert parsed.cleaned_query == "Incidents"


# -- M7: Mixed ISO / relative / preposition & reversed month ranges -----------


@pytest.mark.parametrize(
    ("query", "start", "end"),
    [
        ("port from 2026-03-01 to today", _utc(2026, 3, 1), _utc(2026, 6, 16)),
        ("port från 2026-03-01 till i dag", _utc(2026, 3, 1), _utc(2026, 6, 16)),
        ("port from yesterday to 2026-06-20", _utc(2026, 6, 14), _utc(2026, 6, 21)),
        ("port från 2026-03-01 till 2026-06-01", _utc(2026, 3, 1), _utc(2026, 6, 2)),
        ("port from May 2026 to March 2026", _utc(2026, 3, 1), _utc(2026, 6, 1)),
        ("port between May 2026 and March 2026", _utc(2026, 3, 1), _utc(2026, 6, 1)),
        ("port mellan igår och idag", _utc(2026, 6, 14), _utc(2026, 6, 16)),
    ],
)
def test_mixed_and_reversed_ranges_preserve_both_endpoints(
    query: str, start: datetime, end: datetime
) -> None:
    parsed = parse_temporal_query(query, reference_time=_REF)
    assert parsed.window_start == start
    assert parsed.window_end == end
    assert parsed.cleaned_query == "port"
    assert parsed.valid_at is not None
    assert parsed.window_start <= parsed.valid_at < parsed.window_end


@pytest.mark.parametrize(
    "query",
    [
        "May I update the config?",
        "March forward with migration",
        "port 2025",
        "sen kväll",
        "före mötet",
        "innan deploy",
        "från 2025 till 2026",
        "copy from 2026-03-01 to prod",
    ],
)
def test_temporal_false_positives_remain_ignored(query: str) -> None:
    parsed = parse_temporal_query(query, reference_time=_REF)
    assert parsed.matched_phrases == ()
    assert parsed.window_start is None
    assert parsed.window_end is None
    assert parsed.valid_at is None
    assert parsed.cleaned_query == query


# -- M8: Dangling conjunctions stripped on standalone multi-period queries ----


@pytest.mark.parametrize(
    "query",
    [
        "i går och i dag",
        "i går eller i dag",
        "yesterday and today",
        "från i går till i dag",
    ],
)
def test_standalone_joined_periods_do_not_leak_conjunctions(query: str) -> None:
    parsed = parse_temporal_query(query, reference_time=_REF)
    assert parsed.cleaned_query == query


def test_standalone_swedish_conjunction_does_not_trigger_fallback_search(
    tmp_path: Path,
) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=_SCOPE) as memory:
        memory.remember(
            "Kaffe och bulle serveras.",
            observed_at=(_REF - timedelta(days=30)).isoformat(),
        )
    with SyncHybridMemoryRuntime.open(db, scope=_SCOPE, language="default") as runtime:
        response = runtime.recall_with_plan(
            _SCOPE,
            "i går och i dag",
            reference_time=_REF,
            drop_empty_time_window=True,
        )
    assert response.results == ()


# -- Low: Union valid_at advances to the later period -------------------------


def test_union_valid_at_advances_to_later_period() -> None:
    yt = parse_temporal_query("port yesterday and today", reference_time=_REF)
    assert yt.window_start == _utc(2026, 6, 14)
    assert yt.window_end == _utc(2026, 6, 16)
    assert yt.valid_at == _REF

    ma = parse_temporal_query("port March 2026 and April 2026", reference_time=_REF)
    assert ma.window_start == _utc(2026, 3, 1)
    assert ma.window_end == _utc(2026, 5, 1)
    assert ma.valid_at == _utc(2026, 4, 30, 23, 59, 59)


def test_non_opener_before_prefix_does_not_form_range() -> None:
    parsed = parse_temporal_query("before yesterday to today", reference_time=_REF)
    assert parsed.window_start is None
    assert parsed.window_end == _utc(2026, 6, 14)

    since_until = parse_temporal_query(
        "port since March 2026 until May 2026", reference_time=_REF
    )
    assert since_until.window_start == _utc(2026, 3, 1)
    assert since_until.window_end == _utc(2026, 6, 1)
    assert since_until.cleaned_query == "port"

    sv_bounds = parse_temporal_query("port sedan i går till i dag", reference_time=_REF)
    assert sv_bounds.window_start == _utc(2026, 6, 14)
    assert sv_bounds.window_end == _utc(2026, 6, 16)
    assert sv_bounds.cleaned_query == "port"

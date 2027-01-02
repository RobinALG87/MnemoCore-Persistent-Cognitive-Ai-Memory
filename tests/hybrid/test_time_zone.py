"""Days begin where the user is, and a date in the question is also a name."""

from __future__ import annotations

import zoneinfo
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

import pytest

from mnemocore import _timezone
from mnemocore._timezone import (
    SYSTEM_ZONE,
    TIMEZONE_ENV,
    resolve_timezone,
    zone_label,
    zoned_text,
)
from mnemocore.agent_memory import (
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
)
from mnemocore.hybrid import (
    AbstentionConfig,
    HybridMemoryRuntime,
    PlannedRetrievalResponse,
    SyncHybridMemoryRuntime,
    filter_records_by_temporal_plan,
)
from mnemocore.hybrid.planner import (
    names_of_period,
    period_text,
    record_matches_temporal_plan,
)
from mnemocore.hybrid.query_parser import parse_temporal_query

SCOPE = MemoryScope(user_id="u", agent_id="a")
UTC = timezone.utc


@pytest.fixture
def stockholm() -> tzinfo:
    try:
        return zoneinfo.ZoneInfo("Europe/Stockholm")
    except zoneinfo.ZoneInfoNotFoundError:
        pytest.skip("this computer has no time zone database")


def _window(query: str, now: str, zone: tzinfo | None = None) -> tuple[str, str]:
    parsed = parse_temporal_query(
        query, reference_time=datetime.fromisoformat(f"{now}+00:00"), time_zone=zone
    )
    return tuple(  # type: ignore[return-value]
        "" if moment is None else f"{moment:%Y-%m-%dT%H:%M}"
        for moment in (parsed.window_start, parsed.window_end)
    )


# --- Where days begin --------------------------------------------------------


def test_days_begin_at_midnight_in_the_zone(stockholm: tzinfo) -> None:
    late = "2026-12-30T23:30"  # Half past midnight on the 31st in Stockholm.

    assert _window("yesterday", late) == ("2026-12-29T00:00", "2026-12-30T00:00")
    assert _window("yesterday", late, stockholm) == (
        "2026-12-29T23:00",
        "2026-12-30T23:00",
    )
    assert _window("today", late, stockholm)[0] == "2026-12-30T23:00"
    assert _window("on 2026-12-30", late, stockholm) == (
        "2026-12-29T23:00",
        "2026-12-30T23:00",
    )


@pytest.mark.parametrize(
    ("query", "now", "window", "hours"),
    [
        ("yesterday", "2026-10-26T10:00", "2026-10-24T22:00", 25),
        ("yesterday", "2026-03-30T10:00", "2026-03-28T23:00", 23),
        ("in October 2026", "2026-12-01T10:00", "2026-09-30T22:00", 31 * 24 + 1),
        ("in March 2026", "2026-12-01T10:00", "2026-02-28T23:00", 31 * 24 - 1),
        ("last 7 days", "2026-10-28T10:00", "2026-10-20T22:00", 7 * 24 + 12),
        ("5 days ago", "2026-10-28T10:00", "2026-10-22T22:00", 24),
    ],
)
def test_a_change_of_the_clock_inside_the_period(
    stockholm: tzinfo, query: str, now: str, window: str, hours: int
) -> None:
    first, last = _window(query, now, stockholm)

    assert first == window
    length = datetime.fromisoformat(last) - datetime.fromisoformat(first)
    assert length == timedelta(hours=hours)


def test_a_time_with_its_own_offset_is_left_alone(stockholm: tzinfo) -> None:
    now = "2026-12-28T10:00"
    for stamp in ("2026-12-01T10:00:00+05:00", "2026-12-01T05:00:00Z"):
        query = f"since {stamp}"
        assert _window(query, now, stockholm) == _window(query, now)
    assert _window("since 2026-12-01T10:00:00", now)[0] == "2026-12-01T10:00"
    assert _window("since 2026-12-01T10:00:00", now, stockholm)[0] == "2026-12-01T09:00"


@pytest.mark.parametrize("hours", [-12, 14])
@pytest.mark.parametrize(
    "query", ["on 0001-01-01", "on 9999-12-31", "since 0001-01-01"]
)
def test_the_first_and_the_last_day_there_is(query: str, hours: int) -> None:
    zone = timezone(timedelta(hours=hours))
    parsed = parse_temporal_query(query, time_zone=zone)

    for moment in (parsed.window_start, parsed.window_end):
        assert moment is None or moment.utcoffset() == timedelta(0)
    assert parsed.window_start is not None
    assert period_text(parsed, now=datetime.now(UTC))


@pytest.mark.parametrize("hours", [-12, 14])
def test_the_edges_of_time_are_no_error_in_another_zone(hours: int) -> None:
    zone = timezone(timedelta(hours=hours))
    for query in (
        "between 9999-12-31T23:59:59Z and 2026-01-01",
        "between 0001-01-01T00:00:00Z and 2026-01-01",
    ):
        parsed = parse_temporal_query(query, time_zone=zone)
        assert parsed.window_start is not None and parsed.window_end is not None
        assert parsed.window_start < parsed.window_end
        assert period_text(parsed, now=datetime.now(UTC))
    for moment in (datetime.min, datetime.max):
        now = moment.replace(tzinfo=UTC)
        assert zoned_text(now, zone, "seconds")
        assert parse_temporal_query(
            "kiln yesterday", reference_time=now, time_zone=zone
        )


@pytest.mark.parametrize(
    ("name", "day", "hours"),
    [("America/Santiago", "2025-09-07", 23), ("America/Havana", "2025-11-02", 25)],
)
def test_a_day_whose_midnight_is_missing_or_comes_twice(
    name: str, day: str, hours: int
) -> None:
    """There the clock changes at midnight."""
    try:
        zone = zoneinfo.ZoneInfo(name)
    except zoneinfo.ZoneInfoNotFoundError:
        pytest.skip("this computer has no time zone database")
    parsed = parse_temporal_query(f"what is on {day}", time_zone=zone)

    assert parsed.window_start is not None and parsed.window_end is not None
    assert parsed.window_end - parsed.window_start == timedelta(hours=hours)
    assert period_text(parsed, now=datetime.now(UTC)) == f"{day}..{day}"
    named = names_of_period(parsed)
    assert named is not None and named(f"The fair is on {day}.")


def test_without_a_zone_nothing_has_changed() -> None:
    now = datetime(2026, 12, 30, 23, 30, tzinfo=UTC)
    for query in ("yesterday", "this week", "in May 2026", "since 2026-12-01", "port"):
        assert parse_temporal_query(query, reference_time=now) == parse_temporal_query(
            query, reference_time=now, time_zone=UTC
        )


def test_the_runtime_counts_days_in_its_zone(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    east = timezone(timedelta(hours=14))
    now = datetime.now(UTC)
    # An hour into "today" as it is in the far east.
    started = now.astimezone(east).replace(hour=1, minute=0, second=0, microsecond=0)
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember("Moved the kiln.", observed_at=started.isoformat())
        memory.remember(
            "Sold the kiln.", observed_at=(started - timedelta(hours=2)).isoformat()
        )
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE, time_zone=east) as runtime:
        found = runtime.recall_with_plan(SCOPE, "what about the kiln today")
    assert [hit.memory.content for hit in found.results] == ["Moved the kiln."]
    (period,) = found.periods
    assert period is not None and period.time_zone is east


def test_a_zone_has_to_be_one(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "memory.db", scope=SCOPE) as memory:
        for wrong in ("UTC", 1):
            with pytest.raises(TypeError, match="time_zone"):
                HybridMemoryRuntime(memory._client, scope=SCOPE, time_zone=wrong)  # type: ignore[arg-type]


# --- Which zone it is --------------------------------------------------------


def test_the_option_comes_before_the_variable_and_then_the_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(TIMEZONE_ENV, "UTC")
    assert resolve_timezone(None) is UTC
    assert resolve_timezone("local") is SYSTEM_ZONE
    monkeypatch.setenv(TIMEZONE_ENV, "No/Where")
    assert resolve_timezone("utc") is UTC
    for unset in ("", None):
        if unset is None:
            monkeypatch.delenv(TIMEZONE_ENV)
        else:
            monkeypatch.setenv(TIMEZONE_ENV, unset)
        assert resolve_timezone(None) is SYSTEM_ZONE


def test_a_name_from_the_database(stockholm: tzinfo) -> None:
    assert resolve_timezone("Europe/Stockholm") is stockholm
    assert zone_label(stockholm) == "Europe/Stockholm"


@pytest.mark.parametrize("name", ["Europe/Stokholm", "", "../UTC", "C:\\x", "Europe"])
def test_an_unknown_name_is_an_error_that_says_where_it_stands(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setattr(zoneinfo, "available_timezones", lambda: {"Europe/Stockholm"})
    with pytest.raises(ValueError, match="--timezone names an unknown time zone"):
        resolve_timezone(name)
    if name:
        monkeypatch.setenv(TIMEZONE_ENV, name)
        with pytest.raises(ValueError, match=f"{TIMEZONE_ENV} names an unknown"):
            resolve_timezone(None)


def test_without_a_database_the_error_says_what_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(name: str) -> tzinfo:
        raise zoneinfo.ZoneInfoNotFoundError(name)

    monkeypatch.setattr(zoneinfo, "ZoneInfo", missing)
    monkeypatch.setattr(zoneinfo, "available_timezones", set)

    with pytest.raises(ValueError, match="only 'local' and 'UTC' work"):
        resolve_timezone("Europe/Stockholm")
    assert resolve_timezone("UTC") is UTC
    assert resolve_timezone("local") is SYSTEM_ZONE


def test_the_system_zone_follows_the_clock_of_the_computer_all_year() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    for half_hour in range(0, 366 * 48):
        moment = start + timedelta(minutes=30 * half_hour)
        there = moment.astimezone(SYSTEM_ZONE)
        assert there.utcoffset() == moment.astimezone().utcoffset()
        assert there.astimezone(UTC) == moment


@pytest.mark.parametrize("year", [1, 1969, 9999])
def test_the_system_zone_has_an_answer_for_every_year(year: int) -> None:
    moment = datetime(year, 6, 15, 12, tzinfo=UTC)

    there = moment.astimezone(SYSTEM_ZONE)
    assert abs(there.replace(tzinfo=UTC) - moment) <= timedelta(hours=14)
    assert there.dst() is None and there.tzname() == "local"


def test_the_label_of_the_system_zone_has_its_offset() -> None:
    offset = datetime.now().astimezone().utcoffset()
    assert offset is not None
    label = zone_label(SYSTEM_ZONE)

    assert label.startswith("local") and str(SYSTEM_ZONE) == "local"
    sign, hours, minutes = label[5], int(label[6:8]), int(label[9:11])
    shown = timedelta(hours=hours, minutes=minutes)
    assert (shown if sign == "+" else -shown) == offset


def test_a_shown_time_has_an_offset_only_where_the_label_does_not_give_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moment = datetime.now(UTC).replace(microsecond=0)
    fixed = timezone(timedelta(hours=5), "Somewhere")

    assert zoned_text(moment, UTC, "minutes").endswith("Z")
    assert zoned_text(moment, fixed, "minutes") == (
        (moment + timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M")
    )
    assert len(zoned_text(moment, SYSTEM_ZONE, "minutes")) == len("2026-01-01T00:00")

    other = _timezone._SystemZone()
    monkeypatch.setattr(_timezone, "SYSTEM_ZONE", other)
    monkeypatch.setattr(
        _timezone._SystemZone,
        "utcoffset",
        lambda self, when: timedelta(hours=2 if when and when.month < 12 else 1),
    )
    monkeypatch.setattr(
        _timezone._SystemZone,
        "fromutc",
        lambda self, when: when + timedelta(hours=2 if when.month < 12 else 1),
    )
    now = datetime.now(other)
    summer = now.month < 12
    june, december = (datetime(2026, month, 5, 12, tzinfo=UTC) for month in (6, 12))
    assert zoned_text(june, other, "minutes").endswith("+02:00") is not summer
    assert zoned_text(december, other, "minutes").endswith("+01:00") is summer


def test_an_hour_that_comes_twice_is_shown_with_its_offset(stockholm: tzinfo) -> None:
    """Two notes an hour apart would read as noted in the same minute."""
    first = datetime(2026, 10, 25, 0, 30, tzinfo=UTC)
    shown = [
        zoned_text(first + timedelta(hours=hours), stockholm, "minutes")
        for hours in range(3)
    ]
    assert shown == [
        "2026-10-25T02:30+02:00",
        "2026-10-25T02:30+01:00",
        "2026-10-25T03:30",
    ]


# --- Memories that name the date ---------------------------------------------

DAY = "2026-12-08"


@pytest.mark.parametrize(
    "text",
    [
        "The meeting is on 2026-12-08.",
        "Mötet är 2026/12/8 kl 10",
        "2026.12.08: release",
        "The release is on 8 December 2026.",
        "Released on the 8th of December, 2026",
        "December 8, 2026 is the day",
        "Dec. 8th 2026",
        "Mötet är den 8 december 2026.",
        "den 8:e dec 2026",
        "DEN 08 DECEMBER 2026",
    ],
)
def test_the_day_is_recognised_however_it_is_written(text: str) -> None:
    named = names_of_period(parse_temporal_query(f"what is on {DAY}"))

    assert named is not None and named(text)


@pytest.mark.parametrize(
    "text",
    [
        "The meeting is on 18 December 2026.",
        "The meeting is on 2026-12-18.",
        "The meeting is on 2026-12-081.",
        "The meeting is on 12026-12-08.",
        "The meeting is on 8 December.",
        "The meeting is on 8 December 2025.",
        "The meeting is on 8 November 2026.",
        "8 meetings in December 2026",
        "2026-12/08",
        "",
    ],
)
def test_another_day_is_not_taken_for_it(text: str) -> None:
    named = names_of_period(parse_temporal_query(f"what is on {DAY}"))

    assert named is not None and not named(text)


def test_a_month_is_named_by_itself_and_by_its_days() -> None:
    named = names_of_period(parse_temporal_query("the plan in May 2026"))

    assert named is not None
    for text in ("May 2026", "maj 2026", "2026-05", "2026-05-17", "17 maj 2026"):
        assert named(f"Planned for {text}.")
    for text in ("June 2026", "May 2025", "2026-15", "Mayor 2026", "may 20261"):
        assert not named(f"Planned for {text}.")


@pytest.mark.parametrize(
    "query",
    [
        "port",
        "since 2026-12-08",
        "before 2026-12-08",
        "between 2026-12-08 and 2026-12-10",
    ],
)
def test_other_periods_have_no_name(query: str) -> None:
    assert names_of_period(parse_temporal_query(query)) is None


def test_the_day_named_is_the_one_of_the_zone(stockholm: tzinfo) -> None:
    for zone in (UTC, stockholm, timezone(timedelta(hours=-11))):
        parsed = parse_temporal_query(f"on {DAY}", time_zone=zone)
        named = names_of_period(parsed)
        assert named is not None and named("due 2026-12-08")
        assert not named("due 2026-12-07") and not named("due 2026-12-09")


def _record(
    content: str,
    observed: str,
    *,
    kind: MemoryKind = MemoryKind.OBSERVATION,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    valid_from: str | None = None,
    valid_to: str | None = None,
) -> MemoryRecord:
    def moment(text: str | None) -> datetime | None:
        return datetime.fromisoformat(f"{text}T00:00:00+00:00") if text else None

    when = moment(observed)
    assert when is not None
    return MemoryRecord(
        id="m1",
        scope=SCOPE,
        content=content,
        kind=kind,
        status=status,
        observed_at=when,
        created_at=when,
        updated_at=when,
        valid_from=moment(valid_from),
        valid_to=moment(valid_to),
    )


NOTED = "The fair is on 2026-12-08."


@pytest.mark.parametrize(
    ("record", "kept"),
    [
        (_record(NOTED, "2026-11-01"), True),
        (_record(NOTED, "2026-12-20"), True),
        (_record(NOTED, "2026-11-01", kind=MemoryKind.FACT), True),
        (_record("The fair was fun.", "2026-12-08"), True),
        (_record("The fair is soon.", "2026-11-01"), False),
        (_record(NOTED, "2026-11-01", status=MemoryStatus.SUPERSEDED), False),
        (_record(NOTED, "2026-11-01", valid_to="2026-12-01"), False),
        (_record(NOTED, "2026-11-01", valid_from="2026-12-09"), False),
        (_record(NOTED, "2026-11-01", valid_from="2026-12-01"), True),
        (_record(NOTED, "2026-11-01", status=MemoryStatus.QUARANTINED), False),
    ],
)
def test_a_memory_that_names_the_day_is_kept_whenever_it_was_saved(
    record: MemoryRecord, kept: bool
) -> None:
    period = parse_temporal_query(f"what happens on {DAY}")

    assert record_matches_temporal_plan(record, period) is kept
    assert filter_records_by_temporal_plan([record], period) == (
        (record,) if kept else ()
    )


@pytest.mark.parametrize("budget", [5_000, 2])
def test_a_search_finds_what_was_noted_before_the_day(
    tmp_path: Path, budget: int
) -> None:
    db = tmp_path / "memory.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        wanted = memory.remember(
            "The conference in Lund is on 18 november 2026.",
            observed_at="2026-09-01T00:00:00Z",
        )
        for number in range(3):
            memory.remember(f"Packed bag {number}.", observed_at="2026-11-18T10:00:00Z")
    with SyncHybridMemoryRuntime.open(
        db, scope=SCOPE, candidate_budget=budget
    ) as runtime:
        found = runtime.recall_with_plan(SCOPE, "which conference is on 2026-11-18?")
    assert found.results[0].memory.id == wanted.id
    assert found.time_window_dropped is False


NOW = datetime(2026, 12, 20, 12, tzinfo=UTC)
NAMING = "The vendor conference is on 2026-11-18."
FREEZE = "Release freeze starts 18 November 2026."
NOTED = "The invoice run stopped."


@pytest.fixture
def dated(tmp_path: Path) -> Path:
    """Two memories that name a day, one that was noted on it, and one that was not."""
    db = tmp_path / "memory.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        for content, kind, noted in (
            (NAMING, MemoryKind.FACT, datetime(2026, 9, 1, tzinfo=UTC)),
            (FREEZE, MemoryKind.DECISION, datetime(2026, 9, 2, tzinfo=UTC)),
            (NOTED, MemoryKind.OBSERVATION, datetime(2026, 11, 18, 9, tzinfo=UTC)),
            ("Parcels go by rail.", MemoryKind.FACT, datetime(2026, 9, 3, tzinfo=UTC)),
        ):
            memory.remember(content, kind=kind, observed_at=noted.isoformat())
    return db


def _ask(
    db: Path,
    query: str,
    *more: str,
    candidate_budget: int = 5000,
    **options: Any,
) -> tuple[list[str], PlannedRetrievalResponse]:
    with SyncHybridMemoryRuntime.open(
        db, scope=SCOPE, candidate_budget=candidate_budget
    ) as runtime:
        response = runtime.recall_multi_query(
            SCOPE,
            query,
            queries=more,
            reference_time=NOW,
            drop_empty_time_window=True,
            **options,
        )
        observed = runtime.last_retrieval_observability
    assert observed.abstained is response.abstained is (not response.results)
    return [hit.memory.content for hit in response.results], response


@pytest.mark.parametrize(
    ("query", "weak"),
    [
        ("what do we do on 2026-11-18?", False),
        ("what happens on 2026-11-18?", True),
        ("will Olga sing in November 2026?", True),
        ("Vad händer i november 2026?", True),
    ],
)
def test_what_names_the_day_is_found_without_another_word_in_common(
    dated: Path, query: str, weak: bool
) -> None:
    found, response = _ask(dated, query)

    assert found == [FREEZE, NAMING]
    assert response.periods and not response.time_window_dropped
    assert response.weak_match is weak


def test_a_day_that_no_memory_names_is_still_answered_with_nothing(
    dated: Path,
) -> None:
    for query in ("did Olga sing on 2026-11-17?", "what happened in October 2026?"):
        found, response = _ask(dated, query)
        assert found == [] and response.abstained


def test_what_names_the_day_keeps_every_other_limit(dated: Path) -> None:
    day = "what happens on 2026-11-18?"
    _, response = _ask(dated, day)
    hidden = {response.results[0].memory.id}

    assert _ask(dated, day, limit=1)[0] == [FREEZE]
    assert _ask(dated, day, kind=MemoryKind.FACT)[0] == [NAMING]
    assert _ask(dated, day, hidden_memory_ids=hidden)[0] == [NAMING]
    assert _ask(dated, day, abstention=AbstentionConfig(True))[0] == []
    with SyncAgentMemory.open(dated, scope=SCOPE) as memory:
        memory.forget(response.results[1].memory.id)
    assert _ask(dated, day)[0] == [FREEZE]


def test_the_day_is_found_among_more_memories_than_are_read(dated: Path) -> None:
    with SyncAgentMemory.open(dated, scope=SCOPE) as memory:
        for number in range(30):
            memory.remember(f"Lamp {number} glows.", observed_at=NOW.isoformat())

    assert NAMING in _ask(dated, "what happens on 2026-11-18?", candidate_budget=10)[0]


def test_a_reworded_question_finds_what_names_the_day_too(dated: Path) -> None:
    found, response = _ask(dated, "what happens on 2026-11-18?", "events on 2026-11-18")
    assert found == [FREEZE, NAMING] and response.weak_match

    # One wording that finds something is enough: nothing is added to it.
    found, _ = _ask(dated, "what happens on 2026-11-18?", "parcels by rail")
    assert found == ["Parcels go by rail."]


# --- How a period is written -------------------------------------------------


@pytest.mark.parametrize(
    ("query", "text"),
    [
        ("yesterday", "2026-12-29..2026-12-29"),
        ("today", "2026-12-30..2026-12-30"),
        ("in November 2026", "2026-11-01..2026-11-30"),
        ("last 2 days", "2026-12-28..2026-12-30"),
        ("since 2026-12-01", "2026-12-01.."),
        ("before 2026-12-01", "..2026-11-30"),
        ("since 2026-12-01T10:00:00Z", "2026-12-01T10:00:00Z.."),
        ("since 2026-12-01T10:00:00+02:00", "2026-12-01T08:00:00Z.."),
    ],
)
def test_a_period_is_written_with_its_last_day(query: str, text: str) -> None:
    now = datetime(2026, 12, 30, 9, 15, tzinfo=UTC)
    parsed = parse_temporal_query(query, reference_time=now)

    assert period_text(parsed, now=now + timedelta(seconds=2)) == text


def test_a_period_is_written_in_its_zone(stockholm: tzinfo) -> None:
    now = datetime(2026, 12, 30, 23, 30, tzinfo=UTC)

    def text(query: str) -> str:
        parsed = parse_temporal_query(query, reference_time=now, time_zone=stockholm)
        return period_text(parsed, now=now)

    assert text("today") == "2026-12-31..2026-12-31"
    assert text("on 2026-10-25") == "2026-10-25..2026-10-25"
    assert text("since 2026-07-01T10:00:00Z") == "2026-07-01T12:00:00+02:00.."

"""The time zone and the period, from the option to what the model reads."""

from __future__ import annotations

import asyncio
import io
import json
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

import pytest

from mnemocore._timezone import SYSTEM_ZONE, TIMEZONE_ENV
from mnemocore.agent_memory import MemoryKind, MemoryScope, SyncAgentMemory
from mnemocore.cli import v3_cli
from mnemocore.cli.recall_hook import MIN_OUTPUT_CHARS
from mnemocore.mcp import v3_stdio
from mnemocore.mcp.v3_stdio import V3StdioMCPServer

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
UTC = timezone.utc
EAST = timezone(timedelta(hours=14), "Far/East")
#: One o'clock at night on the 5th in the far east, and still the 4th in UTC.
NIGHT = datetime(2026, 5, 4, 11, 0, tzinfo=UTC)
FACT = "The kiln fires stoneware at a firing temperature of 1010 C."
OTHER = "The kiln needs a new firing thermocouple, type K."


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "memory.db"
    with SyncAgentMemory.open(path, scope=SCOPE) as memory:
        memory.remember(FACT, observed_at=NIGHT.isoformat())
    return path


def _add(db: Path, content: str, observed: datetime) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember(content, observed_at=observed.isoformat())


def _search(
    db: Path, zone: tzinfo | None, query: str, **arguments: Any
) -> tuple[dict[str, Any], str]:
    async def run() -> tuple[dict[str, Any], str]:
        server = await V3StdioMCPServer.open(db, scope=SCOPE, time_zone=zone)
        try:
            payload = await server.call_tool(
                "memory_search", {"query": query, **arguments}
            )
            return payload, await server.render_compact_search(payload)
        finally:
            await server.close()

    return asyncio.run(run())


def _command(db: Path, *words: str, stdin: bytes = b"") -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = v3_cli.main(
        ["--db", str(db), *words], stdout=out, stderr=err, stdin=io.BytesIO(stdin)
    )
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def east(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let ``--timezone`` know a zone that needs no time zone database."""
    monkeypatch.setattr(v3_cli, "resolve_timezone", {"Far/East": EAST}.__getitem__)


PROMPT = json.dumps(
    {
        "hook_event_name": "UserPromptSubmit",
        "prompt": "What is the firing temperature of the kiln?",
    }
).encode()


# --- The dates that are shown ------------------------------------------------


def test_dates_are_shown_in_the_zone_which_is_named_once(db: Path) -> None:
    payload, text = _search(db, EAST, "kiln firing temperature")

    assert " 2026-05-05\n" in text
    assert text.count("timezone=Far/East") == 1
    assert "timezone=Far/East" in text.splitlines()[1]
    # A program that reads the payload gets the full time, in UTC as before.
    assert payload["results"][0]["observed_at"].startswith("2026-05-04T11:00:00")


@pytest.mark.parametrize("zone", [None, UTC])
def test_in_utc_nothing_is_added(db: Path, zone: tzinfo | None) -> None:
    _, text = _search(db, zone, "kiln firing temperature")

    assert " 2026-05-04\n" in text
    assert "timezone" not in text


def test_times_on_the_same_day_have_no_offset_on_every_line(db: Path) -> None:
    _add(db, OTHER, NIGHT + timedelta(minutes=5))

    _, text = _search(db, EAST, "kiln firing")
    assert " 2026-05-05T01:00\n" in text and " 2026-05-05T01:05\n" in text
    assert text.count("timezone=") == 1 and "+14:00" not in text

    _, text = _search(db, None, "kiln firing")
    assert " 2026-05-04T11:00Z\n" in text


def test_an_empty_answer_names_no_zone(db: Path) -> None:
    _, text = _search(db, EAST, "submarine")

    assert "timezone" not in text


@pytest.mark.parametrize("zone", ["--timezone=Far/East", None])
def test_the_hook_shows_dates_in_the_zone(
    db: Path, east: None, monkeypatch: pytest.MonkeyPatch, zone: str | None
) -> None:
    if zone is None:
        monkeypatch.setattr(v3_cli, "resolve_timezone", lambda option: UTC)
    code, output, errors = _command(
        db, "recall-hook", *([zone] if zone else []), stdin=PROMPT
    )

    assert (code, errors) == (0, "")
    if zone:
        assert " 2026-05-05\n" in output
        assert output.count("timezone=") == 1
        assert output.splitlines()[0].endswith(" timezone=Far/East")
    else:
        assert " 2026-05-04\n" in output and "timezone" not in output


def test_the_hook_names_the_zone_for_several_questions_too(
    db: Path, east: None
) -> None:
    _add(db, "The gallery in Malmo opens at nine.", NIGHT)
    prompt = (
        "1. What is the firing temperature of the kiln?\n"
        "2. When does the gallery in Malmo open?"
    )
    event = json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": prompt})

    _, output, _ = _command(
        db, "recall-hook", "--timezone", "Far/East", stdin=event.encode()
    )

    assert FACT in output and "opens at nine" in output
    assert output.splitlines()[0].endswith(" timezone=Far/East")


def test_the_name_of_the_zone_counts_towards_the_size_of_the_hook(
    db: Path, east: None
) -> None:
    for number in range(8):
        _add(db, f"{FACT} Run {number}: {'glaze ' * 40}", NIGHT)

    _, output, _ = _command(
        db,
        "recall-hook",
        "--timezone=Far/East",
        f"--max-chars={MIN_OUTPUT_CHARS}",
        stdin=PROMPT,
    )

    assert "timezone=Far/East" in output
    assert len(output) <= MIN_OUTPUT_CHARS


@pytest.mark.parametrize(
    ("bound", "hours"),
    [
        ({"valid_to": "9999-12-31T23:59:59Z"}, 1),
        ({"valid_from": "0001-01-01T00:00:00Z"}, -8),
    ],
)
def test_a_time_that_does_not_exist_in_the_zone_is_shown_in_utc(
    db: Path, monkeypatch: pytest.MonkeyPatch, bound: dict[str, str], hours: int
) -> None:
    """ "For ever" is often written as the last second of the year 9999."""
    zone = timezone(timedelta(hours=hours), "Some/Where")
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember("The kiln has a firing permit.", kind=MemoryKind.FACT, **bound)

    _, text = _search(db, zone, "kiln firing permit")
    assert " valid_to=9999-12-31T23:59:59Z" in text or " valid_from=0001-01-01" in text

    monkeypatch.setattr(v3_cli, "resolve_timezone", lambda option: zone)
    code, output, errors = _command(db, "recall-hook", stdin=PROMPT)
    assert (code, errors) == (0, "") and "firing permit" in output


# --- One clock in every answer ------------------------------------------------


def _answers(db: Path, zone: tzinfo, *calls: tuple[str, dict[str, Any]]) -> list[str]:
    """Return what a model reads after each call of a session that may write."""

    async def run() -> list[str]:
        server = await V3StdioMCPServer.open(
            db, scope=SCOPE, time_zone=zone, allow_write=True, tools="all"
        )
        try:
            return [
                await server.render_compact(
                    name, await server.call_tool(name, arguments)
                )
                for name, arguments in calls
            ]
        finally:
            await server.close()

    return asyncio.run(run())


def test_every_answer_gives_a_memory_the_same_day(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        old = memory.remember(
            "The api port of Zephyr is 8080.",
            kind=MemoryKind.FACT,
            observed_at=NIGHT.isoformat(),
            valid_from=NIGHT.isoformat(),
        )
    answers = _answers(
        db,
        EAST,
        ("memory_search", {"query": "Zephyr port"}),
        ("memory_get", {"memory_id": old.id}),
        ("memory_get", {"memory_id": old.id, "query": "port"}),
        ("memory_history", {"memory_id": old.id}),
        (
            "memory_remember",
            {"content": "The api port of Zephyr is 9443.", "kind": "fact"},
        ),
    )
    assert "possible_earlier" in answers[-1]
    for text in answers:
        assert "2026-05-05" in text and "2026-05-04" not in text
    for text in answers[:-1]:
        assert text.count("timezone=Far/East") == 1


def test_a_history_in_utc_reads_as_before(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        (stored,) = memory.list()
    (history, got) = _answers(
        db,
        UTC,
        ("memory_history", {"memory_id": stored.id}),
        ("memory_get", {"memory_id": stored.id}),
    )
    assert f" {NIGHT.date()} " in history and "timezone" not in history
    assert " 2026-05-04T11:00:00Z " in got and "timezone" not in got


def test_a_block_was_changed_at_a_time_on_the_same_clock(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.upsert_block("owner", "Anna")
        memory.upsert_block("stack", "Python")
    changed = datetime.now(EAST)
    text, listed = _answers(
        db,
        EAST,
        ("memory_block_append", {"label": "stack", "text": "SQLite"}),
        ("memory_blocks_list", {}),
    )
    assert text.splitlines()[1] == "timezone=Far/East"
    assert listed.splitlines()[1] == "count=2 timezone=Far/East"
    assert listed.count("timezone=") == 1
    shown = text.partition("updated_at=")[2].split()[0]
    assert abs(datetime.fromisoformat(shown) - changed.replace(tzinfo=None)) < (
        timedelta(minutes=10)
    )


@pytest.mark.parametrize("zone", [EAST, SYSTEM_ZONE])
@pytest.mark.parametrize("day", ["2026-05-05", "2026-01-31", "1950-03-01"])
def test_a_date_that_is_sent_starts_on_the_clock_that_is_shown(
    db: Path, zone: tzinfo, day: str
) -> None:
    _, text = _answers(
        db,
        zone,
        ("memory_remember", {"content": "The glaze is blue.", "valid_from": day}),
        ("memory_search", {"query": "blue glaze"}),
    )
    assert f" valid_from={day}\n" in text

    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        (start,) = [r.valid_from for r in memory.list() if r.valid_from is not None]
    assert start == datetime.fromisoformat(day).replace(tzinfo=zone)


def test_the_session_brief_names_its_clock(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember(
            "Fire at night.", kind=MemoryKind.DECISION, observed_at=NIGHT.isoformat()
        )
    code, text, _ = _command(db, "session-brief")

    assert code == 0 and "[decision 2026-05-04 " in text
    assert "dates in UTC" in text.splitlines()[0]


# --- The period that was applied ---------------------------------------------


def test_an_applied_period_is_named_with_and_without_results(db: Path) -> None:
    payload, text = _search(db, EAST, "the kiln on 2026-05-05")
    assert [hit["content"] for hit in payload["results"]] == [FACT]
    assert payload["time_window"] == "2026-05-05..2026-05-05"
    assert payload["timezone"] == "Far/East"
    summary = text.splitlines()[1]
    assert "time_window=2026-05-05..2026-05-05" in summary
    assert text.count("timezone=Far/East") == 1

    # "what happened" names nothing that other dates could be searched for.
    payload, text = _search(db, EAST, "what happened on 2026-05-04")
    assert payload["results"] == []
    assert "time_window=2026-05-04..2026-05-04" in text
    assert "timezone=Far/East" in text


def test_in_utc_the_period_stands_alone(db: Path) -> None:
    payload, text = _search(db, None, "the kiln on 2026-05-04")

    assert payload["time_window"] == "2026-05-04..2026-05-04"
    assert "timezone" not in payload and "timezone" not in text


def test_a_question_without_a_period_names_none(db: Path) -> None:
    payload, _ = _search(db, EAST, "kiln")

    assert "time_window" not in payload and "timezone" not in payload


def test_a_dropped_period_is_not_called_applied(db: Path) -> None:
    payload, text = _search(db, EAST, "the kiln firing temperature in May 2024")

    assert [hit["content"] for hit in payload["results"]] == [FACT]
    assert "all dates" in payload["time_window"]
    assert "2024" not in text


def test_each_period_of_several_wordings_is_named(db: Path) -> None:
    _add(db, OTHER, NIGHT - timedelta(days=30))
    payload, _ = _search(
        db,
        None,
        "the kiln on 2026-05-04",
        queries=["the kiln in April 2026", "firing the kiln"],
    )

    assert len(payload["results"]) == 2
    assert payload["time_window"] == ("2026-05-04..2026-05-04,2026-04-01..2026-04-30")


def test_the_full_format_is_as_before(db: Path) -> None:
    payload, _ = _search(db, EAST, "the kiln on 2026-05-05", response_format="full")

    assert "time_window" not in payload and "timezone" not in payload
    assert payload["results"][0]["observed_at"].startswith("2026-05-04T11:00:00")


# --- The option --------------------------------------------------------------


@pytest.mark.parametrize(
    ("words", "found"), [((), False), (("--timezone", "Far/East"), True)]
)
def test_recall_counts_days_in_the_zone(
    db: Path,
    east: None,
    monkeypatch: pytest.MonkeyPatch,
    words: tuple[str, ...],
    found: bool,
) -> None:
    if not words:
        monkeypatch.setattr(v3_cli, "resolve_timezone", lambda option: UTC)
    question = "the kiln on 2026-05-05"
    code, output, _ = _command(db, "recall", question, "--json", *words)

    assert code == 0
    assert ("time_window_dropped" not in json.loads(output)) is found


def test_the_compiled_context_counts_days_in_the_zone(
    db: Path, east: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    question = (
        "--query=the kiln on 2026-05-05",
        "--observation-token-budget=1",
        "--json",
    )
    code, output, _ = _command(
        db, "compile-context", *question, "--timezone", "Far/East"
    )

    assert code == 0
    assert FACT in json.loads(output)["dynamic_tail"]

    monkeypatch.setattr(v3_cli, "resolve_timezone", lambda option: UTC)
    _, output, _ = _command(db, "compile-context", *question)
    assert FACT not in json.loads(output)["dynamic_tail"]


@pytest.mark.parametrize(
    "words", [("recall", "kiln"), ("recall-hook",), ("compile-context",)]
)
@pytest.mark.parametrize("by", ["--timezone", TIMEZONE_ENV])
def test_an_unknown_zone_stops_the_command(
    db: Path, monkeypatch: pytest.MonkeyPatch, words: tuple[str, ...], by: str
) -> None:
    option = ("--timezone", "No/Where") if by == "--timezone" else ()
    if not option:
        monkeypatch.setenv(TIMEZONE_ENV, "No/Where")
    code, output, errors = _command(db, *words, *option, stdin=PROMPT)

    assert code == 1  # Not 2: a client takes that from a hook as "reject the prompt".
    assert output == ""
    assert f"{by} names" in errors and "'No/Where'" in errors


def _serve(db: Path, *options: str) -> tuple[int, str]:
    messages = (
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "memory_search", "arguments": {"query": "kiln"}},
        },
    )
    stdin = io.BytesIO("".join(f"{json.dumps(m)}\n" for m in messages).encode())
    stdout = io.BytesIO()
    code = v3_stdio.main(["--db", str(db), *options], stdin=stdin, stdout=stdout)
    return code, stdout.getvalue().decode()


def test_the_server_takes_the_option_and_the_variable(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, answer = _serve(db)  # The tests set the variable to UTC.
    assert code == 0 and FACT in answer and "timezone=" not in answer

    code, answer = _serve(db, "--timezone", "local")
    assert code == 0 and "timezone=local" in answer

    monkeypatch.delenv(TIMEZONE_ENV)
    code, answer = _serve(db)
    assert code == 0 and "timezone=local" in answer
    day = NIGHT.astimezone(SYSTEM_ZONE).date()
    assert f" {day}\\n" in answer


def test_an_unknown_zone_stops_the_server_before_it_opens_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "none.db"
    code, answer = _serve(db, "--allow-write", "--timezone", "No/Where")

    assert (code, answer) == (2, "")
    assert "--timezone names" in capsys.readouterr().err
    assert not db.exists()

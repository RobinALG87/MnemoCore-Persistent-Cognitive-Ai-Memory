"""What one small search answer shows: the newest value, whole lines, short headers."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import MemoryScope, SyncAgentMemory
from mnemocore.cli.recall_hook import recall_for_prompt
from mnemocore.hybrid.snippets import (
    excerpt,
    focus_passages,
    share_passages,
    shared_words,
)
from mnemocore.mcp import v3_stdio
from mnemocore.mcp.v3_stdio import (
    V3StdioMCPServer,
    _adaptive_time_map,
    _shorten_hits,
    render_get_text,
    render_search_text,
)

START = datetime(2026, 5, 4, 8, 0, tzinfo=timezone.utc)
CHAT = "We talked about the weather and had lunch in the garden today.\n"
ASKED = ["pressure limit of the pump"]


def _log(value: int, times: int, day: int = 0) -> str:
    """No two lines about the pump are the same: those that are, are shown last."""
    return "".join(
        f"Round {day}-{n}: the pressure limit of the pump is {value} bar.\n{CHAT}"
        for n in range(times)
    )


def _share(texts: list[str], total: int = 1_200, **options: Any) -> list[str]:
    return share_passages(texts, ASKED, total, guarantee_top=5, **options)


def test_the_newest_answer_is_shown_when_old_ones_fill_the_budget() -> None:
    new = CHAT * 20 + "The pressure limit of the pump is now 45 bar.\n" + CHAT * 20
    texts = [*(_log(30, 12, day) for day in range(5)), new]
    assert "45 bar" not in " ".join(_share(texts))
    assert "45 bar" in _share(texts, times=range(6))[5]
    # The order of the results is not the order in time.
    assert "45 bar" not in " ".join(_share(texts, times=range(6, 0, -1)))


def test_updates_that_name_only_the_old_value_are_followed() -> None:
    new = CHAT * 9 + "pump: 30 -> 45\n" + CHAT * 9 + "pump: 45 -> 52\n" + CHAT * 9
    texts = [*(_log(30, 12, day) for day in range(5)), new]
    assert "45 -> 52" not in " ".join(_share(texts))
    assert "45 -> 52" in _share(texts, times=range(6))[5]


def test_a_value_that_was_set_back_is_shown_although_it_was_shown_before() -> None:
    line = (
        "The pressure limit of the pump is {} bar, as it also says on the sheet of "
        "paper next to the door.\n"
    )
    checks = [
        "".join(f"Round {n}-{m}: the pump has pressure.\n" for m in range(40))
        for n in range(6)
    ]
    values = (30, 30, 30, 30, 30, 45)
    texts = [c + line.format(value) + CHAT * 4 for c, value in zip(checks, values)]
    texts.append(CHAT * 9 + line.format(30) + CHAT * 9)
    assert "is 30 bar" in _share(texts, times=range(7))[6]


@pytest.mark.parametrize("total", [1_200, 3_600])
def test_short_lines_that_repeat_leave_room_for_others(total: int) -> None:
    old = "The pressure limit of the pump is 30 bar.\n" + CHAT
    new = "The pressure limit of the pump is 45 bar.\n"
    texts = [*(old * 30 for _ in range(5)), CHAT * 9 + new + CHAT * 9]
    assert "45 bar" in _share(texts, total)[5]


def test_the_newest_answer_is_not_lost_to_a_remark_below_it() -> None:
    new = "The pressure limit of the pump is 45 bar.\n"
    remark = "Nobody asked about the pressure limit of it after that.\n"
    texts = [*(_log(30, 40, day) for day in range(6)), CHAT * 9 + new + remark + CHAT]
    assert "45 bar" in _share(texts, times=range(7))[6]


def test_a_newer_text_about_something_else_does_not_take_the_place() -> None:
    other = CHAT * 9 + "The pump room was painted green.\n" + CHAT * 9
    shown = _share([*(_log(30, 12, day) for day in range(5)), other], times=range(6))
    assert "painted" not in " ".join(shown)


def test_texts_of_the_same_moment_are_not_newer_than_each_other() -> None:
    texts = [_log(30, 12), *(_log(31, 12, day) for day in range(5))]
    assert _share(texts, times=[1.0] * 6) == _share(texts)


def test_a_question_without_a_match_has_no_newest_answer() -> None:
    texts = [CHAT * 40, CHAT * 50]
    assert _share(texts, times=[1.0, 2.0]) == _share(texts)


@pytest.mark.parametrize("total", [1_000, 1_200, 3_600])
def test_the_newest_answer_stays_inside_the_budget(total: int) -> None:
    texts = [_log(30 + n, 40) for n in range(8)]
    shown = _share(texts, total, times=range(8))
    assert sum(map(len, shown)) <= total and all(shown[:5])
    for text, part in zip(texts, shown):
        assert all(piece.strip() in text for piece in part.split("\u2026"))


def test_a_line_is_a_passage_of_its_own() -> None:
    rows = [f"station {name}: readings were taken at noon" for name in "abcdefghij"]
    rows[6] = "station g: the seal was replaced with a green one"
    log = "\n".join(rows) + "\n"
    (shown,) = share_passages([log * 8], ["seal replaced"], 300)
    assert "green one" in shown and shown.count("readings") <= shown.count("green")


@pytest.mark.parametrize(
    "block",
    [
        "## Ports in use\n\n- web {}\n- mail {}\n- cache {}\n- index {}\n- queue {}\n",
        "- Lunch and coffee\n- Ports in use:\n"
        "  1. web {}\n  2. mail {}\n  3. cache {}\n  4. index {}\n  5. queue {}\n",
        "| Ports in use | checked |\n|---|---|\n| web {} | yes |\n| mail {} | no |\n"
        "| cache {} | yes |\n| index {} | no |\n| queue {} | yes |\n",
        "ports in use:\n    web: {}\n    mail: {}\n    cache: {}\n    index: {}\n"
        "    queue: {}\n",
        "Ports in use\nweb {}\nmail {}\ncache {}\nindex {}\nqueue {}\n",
    ],
)
def test_the_lines_under_a_heading_come_with_it(block: str) -> None:
    """The heading has the words that are asked, and each line below it an answer."""
    ports = [str(8_000 + 37 * n) for n in range(5)]
    wide = block.replace(" {}", " {} on the machine in the basement")
    text = f"{CHAT * 6}\n{wide.format(*ports)}\n{CHAT * 6}"
    others = [CHAT * 3 + "Somebody asked about ports again.\n" + CHAT * 6] * 6
    shown = share_passages(
        [text, *others], ["which ports are in use"], 2_000, guarantee_top=5
    )[0]
    assert [port for port in ports if port in shown] == ports


def test_a_line_that_is_folded_is_not_a_sentence_of_its_own() -> None:
    fact = (
        "The importer may be started again at any hour of the day by the crew\n"
        "but only when the run before it ended without a lock."
    )
    text = CHAT * 6 + fact + "\n\n" + CHAT * 6
    assert fact in _share([text], 500)[0] or fact in excerpt(text, ["importer"], 240)
    (shown,) = share_passages([text], ["importer started again"], 400)
    assert "only when the run before it" in shown


def test_a_log_line_that_begins_with_a_small_letter_is_still_a_line() -> None:
    log = "\n".join(
        f"worker {n}: the job for station {n * 7} ended after a while and wrote "
        + "one more file " * (n % 4)
        + "to the disk"
        for n in range(30)
    )
    (shown,) = share_passages([log], ["worker 17 job"], 500)
    lines = log.split("\n")
    assert all(
        line in lines
        for part in shown.strip("\u2026").split(" \u2026 ")
        for line in part.split("\n")
    )


def test_the_last_lines_of_a_log_are_passages_of_their_own_too() -> None:
    valve = "The valve in the east hall is set to 12 mm."
    last = ["The lamp in the north hall is set to 40 lux.", valve, "The fan is off."]
    log = CHAT * 9 + "\n".join(last)
    shown = share_passages([log, _log(30, 40)], ["east valve", *ASKED], 400)[0]
    assert shown.strip("\u2026").split("\n")[0] == valve


@pytest.mark.parametrize("size", [200, 300, 400])
def test_an_unbroken_value_is_not_cut_into_single_characters(size: int) -> None:
    key = "k9" * 700
    text = f"token {key} end"
    parts = share_passages([text], ["token"], size)[0].split("\u2026")
    assert all(part.strip() in text for part in parts)
    assert min(len(part) for part in parts if part) > 1
    spans, _ = focus_passages(text, "token", size)
    assert all(end - start > 1 for start, end in spans)


def test_a_word_inside_a_longer_one_is_found_with_every_language() -> None:
    text = f"{CHAT * 20}uploadTimeoutMs = 9000\n{CHAT * 20}"
    for language in ("default", "nordic"):
        assert "9000" in excerpt(text, ["timeout"], 200, language=language)


@pytest.mark.parametrize(
    "fact, query",
    [
        ("数据库的端口是5432，只在内网开放。", "数据库端口是多少？"),
        ("本番データベースのポートは5432です。", "データベースのポートは何番ですか？"),
        ("ฐานข้อมูลใช้พอร์ต 5432 ในเครือข่ายภายใน", "พอร์ตฐานข้อมูลคืออะไร"),
    ],
)
def test_a_sentence_without_spaces_is_found_by_its_parts(fact: str, query: str) -> None:
    filler = "今天天气很好，大家一起在花园里吃了午饭。" * 30
    text = f"{filler}{fact}{filler}"
    assert "5432" in excerpt(text, [query], 120)
    assert "5432" in share_passages([text, filler], [query], 400)[0]
    assert shared_words(fact, query) >= 2
    spans, _ = focus_passages(text, query, 400)
    assert any("5432" in text[start:end] for start, end in spans)


def test_the_hook_sees_words_of_a_script_without_spaces(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    scope = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
    with SyncAgentMemory.open(db, scope=scope) as memory:
        memory.remember("数据库的端口是5432，只在内网开放。")
        memory.remember("办公室的咖啡机坏了，下周会有人来修。")
        for day in range(20):
            memory.remember(f"Entry {day}: nothing of note was seen by the crew.")

    shown = asyncio.run(recall_for_prompt(db, scope, "数据库端口是多少？"))

    assert "5432" in shown and "咖啡机" not in shown
    assert not asyncio.run(recall_for_prompt(db, scope, "明天的会议几点开始？"))


def test_hits_without_a_time_are_shortened_as_before() -> None:
    hits = [{"id": str(n), "content": _log(n, 20), "score": 1.0} for n in range(6)]
    _shorten_hits(
        hits,
        ASKED,
        max_chars=None,
        max_total_chars=1_200,
        language="default",
        guarantee_top=5,
    )
    assert all(len(hit["content"]) < len(_log(0, 20)) for hit in hits)


def test_a_search_shows_the_newest_value_of_a_long_history(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    scope = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
    with SyncAgentMemory.open(db, scope=scope) as memory:
        for day in range(9):
            memory.remember(
                _log(30, 15, day),
                observed_at=(START + timedelta(days=day)).isoformat(),
            )
        memory.remember(
            CHAT * 20 + "The pressure limit of the pump is now 45 bar.\n" + CHAT * 20,
            observed_at=(START + timedelta(days=9)).isoformat(),
        )

    async def search() -> Any:
        server = await V3StdioMCPServer.open(db, scope=scope)
        try:
            return await server.call_tool("memory_search", {"query": ASKED[0]})
        finally:
            await server.close()

    found = asyncio.run(search())["results"]
    assert "45 bar" in " ".join(hit["content"] for hit in found)
    shown = sum(len(hit["content"]) for hit in found)
    assert shown <= v3_stdio.DEFAULT_MAX_TOTAL_CHARS


def test_each_time_is_as_short_as_keeps_it_apart() -> None:
    moments = [
        START,
        START + timedelta(seconds=7),
        START + timedelta(hours=2),
        START + timedelta(days=3, hours=1),
    ]
    entries = [{"observed_at": moment.isoformat()} for moment in moments]
    short = _adaptive_time_map(entries, "observed_at")
    assert [short[entry["observed_at"]] for entry in entries] == [
        "2026-05-04T08:00:00Z",
        "2026-05-04T08:00:07Z",
        "2026-05-04T10:00Z",
        "2026-05-07",
    ]


def test_the_same_moment_is_written_the_same_way_twice() -> None:
    entries = [
        {"observed_at": "2026-05-04T08:00:00+00:00"},
        {"observed_at": "2026-05-04T10:00:00+02:00"},
        {"observed_at": "2026-05-05T08:00:00.000001+00:00"},
        {"observed_at": "2026-05-05T08:00:00.000002+00:00"},
    ]
    short = _adaptive_time_map(entries, "observed_at")
    assert [short.get(entry["observed_at"]) for entry in entries] == [
        "2026-05-04",
        "2026-05-04",
        None,  # Nothing shorter tells these two apart.
        None,
    ]


def test_the_end_of_validity_is_never_shortened_to_another_moment() -> None:
    entries = [
        {"valid_to": "2026-05-04T08:30:00+00:00"},
        {"valid_to": "2026-06-04T00:00:00+00:00"},
    ]
    short = _adaptive_time_map(entries, "valid_to")
    assert [short[entry["valid_to"]] for entry in entries] == [
        "2026-05-04T08:30Z",
        "2026-06-04T00:00Z",
    ]


@pytest.mark.parametrize("start", ["12345678", "1e900015", "a1b2c3d4"])
def test_an_id_is_never_in_quotation_marks(start: str) -> None:
    key = f"{start}{'0' * 24}"
    hit = {"id": key, "observed_at": START.isoformat(), "content": "Limit 45 bar."}
    later = {"id": "9" * 32, "later_than": "8" * 32, "content": "Limit 50 bar."}
    text = render_search_text({"results": [hit], "later_related": [later]})
    assert f"\n[1] {start} 2026-05-04\n" in text
    assert f"\n[L1] 99999999 later_than={'8' * 32}\n" in text
    assert f"\n[memory] {key} " in render_get_text(hit)


@pytest.mark.parametrize("value", ["12345678 <b>", "1234567", "12E45678", "12345678\n"])
def test_what_is_no_id_keeps_its_quotation_marks(value: str) -> None:
    text = render_search_text({"results": [{"id": value, "content": "x"}]})
    header = text.split("\n")[1]
    assert (
        header.startswith('[1] "') or value == "12E45678" and header == f"[1] {value}"
    )


def test_other_values_that_look_like_an_id_are_still_quoted() -> None:
    hit = {"id": "a" * 32, "content": "x", "origin": "12345678"}
    assert 'origin="12345678"' in render_search_text({"results": [hit]})


def test_a_model_is_not_invited_to_raise_the_cap(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    scope = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
    SyncAgentMemory.open(db, scope=scope).close()

    async def described() -> str:
        server = await V3StdioMCPServer.open(db, scope=scope, tools="all")
        try:
            [tool] = [t for t in server.list_tools() if t["name"] == "memory_search"]
        finally:
            await server.close()
        return str(tool["inputSchema"]["properties"]["max_total_chars"]["description"])

    text = asyncio.run(described())
    assert "Leave unset" in text
    assert "12,000" not in text and "12000" not in text

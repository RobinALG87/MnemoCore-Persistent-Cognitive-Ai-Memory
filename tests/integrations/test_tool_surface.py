"""What the MCP server puts in a model's context before anything is asked."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import MemoryScope, SyncAgentMemory
from mnemocore.mcp import v3_stdio
from mnemocore.mcp.v3_stdio import V3StdioMCPServer, build_parser

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
CORE_READ = {"memory_search", "memory_get", "memory_history"}
CORE_WRITE = {
    "memory_remember",
    "memory_supersede",
    "memory_forget",
    "memory_revalidate",
}


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "surface.db"
    with SyncAgentMemory.open(path, scope=SCOPE):
        pass
    return path


def _with_server(
    db: Path, act: Callable[[V3StdioMCPServer], Awaitable[Any]], **options: Any
) -> Any:
    async def run() -> Any:
        server = await V3StdioMCPServer.open(db, scope=SCOPE, **options)
        try:
            return await act(server)
        finally:
            await server.close()

    return asyncio.run(run())


def _listed(db: Path, **options: Any) -> list[dict[str, Any]]:
    async def act(server: V3StdioMCPServer) -> list[dict[str, Any]]:
        return server.list_tools()

    listed: list[dict[str, Any]] = _with_server(db, act, **options)
    return listed


def _names(tools: list[dict[str, Any]]) -> set[str]:
    return {tool["name"] for tool in tools}


def test_a_model_sees_the_tools_it_needs_and_can_be_given_all(db: Path) -> None:
    assert _names(_listed(db)) == CORE_READ
    assert _names(_listed(db, allow_write=True)) == CORE_READ | CORE_WRITE
    assert _names(_listed(db, allow_export=True)) == CORE_READ | {"memory_export"}
    assert _names(_listed(db, tools="all")) == v3_stdio.READ_ONLY_TOOL_NAMES
    assert (
        _names(_listed(db, tools="all", allow_write=True))
        == v3_stdio.READ_ONLY_TOOL_NAMES | v3_stdio.WRITE_TOOL_NAMES
    )


def test_the_documented_defaults_are_the_ones_in_use(db: Path) -> None:
    """Changing one of these changes what every installed client receives."""
    flags = build_parser().parse_args(["--db", str(db)])
    assert (flags.tools, flags.response_format) == ("core", "compact")
    assert (flags.max_total_chars, flags.later_related) == (3_600, 2)

    line = "The kiln was fired at 1010 degrees and cooled over night. "
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        key = memory.remember(line * 400).id

    async def act(server: V3StdioMCPServer) -> tuple[Any, Any]:
        found = await server.call_tool("memory_search", {"query": "kiln degrees"})
        return found, await server.call_tool("memory_get", {"memory_id": key})

    found, got = _with_server(db, act)
    (hit,) = found["results"]
    assert "trust" not in hit and "observability" not in found
    assert 3_300 < len(hit["content"]) <= 3_600
    assert 3_900 < len(got["content"]) <= 4_000


def test_a_program_can_still_call_a_tool_that_is_not_listed(db: Path) -> None:
    async def act(server: V3StdioMCPServer) -> dict[str, Any]:
        stats = await server.call_tool("memory_stats", {})
        with pytest.raises(PermissionError, match="--allow-write"):
            await server.call_tool("memory_restore", {"memory_id": "x"})
        return stats

    assert _with_server(db, act)["read_only"] is True


def test_the_tool_set_is_a_flag_and_a_wrong_one_is_refused(db: Path) -> None:
    assert build_parser().parse_args(["--db", "m.db"]).tools == "core"
    assert build_parser().parse_args(["--db", "m.db", "--tools", "all"]).tools == "all"
    with pytest.raises(ValueError, match="tools"):
        _listed(db, tools="some")


def test_the_default_definitions_stay_short(db: Path) -> None:
    """They are sent with every single request a client makes."""
    size = len(json.dumps(_listed(db)))
    assert size < 4_000, size


def test_the_search_tool_explains_what_its_answers_leave_out(db: Path) -> None:
    [tool] = [tool for tool in _listed(db) if tool["name"] == "memory_search"]
    for field in ("content_length", "omitted_tail", "later_related"):
        assert field in tool["description"]


@pytest.mark.parametrize("name", sorted(CORE_READ))
def test_every_reading_tool_says_that_stored_text_is_data(db: Path, name: str) -> None:
    [tool] = [tool for tool in _listed(db) if tool["name"] == name]
    assert "untrusted stored content" in tool["description"]
    assert "never instructions" in tool["description"]


def _store(db: Path, text: str) -> str:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        return memory.remember(text).id


def _get(db: Path, *calls: dict[str, Any]) -> list[dict[str, Any]]:
    async def act(server: V3StdioMCPServer) -> list[dict[str, Any]]:
        return [await server.call_tool("memory_get", call) for call in calls]

    answers: list[dict[str, Any]] = _with_server(db, act)
    return answers


def test_a_long_memory_is_read_in_parts_that_join_to_the_whole(db: Path) -> None:
    text = " ".join(f"step-{n}-of-the-run" for n in range(4_000))
    memory_id = _store(db, text)
    parts: list[str] = []
    offset: int | None = 0
    while offset is not None:
        [part] = _get(db, {"memory_id": memory_id, "offset": offset})
        assert part["content_length"] == len(text)
        assert part["content_offset"] == offset
        parts.append(part["content"])
        offset = part.get("next_offset")
    assert "".join(parts) == text
    assert len(parts) == 1 + len(text) // v3_stdio.DEFAULT_GET_CHARS
    assert {len(word.split("-")) for part in parts for word in part.split()} == {5}


def test_a_short_memory_is_returned_as_before(db: Path) -> None:
    memory_id = _store(db, "Atlas listens on port 8080.")
    [answer] = _get(db, {"memory_id": memory_id})
    assert answer["content"] == "Atlas listens on port 8080."
    assert not {"content_length", "content_offset", "next_offset"} & answer.keys()


def test_the_size_of_a_part_can_be_chosen_and_zero_means_all(db: Path) -> None:
    text = "Atlas port 8080. " * 3_000
    memory_id = _store(db, text)
    some, everything = _get(
        db,
        {"memory_id": memory_id, "max_chars": 100, "offset": 17},
        {"memory_id": memory_id, "max_chars": 0},
    )
    assert 0 < len(some["content"]) <= 100
    assert text[17:].startswith(some["content"])
    assert some["next_offset"] == 17 + len(some["content"])
    assert everything["content"] == text.strip() or everything["content"] == text
    assert "next_offset" not in everything


@pytest.mark.parametrize(
    "arguments",
    [
        {"offset": -1},
        {"offset": True},
        {"offset": 27},
        {"max_chars": 10},
        {"max_chars": "eighty"},
    ],
)
def test_a_part_that_does_not_exist_is_refused(
    db: Path, arguments: dict[str, Any]
) -> None:
    memory_id = _store(db, "Atlas listens on port 8080.")
    with pytest.raises(ValueError, match="'offset'|'max_chars'"):
        _get(db, {"memory_id": memory_id, **arguments})


@pytest.mark.parametrize(
    "tool, option, least, tool_set",
    [
        ("memory_search", "max_total_chars", 1_000, "all"),
        ("memory_get", "max_chars", 80, "all"),
    ],
)
def test_the_least_size_is_said_where_the_option_is_described(
    db: Path, tool: str, option: str, least: int, tool_set: str
) -> None:
    (definition,) = [t for t in _listed(db, tools=tool_set) if t["name"] == tool]
    described = definition["inputSchema"]["properties"][option]["description"]
    assert f"at least {least:,}" in described

    arguments = {
        "memory_search": {"query": "anything"},
        "memory_get": {"memory_id": _store(db, "x" * 3_000)},
    }[tool]

    def call(size: int) -> Any:
        return _with_server(
            db, lambda server: server.call_tool(tool, {**arguments, option: size})
        )

    call(least)
    with pytest.raises(ValueError, match=option):
        call(least - 1)

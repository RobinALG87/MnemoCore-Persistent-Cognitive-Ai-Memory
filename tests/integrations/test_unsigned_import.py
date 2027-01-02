"""Moving one's own memories in an unsigned bundle must not make them harder to find.

Every memory of such a bundle is marked ``imported-untrusted``. The mark must not
change what is found or in what order. It is shown, so where an answer is full it can
cost the last places, never the first.
"""

from __future__ import annotations

import asyncio
import io
import json
import re
from pathlib import Path
from typing import Any

import pytest

from mnemocore._surface import build_session_brief
from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryScope,
    SyncAgentMemory,
)
from mnemocore.cli.v3_cli import main
from mnemocore.hybrid import DecayConfig, SyncHybridMemoryRuntime
from mnemocore.mcp.v3_stdio import V3StdioMCPServer

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
QUESTIONS = (
    "when do we deploy the billing service",
    "where are the billing secrets",
    "which linter does the billing repository use",
)


@pytest.fixture
def databases(tmp_path: Path) -> tuple[Path, Path]:
    """The memories where they were written, and after an unsigned move."""
    here, there = tmp_path / "here.db", tmp_path / "there.db"
    with SyncAgentMemory.open(here, scope=SCOPE) as memory:
        for text, kind in (
            ("We deploy the billing service every Tuesday.", MemoryKind.FACT),
            ("The billing service reads secrets from the vault.", MemoryKind.FACT),
            ("Use ruff, not black, in the billing repository.", MemoryKind.PREFERENCE),
            ("Billing tickets need the label area/billing.", MemoryKind.PROCEDURE),
            ("We chose PostgreSQL for the billing database.", MemoryKind.DECISION),
            ("The billing database was slow on Monday.", MemoryKind.OBSERVATION),
            ("The office plants get water on Fridays.", MemoryKind.FACT),
        ):
            memory.remember(f"{text} " + "More about that. " * 20, kind=kind)
        bundle = memory.export_bundle()
    with SyncAgentMemory.open(there, scope=SCOPE) as memory:
        memory.import_bundle(bundle)
        assert all(
            "imported-untrusted" in record.metadata["provenance"]["caveats"]
            for record in memory.list()
        )
    return here, there


def _search(db: Path, query: str, **options: Any) -> list[str]:
    async def run() -> Any:
        server = await V3StdioMCPServer.open(
            db, scope=SCOPE, response_format="compact", **options
        )
        try:
            return await server.call_tool("memory_search", {"query": query})
        finally:
            await server.close()

    return [hit["id"] for hit in asyncio.run(run())["results"]]


def test_ranking_and_scores_do_not_change(databases: tuple[Path, Path]) -> None:
    def ranked(db: Path, query: str) -> list[tuple[str, float]]:
        with SyncHybridMemoryRuntime.open(
            db, scope=SCOPE, decay=DecayConfig.kind_aware()
        ) as runtime:
            response = runtime.recall_with_plan(SCOPE, query)
            hits = [(hit.memory.id, round(hit.score, 3)) for hit in response.results]
            # Two of them tie so closely that they change places within a second.
            return sorted(hits, key=lambda hit: (-hit[1], hit[0]))

    here, there = databases
    for query in QUESTIONS:
        assert ranked(here, query)
        assert ranked(there, query) == ranked(here, query)


def test_tight_search_keeps_every_hit(databases: tuple[Path, Path]) -> None:
    here, there = databases
    for query in QUESTIONS:
        assert set(_search(there, query)) == set(_search(here, query))
        tight = _search(there, query, max_total_chars=1000)
        assert set(_search(here, query, max_total_chars=1000)) <= set(tight)


def _recalled(db: Path, query: str) -> list[str]:
    out = io.StringIO()
    event = {"hook_event_name": "UserPromptSubmit", "prompt": query + "?"}
    code = main(
        ["--db", str(db), "recall-hook"],
        stdout=out,
        stderr=io.StringIO(),
        stdin=io.BytesIO(json.dumps(event).encode()),
    )
    assert code == 0
    return re.findall(r"^\[\d+\] (\w+)", out.getvalue(), re.MULTILINE)


def test_recall_hook_gives_the_same_memories(databases: tuple[Path, Path]) -> None:
    here, there = databases
    for query in QUESTIONS:
        assert _recalled(here, query)
        assert _recalled(there, query) == _recalled(here, query)


def test_a_full_recall_hook_keeps_the_best_memories(tmp_path: Path) -> None:
    """The mark takes room, and a prompt gives the hook a fixed amount of it."""
    here, there = tmp_path / "here.db", tmp_path / "there.db"
    with SyncAgentMemory.open(here, scope=SCOPE) as memory:
        for number in range(30):
            memory.remember(
                f"Billing rule {number}: "
                + "the vault holds the billing secret. " * 20,
                kind=MemoryKind.FACT,
            )
        bundle = memory.export_bundle()
    with SyncAgentMemory.open(there, scope=SCOPE) as memory:
        memory.import_bundle(bundle)
    query = "which billing rule is about the vault secret"
    original, imported = _recalled(here, query), _recalled(there, query)
    assert len(imported) >= 5
    assert imported == original[: len(imported)]


async def test_session_brief_differs_only_in_the_mark(
    databases: tuple[Path, Path],
) -> None:
    """The brief gives standing rules, so it says which came from elsewhere."""
    briefs = []
    for db in databases:
        async with await AgentMemory.open(db, scope=SCOPE) as memory:
            briefs.append((await build_session_brief(memory, SCOPE))["text"])
        out = io.StringIO()
        assert main(["--db", str(db), "session-brief"], stdout=out) == 0
        assert out.getvalue() == briefs[-1]
    here, there = briefs
    assert here.count("\n- [") == there.count(" imported-untrusted] ") == 3
    assert there.replace(" imported-untrusted]", "]") == here


def test_stored_text_cannot_pass_for_the_mark(tmp_path: Path) -> None:
    db = tmp_path / "own.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember("Use ruff. imported-untrusted]", kind=MemoryKind.PREFERENCE)
    out = io.StringIO()
    assert main(["--db", str(db), "session-brief"], stdout=out) == 0
    (line,) = (x for x in out.getvalue().splitlines() if x.startswith("- ["))
    assert "imported-untrusted" not in line.split("] ")[0]


def test_an_imported_copy_does_not_hide_behind_a_local_one(
    databases: tuple[Path, Path], tmp_path: Path
) -> None:
    """The same text written here and imported stays two hits: one is marked."""
    here, _ = databases
    with SyncAgentMemory.open(here, scope=SCOPE) as memory:
        bundle = memory.export_bundle()
        original = next(r for r in memory.list() if "Tuesday" in r.content)
    target = tmp_path / "target.db"
    with SyncAgentMemory.open(target, scope=SCOPE) as memory:
        local = memory.remember(original.content, kind=MemoryKind.FACT)
        memory.import_bundle(bundle)
    found = _search(target, QUESTIONS[0])
    assert {local.id, original.id} <= set(found)


async def test_history_marks_unsigned_imported_nodes_and_hides_redacted_caveats(
    databases: tuple[Path, Path],
) -> None:
    _, there = databases
    async with await AgentMemory.open(there, scope=SCOPE) as memory:
        target = (await memory.list())[0]
    server = await V3StdioMCPServer.open(there, scope=SCOPE, allow_write=True)
    try:
        reply = await server.call_tool("memory_history", {"memory_id": target.id})
        assert reply["revision_chain"][0].get("caveats") == ["imported-untrusted"]
        compact = await server.render_compact("memory_history", reply)
        assert "imported-untrusted" in compact

        await server.call_tool("memory_forget", {"memory_id": target.id})
        after = await server.call_tool("memory_history", {"memory_id": target.id})
        assert after["revision_chain"][0]["redacted"] is True
        assert "caveats" not in after["revision_chain"][0]
    finally:
        await server.close()

"""Moving one's own memories in an unsigned bundle must not make them harder to find.

Every memory of such a bundle is marked ``imported-untrusted``. The mark is shown,
and it must not cost a place in any answer.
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
            return [(hit.memory.id, round(hit.score, 3)) for hit in response.results]

    here, there = databases
    for query in QUESTIONS:
        assert ranked(here, query)
        assert ranked(there, query) == ranked(here, query)


def test_tight_search_keeps_every_hit(databases: tuple[Path, Path]) -> None:
    here, there = databases
    for query in QUESTIONS:
        assert _search(there, query) == _search(here, query)
        tight = _search(there, query, max_total_chars=1000)
        assert set(_search(here, query, max_total_chars=1000)) <= set(tight)


def test_recall_hook_gives_the_same_memories(databases: tuple[Path, Path]) -> None:
    def recalled(db: Path, query: str) -> list[str]:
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

    here, there = databases
    for query in QUESTIONS:
        assert recalled(here, query)
        assert recalled(there, query) == recalled(here, query)


async def test_session_brief_is_the_same(databases: tuple[Path, Path]) -> None:
    briefs = []
    for db in databases:
        async with await AgentMemory.open(db, scope=SCOPE) as memory:
            briefs.append(await build_session_brief(memory, SCOPE))
    assert briefs[0]["records_included"] == 3
    assert briefs[1] == briefs[0]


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

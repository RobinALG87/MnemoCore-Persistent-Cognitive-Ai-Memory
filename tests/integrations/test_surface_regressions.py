"""Requests that got an internal error, a wrong answer or a false receipt.

Covers the MCP server, the command line, the REST app and context packing.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryScope,
    SyncAgentMemory,
)
from mnemocore.cli.v3_cli import main as cli_main
from mnemocore.hybrid.context_packer import pack_context
from mnemocore.integrations import AgentMemoryBridge, IntegrationPolicy
from mnemocore.integrations.bridge import IntegrationError
from mnemocore.mcp._framing import read_framed_message
from mnemocore.mcp.v3_stdio import V3StdioMCPServer

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
IDS = {"tenant_id": "local", "user_id": "default", "agent_id": "default"}


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


def _cli(*args: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    return cli_main(list(args), stdout=out, stderr=err), out.getvalue(), err.getvalue()


# -- MCP ----------------------------------------------------------------------


@pytest.mark.parametrize("header", [b"", b"Content-Length: %d\r\n\r\n"])
def test_a_byte_order_mark_before_the_first_message_is_skipped(header: bytes) -> None:
    body = b'{"jsonrpc":"2.0","id":1,"method":"ping"}'
    head = header % len(body) if header else b""
    stream = io.BytesIO(b"\xef\xbb\xbf" + head + body + b"\n")

    message = read_framed_message(stream)

    assert message is not None
    assert json.loads(message[0])["method"] == "ping"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("memory_relation_timeline", {"relation_type": 5}),
        ("memory_relation_timeline", {"offset": 10**30}),
        ("memory_relation_timeline", {"memory_id": ["a"]}),
        ("memory_relation_invalidate", {"relation_id": "a" * 32}),
        (
            "memory_relation_add",
            {
                "source_id": "a" * 32,
                "target_id": "b" * 32,
                "relation_type": "uses",
                "confidence": 10**400,
            },
        ),
        ("memory_remember", {"content": "The api port", "confidence": 10**400}),
    ],
)
async def test_an_odd_argument_is_the_callers_error(
    db: Path, tool: str, arguments: dict[str, Any]
) -> None:
    server = await V3StdioMCPServer.open(db, scope=SCOPE, allow_write=True, tools="all")
    try:
        response = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool, "arguments": arguments},
            }
        )
    finally:
        await server.close()

    assert response is not None
    assert response["result"]["isError"] is True
    assert "Storage backend" not in response["result"]["content"][0]["text"]


@pytest.mark.asyncio
async def test_a_repeated_write_with_sources_gets_its_memory_back(db: Path) -> None:
    server = await V3StdioMCPServer.open(
        db, scope=SCOPE, allow_write=True, tools="all", admission_mode="content"
    )
    try:
        source = await server.call_tool(
            "memory_remember", {"content": "Order 17 left the warehouse late"}
        )
        request = {
            "content": "Late deliveries come from the warehouse",
            "source_ids": [source["id"]],
            "idempotency_key": " summary-1 ",
        }
        first = await server.call_tool("memory_remember", request)
        second = await server.call_tool("memory_remember", request)
    finally:
        await server.close()

    assert first["id"] == second["id"]


# -- Command line -------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        ("quarantine", "a" * 32, "--reason", "r"),
        ("restore", "a" * 32),
        ("revalidate", "a" * 32),
        ("trace-downstream", "a" * 32),
        ("blocks", "list"),
        ("blocks", "append", "notes", "text"),
        ("relation", "timeline"),
    ],
    ids=lambda command: "-".join(command[:2])[:20],
)
def test_a_mistyped_database_path_creates_nothing(
    db: Path, command: tuple[str, ...]
) -> None:
    code, _, err = _cli("--db", str(db), *command)

    assert code == 1
    assert "does not exist" in err
    assert not db.exists()


def test_a_first_block_can_still_create_the_database(db: Path) -> None:
    assert _cli("--db", str(db), "blocks", "set", "notes", "text")[0] == 0
    assert db.exists()


def test_a_page_beyond_the_last_integer_is_a_normal_error(db: Path) -> None:
    _cli("--db", str(db), "remember", "The api port is 5432")

    code, _, err = _cli("--db", str(db), "relation", "timeline", "--offset", "9" * 30)

    assert code == 1
    assert "offset" in err


def test_onboarding_does_not_report_what_it_left_forgotten(
    db: Path, tmp_path: Path
) -> None:
    answers = tmp_path / "answers.json"
    answers.write_text(
        json.dumps({"project_name": "P", "seed_facts": ["The build runs on Fridays"]})
    )
    onboard = ("--db", str(db), "--json", "onboard", "--answers", str(answers))
    applied = json.loads(_cli(*onboard, "--apply")[1])["receipt"]
    assert "seed_facts[0]" in applied["applied"]
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.forget(memory.list()[0].id)

    again = json.loads(_cli(*onboard, "--apply")[1])["receipt"]

    assert again["applied_count"] == 0
    assert {
        "target": "seed_facts[0]",
        "reason": "forgotten since an earlier onboarding",
    } in again["skipped"]


# -- REST ---------------------------------------------------------------------


@pytest.fixture
def client(db: Path) -> Any:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mnemocore.api.v3_app import create_v3_app

    class _Everyone:
        async def authorize(self, request: Any, scope: MemoryScope) -> bool:
            return True

    app = create_v3_app(db, scope_authorizer=_Everyone())
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_a_broken_metadata_key_is_refused(client: Any) -> None:
    body = json.dumps({**IDS, "content": "x y", "metadata": {"\ud800": 1}})

    response = client.post(
        "/v3/memories", content=body, headers={"content-type": "application/json"}
    )

    assert response.status_code == 422


def test_a_replacement_may_name_the_kind_that_it_keeps(client: Any) -> None:
    def replace(memory_id: str, **body: str) -> Any:
        return client.post(f"/v3/memories/{memory_id}/supersede", json={**IDS, **body})

    created = client.post(
        "/v3/memories", json={**IDS, "content": "Use tabs", "kind": "preference"}
    ).json()["memory"]

    refused = replace(created["id"], content="Use spaces", kind="decision")
    accepted = replace(created["id"], content="Use spaces", kind="preference")

    assert refused.status_code == 422
    assert "preference" in refused.json()["detail"]
    assert accepted.status_code == 201
    assert accepted.json()["memory"]["kind"] == "preference"


# -- Integrations and packing -------------------------------------------------


@pytest.mark.asyncio
async def test_a_transcript_in_one_string_is_refused(db: Path) -> None:
    from mnemocore.agent_memory import AgentMemory

    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        bridge = AgentMemoryBridge(memory, policy=IntegrationPolicy(allow_writes=True))
        with pytest.raises(IntegrationError, match="sequence of strings"):
            await bridge.pre_compaction_flush("one long text", flush_id="f")
        assert await memory.list() == []


@pytest.mark.parametrize(
    ("one", "other"),
    [
        (
            "The staging api gateway listens on port 5432 behind the proxy",
            "The staging api gateway listens on port 6432 behind the proxy",
        ),
        (
            "Deploying the billing service on Fridays after lunch is allowed",
            "Deploying the billing service on Fridays after lunch is not allowed",
        ),
        (
            "Nattjobbet mot kundregistret körs varje vardag efter lunch",
            "Nattjobbet mot kundregistret körs inte varje vardag efter lunch",
        ),
        (
            "The weekly report about orders goes to the team in Oslo",
            "The weekly report about orders goes to the team in Bergen",
        ),
        (
            "The new feature flag for the Swedish web shop customers is on",
            "The new feature flag for the Swedish web shop customers is off",
        ),
        (
            "The whole support team moved its office from Oslo to Bergen",
            "The whole support team moved its office from Bergen to Oslo",
        ),
    ],
)
def test_two_texts_that_disagree_are_both_packed(
    db: Path, one: str, other: str
) -> None:
    from mnemocore.hybrid import SyncHybridMemoryRuntime

    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        for text in (one, other):
            runtime.remember(text, kind=MemoryKind.FACT)
        packed = pack_context(runtime.recall(SCOPE, one, limit=10), token_budget=1000)

    assert {item.content for item in packed.items} == {one, other}


def test_a_shorter_copy_is_still_left_out(db: Path) -> None:
    from mnemocore.hybrid import SyncHybridMemoryRuntime

    longer = "The staging api gateway listens on port 5432 behind the inner proxy"
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        runtime.remember(longer)
        runtime.remember(
            "The staging api gateway listens on port 5432 behind the proxy"
        )
        packed = pack_context(
            runtime.recall(SCOPE, longer, limit=10), token_budget=1000
        )

    assert [item.content for item in packed.items] == [longer]

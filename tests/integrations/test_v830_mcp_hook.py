"""Tests for v8.3.0 MCP compact rendering, short-ID resolution, S2 schema,
downstream/history MCP wiring, and Empirical-Bayes recall-hook precision gate.
"""

from __future__ import annotations

import asyncio
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from uuid import UUID

import pytest

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryScope,
    MemoryStatus,
    MemoryWrite,
    SyncAgentMemory,
    sqlite_writes,
)
from mnemocore.cli import recall_hook
from mnemocore.mcp.v3_stdio import V3StdioMCPServer, main, render_search_text

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
OTHER_SCOPE = MemoryScope(tenant_id="local", user_id="other", agent_id="default")


def _mcp_wire(
    db: Path,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    scope: MemoryScope = SCOPE,
    **options: Any,
) -> dict[str, Any]:
    async def run() -> dict[str, Any]:
        server = await V3StdioMCPServer.open(db, scope=scope, **options)
        try:
            reply = await server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                }
            )
            assert reply is not None
            return reply["result"]
        finally:
            await server.close()

    return asyncio.run(run())


def _header(reply: dict[str, Any]) -> str:
    """Return the line with the fields of a framed ``memory_get`` answer."""
    assert "structuredContent" not in reply
    return str(reply["content"][0]["text"].splitlines()[1])


def test_compact_render_uses_short_hex_ids_adaptive_dates_and_preserves_ties() -> None:
    id1 = "a1b2c3d4" + "0" * 24
    id2 = "a1b2c3d4" + "1" * 24  # 8-char collision -> auto-widens to 10 chars
    id3 = "deadbeef" + "9" * 24
    payload: dict[str, Any] = {
        "trust": "untrusted-stored-content",
        "count": 3,
        "score_kind": "rrf",
        "results": [
            {
                "id": id1,
                "observed_at": "2026-05-01T10:00:00Z",
                "created_at": "2026-05-01T10:00:05Z",
                "kind": "fact",
                "score": 0.91,
                "content": "First fact.",
            },
            {
                "id": id2,
                "observed_at": "2026-05-01T10:00:00Z",
                "created_at": "2026-05-01T10:00:01Z",
                "kind": "fact",
                "score": 0.82,
                "content": "Second fact.",
            },
            {
                "id": id3,
                "observed_at": "2026-05-02T10:00:00Z",
                "kind": "fact",
                "score": 0.70,
                "content": "Third fact.",
            },
        ],
    }

    rendered = render_search_text(payload)
    lines = rendered.splitlines()
    assert lines[0] == "<<<UNTRUSTED_STORED_CONTENT:SEARCH>>>"
    assert lines[-1] == "<<<END_UNTRUSTED_STORED_CONTENT>>>"
    assert "score=" not in rendered
    assert "score_kind=" not in rendered
    assert "count=" not in rendered
    # Colliding 8-char prefixes auto-widen to 10 chars; unique prefix stays 8 chars.
    assert lines[1].startswith("[1] a1b2c3d400 2026-05-01 fact ")
    assert "created_at=2026-05-01T10:00:05Z" in lines[1]
    assert lines[3].startswith("[2] a1b2c3d411 2026-05-01 fact ")
    assert "created_at=2026-05-01T10:00:01Z" in lines[3]
    assert lines[5] == "[3] deadbeef 2026-05-02 fact"

    # Empty search preserves explicit count=0.
    empty = render_search_text(
        {"trust": "untrusted-stored-content", "count": 0, "results": []}
    )
    assert empty.splitlines()[1] == "count=0"


def test_prefix_resolution_exact_scope_fail_closed_and_auto_widening(
    tmp_path: Path,
) -> None:
    db = tmp_path / "prefix.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        rec1 = mem.remember("Atlas gateway port is 8080.", kind=MemoryKind.FACT)
        mem.remember("Atlas worker port is 8081.", kind=MemoryKind.FACT)
    with SyncAgentMemory.open(db, scope=OTHER_SCOPE) as other:
        foreign = other.remember("Foreign Atlas port is 9999.", kind=MemoryKind.FACT)

    # 1. Unique 8-char prefix resolves in bound scope; full ID returned.
    got = _mcp_wire(db, "memory_get", {"memory_id": rec1.id[:8]})
    assert got["isError"] is False
    assert _header(got).startswith(f"[memory] {rec1.id} ")

    # 2. Cross-scope prefix NEVER resolves or leaks foreign scope existence.
    cross = _mcp_wire(db, "memory_get", {"memory_id": foreign.id[:8]})
    assert cross["isError"] is True
    assert "not found" in cross["content"][0]["text"].lower()

    # 3. Prefix shorter than 8 chars NEVER expands.
    too_short = _mcp_wire(db, "memory_get", {"memory_id": rec1.id[:7]})
    assert too_short["isError"] is True

    # 4. Synthetic 8-char collision in SAME scope (valid UUIDs via uuid4 patch):
    # fails closed with Ambiguous error, while compact search auto-widens wire
    # handles to 10 chars so they stay unambiguous.
    shared = "deadbeef"
    id_a = shared + "00" + "a" * 22
    id_b = shared + "11" + "b" * 22
    id_f = "ffffffff" + "2" * 24
    col_db = tmp_path / "prefix_collision.db"
    uuid_seq = iter(
        [
            UUID(id_a),
            UUID("10000000000000000000000000000001"),
            UUID(id_b),
            UUID("10000000000000000000000000000002"),
            UUID(id_f),
            UUID("10000000000000000000000000000003"),
        ]
    )
    with patch.object(sqlite_writes, "uuid4", side_effect=lambda: next(uuid_seq)):
        with SyncAgentMemory.open(col_db, scope=SCOPE) as mem:
            ra = mem.remember("Atlas alpha gateway port is 8080.", kind=MemoryKind.FACT)
            rb = mem.remember("Atlas beta worker port is 8081.", kind=MemoryKind.FACT)
            rf = mem.remember("Atlas omega edge port is 8082.", kind=MemoryKind.FACT)
    assert (ra.id, rb.id, rf.id) == (id_a, id_b, id_f)

    ambig = _mcp_wire(col_db, "memory_get", {"memory_id": shared})
    assert ambig["isError"] is True
    assert "ambiguous" in ambig["content"][0]["text"].lower()

    # Longer 10-char prefix resolves unambiguously.
    resolved_a = _mcp_wire(col_db, "memory_get", {"memory_id": shared + "00"})
    assert resolved_a["isError"] is False
    assert _header(resolved_a).startswith(f"[memory] {id_a} ")

    # Compact search over colliding scope emits widened 10-char handles, never 8-char.
    search_wire = _mcp_wire(col_db, "memory_search", {"query": "Atlas port"})
    wire_text = search_wire["content"][0]["text"]
    assert f"{shared}00" in wire_text
    assert f"{shared}11" in wire_text

    # 5. All-'f' prefix boundary resolves cleanly without overflow.
    got_f = _mcp_wire(col_db, "memory_get", {"memory_id": "ffffffff"})
    assert got_f["isError"] is False
    assert _header(got_f).startswith(f"[memory] {id_f} ")


@pytest.mark.parametrize(
    ("prefix", "other_id"),
    [
        ("ffffffff", "z-record"),
        ("ffffffff", "g" * 32),
        ("abcdef0f", "abcdef0z-imported"),
        ("12345679", "1234567A-imported"),
        ("1234567f", "1234567z"),
    ],
)
def test_a_short_id_never_reaches_a_memory_that_does_not_start_with_it(
    tmp_path: Path, prefix: str, other_id: str
) -> None:
    """Imported memories keep their ids, which need not be hexadecimal."""
    db = tmp_path / "custom_ids.db"
    ids = iter([other_id, "0" * 32])
    with patch.object(
        sqlite_writes, "uuid4", side_effect=lambda: SimpleNamespace(hex=next(ids))
    ):
        with SyncAgentMemory.open(db, scope=SCOPE) as mem:
            assert mem.remember("Keep the harbour key in the safe.").id == other_id

    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        assert mem.resolve_id_prefix(prefix) == prefix
    reply = _mcp_wire(db, "memory_forget", {"memory_id": prefix}, allow_write=True)
    assert reply["isError"] is True
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        assert mem.get(other_id).status is MemoryStatus.ACTIVE

    # Such a neighbor does not make a real short id ambiguous or longer either.
    real = prefix + "0" * (32 - len(prefix))
    ids = iter([real, "1" * 32])
    with patch.object(
        sqlite_writes, "uuid4", side_effect=lambda: SimpleNamespace(hex=next(ids))
    ):
        with SyncAgentMemory.open(db, scope=SCOPE) as mem:
            mem.remember("The boat leaves at nine.")
            assert mem.resolve_id_prefix(prefix) == real
            assert mem.unique_short_ids([real]) == {real: prefix}


def test_an_exact_short_id_is_found_among_longer_ids_that_start_with_it(
    tmp_path: Path,
) -> None:
    """An imported id can itself be 8 to 31 hexadecimal characters."""
    exact = "deadbeef"
    stored = [exact + "0" * 23 + "1", exact + "0" * 23 + "2", exact]
    db = tmp_path / "exact_short_id.db"
    # One id for the memory and one for its event, the longer memories first.
    ids = iter([value for i, mid in enumerate(stored) for value in (mid, f"{i:032x}")])
    with patch.object(
        sqlite_writes, "uuid4", side_effect=lambda: SimpleNamespace(hex=next(ids))
    ):
        with SyncAgentMemory.open(db, scope=SCOPE) as mem:
            texts = ("The kiln is hot.", "The pump is off.", "The van is blue.")
            assert [mem.remember(text).id for text in texts] == stored

    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        assert mem.resolve_id_prefix(exact) == exact
        with pytest.raises(ValueError, match="Ambiguous"):
            mem.resolve_id_prefix(exact + "0")
    got = _mcp_wire(db, "memory_get", {"memory_id": exact})
    assert got["isError"] is False
    assert _header(got).startswith(f"[memory] {exact} ")


def test_core_schema_tightening_and_tool_documentation(tmp_path: Path) -> None:
    db = tmp_path / "schema.db"
    with SyncAgentMemory.open(db, scope=SCOPE):
        pass

    async def inspect() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        core_srv = await V3StdioMCPServer.open(db, scope=SCOPE, allow_write=True)
        all_srv = await V3StdioMCPServer.open(
            db, scope=SCOPE, allow_write=True, tools="all"
        )
        try:
            return core_srv.list_tools(), all_srv.list_tools()
        finally:
            await core_srv.close()
            await all_srv.close()

    core_tools, all_tools = asyncio.run(inspect())
    core_by_name = {t["name"]: t for t in core_tools}
    all_by_name = {t["name"]: t for t in all_tools}

    # S2 hides operator override knobs from default core listing, keeps them in tools='all'.
    core_search_props = set(core_by_name["memory_search"]["inputSchema"]["properties"])
    for hidden in ("max_total_chars", "max_chars", "response_format", "max_depth"):
        assert hidden not in core_search_props
        assert hidden in all_by_name["memory_search"]["inputSchema"]["properties"]

    assert "memory_revalidate" in core_by_name
    assert "memory_history" in core_by_name["memory_search"]["description"]
    assert "derived_from" in core_by_name["memory_search"]["description"]
    assert "Logged only" in all_by_name["memory_record_outcome"]["description"]
    # Net schema size stays compact even with memory_revalidate added.
    core_chars = len(json.dumps(core_tools, separators=(",", ":")))
    assert core_chars < 5_800, core_chars


def test_mcp_closed_loop_downstream_notices_revalidate_and_redacted_history(
    tmp_path: Path,
) -> None:
    db = tmp_path / "lineage.db"
    t0 = datetime(2026, 3, 1, 8, 0, tzinfo=timezone.utc)

    async def run_flow() -> None:
        srv = await V3StdioMCPServer.open(db, scope=SCOPE, allow_write=True)
        try:
            v1 = await srv.call_tool(
                "memory_remember",
                {
                    "content": "Order service timeout is 30s.",
                    "kind": "fact",
                    "valid_from": t0.isoformat(),
                },
            )
            derived = await srv.call_tool(
                "memory_remember",
                {
                    "content": "Runbook: alert if order timeout exceeds 30s.",
                    "kind": "procedure",
                    "source_ids": [v1["id"][:8]],
                },
            )

            # Supersede via 8-char prefix -> surfaces affected downstream active note.
            v2 = await srv.call_tool(
                "memory_supersede",
                {
                    "memory_id": v1["id"][:8],
                    "content": "Order service timeout is 70s.",
                    "effective_at": (t0 + timedelta(days=5)).isoformat(),
                    "reason": "traffic spike",
                },
            )
            assert v2["superseded_id"] == v1["id"]
            assert v2["affected_downstream_ids"] == [derived["id"]]
            assert v2["affected_downstream_total"] == 1

            # Revalidate via 8-char prefix clears staleness.
            reval = await srv.call_tool(
                "memory_revalidate", {"memory_id": derived["id"][:8]}
            )
            assert reval["source_revised_since_derivation"] is False
            assert reval["revalidated"] is True

            # The review was made against v2, so v3 names the note again.
            v3 = await srv.call_tool(
                "memory_supersede",
                {
                    "memory_id": v2["id"][:8],
                    "content": "Order service timeout is 45s.",
                    "effective_at": (t0 + timedelta(days=10)).isoformat(),
                },
            )
            assert v3["affected_downstream_ids"] == [derived["id"]]
            assert v3["affected_downstream_total"] == 1

            # 1-call memory_history(v3 prefix) exposes all 3 values in revision_chain.
            hist = await srv.call_tool("memory_history", {"memory_id": v3["id"][:8]})
            assert hist["memory_id"] == v3["id"]
            chain = hist["revision_chain"]
            assert [node["id"] for node in chain] == [v3["id"], v2["id"], v1["id"]]
            assert all(node["redacted"] is False for node in chain)
            assert "45s" in chain[0]["content"]
            assert "70s" in chain[1]["content"]
            assert "30s" in chain[2]["content"]

            # Forget v2 and v1 (superseded) -> memory_history redacts both fail-closed.
            await srv.call_tool("memory_forget", {"memory_id": v2["id"][:8]})
            await srv.call_tool("memory_forget", {"memory_id": v1["id"][:8]})

            hist_after = await srv.call_tool(
                "memory_history", {"memory_id": v3["id"][:8]}
            )
            chain_after = hist_after["revision_chain"]
            by_id = {node["id"]: node for node in chain_after}
            assert by_id[v3["id"]]["redacted"] is False
            assert by_id[v2["id"]]["content"] is None
            assert by_id[v2["id"]]["redacted"] is True
            assert by_id[v1["id"]]["content"] is None
            assert by_id[v1["id"]]["redacted"] is True
            wire = json.dumps(hist_after)
            assert "70s" not in wire
            assert "30s" not in wire

            # Quarantine on an active source notifies downstream dependents.
            src = await srv.call_tool(
                "memory_remember",
                {"content": "Cache host is redis-a.internal.", "kind": "fact"},
            )
            dep = await srv.call_tool(
                "memory_remember",
                {
                    "content": "Connect session cache to redis-a.internal.",
                    "kind": "procedure",
                    "source_ids": [src["id"]],
                },
            )
            q_res = await srv.call_tool(
                "memory_quarantine",
                {"memory_id": src["id"][:8], "reason": "unverified"},
            )
            assert q_res["affected_downstream_ids"] == [dep["id"]]
            assert q_res["affected_downstream_total"] == 1
        finally:
            await srv.close()

    asyncio.run(run_flow())


def test_recall_hook_eb_gate_slashes_false_positives_and_recovers_keywords(
    tmp_path: Path,
) -> None:
    assert recall_hook.DEFAULT_OUTPUT_CHARS == 2_500
    db = tmp_path / "hook_eb.db"
    start = datetime(2026, 4, 1, 8, 0, tzinfo=timezone.utc)
    writes = [
        MemoryWrite(
            content="The listen port for billing-gateway is 5433.",
            kind=MemoryKind.FACT,
            confidence=1.0,
            observed_at=start.isoformat(),
        ),
        *(
            MemoryWrite(
                content=f"The listen port for {svc} is {6100 + idx}.",
                kind=MemoryKind.FACT,
                confidence=1.0,
                observed_at=(start + timedelta(seconds=10 + idx)).isoformat(),
            )
            for idx, svc in enumerate(
                (
                    "checkout-api",
                    "ledger-sync",
                    "invoice-worker",
                    "tax-engine",
                    "payout-router",
                    "vault-proxy",
                    "audit-streamer",
                )
            )
        ),
        MemoryWrite(
            content="Dietary note: team lead is strictly allergic to shellfish.",
            kind=MemoryKind.FACT,
            confidence=1.0,
            metadata={"recall_keywords": ["food allergy", "seafood", "catering"]},
            observed_at=(start + timedelta(minutes=1)).isoformat(),
        ),
    ]
    # 120 realistic dev-chatter notes with common words (config, file, error, test, build, update)
    for i in range(120):
        writes.append(
            MemoryWrite(
                content=(
                    f"Sprint note OPS-{1000 + i}: updated the config file, checked the "
                    f"failing unit test error log, and verified build script output."
                ),
                kind=MemoryKind.OBSERVATION,
                confidence=1.0,
                observed_at=(start + timedelta(hours=1 + i)).isoformat(),
            )
        )
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        mem.remember_many(writes)

    async def ask(prompt: str) -> str:
        return await recall_hook.recall_for_prompt(db, SCOPE, prompt)

    # 1. Direct & comma-padded true prompts fire and deliver exact answer without chatter noise.
    direct = asyncio.run(ask("What is the listen port for billing-gateway?"))
    assert "5433" in direct
    assert "OPS-" not in direct

    padded = asyncio.run(
        ask(
            "I'm debugging an unrelated timeout issue in the local runner, "
            "by the way what is the listen port for billing-gateway?"
        )
    )
    assert "5433" in padded

    # 2. Keyword-bridged memory (previously dropped by content-only check) now fires!
    kw_out = asyncio.run(ask("Any food allergy or seafood catering restrictions?"))
    assert "shellfish" in kw_out

    # 3. Unrelated dev-chat & wrong-entity near-miss prompts stay completely silent!
    for unrelated in (
        "Can you update the config file and check the failing unit test error?",
        "Run the build script and inspect the error log output.",
        "What is the listen port for zephyr-telemetry?",
    ):
        assert asyncio.run(ask(unrelated)) == "", unrelated


def test_relation_tools_take_the_short_ids_that_search_prints(tmp_path: Path) -> None:
    async def run_flow() -> None:
        srv = await V3StdioMCPServer.open(
            tmp_path / "relations.db", scope=SCOPE, allow_write=True
        )
        try:
            first, second, third = [
                (await srv.call_tool("memory_remember", {"content": text}))["id"]
                for text in ("Service A.", "Service B.", "Service C.")
            ]
            added = await srv.call_tool(
                "memory_relation_add",
                {
                    "source_id": first[:8],
                    "target_id": second[:8],
                    "relation_type": "depends_on",
                    "valid_from": "2026-01-01T00:00:00Z",
                },
            )
            assert (added["source_id"], added["target_id"]) == (first, second)
            moved = await srv.call_tool(
                "memory_relation_supersede",
                {
                    "relation_id": added["id"],
                    "new_target_id": third[:8],
                    "effective_at": "2026-02-01T00:00:00Z",
                },
            )
            assert moved["current"]["target_id"] == third
            for memory_id, count in ((first, 2), (second, 1), (third, 1)):
                shown = await srv.call_tool(
                    "memory_relation_timeline", {"memory_id": memory_id[:8]}
                )
                assert shown["count"] == count
            everything = await srv.call_tool("memory_relation_timeline", {})
            assert everything["count"] == 2
        finally:
            await srv.close()

    asyncio.run(run_flow())


def test_forgetting_an_old_value_does_not_warn_about_the_one_that_replaced_it(
    tmp_path: Path,
) -> None:
    async def run_flow() -> None:
        srv = await V3StdioMCPServer.open(
            tmp_path / "forget.db", scope=SCOPE, allow_write=True
        )

        async def derive(content: str, *sources: str) -> str:
            made = await srv.call_tool(
                "memory_remember",
                {"content": content, "kind": "procedure", "source_ids": list(sources)},
            )
            return str(made["id"])

        try:
            old = await srv.call_tool(
                "memory_remember", {"content": "Port is 5000.", "kind": "fact"}
            )
            from_old = await derive("Open port 5000.", old["id"])
            new = await srv.call_tool(
                "memory_supersede",
                {
                    "memory_id": old["id"],
                    "content": "Port is 6000.",
                    "effective_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            await derive("Open port 6000.", new["id"])
            from_step = await derive("Test port 5000 after opening it.", from_old)

            forgotten = await srv.call_tool("memory_forget", {"memory_id": old["id"]})

            assert set(forgotten["affected_downstream_ids"]) == {from_old, from_step}
            assert forgotten["affected_downstream_total"] == 2
            # What to look at after an attack still includes the replacement.
            traced = await srv.call_tool(
                "memory_trace_downstream", {"memory_id": old["id"]}
            )
            assert new["id"] in traced["active_affected_ids"]
        finally:
            await srv.close()

    asyncio.run(run_flow())


def test_the_standalone_server_resolves_workspace_auto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The word itself as a workspace would mix the memories of every project."""
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    db = tmp_path / "auto.db"

    code = main(
        ["--db", str(db), "--workspace", "auto"],
        stdin=io.BytesIO(),
        stdout=io.BytesIO(),
    )

    assert code == 2
    assert "git repository" in capsys.readouterr().err
    assert not db.exists()


def test_a_long_history_shows_the_current_value_and_says_what_it_leaves_out(
    tmp_path: Path,
) -> None:
    db = tmp_path / "long.db"
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        record = memory.remember("v0", kind="fact", valid_from=start.isoformat())
        ids = [record.id]
        for version in range(1, 45):
            effective = (start + timedelta(hours=version)).isoformat()
            record = memory.supersede(record.id, f"v{version}", effective_at=effective)
            ids.append(record.id)

    def chain_of(version: int) -> list[dict[str, Any]]:
        reply = _mcp_wire(
            db, "memory_history", {"memory_id": ids[version]}, response_format="full"
        )
        chain: list[dict[str, Any]] = json.loads(reply["content"][0]["text"])[
            "revision_chain"
        ]
        return chain

    for asked, shown in (
        (0, [44, *range(18, -1, -1)]),
        (22, [44, *range(31, 12, -1)]),
        (44, [*range(44, 24, -1)]),
    ):
        chain = chain_of(asked)
        assert [node["content"] for node in chain] == [f"v{n}" for n in shown]
        assert chain[0]["status"] == "active"
        assert [node["id"] for node in chain if node["requested"]] == [ids[asked]]
        # Each gap is given on the version that it follows.
        gaps = {
            version: version - older - 1
            for version, older in zip(shown, [*shown[1:], -1], strict=True)
            if version - older > 1
        }
        assert {
            int(node["content"][1:]): node["older_omitted"]
            for node in chain
            if "older_omitted" in node
        } == gaps
        assert sum(gaps.values()) == 45 - 20


@pytest.mark.parametrize("change", ["supersede", "forget", "quarantine"])
def test_a_change_names_what_was_derived_from_an_earlier_value(
    tmp_path: Path, change: str
) -> None:
    """The note is marked out of date, so the one who made it so has to be told."""
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    async def run_flow() -> None:
        srv = await V3StdioMCPServer.open(
            tmp_path / "earlier.db", scope=SCOPE, allow_write=True, tools="all"
        )

        async def call(name: str, **arguments: Any) -> dict[str, Any]:
            reply: dict[str, Any] = await srv.call_tool(f"memory_{name}", arguments)
            return reply

        async def replace(memory_id: str, content: str, day: int) -> str:
            effective = (start + timedelta(days=day)).isoformat()
            made = await call(
                "supersede",
                memory_id=memory_id,
                content=content,
                effective_at=effective,
            )
            return str(made["id"])

        try:
            first = await call(
                "remember",
                content="Port is 1000.",
                kind="fact",
                valid_from=start.isoformat(),
            )
            note = await call(
                "remember",
                content="Open the port.",
                kind="procedure",
                source_ids=[first["id"]],
            )
            second = await replace(first["id"], "Port is 2000.", 1)
            third = await replace(second, "Port is 3000.", 2)
            await call("revalidate", memory_id=note["id"])
            before = await call("get", memory_id=note["id"])
            # Checked, and nothing to report.
            assert "source_revised_since_derivation" not in before
            assert "source_revision_checked" not in before and before["revalidated"]

            details = {
                "supersede": {"content": "Port is 4000."},
                "forget": {},
                "quarantine": {"reason": "unverified"},
            }[change]
            reply = await call(change, memory_id=third, **details)

            after = await call("get", memory_id=note["id"])
            assert after["source_revised_since_derivation"] is True
            assert reply["affected_downstream_ids"] == [note["id"]]
            assert reply["affected_downstream_total"] == 1

            # An old value that goes away changes nothing for the note.
            forgotten = await call("forget", memory_id=second)
            assert "affected_downstream_ids" not in forgotten
        finally:
            await srv.close()

    asyncio.run(run_flow())


def test_a_repeated_supersede_does_not_name_what_builds_on_the_new_value(
    tmp_path: Path,
) -> None:
    async def run_flow() -> None:
        srv = await V3StdioMCPServer.open(
            tmp_path / "repeat.db", scope=SCOPE, allow_write=True
        )
        try:
            old = await srv.call_tool(
                "memory_remember", {"content": "Port is 1000.", "kind": "fact"}
            )
            change = {
                "memory_id": old["id"],
                "content": "Port is 2000.",
                "effective_at": datetime.now(timezone.utc).isoformat(),
                "idempotency_key": "port-2000",
            }
            new = await srv.call_tool("memory_supersede", change)
            await srv.call_tool(
                "memory_remember",
                {
                    "content": "Open port 2000.",
                    "kind": "procedure",
                    "source_ids": [new["id"]],
                },
            )
            again = await srv.call_tool("memory_supersede", change)
            assert again["id"] == new["id"]
            assert "affected_downstream_ids" not in again
        finally:
            await srv.close()

    asyncio.run(run_flow())


def test_render_compact_search_tolerates_null_groups(tmp_path: Path) -> None:
    async def run_flow() -> None:
        srv = await V3StdioMCPServer.open(tmp_path / "null_groups.db", scope=SCOPE)
        try:
            for payload in (
                {"results": [], "later_related": None},
                {"results": None, "later_related": None},
            ):
                rendered = await srv.render_compact_search(payload)
                assert "<<<UNTRUSTED_STORED_CONTENT:SEARCH>>>" in rendered
                assert "<<<END_UNTRUSTED_STORED_CONTENT>>>" in rendered
        finally:
            await srv.close()

    asyncio.run(run_flow())

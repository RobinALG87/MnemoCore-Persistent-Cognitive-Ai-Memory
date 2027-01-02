"""Release checks for storage and read-only clients."""

import io
import json
import sqlite3
from contextlib import closing

import pytest

from mnemocore import MemoryScope, SyncAgentMemory
from mnemocore.agent_memory import (
    AgentMemory,
    MemoryConflictError,
    MemoryKind,
    MemoryNotFoundError,
    StorageError,
)
from mnemocore.hybrid import HybridMemoryRuntime
from mnemocore.hybrid.plans import CognitivePlan, ProposedMemory
from mnemocore.mcp.v3_stdio import V3StdioMCPServer

SCOPE = MemoryScope(user_id="local", agent_id="test")


@pytest.mark.asyncio
async def test_readonly_cannot_request_hidden_text(tmp_path):
    db = tmp_path / "store.db"
    async with await AgentMemory.open(db, scope=SCOPE) as mem:
        hidden = await mem.remember("A removed observation.")
        await mem.forget(hidden.id)
        review = await mem.remember("An observation awaiting review.")
        await mem.quarantine(review.id, reason="offline review")
    server = await V3StdioMCPServer.open(db, scope=SCOPE)
    try:
        schema = next(t for t in server.list_tools() if t["name"] == "memory_get")
        for record, flag in [
            (hidden, "include_forgotten"),
            (review, "include_quarantined"),
        ]:
            assert flag not in schema["inputSchema"]["properties"]
            with pytest.raises((ValueError, MemoryNotFoundError)):
                await server.call_tool(
                    "memory_get", {"memory_id": record.id, flag: "true"}
                )
            with pytest.raises(MemoryNotFoundError):
                await server.call_tool("memory_history", {"memory_id": record.id})
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_lineage_and_plan_share_a_transaction(tmp_path):
    db = tmp_path / "store.db"
    async with await AgentMemory.open(db, scope=SCOPE) as mem:
        source = await mem.remember("Source observation.")
        proposal = ProposedMemory(
            "Local summary.",
            MemoryKind.SUMMARY,
            "worker",
            0.9,
            source_memory_ids=(source.id,),
        )
        plan = CognitivePlan(
            scope=SCOPE, provenance="worker", confidence=0.9, proposals=(proposal,)
        )
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("""CREATE TRIGGER reject_lineage BEFORE INSERT ON memory_relations
                        BEGIN SELECT RAISE(ABORT, 'lineage unavailable'); END""")
        runtime = HybridMemoryRuntime(mem, scope=SCOPE)
        with pytest.raises(StorageError, match="lineage unavailable"):
            await runtime.apply(plan)
        assert [row.id for row in await mem.list()] == [source.id]


@pytest.mark.parametrize(
    "change",
    [
        "status='forgotten'",
        "confidence=0.125",
        "valid_to='2031-02-01T00:00:00Z'",
        "kind='summary'",
        "lifecycle",
        "missing",
    ],
)
def test_verify_detects_projection_drift(tmp_path, change):
    db = tmp_path / "store.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        record = mem.remember("A local sample.")
        assert mem.verify_commitments().valid
        with closing(sqlite3.connect(db)) as conn, conn:
            if change == "missing":
                conn.execute("DELETE FROM memories")
            elif change == "lifecycle":
                conn.execute("UPDATE memory_lifecycle SET status='forgotten'")
            else:
                conn.execute("UPDATE memories SET " + change)
        result = mem.verify_commitments()
        assert not result.valid
        assert record.id in result.projection_mismatched_ids


@pytest.mark.asyncio
async def test_default_supersede_time_is_reused_on_retry(tmp_path):
    from mnemocore._surface import supersede_memory

    async with await AgentMemory.open(tmp_path / "store.db", scope=SCOPE) as mem:
        source = await mem.remember("A.", kind=MemoryKind.FACT)
        first = await supersede_memory(mem, source.id, "B.", idempotency_key="key")
        retry = await supersede_memory(mem, source.id, "B.", idempotency_key="key")
        assert retry.id == first.id
        with pytest.raises(MemoryConflictError):
            await supersede_memory(mem, source.id, "C.", idempotency_key="key")


def test_strict_cli_rejects_unanchored_import(tmp_path):
    from mnemocore.cli.v3_cli import main

    scope = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
    with SyncAgentMemory.open(tmp_path / "source.db", scope=scope) as mem:
        mem.remember("A sample.")
        bundle = mem.export_bundle()
    db = tmp_path / "target.db"
    with SyncAgentMemory.open(db, scope=scope) as mem:
        mem.import_bundle(bundle)
    args = ["--db", str(db), "--json", "verify"]
    assert main(args, stdout=io.StringIO()) == 0
    out = io.StringIO()
    assert main([*args, "--strict"], stdout=out) == 1
    assert json.loads(out.getvalue())["strict_valid"] is False


def test_reuse_with_different_content_is_a_conflict(tmp_path):
    with SyncAgentMemory.open(tmp_path / "store.db", scope=SCOPE) as mem:
        first = mem.remember("Original.", idempotency_key="a")
        assert mem.remember("Original.", idempotency_key="a").id == first.id
        with pytest.raises(MemoryConflictError):
            mem.remember("Other.", idempotency_key="a")
        mem.remember_derived(
            "Summary.", source_memory_ids=[first.id], idempotency_key="b"
        )
        with pytest.raises(MemoryConflictError):
            mem.remember_derived(
                "Changed.", source_memory_ids=[first.id], idempotency_key="b"
            )
        with pytest.raises(MemoryConflictError):
            mem.remember_derived(
                "Summary.",
                source_memory_ids=[first.id],
                idempotency_key="b",
                origin="other",
            )

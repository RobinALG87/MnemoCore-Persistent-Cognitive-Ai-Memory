"""Tests for first-class bitemporal relations API across Python, CLI, and MCP (P1-6)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryConflictError,
    MemoryNotFoundError,
    MemoryScope,
    SyncAgentMemory,
    ValidationError,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.cli.v3_cli import main as cli_main
from mnemocore.hybrid import HybridMemoryRuntime
from mnemocore.mcp.v3_stdio import V3StdioMCPServer


def _scope(user: str = "u1") -> MemoryScope:
    return MemoryScope(tenant_id="rel", user_id=user, agent_id="a1", project_id="p1")


def test_bitemporal_relations_idempotent_add_invalidate_supersede_timeline_and_erase(
    tmp_path: Path,
) -> None:
    scope = _scope("alice")
    other_scope = _scope("bob")
    db = tmp_path / "rel.db"
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=10)
    t2 = t0 + timedelta(days=20)
    t3 = t0 + timedelta(days=30)

    with SyncAgentMemory.open(db, scope=other_scope) as mem_b:
        foreign_mem = mem_b.remember("Foreign target service")

    with SyncAgentMemory.open(db, scope=scope) as mem:
        svc = mem.remember("Billing service")
        db_old = mem.remember("Postgres 15 primary")
        db_new = mem.remember("Postgres 16 primary")

        # Cross-scope endpoint must fail closed.
        with pytest.raises((MemoryNotFoundError, ValidationError)):
            mem.add_relation(svc.id, foreign_mem.id, "depends_on")

        # Self-loop must be rejected.
        with pytest.raises(ValidationError):
            mem.add_relation(svc.id, svc.id, "depends_on")

        # System-managed relation types cannot be authored manually.
        with pytest.raises(ValidationError):
            mem.add_relation(svc.id, db_old.id, "supersedes")

        # Invalid half-open interval (valid_from >= valid_to) rejected.
        with pytest.raises(ValidationError):
            mem.add_relation(
                svc.id,
                db_old.id,
                "depends_on",
                valid_from=t2.isoformat(),
                valid_to=t1.isoformat(),
            )

        # Idempotent add_relation: repeated identical call returns same ID, 1 audit entry.
        r1 = mem.add_relation(
            svc.id,
            db_old.id,
            "depends_on",
            valid_from=t0.isoformat(),
            confidence=0.9,
        )
        chain_after_first = mem.verify_chain()
        assert chain_after_first.valid is True
        r1_dup = mem.add_relation(
            svc.id,
            db_old.id,
            "depends_on",
            valid_from=t0.isoformat(),
            confidence=0.9,
        )
        assert r1_dup.id == r1.id
        assert mem.verify_chain().entry_count == chain_after_first.entry_count

        # Atomic supersede_relation at shared half-open boundary t1:
        # old -> [t0, t1), new -> [t1, None)
        old_closed, new_rel = mem.supersede_relation(
            r1.id,
            new_target_id=db_new.id,
            effective_at=t1.isoformat(),
            confidence=0.95,
        )
        assert old_closed.id == r1.id
        assert old_closed.valid_to == t1
        assert new_rel.source_id == svc.id
        assert new_rel.target_id == db_new.id
        assert new_rel.valid_from == t1
        assert new_rel.valid_to is None

        # Cannot supersede an already-closed relation at t2 > valid_to.
        with pytest.raises(MemoryConflictError):
            mem.supersede_relation(
                r1.id,
                new_target_id=db_new.id,
                effective_at=t2.isoformat(),
            )

        # Half-open point-in-time queries:
        at_t0 = mem.relation_timeline(memory_id=svc.id, valid_at=t0.isoformat())
        assert [r.id for r in at_t0] == [r1.id]

        at_t1 = mem.relation_timeline(memory_id=svc.id, valid_at=t1.isoformat())
        assert [r.id for r in at_t1] == [new_rel.id]

        # Paginated full timeline returns both in chronological order.
        page1 = mem.relation_timeline(memory_id=svc.id, limit=1, offset=0)
        page2 = mem.relation_timeline(memory_id=svc.id, limit=1, offset=1)
        assert [r.id for r in page1] == [r1.id]
        assert [r.id for r in page2] == [new_rel.id]

        # Invalidate new_rel at t2; at t3 nothing is active.
        inv = mem.invalidate_relation(new_rel.id, effective_at=t2.isoformat())
        assert inv.valid_to == t2
        assert mem.relation_timeline(memory_id=svc.id, valid_at=t3.isoformat()) == ()

        # Audit chain and commitments stay valid throughout.
        assert mem.verify_chain().valid is True
        assert mem.verify_commitments().valid is True

        # Physical erase of target memory scrubs its relations cleanly and keeps chain valid.
        mem.erase([db_new.id])
        remaining = mem.relation_timeline(memory_id=svc.id)
        assert all(r.target_id != db_new.id for r in remaining)
        assert mem.verify_chain().valid is True


def test_bitemporal_relations_cli_and_mcp_surfaces(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scope = _scope("cli_mcp")
    db = tmp_path / "surfaces.db"
    t0 = "2026-06-01T00:00:00+00:00"
    t1 = "2026-06-15T00:00:00+00:00"

    with SyncAgentMemory.open(db, scope=scope) as mem:
        m_a = mem.remember("Service A")
        m_b = mem.remember("Service B")
        m_c = mem.remember("Service C")

    base_args = [
        "--db",
        str(db),
        "--tenant",
        scope.tenant_id,
        "--user",
        scope.user_id,
        "--agent",
        scope.agent_id,
        "--workspace",
        scope.project_id or "",
    ]
    # CLI add -> supersede -> timeline -> invalidate
    assert (
        cli_main(
            [
                *base_args,
                "relation",
                "add",
                m_a.id,
                m_b.id,
                "calls",
                "--valid-from",
                t0,
                "--json",
            ]
        )
        == 0
    )
    rel_added = json.loads(capsys.readouterr().out)
    rel_id = rel_added["id"]

    assert (
        cli_main(
            [
                *base_args,
                "relation",
                "supersede",
                rel_id,
                "--new-target",
                m_c.id,
                "--effective-at",
                t1,
                "--json",
            ]
        )
        == 0
    )
    sup_out = json.loads(capsys.readouterr().out)
    assert sup_out["previous"]["valid_to"] == t1
    assert sup_out["current"]["target_id"] == m_c.id

    assert (
        cli_main(
            [
                *base_args,
                "relation",
                "timeline",
                "--memory-id",
                m_a.id,
                "--valid-at",
                t1,
                "--json",
            ]
        )
        == 0
    )
    tl_out = json.loads(capsys.readouterr().out)
    assert len(tl_out["relations"]) == 1
    assert tl_out["relations"][0]["target_id"] == m_c.id

    # MCP read-only server exposes memory_relation_timeline but NOT write relation tools!
    async def _check_mcp() -> None:
        store = await SQLiteMemoryStore.open(db)
        try:
            amem = AgentMemory(store, scope)
            rt = HybridMemoryRuntime(amem, scope=scope)
            ro = V3StdioMCPServer(amem, rt, scope=scope, allow_write=False, tools="all")
            ro_tools = await ro.handle_message(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
            )
            assert ro_tools is not None
            ro_names = {t["name"] for t in ro_tools["result"]["tools"]}
            assert "memory_relation_timeline" in ro_names
            assert "memory_relation_add" not in ro_names
            assert "memory_relation_invalidate" not in ro_names
            assert "memory_relation_supersede" not in ro_names

            # Read-only timeline works
            tl_resp = await ro.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_relation_timeline",
                        "arguments": {"memory_id": m_a.id, "valid_at": t1},
                    },
                }
            )
            assert tl_resp is not None and not tl_resp["result"].get("isError")

            # Write-enabled server supports add/invalidate/supersede
            rw = V3StdioMCPServer(amem, rt, scope=scope, allow_write=True, tools="all")
            rw_tools = await rw.handle_message(
                {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}
            )
            assert rw_tools is not None
            rw_names = {t["name"] for t in rw_tools["result"]["tools"]}
            assert {
                "memory_relation_add",
                "memory_relation_invalidate",
                "memory_relation_supersede",
                "memory_relation_timeline",
            } <= rw_names
        finally:
            await store.close()

    asyncio.run(_check_mcp())


def test_rebuild_preserves_user_relations_and_their_lifecycle(tmp_path: Path) -> None:
    """relation_* ledger events must not make rebuild() fail or drop the edges."""
    from mnemocore.agent_memory import SyncAgentMemory

    scope = _scope()
    with SyncAgentMemory.open(tmp_path / "rebuild.db", scope=scope) as mem:
        a = mem.remember("alpha fact")
        b = mem.remember("beta fact")
        c = mem.remember("gamma fact")
        added = mem.add_relation(a.id, b.id, "related_to")
        _closed, _opened = mem.supersede_relation(
            added.id,
            new_target_id=c.id,
            effective_at=datetime.now(timezone.utc) + timedelta(seconds=1),
        )
        other = mem.add_relation(b.id, c.id, "mentions")
        mem.invalidate_relation(
            other.id, effective_at=datetime.now(timezone.utc) + timedelta(seconds=1)
        )
        before = [r.to_dict() for r in mem.relation_timeline()]

        mem.rebuild()

        assert [r.to_dict() for r in mem.relation_timeline()] == before
        assert len(before) == 3
        mem.erase([c.id], cascade=False)
        mem.rebuild()
        assert mem.verify_chain().valid is True

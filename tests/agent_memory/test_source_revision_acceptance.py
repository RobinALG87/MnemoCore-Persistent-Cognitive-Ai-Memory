"""Acceptance scenarios for skipped ids and read-time source-revision staleness.

One end-to-end test per acceptance criterion of the feature, written against
the public API only (``SyncAgentMemory`` and the ``mnemocore-mcp`` stdio
server). The more granular unit tests live in ``test_source_revision.py`` and
``tests/integrations/test_source_revision_surfaces.py``; some overlap with
them is intentional, so these scenarios read as a specification on their own.

Story: service "Atlas" listens on a port. A FACT is summarized with
``remember_derived`` into a SUMMARY shift handoff, and the handoff into a
PROCEDURE checklist. Ports are arbitrary high numbers so nothing can depend on
a guessable default such as 8080. Timestamps are fixed constants; no test
sleeps or reads the clock.
"""

from __future__ import annotations

import io
import json
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    SOURCE_REVISED_MARKER,
    ContextItem,
    ContextPack,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    SourceRevision,
    SyncAgentMemory,
    extract_provenance,
    render_context_item,
)
from mnemocore.agent_memory.context import SOURCE_UNAVAILABLE_MARKER
from mnemocore.mcp import v3_stdio

# The scope ``mnemocore-mcp --workspace ops`` resolves to, so scenario 7 can
# open the same database through the MCP server.
SCOPE = MemoryScope(
    tenant_id="local", user_id="default", agent_id="default", project_id="ops"
)
MCP_SCOPE_ARGS = ("--workspace", "ops")

ATLAS_PORT = 47319
DETOUR_PORT = 51842
FIRST_REVISION_AT = "2026-12-01T00:00:00Z"
SECOND_REVISION_AT = "2026-12-02T00:00:00Z"
THIRD_REVISION_AT = "2026-12-03T00:00:00Z"
ROOMY_BUDGET = 4000
LEVELS = ("core", "working", "procedural", "episodic", "semantic")


@dataclass(frozen=True)
class Chain:
    """FACT -> SUMMARY handoff -> PROCEDURE checklist for one service."""

    fact: MemoryRecord
    handoff: MemoryRecord
    checklist: MemoryRecord


def _fact_text(service: str, port: int) -> str:
    # Deliberately longer than the handoff so a budget sized for the handoff
    # can never also admit the fact (scenario 2, depth 1).
    return (
        f"{service} service listens on port {port} behind the internal load "
        "balancer in the primary region"
    )


def _remember_chain(memory: SyncAgentMemory, service: str, port: int) -> Chain:
    fact = memory.remember(_fact_text(service, port), kind=MemoryKind.FACT)
    handoff = memory.remember_derived(
        f"Handoff: {service} on {port}", source_memory_ids=[fact.id]
    )
    checklist = memory.remember_derived(
        f"Checklist: probe {service} on {port} before deploy",
        source_memory_ids=[handoff.id],
        kind=MemoryKind.PROCEDURE,
    )
    return Chain(fact, handoff, checklist)


def _supersede_aba(memory: SyncAgentMemory, fact: MemoryRecord) -> MemoryRecord:
    """Move the fact 47319 -> 51842 -> 47319; the final text equals the original."""
    detour = memory.supersede(
        fact.id,
        _fact_text("Atlas", DETOUR_PORT),
        effective_at=FIRST_REVISION_AT,
    )
    current = memory.supersede(detour.id, fact.content, effective_at=SECOND_REVISION_AT)
    assert current.content == fact.content
    assert current.id != fact.id
    return current


def _items(pack: ContextPack) -> Iterator[ContextItem]:
    for level in LEVELS:
        yield from getattr(pack, level)


def _selected(pack: ContextPack) -> dict[str, ContextItem]:
    return {item.receipt.memory_id: item for item in _items(pack)}


def _tokens(memory: SyncAgentMemory, query: str, memory_id: str) -> int:
    """The pack's own token estimate for *memory_id*, read from a roomy compile."""
    pack = memory.compile_context(query, token_budget=ROOMY_BUDGET)
    return _selected(pack)[memory_id].receipt.estimated_tokens


def _assert_flagged(item: ContextItem, *stale_ids: str, removed: bool = False) -> None:
    assert item.source_revised_since_derivation is True
    assert item.stale_source_ids == tuple(sorted(stale_ids))
    if removed:
        assert item.unavailable_source_ids == tuple(sorted(stale_ids))
        assert render_context_item(item) == (
            f"{SOURCE_REVISED_MARKER} {SOURCE_UNAVAILABLE_MARKER} {item.content}"
        )
    else:
        assert item.unavailable_source_ids == ()
        assert render_context_item(item) == f"{SOURCE_REVISED_MARKER} {item.content}"


def _assert_clean(item: ContextItem) -> None:
    assert item.source_revised_since_derivation is False
    assert item.stale_source_ids == ()
    assert render_context_item(item) == item.content


@pytest.fixture
def memory(tmp_path: Path) -> Iterator[SyncAgentMemory]:
    with SyncAgentMemory.open(tmp_path / "acceptance.db", scope=SCOPE) as client:
        yield client


# ---------------------------------------------------------------------------
# 1. Budget-skipped memories are reported, not silently dropped
# ---------------------------------------------------------------------------


def test_1_oversized_memory_is_reported_in_skipped_ids_until_the_budget_fits(
    memory: SyncAgentMemory,
) -> None:
    pointer = memory.remember("Atlas runbook lives in the ops wiki")
    oversized = memory.remember(
        "Atlas runbook: "
        + " ".join(
            f"step {n} drains shard {n} and verifies its replica." for n in range(60)
        )
    )

    tight = memory.compile_context("Atlas runbook", token_budget=64)

    assert pointer.id in _selected(tight)
    assert oversized.id not in _selected(tight)
    assert tight.skipped_ids == (oversized.id,)

    roomy = memory.compile_context("Atlas runbook", token_budget=ROOMY_BUDGET)

    assert {pointer.id, oversized.id} <= set(_selected(roomy))
    assert roomy.skipped_ids == ()


# ---------------------------------------------------------------------------
# 2. Depth-1 and depth-2 ABA supersession, independent of the token budget
# ---------------------------------------------------------------------------


def test_2_aba_supersession_flags_handoff_and_checklist_even_when_ancestors_miss_the_budget(
    memory: SyncAgentMemory,
) -> None:
    atlas = _remember_chain(memory, "Atlas", ATLAS_PORT)
    current = _supersede_aba(memory, atlas.fact)
    query = f"Atlas {ATLAS_PORT}"
    # Every id on the lineage, including each revision of the root fact.
    lineage_ids = {atlas.fact.id, atlas.handoff.id, current.id}

    # Depth 2: only the checklist fits. Its parent handoff and the root fact
    # (any revision) are not in the pack, yet the checklist is flagged.
    checklist_tokens = _tokens(memory, query, atlas.checklist.id)
    depth_two = memory.compile_context(query, token_budget=checklist_tokens)
    selected = _selected(depth_two)
    assert set(selected) == {atlas.checklist.id}
    assert lineage_ids.isdisjoint(selected)
    assert {atlas.handoff.id, current.id} <= set(depth_two.skipped_ids)
    _assert_flagged(selected[atlas.checklist.id], atlas.fact.id)

    # Depth 1: the handoff fits, but no revision of the fact it summarizes does.
    handoff_tokens = _tokens(memory, query, atlas.handoff.id)
    depth_one = memory.compile_context(
        query, token_budget=checklist_tokens + handoff_tokens
    )
    selected = _selected(depth_one)
    assert set(selected) == {atlas.checklist.id, atlas.handoff.id}
    assert {atlas.fact.id, current.id}.isdisjoint(selected)
    assert current.id in depth_one.skipped_ids
    _assert_flagged(selected[atlas.handoff.id], atlas.fact.id)
    _assert_flagged(selected[atlas.checklist.id], atlas.fact.id)

    # With room for everything both stay visible and flagged; the re-asserted
    # fact itself is a fresh revision, not a derived memory.
    roomy = _selected(memory.compile_context(query, token_budget=ROOMY_BUDGET))
    _assert_flagged(roomy[atlas.handoff.id], atlas.fact.id)
    _assert_flagged(roomy[atlas.checklist.id], atlas.fact.id)
    _assert_clean(roomy[current.id])


# ---------------------------------------------------------------------------
# 3. Control: an unrelated service changing does not flag Atlas
# ---------------------------------------------------------------------------


def test_3_bravo_supersession_does_not_flag_the_atlas_chain(
    memory: SyncAgentMemory,
) -> None:
    atlas = _remember_chain(memory, "Atlas", ATLAS_PORT)
    bravo = _remember_chain(memory, "Bravo", DETOUR_PORT)
    memory.supersede(
        bravo.fact.id,
        _fact_text("Bravo", ATLAS_PORT),
        effective_at=FIRST_REVISION_AT,
    )

    selected = _selected(
        memory.compile_context(f"Atlas {ATLAS_PORT}", token_budget=ROOMY_BUDGET)
    )
    _assert_clean(selected[atlas.handoff.id])
    _assert_clean(selected[atlas.checklist.id])

    verdicts = memory.source_revisions(
        [atlas.handoff.id, atlas.checklist.id, bravo.checklist.id]
    )
    assert verdicts[atlas.handoff.id] == SourceRevision(memory_id=atlas.handoff.id)
    assert verdicts[atlas.checklist.id] == SourceRevision(memory_id=atlas.checklist.id)
    # The control is sensitive: the Bravo chain itself is flagged.
    assert verdicts[bravo.checklist.id].stale_source_ids == (bravo.fact.id,)


# ---------------------------------------------------------------------------
# 4. Control: swapping arbitrary ports is caught by ids, not by text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("atlas_port", "bravo_port"),
    [(47319, 51842), (39017, 60443), (52981, 33107)],
)
def test_4_arbitrary_port_swap_flags_both_chains_by_their_own_root(
    memory: SyncAgentMemory, atlas_port: int, bravo_port: int
) -> None:
    atlas = _remember_chain(memory, "Atlas", atlas_port)
    bravo = _remember_chain(memory, "Bravo", bravo_port)
    memory.supersede(
        atlas.fact.id,
        _fact_text("Atlas", bravo_port),
        effective_at=FIRST_REVISION_AT,
    )
    memory.supersede(
        bravo.fact.id,
        _fact_text("Bravo", atlas_port),
        effective_at=FIRST_REVISION_AT,
    )

    verdicts = memory.source_revisions(
        [
            atlas.handoff.id,
            atlas.checklist.id,
            bravo.handoff.id,
            bravo.checklist.id,
        ]
    )
    for chain in (atlas, bravo):
        for note in (chain.handoff, chain.checklist):
            assert verdicts[note.id] == SourceRevision(
                memory_id=note.id,
                source_revised_since_derivation=True,
                stale_source_ids=(chain.fact.id,),
            )
    # No well-known port appears anywhere the verdict could have looked.
    for chain in (atlas, bravo):
        for record in (chain.fact, chain.handoff, chain.checklist):
            assert "8080" not in record.content


# ---------------------------------------------------------------------------
# 5. revalidate() clears exactly one note, never launders trust, re-triggers
# ---------------------------------------------------------------------------


def test_5_revalidate_clears_only_the_revalidated_note_and_retriggers(
    memory: SyncAgentMemory,
) -> None:
    atlas = _remember_chain(memory, "Atlas", ATLAS_PORT)
    sibling = memory.remember_derived(
        atlas.checklist.content,
        source_memory_ids=[atlas.handoff.id],
        kind=MemoryKind.PROCEDURE,
    )
    assert sibling.id != atlas.checklist.id
    assert sibling.content == atlas.checklist.content
    current = _supersede_aba(memory, atlas.fact)

    before = memory.get(atlas.checklist.id)
    before_provenance = extract_provenance(before)
    assert before_provenance is not None
    assert memory.verify_chain().valid is True
    assert memory.verify_commitments().valid is True

    result = memory.revalidate(
        atlas.checklist.id, reason="probed 47319 by hand", actor="ops-oncall"
    )

    assert result == SourceRevision(memory_id=atlas.checklist.id, revalidated=True)
    verdicts = memory.source_revisions([atlas.checklist.id, sibling.id])
    assert verdicts[atlas.checklist.id] == SourceRevision(
        memory_id=atlas.checklist.id, revalidated=True
    )
    assert verdicts[sibling.id].source_revised_since_derivation is True
    assert verdicts[sibling.id].revalidated is False

    selected = _selected(
        memory.compile_context(f"Atlas {ATLAS_PORT}", token_budget=ROOMY_BUDGET)
    )
    _assert_clean(selected[atlas.checklist.id])
    _assert_flagged(selected[sibling.id], atlas.fact.id)

    # The memory itself, its trust and its attestation are untouched.
    after = memory.get(atlas.checklist.id)
    assert after == before
    after_provenance = extract_provenance(after)
    assert after_provenance == before_provenance
    assert after_provenance is not None
    assert after_provenance.source_trust is before_provenance.source_trust
    assert after_provenance.attested is before_provenance.attested
    assert memory.verify_chain().valid is True
    assert memory.verify_commitments().valid is True

    # Superseding the root fact again re-triggers the revalidated note.
    memory.supersede(
        current.id,
        _fact_text("Atlas", DETOUR_PORT),
        effective_at=THIRD_REVISION_AT,
    )
    retriggered = memory.source_revisions([atlas.checklist.id])[atlas.checklist.id]
    assert retriggered.source_revised_since_derivation is True
    assert retriggered.stale_source_ids == (atlas.fact.id,)
    assert retriggered.revalidated is False
    assert memory.verify_chain().valid is True
    assert memory.verify_commitments().valid is True


# ---------------------------------------------------------------------------
# 6. A quarantined ancestor flags its descendants at pack time
# ---------------------------------------------------------------------------


def test_6_quarantined_ancestor_flags_descendants_which_stay_visible(
    memory: SyncAgentMemory,
) -> None:
    atlas = _remember_chain(memory, "Atlas", ATLAS_PORT)
    query = f"Atlas {ATLAS_PORT}"
    before = _selected(memory.compile_context(query, token_budget=ROOMY_BUDGET))
    _assert_clean(before[atlas.handoff.id])
    _assert_clean(before[atlas.checklist.id])

    memory.quarantine(atlas.fact.id, reason="poisoned port record")

    after = _selected(memory.compile_context(query, token_budget=ROOMY_BUDGET))
    assert atlas.fact.id not in after
    _assert_flagged(after[atlas.handoff.id], atlas.fact.id, removed=True)
    _assert_flagged(after[atlas.checklist.id], atlas.fact.id, removed=True)


# ---------------------------------------------------------------------------
# 7. MCP: read-only surfaces staleness without writing; revalidate needs writes
# ---------------------------------------------------------------------------


def _call(name: str, arguments: Mapping[str, Any], req_id: int) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": dict(arguments)},
    }


def _list_tools(req_id: int) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "method": "tools/list"}


def _run_mcp(
    db: Path, requests: Sequence[Mapping[str, Any]], *flags: str
) -> list[dict[str, Any]]:
    stdin = io.BytesIO(b"".join(json.dumps(r).encode() + b"\n" for r in requests))
    stdout = io.BytesIO()
    exit_code = v3_stdio.main(
        [
            "--db",
            str(db),
            "--tools",
            "all",
            "--response-format",
            "full",
            *MCP_SCOPE_ARGS,
            *flags,
        ],
        stdin=stdin,
        stdout=stdout,
    )
    assert exit_code == 0
    responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line]
    assert [r["id"] for r in responses] == [r["id"] for r in requests]
    return responses


def _structured(response: Mapping[str, Any]) -> dict[str, Any]:
    assert response["result"]["isError"] is False, response
    return response["result"]["structuredContent"]


def _tool_names(response: Mapping[str, Any]) -> set[str]:
    return {tool["name"] for tool in response["result"]["tools"]}


def _row_counts(db: Path) -> dict[str, int]:
    uri = f"{db.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            )
        ]
        return {
            table: conn.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
            for table in tables
        }


def test_7_mcp_read_only_surfaces_staleness_and_revalidate_requires_allow_write(
    tmp_path: Path,
) -> None:
    db = tmp_path / "mcp.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        atlas = _remember_chain(memory, "Atlas", ATLAS_PORT)
        _supersede_aba(memory, atlas.fact)
    stale = (True, [atlas.fact.id], False)

    def verdict(payload: Mapping[str, Any]) -> tuple[bool, list[str], bool]:
        return (
            payload["source_revised_since_derivation"],
            payload["stale_source_ids"],
            payload["revalidated"],
        )

    before = _row_counts(db)
    read_only = _run_mcp(
        db,
        [
            _list_tools(1),
            _call("memory_get", {"memory_id": atlas.handoff.id}, 2),
            _call("memory_get", {"memory_id": atlas.checklist.id}, 3),
            _call("memory_compile_cache_context", {"query": "Atlas probe deploy"}, 4),
            _call("memory_revalidate", {"memory_id": atlas.checklist.id}, 5),
        ],
    )

    assert "memory_revalidate" not in _tool_names(read_only[0])
    assert verdict(_structured(read_only[1])) == stale
    assert verdict(_structured(read_only[2])) == stale
    compiled = _structured(read_only[3])
    assert {atlas.handoff.id, atlas.checklist.id} <= set(compiled["source_revised_ids"])
    assert SOURCE_REVISED_MARKER in compiled["full_prompt"]
    assert read_only[4]["error"]["code"] == -32601
    assert _row_counts(db) == before

    writable = _run_mcp(
        db,
        [
            _list_tools(1),
            _call(
                "memory_revalidate",
                {"memory_id": atlas.checklist.id, "reason": "re-probed"},
                2,
            ),
            _call("memory_get", {"memory_id": atlas.checklist.id}, 3),
            _call("memory_get", {"memory_id": atlas.handoff.id}, 4),
        ],
        "--allow-write",
    )

    assert "memory_revalidate" in _tool_names(writable[0])
    assert verdict(_structured(writable[1])) == (False, [], True)
    assert verdict(_structured(writable[2])) == (False, [], True)
    assert verdict(_structured(writable[3])) == stale
    after = _row_counts(db)
    assert after == {**before, "audit_journal": before["audit_journal"] + 1}
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        assert memory.verify_chain().valid is True
        assert memory.verify_commitments().valid is True

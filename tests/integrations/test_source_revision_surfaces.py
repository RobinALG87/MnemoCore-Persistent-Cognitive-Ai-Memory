"""Source-revision staleness and skipped ids on the CLI, MCP and shared serializers.

Scenario (deterministic, no guessable ports): the Atlas fact (port 47319) is
summarized into a handoff, the handoff into a checklist, and the fact is then
superseded twice so its text returns to the original value (ABA).  An
unrelated Bravo fact is superseded as a control.
"""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mnemocore import _surface
from mnemocore.agent_memory import (
    MemoryKind,
    MemoryScope,
    MemoryWrite,
    SyncAgentMemory,
)
from mnemocore.agent_memory.cache_context import MAX_REPORTED_SKIPPED_IDS
from mnemocore.agent_memory.context import (
    REVIEW_STALE_MARKER,
    REVIEW_STALE_PLACEHOLDER,
    SOURCE_REVISED_MARKER,
    SOURCE_REVISED_PLACEHOLDER,
)
from mnemocore.agent_memory.models import SourceRevision
from mnemocore.agent_memory.observation import OBSERVATION_SCHEMA
from mnemocore.agent_memory.sqlite_observation import MAX_OBSERVATION_IDS
from mnemocore.cli import v3_cli
from mnemocore.hybrid.contracts import HybridRecallResult
from mnemocore.mcp import v3_stdio

SCOPE = MemoryScope(
    tenant_id="local", user_id="default", agent_id="default", project_id="ops"
)
SCOPE_ARGS = ["--workspace", "ops"]
STALENESS_KEYS = (
    "source_revised_since_derivation",
    "stale_source_ids",
    "revalidated",
    "unavailable_source_ids",
    "eligibility_changed_since_review",
    "review_current",
)


@dataclass(frozen=True)
class Chain:
    db: Path
    fact: str
    handoff: str
    checklist: str
    bravo: str


@pytest.fixture
def chain(tmp_path: Path) -> Chain:
    db = tmp_path / "chain.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        fact = memory.remember("Atlas listens on port 47319.", kind=MemoryKind.FACT)
        bravo = memory.remember("Bravo listens on port 51842.", kind=MemoryKind.FACT)
        handoff = memory.remember_derived(
            "Handoff: Atlas service is reachable on port 47319.",
            source_memory_ids=[fact.id],
        )
        checklist = memory.remember_derived(
            "Checklist: open firewall port 47319 for Atlas.",
            source_memory_ids=[handoff.id],
            kind=MemoryKind.PROCEDURE,
        )
        moved = memory.supersede(
            fact.id,
            "Atlas listens on port 51842.",
            effective_at="2026-12-18T10:00:00Z",
        )
        memory.supersede(
            moved.id,
            "Atlas listens on port 47319.",
            effective_at="2026-12-18T11:00:00Z",
        )
        memory.supersede(
            bravo.id,
            "Bravo listens on port 47320.",
            effective_at="2026-12-18T10:30:00Z",
        )
    return Chain(db, fact.id, handoff.id, checklist.id, bravo.id)


def _call(name: str, arguments: Mapping[str, Any], req_id: int) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": dict(arguments)},
    }


def _run_mcp(
    db: Path, requests: Sequence[Mapping[str, Any]], *flags: str
) -> list[dict[str, Any]]:
    stdin = io.BytesIO(
        b"".join(json.dumps(r).encode("utf-8") + b"\n" for r in requests)
    )
    stdout = io.BytesIO()
    assert (
        v3_stdio.main(
            [
                "--db",
                str(db),
                "--tools",
                "all",
                "--response-format",
                "full",
                *SCOPE_ARGS,
                *flags,
            ],
            stdin=stdin,
            stdout=stdout,
        )
        == 0
    )
    responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line]
    assert [r["id"] for r in responses] == [r["id"] for r in requests]
    return responses


def _structured(response: Mapping[str, Any]) -> dict[str, Any]:
    result = response["result"]
    assert result["isError"] is False, result
    return result["structuredContent"]


def _tool_error(response: Mapping[str, Any]) -> str:
    result = response["result"]
    assert result["isError"] is True, result
    return result["content"][0]["text"]


def _listed_tools(response: Mapping[str, Any]) -> set[str]:
    return {tool["name"] for tool in response["result"]["tools"]}


def _snapshot(db: Path) -> dict[str, list[tuple[Any, ...]]]:
    """Every row of every table, read through a read-only connection.

    Compared logically rather than as file bytes: merely opening and closing a
    store already rewrites SQLite header bytes, with or without this feature.
    """
    with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            )
        ]
        return {
            table: sorted(conn.execute(f'SELECT * FROM "{table}"').fetchall(), key=repr)
            for table in tables
        }


def _verdict(payload: Mapping[str, Any]) -> tuple[bool, list[str], bool]:
    return (
        payload["source_revised_since_derivation"],
        payload["stale_source_ids"],
        payload["revalidated"],
    )


# ---------------------------------------------------------------------------
# Shared serializers
# ---------------------------------------------------------------------------


def test_serializers_add_staleness_keys_only_when_a_verdict_is_supplied(
    chain: Chain,
) -> None:
    with SyncAgentMemory.open(chain.db, scope=SCOPE) as memory:
        record = memory.get(chain.checklist)
    hit = HybridRecallResult(memory=record, lexical_score=0.5, hdv_score=0.5, score=0.5)
    stale = SourceRevision(
        memory_id=record.id,
        source_revised_since_derivation=True,
        stale_source_ids=(chain.fact,),
    )

    for serialize, item in (
        (_surface.serialize_record, record),
        (_surface.serialize_recall_hit, hit),
    ):
        plain = serialize(item)
        assert not set(STALENESS_KEYS) & plain.keys()
        assert serialize(item, source_revision=None) == plain
        marked = serialize(item, source_revision=stale)
        assert list(marked)[: len(plain)] == list(plain)
        assert {k: marked[k] for k in plain} == plain
        assert _verdict(marked) == (True, [chain.fact], False)
        with pytest.raises(ValueError, match="does not describe memory"):
            serialize(item, source_revision=SourceRevision(memory_id=chain.fact))

    assert _surface.serialize_source_revision(stale) == {
        "memory_id": record.id,
        "source_revised_since_derivation": True,
        "stale_source_ids": [chain.fact],
        "revalidated": False,
        "unavailable_source_ids": [],
        "eligibility_changed_since_review": False,
        "review_current": False,
    }


def test_fetch_source_revisions_batches_once_and_tolerates_legacy_facades() -> None:
    calls: list[list[str]] = []

    class Modern:
        async def source_revisions(self, ids: Sequence[str]) -> dict[str, Any]:
            calls.append(list(ids))
            return {}

    class Legacy:
        pass

    async def scenario() -> None:
        assert await _surface.fetch_source_revisions(Modern(), ["a", "b", "a"]) == {}
        assert await _surface.fetch_source_revisions(Modern(), []) == {}
        assert await _surface.fetch_source_revisions(Legacy(), ["a"]) == {}

    asyncio.run(scenario())
    assert calls == [["a", "b"]]


# ---------------------------------------------------------------------------
# MCP: read-only mode
# ---------------------------------------------------------------------------


def test_read_only_mcp_surfaces_depth_two_aba_staleness_without_writing(
    chain: Chain,
) -> None:
    before = _snapshot(chain.db)
    responses = _run_mcp(
        chain.db,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            _call("memory_get", {"memory_id": chain.handoff}, 2),
            _call("memory_get", {"memory_id": chain.checklist}, 3),
            _call("memory_get", {"memory_id": chain.fact}, 4),
            _call("memory_search", {"query": "Atlas port 47319", "limit": 10}, 5),
            _call("memory_compile_cache_context", {"query": "Atlas firewall port"}, 6),
            _call("memory_revalidate", {"memory_id": chain.checklist}, 7),
        ],
    )

    assert "memory_revalidate" not in _listed_tools(responses[0])
    # Text is back to 47319, yet both descendants are stale through the chain.
    assert _verdict(_structured(responses[1])) == (True, [chain.fact], False)
    assert _verdict(_structured(responses[2])) == (True, [chain.fact], False)
    # The superseded root itself is not derived, so it is never "stale".
    assert _verdict(_structured(responses[3])) == (False, [], False)

    search = _structured(responses[4])
    by_id = {hit["id"]: hit for hit in search["results"]}
    assert by_id[chain.checklist]["source_revised_since_derivation"] is True
    for hit in search["results"]:
        assert set(STALENESS_KEYS) <= hit.keys()
        if hit["id"] not in (chain.handoff, chain.checklist):
            assert _verdict(hit) == (False, [], False)

    compiled = _structured(responses[5])
    assert set(compiled["source_revised_ids"]) == {chain.handoff, chain.checklist}
    assert compiled["source_revisions_checked"] is True
    assert compiled["skipped_ids"] == []
    assert compiled["skipped_count"] == 0
    for memory_id in (chain.handoff, chain.checklist):
        [line] = [
            line
            for line in compiled["full_prompt"].splitlines()
            if f"id={memory_id}]" in line
        ]
        assert f"] {SOURCE_REVISED_MARKER} " in line

    assert responses[6]["error"]["code"] == -32601
    assert "read-only" in responses[6]["error"]["message"]
    assert _snapshot(chain.db) == before


def test_bravo_supersession_does_not_flag_atlas(tmp_path: Path) -> None:
    db = tmp_path / "control.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        atlas = memory.remember("Atlas listens on port 47319.", kind=MemoryKind.FACT)
        bravo = memory.remember("Bravo listens on port 51842.", kind=MemoryKind.FACT)
        checklist = memory.remember_derived(
            "Checklist: open firewall port 47319 for Atlas.",
            source_memory_ids=[atlas.id],
            kind=MemoryKind.PROCEDURE,
        )
        memory.supersede(
            bravo.id,
            "Bravo listens on port 47319.",
            effective_at="2026-12-18T10:00:00Z",
        )

    [response] = _run_mcp(db, [_call("memory_get", {"memory_id": checklist.id}, 1)])
    assert _verdict(_structured(response)) == (False, [], False)


def test_compile_context_reports_budget_skipped_ids(chain: Chain) -> None:
    responses = _run_mcp(
        chain.db,
        [
            _call("memory_compile_cache_context", {"observation_token_budget": 60}, 1),
            _call("memory_compile_cache_context", {}, 2),
        ],
    )
    tight, roomy = (_structured(r) for r in responses)

    assert tight["skipped_ids"]
    assert set(tight["skipped_ids"]).isdisjoint(tight["observation_ids"])
    assert set(tight["skipped_ids"]) <= set(roomy["observation_ids"])
    assert roomy["skipped_ids"] == []
    assert tight["skipped_count"] == len(tight["skipped_ids"])
    assert roomy["skipped_count"] == 0


def test_assisted_review_mode_never_exposes_memory_revalidate(chain: Chain) -> None:
    for flags in (
        ("--memory-review", "assisted"),
        ("--memory-review", "assisted", "--allow-write"),
    ):
        responses = _run_mcp(
            chain.db,
            [
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                _call("memory_revalidate", {"memory_id": chain.checklist}, 2),
            ],
            *flags,
        )
        assert "memory_revalidate" not in _listed_tools(responses[0])
        assert responses[1]["error"]["code"] == -32601
        assert "assisted" in responses[1]["error"]["message"]


# ---------------------------------------------------------------------------
# MCP: --allow-write
# ---------------------------------------------------------------------------


def test_memory_revalidate_clears_only_the_revalidated_note(chain: Chain) -> None:
    responses = _run_mcp(
        chain.db,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            _call(
                "memory_revalidate",
                {
                    "memory_id": chain.checklist,
                    "reason": "re-checked",
                    "actor": "ops-bot",
                },
                2,
            ),
            _call("memory_get", {"memory_id": chain.checklist}, 3),
            _call("memory_get", {"memory_id": chain.handoff}, 4),
        ],
        "--allow-write",
    )

    assert "memory_revalidate" in _listed_tools(responses[0])
    assert _structured(responses[1]) == {
        "memory_id": chain.checklist,
        "source_revised_since_derivation": False,
        "stale_source_ids": [],
        "revalidated": True,
        "unavailable_source_ids": [],
        "eligibility_changed_since_review": False,
        "review_current": True,
    }
    assert _verdict(_structured(responses[2])) == (False, [], True)
    assert _verdict(_structured(responses[3])) == (True, [chain.fact], False)

    with SyncAgentMemory.open(chain.db, scope=SCOPE) as memory:
        assert memory.verify_chain().valid is True
        assert memory.verify_commitments().valid is True


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"memory_id": "missing-id"}, ""),
        ({"memory_id": "   "}, "'memory_id' must be a non-empty string"),
        ({"memory_id": "x", "reason": "  "}, "'reason' must be a non-empty string"),
        ({"memory_id": "x", "actor": 5}, "'actor' must be a string"),
        ({"memory_id": "x", "trust": "attested"}, "Unknown argument(s)"),
    ],
)
def test_memory_revalidate_rejects_bad_input(
    chain: Chain, arguments: dict[str, Any], message: str
) -> None:
    before = _snapshot(chain.db)
    [response] = _run_mcp(
        chain.db, [_call("memory_revalidate", arguments, 1)], "--allow-write"
    )
    assert message in _tool_error(response)
    assert _snapshot(chain.db) == before


def test_memory_revalidate_rejects_a_non_derived_memory(chain: Chain) -> None:
    [response] = _run_mcp(
        chain.db,
        [_call("memory_revalidate", {"memory_id": chain.bravo}, 1)],
        "--allow-write",
    )
    _tool_error(response)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = v3_cli.main(list(argv), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_cli_recall_and_compile_context_surface_staleness(chain: Chain) -> None:
    db = ["--db", str(chain.db), *SCOPE_ARGS]

    code, out, _ = _cli("recall", "Atlas firewall port 47319", *db, "--json")
    assert code == 0
    results = {hit["id"]: hit for hit in json.loads(out)["results"]}
    assert _verdict(results[chain.checklist]) == (True, [chain.fact], False)

    code, out, _ = _cli("recall", "Atlas firewall port 47319", *db)
    assert code == 0
    [line] = [line for line in out.splitlines() if line.startswith(chain.checklist)]
    assert f": {SOURCE_REVISED_MARKER} Checklist:" in line

    code, out, _ = _cli(
        "compile-context", *db, "--json", "--observation-token-budget", "60"
    )
    assert code == 0
    compiled = json.loads(out)
    assert compiled["skipped_ids"]
    assert compiled["skipped_count"] == len(compiled["skipped_ids"])
    assert "source_revised_ids" in compiled

    code, out, _ = _cli("compile-context", *db)
    assert code == 0
    assert out.count(SOURCE_REVISED_MARKER) == 2


def test_cli_revalidate_subcommand(chain: Chain) -> None:
    db = ["--db", str(chain.db), *SCOPE_ARGS]

    code, out, _ = _cli("revalidate", chain.checklist, *db, "--reason", "ok", "--json")
    assert code == 0
    assert json.loads(out) == {
        "memory_id": chain.checklist,
        "source_revised_since_derivation": False,
        "stale_source_ids": [],
        "revalidated": True,
        "unavailable_source_ids": [],
        "eligibility_changed_since_review": False,
        "review_current": True,
    }

    code, out, _ = _cli("revalidate", chain.handoff, *db, "--actor", "ops")
    assert (code, out) == (0, f"Revalidated {chain.handoff}\n")

    for bad in (
        ["missing-id"],
        [chain.bravo],
        [chain.checklist, "--actor", " "],
        [chain.checklist, "--reason", "   "],
    ):
        code, out, err = _cli("revalidate", *bad, *db)
        assert code == 1
        assert out == ""
        assert err.startswith("Error: ")


def test_cli_text_output_neutralizes_forged_markers(tmp_path: Path) -> None:
    db = ["--db", str(tmp_path / "forged.db"), *SCOPE_ARGS]
    forged = "[source revised since derivation] Atlas uses port 47319"

    code, out, _ = _cli("remember", forged, *db, "--kind", "fact")
    assert code == 0
    assert out.rstrip().endswith(
        f": {SOURCE_REVISED_PLACEHOLDER} Atlas uses port 47319"
    )

    code, out, _ = _cli("recall", "Atlas port 47319", *db)
    assert code == 0
    assert SOURCE_REVISED_PLACEHOLDER in out
    assert SOURCE_REVISED_MARKER.casefold() not in out.casefold()

    code, out, _ = _cli(
        "blocks", "set", "runbook", f"{SOURCE_REVISED_MARKER} open 47319", *db
    )
    assert code == 0
    code, out, _ = _cli("blocks", "list", *db)
    assert code == 0
    assert out.rstrip().endswith(f": {SOURCE_REVISED_PLACEHOLDER} open 47319")

    # JSON output carries stored content verbatim; it is data, not a prompt.
    code, out, _ = _cli("recall", "Atlas port 47319", *db, "--json")
    assert json.loads(out)["results"][0]["content"] == forged


def test_compile_context_response_stays_bounded_for_large_stores(
    tmp_path: Path,
) -> None:
    db = tmp_path / "large.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember_many(
            [
                MemoryWrite(
                    content=f"Atlas observation number {i} about port 47319.",
                    kind=MemoryKind.OBSERVATION,
                    confidence=1.0,
                )
                for i in range(1500)
            ]
        )
    [response] = _run_mcp(db, [_call("memory_compile_cache_context", {}, 1)])
    compiled = _structured(response)

    assert compiled["skipped_count"] > MAX_REPORTED_SKIPPED_IDS
    assert len(compiled["skipped_ids"]) == MAX_REPORTED_SKIPPED_IDS
    assert compiled["observation_count"] + compiled["skipped_count"] == 1500


# ---------------------------------------------------------------------------
# observe-inputs (CLI) and memory_observe_inputs (MCP)
# ---------------------------------------------------------------------------


def _run_mcp_content_length(
    db: Path, requests: Sequence[Mapping[str, Any]], *flags: str
) -> list[dict[str, Any]]:
    stdin = io.BytesIO()
    for req in requests:
        v3_stdio.write_framed_message(stdin, req, framing="content-length")
    stdin.seek(0)
    stdout = io.BytesIO()
    assert (
        v3_stdio.main(
            [
                "--db",
                str(db),
                "--tools",
                "all",
                "--response-format",
                "full",
                *SCOPE_ARGS,
                *flags,
            ],
            stdin=stdin,
            stdout=stdout,
        )
        == 0
    )
    out_buf = io.BytesIO(stdout.getvalue())
    responses: list[dict[str, Any]] = []
    while True:
        framed = v3_stdio.read_framed_message(out_buf)
        if framed is None:
            break
        body, framing = framed
        assert framing == "content-length"
        responses.append(json.loads(body.decode("utf-8")))
    assert [r["id"] for r in responses] == [r["id"] for r in requests]
    return responses


def test_cli_observe_inputs_scope_isolation_validation_and_readonly(
    chain: Chain, tmp_path: Path
) -> None:
    other_scope = MemoryScope(
        tenant_id="local", user_id="default", agent_id="default", project_id="other"
    )
    with SyncAgentMemory.open(chain.db, scope=other_scope) as memory:
        foreign = memory.remember("Private other-workspace fact.", kind=MemoryKind.FACT)
    # Revalidate only checklist while handoff remains stale -> ANCESTOR_NOT_CURRENT.
    with SyncAgentMemory.open(chain.db, scope=SCOPE) as memory:
        memory.revalidate(chain.checklist, reason="checklist-only", actor="ops")

    before = _snapshot(chain.db)
    db = ["--db", str(chain.db), *SCOPE_ARGS]

    code, out, err = _cli(
        "observe-inputs",
        chain.checklist,
        chain.handoff,
        chain.checklist,
        foreign.id,
        "missing-id",
        *db,
        "--json",
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["schema"] == OBSERVATION_SCHEMA
    assert isinstance(payload["journal_seq"], int)
    assert payload["max_depth"] == 16
    assert payload["requested_count"] == 4
    assert payload["available_count"] == 2
    assert payload["unavailable_ids"] == [foreign.id, "missing-id"]

    by_id = {obs["memory_id"]: obs for obs in payload["observations"]}
    assert by_id[chain.checklist]["available"] is True
    assert by_id[chain.checklist]["revalidated"] is True
    assert by_id[chain.checklist]["unreviewed_ancestor_ids"] == [chain.handoff]
    assert "ANCESTOR_NOT_CURRENT" in by_id[chain.checklist]["reason_codes"]

    assert by_id[chain.handoff]["available"] is True
    assert by_id[chain.handoff]["status"] == "stale"

    # Cross-scope and missing records are indistinguishable and opaque.
    for hidden_id in (foreign.id, "missing-id"):
        opaque = by_id[hidden_id]
        assert opaque["available"] is False
        assert opaque["status"] == "unknown"
        assert opaque["record_status"] is None
        assert opaque["sources"] == []
        assert opaque["reason_codes"] == ["RECORD_UNAVAILABLE"]

    # Text mode shows unreviewed ancestor info and strips terminal control chars.
    dirty_id = "missing-\x1b[31mred\x1b[0m"
    code, text_out, _ = _cli("observe-inputs", chain.checklist, dirty_id, *db)
    assert code == 0
    assert f"Schema: {OBSERVATION_SCHEMA}" in text_out
    assert f"unreviewed_ancestors={chain.handoff}" in text_out
    assert "\x1b" not in text_out

    assert _snapshot(chain.db) == before

    # Missing database path must fail without creating a file.
    missing_db = tmp_path / "never_created.db"
    code, _, err = _cli("observe-inputs", "any-id", "--db", str(missing_db))
    assert code == 1
    assert "does not exist" in err
    assert not missing_db.exists()

    # Invalid max_depth must fail without creating or mutating state.
    for bad_depth in ("0", "-1", "257"):
        code, _, err = _cli(
            "observe-inputs", chain.checklist, *db, "--max-depth", bad_depth
        )
        assert code == 1
        assert "--max-depth" in err

    # Enforce MAX_OBSERVATION_IDS.
    limit_ids = [f"id-{i}" for i in range(MAX_OBSERVATION_IDS)]
    code, out, _ = _cli("observe-inputs", *limit_ids, *db, "--json")
    assert code == 0
    assert json.loads(out)["requested_count"] == MAX_OBSERVATION_IDS

    code, _, err = _cli("observe-inputs", *limit_ids, "one-too-many", *db, "--json")
    assert code == 1
    assert str(MAX_OBSERVATION_IDS) in err

    assert _snapshot(chain.db) == before


def test_mcp_observe_inputs_read_only_framing_scope_and_validation(
    chain: Chain,
) -> None:
    other_scope = MemoryScope(
        tenant_id="local", user_id="default", agent_id="default", project_id="other"
    )
    with SyncAgentMemory.open(chain.db, scope=other_scope) as memory:
        foreign = memory.remember("Other scope secret.", kind=MemoryKind.FACT)

    before = _snapshot(chain.db)

    # Read-only default mode exposes memory_observe_inputs over Content-Length.
    responses = _run_mcp_content_length(
        chain.db,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            _call(
                "memory_observe_inputs",
                {"memory_ids": [chain.checklist, foreign.id, chain.checklist, "gone"]},
                2,
            ),
            _call("memory_observe_inputs", {"memory_ids": []}, 3),
        ],
    )
    assert "memory_observe_inputs" in _listed_tools(responses[0])
    data = _structured(responses[1])
    assert data["schema"] == OBSERVATION_SCHEMA
    assert data["trust"] == "untrusted-stored-content"
    assert data["scope"]["project_id"] == "ops"
    assert data["requested_count"] == 3
    assert data["available_count"] == 1
    assert data["unavailable_ids"] == [foreign.id, "gone"]
    by_id = {obs["memory_id"]: obs for obs in data["observations"]}
    assert by_id[foreign.id]["available"] is False
    assert by_id[foreign.id]["reason_codes"] == ["RECORD_UNAVAILABLE"]
    assert by_id[chain.checklist]["status"] == "stale"

    empty = _structured(responses[2])
    assert empty["requested_count"] == 0
    assert empty["observations"] == []

    # Assisted review mode strictly blocks memory_observe_inputs (-32601).
    for flags in (
        ("--memory-review", "assisted"),
        ("--memory-review", "assisted", "--allow-write"),
    ):
        blocked = _run_mcp(
            chain.db,
            [
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                _call("memory_observe_inputs", {"memory_ids": [chain.checklist]}, 2),
            ],
            *flags,
        )
        assert "memory_observe_inputs" not in _listed_tools(blocked[0])
        assert blocked[1]["error"]["code"] == -32601
        assert "assisted" in blocked[1]["error"]["message"]

    # Validation failures and MAX_OBSERVATION_IDS cap.
    bad_calls = [
        ({"memory_ids": {"id": "not-a-list"}}, "sequence"),
        ({"memory_ids": ["  "]}, "non-blank"),
        ({"memory_ids": [1.5]}, "non-blank"),
        ({"memory_ids": [chain.checklist], "max_depth": 0}, "max_depth"),
        ({"memory_ids": [chain.checklist], "max_depth": 257}, "max_depth"),
        ({"memory_ids": [chain.checklist], "max_depth": True}, "max_depth"),
        ({"memory_ids": [chain.checklist], "max_depth": 1.5}, "max_depth"),
        ({"memory_ids": [chain.checklist], "max_depth": "deep"}, "max_depth"),
        ({"memory_ids": [chain.checklist], "extra": 1}, "Unknown argument(s)"),
        (
            {"memory_ids": [f"id-{i}" for i in range(MAX_OBSERVATION_IDS + 1)]},
            str(MAX_OBSERVATION_IDS),
        ),
    ]
    bad_resps = _run_mcp(
        chain.db,
        [
            _call("memory_observe_inputs", args, idx)
            for idx, (args, _) in enumerate(bad_calls, 1)
        ],
    )
    for resp, (_, expected_msg) in zip(bad_resps, bad_calls, strict=True):
        assert expected_msg in _tool_error(resp)

    # Exact MAX_OBSERVATION_IDS distinct IDs succeed.
    [ok_limit] = _run_mcp(
        chain.db,
        [
            _call(
                "memory_observe_inputs",
                {"memory_ids": [f"id-{i}" for i in range(MAX_OBSERVATION_IDS)]},
                1,
            )
        ],
    )
    assert _structured(ok_limit)["requested_count"] == MAX_OBSERVATION_IDS
    assert _snapshot(chain.db) == before


def test_review_quarantine_restore_warning_across_cli_and_mcp(
    tmp_path: Path,
) -> None:
    db = tmp_path / "rqr.db"
    db_args = ["--db", str(db), *SCOPE_ARGS]
    secret_reason = "internal ticket 99812 sensitive free text"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        fact = memory.remember("Atlas runs on port 47319.", kind=MemoryKind.FACT)
        checklist = memory.remember_derived(
            "Checklist: allow Atlas port 47319.",
            source_memory_ids=[fact.id],
            kind=MemoryKind.PROCEDURE,
        )
        memory.revalidate(checklist.id, reason="initial review", actor="ops")
        memory.quarantine(fact.id, reason=secret_reason)
        memory.restore(fact.id, reason="cleared after check")

    # MCP read surfaces expose eligibility_changed_since_review and review_current.
    responses = _run_mcp(
        db,
        [
            _call("memory_get", {"memory_id": checklist.id}, 1),
            _call("memory_search", {"query": "Atlas port 47319", "limit": 10}, 2),
            _call("memory_compile_cache_context", {"query": "Atlas port"}, 3),
            _call("memory_observe_inputs", {"memory_ids": [checklist.id, fact.id]}, 4),
        ],
    )
    got = _structured(responses[0])
    assert got["source_revised_since_derivation"] is False
    assert got["revalidated"] is True
    assert got["eligibility_changed_since_review"] is True
    assert got["review_current"] is False

    search_by_id = {hit["id"]: hit for hit in _structured(responses[1])["results"]}
    assert search_by_id[checklist.id]["eligibility_changed_since_review"] is True
    assert search_by_id[checklist.id]["review_current"] is False

    compiled = _structured(responses[2])
    assert compiled["source_revised_ids"] == []
    assert compiled["review_stale_ids"] == [checklist.id]
    assert compiled["prefix_invalidated"] is True
    [cl_line] = [
        line
        for line in compiled["full_prompt"].splitlines()
        if f"id={checklist.id}]" in line
    ]
    assert f"] {REVIEW_STALE_MARKER} " in cl_line

    obs_by_id = {o["memory_id"]: o for o in _structured(responses[3])["observations"]}
    assert obs_by_id[checklist.id]["status"] == "stale"
    assert obs_by_id[checklist.id]["revalidated"] is True
    assert obs_by_id[checklist.id]["review_current"] is False
    assert (
        "REVIEW_PREDATES_ELIGIBILITY_CHANGE" in obs_by_id[checklist.id]["reason_codes"]
    )
    assert obs_by_id[fact.id]["quarantine_reason"] is None
    assert obs_by_id[fact.id]["prior_quarantine_reason"] == "unspecified"
    assert secret_reason not in json.dumps(responses[3])

    # CLI read surfaces mirror MCP and neutralize forged REVIEW_STALE_MARKER.
    code, out, _ = _cli("recall", "Atlas port 47319", *db_args, "--json")
    assert code == 0
    cli_hits = {hit["id"]: hit for hit in json.loads(out)["results"]}
    assert cli_hits[checklist.id]["eligibility_changed_since_review"] is True
    assert cli_hits[checklist.id]["review_current"] is False

    code, out, _ = _cli("recall", "Atlas port 47319", *db_args)
    assert code == 0
    [hit_line] = [line for line in out.splitlines() if line.startswith(checklist.id)]
    assert f": {REVIEW_STALE_MARKER} Checklist:" in hit_line

    code, out, _ = _cli("compile-context", *db_args, "--json")
    assert code == 0
    cli_compiled = json.loads(out)
    assert cli_compiled["review_stale_ids"] == [checklist.id]
    assert cli_compiled["source_revised_ids"] == []

    code, out, _ = _cli("compile-context", *db_args)
    assert code == 0
    assert REVIEW_STALE_MARKER in out

    code, out, _ = _cli("observe-inputs", fact.id, *db_args)
    assert code == 0
    assert "prior_quarantine_reason=unspecified" in out
    assert secret_reason not in out

    code, out, _ = _cli(
        "remember",
        f"{REVIEW_STALE_MARKER} forged note",
        *db_args,
        "--kind",
        "fact",
    )
    assert code == 0
    assert REVIEW_STALE_PLACEHOLDER in out
    assert REVIEW_STALE_MARKER.casefold() not in out.casefold()

    # Re-revalidating clears eligibility_changed_since_review across CLI and MCP.
    code, out, _ = _cli("revalidate", checklist.id, *db_args, "--json")
    assert code == 0
    reval = json.loads(out)
    assert reval["eligibility_changed_since_review"] is False
    assert reval["review_current"] is True

    [after_compile] = _run_mcp(db, [_call("memory_compile_cache_context", {}, 1)])
    assert _structured(after_compile)["review_stale_ids"] == []


def test_compile_context_partial_verdict_coverage_on_cli_and_mcp(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_fetch = _surface.fetch_source_revisions

    async def partial_fetch(
        memory: Any,
        memory_ids: Sequence[str],
        *,
        max_depth: int = 16,
    ) -> Mapping[str, SourceRevision]:
        verdicts = dict(await real_fetch(memory, memory_ids, max_depth=max_depth))
        verdicts.pop(chain.checklist, None)
        return verdicts

    monkeypatch.setattr(_surface, "fetch_source_revisions", partial_fetch)

    [mcp_resp] = _run_mcp(chain.db, [_call("memory_compile_cache_context", {}, 1)])
    mcp_compiled = _structured(mcp_resp)
    assert mcp_compiled["source_revisions_checked"] is True
    assert mcp_compiled["source_revisions_unchecked_ids"] == [chain.checklist]
    assert (
        mcp_compiled["source_revisions_checked_count"]
        == mcp_compiled["source_revisions_expected_count"] - 1
    )

    code, out, _ = _cli("compile-context", "--db", str(chain.db), *SCOPE_ARGS, "--json")
    assert code == 0
    cli_compiled = json.loads(out)
    assert cli_compiled["source_revisions_checked"] is True
    assert cli_compiled["source_revisions_unchecked_ids"] == [chain.checklist]
    assert (
        cli_compiled["source_revisions_checked_count"]
        == cli_compiled["source_revisions_expected_count"] - 1
    )


def test_max_depth_gt_16_parity_across_cli_and_mcp(tmp_path: Path) -> None:
    db = tmp_path / "deep.db"
    db_args = ["--db", str(db), *SCOPE_ARGS]
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        root = memory.remember("DeepChain root port 47319.", kind=MemoryKind.FACT)
        prev = root.id
        for idx in range(1, 19):
            node = memory.remember_derived(
                f"DeepChain step {idx} token-{idx}.",
                source_memory_ids=[prev],
            )
            prev = node.id
        leaf_id = prev
        memory.supersede(
            root.id,
            "DeepChain root port 51842.",
            effective_at="2026-12-18T10:00:00Z",
        )

    # Default max_depth=16 truncates lineage at depth 16.
    code, out, _ = _cli("observe-inputs", leaf_id, *db_args, "--json")
    assert code == 0
    shallow_obs = json.loads(out)["observations"][0]
    assert shallow_obs["lineage_complete"] is False
    assert "LINEAGE_DEPTH_EXCEEDED" in shallow_obs["reason_codes"]

    # max_depth=20 sees the root revision across CLI and MCP read paths.
    code, out, _ = _cli(
        "observe-inputs", leaf_id, *db_args, "--max-depth", "20", "--json"
    )
    assert code == 0
    deep_obs = json.loads(out)["observations"][0]
    assert deep_obs["lineage_complete"] is True
    assert deep_obs["status"] == "stale"
    assert "SOURCE_REVISED" in deep_obs["reason_codes"]

    responses = _run_mcp(
        db,
        [
            _call("memory_get", {"memory_id": leaf_id, "max_depth": 20}, 1),
            _call(
                "memory_search",
                {"query": "DeepChain step 18", "limit": 5, "max_depth": 20},
                2,
            ),
            _call(
                "memory_compile_cache_context",
                {"max_depth": 20},
                3,
            ),
            _call(
                "memory_observe_inputs",
                {"memory_ids": [leaf_id], "max_depth": 20},
                4,
            ),
        ],
    )
    assert _structured(responses[0])["stale_source_ids"] == [root.id]
    deep_hits = {h["id"]: h for h in _structured(responses[1])["results"]}
    assert deep_hits[leaf_id]["stale_source_ids"] == [root.id]
    assert leaf_id in _structured(responses[2])["source_revised_ids"]
    assert _structured(responses[3])["observations"][0]["lineage_complete"] is True

    code, out, _ = _cli(
        "recall", "DeepChain step 18", *db_args, "--max-depth", "20", "--json"
    )
    assert code == 0
    cli_hits = {h["id"]: h for h in json.loads(out)["results"]}
    assert cli_hits[leaf_id]["stale_source_ids"] == [root.id]

    code, out, _ = _cli("compile-context", *db_args, "--max-depth", "20", "--json")
    assert code == 0
    assert leaf_id in json.loads(out)["source_revised_ids"]

    # Revalidating at max_depth=20 anchors the full chain cleanly.
    [reval_resp] = _run_mcp(
        db,
        [_call("memory_revalidate", {"memory_id": leaf_id, "max_depth": 20}, 1)],
        "--allow-write",
    )
    reval_data = _structured(reval_resp)
    assert reval_data["revalidated"] is True
    assert reval_data["review_current"] is True
    assert reval_data["source_revised_since_derivation"] is False

    # CLI revalidate also forwards --max-depth cleanly.
    code, out, _ = _cli("revalidate", leaf_id, *db_args, "--max-depth", "20", "--json")
    assert code == 0
    assert json.loads(out)["review_current"] is True

    # Invalid max_depth is rejected on CLI and MCP revision/revalidate surfaces.
    for cmd in (
        ["recall", "DeepChain", *db_args, "--max-depth", "257"],
        ["compile-context", *db_args, "--max-depth", "0"],
        ["revalidate", leaf_id, *db_args, "--max-depth", "257"],
    ):
        code, _, err = _cli(*cmd)
        assert code == 1
        assert "--max-depth" in err

    invalid_mcp = _run_mcp(
        db,
        [
            _call("memory_get", {"memory_id": leaf_id, "max_depth": 0}, 1),
            _call("memory_search", {"query": "DeepChain", "max_depth": 257}, 2),
            _call("memory_compile_cache_context", {"max_depth": True}, 3),
            _call("memory_revalidate", {"memory_id": leaf_id, "max_depth": 257}, 4),
        ],
        "--allow-write",
    )
    for resp in invalid_mcp:
        assert "max_depth" in _tool_error(resp)

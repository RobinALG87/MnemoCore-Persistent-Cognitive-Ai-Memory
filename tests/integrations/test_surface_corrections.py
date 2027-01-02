"""Corrections, honest verification and robust text handling on every surface."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import MemoryKind, MemoryScope, SyncAgentMemory
from mnemocore.cli.v3_cli import main as cli_main
from mnemocore.mcp.v3_stdio import (
    PROTOCOL_VERSION,
    READ_ONLY_TOOL_NAMES,
    SUPPORTED_PROTOCOL_VERSIONS,
    WRITE_TOOL_NAMES,
)
from mnemocore.mcp.v3_stdio import main as mcp_main

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")


def _rpc(db: Path, requests: list[dict[str, Any]], *flags: str) -> list[dict[str, Any]]:
    out = io.BytesIO()
    body = b"".join(json.dumps(r).encode() + b"\n" for r in requests)
    assert mcp_main(["--db", str(db), *flags], stdin=io.BytesIO(body), stdout=out) == 0
    return [json.loads(line) for line in out.getvalue().splitlines()]


def _call(
    db: Path, tool: str, arguments: dict[str, Any], *flags: str
) -> dict[str, Any]:
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }
    flags = ("--allow-write", "--response-format", "full", *flags)
    response: dict[str, Any] = _rpc(db, [request], *flags)[0]["result"]
    return response


def _fact(db: Path, content: str, **kwargs: Any) -> str:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        return memory.remember(content, kind=MemoryKind.FACT, **kwargs).id


def _cli(db: Path, *args: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli_main(["--db", str(db), *args], stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


# ---------------------------------------------------------------- supersede


def test_mcp_supersede_replaces_the_current_value_and_keeps_history(
    tmp_path: Path,
) -> None:
    db = tmp_path / "m.db"
    old = _fact(db, "Staging database port is 5432")

    result = _call(
        db,
        "memory_supersede",
        {"memory_id": old, "content": "Staging database port is 6432"},
    )
    assert result["isError"] is False, result
    new = result["structuredContent"]
    assert new["superseded_id"] == old and new["id"] != old

    hits = _call(
        db,
        "memory_search",
        {"query": "staging database port", "response_format": "full"},
    )
    assert [h["id"] for h in hits["structuredContent"]["results"]] == [new["id"]]
    old_history = _call(db, "memory_history", {"memory_id": old})["structuredContent"]
    assert "superseded" in {entry["action"] for entry in old_history["history"]}


def test_two_quick_corrections_both_succeed(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    current = _fact(db, "Release train leaves on day 1")
    for day in range(2, 8):
        result = _call(
            db,
            "memory_supersede",
            {"memory_id": current, "content": f"Release train leaves on day {day}"},
        )
        assert result["isError"] is False, result
        current = result["structuredContent"]["id"]


def test_mcp_supersede_is_idempotent_without_an_explicit_time(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    old = _fact(db, "Cache size is 128 MB")
    arguments = {
        "memory_id": old,
        "content": "Cache size is 256 MB",
        "idempotency_key": "cache-256",
    }
    first = _call(db, "memory_supersede", arguments)
    retry = _call(db, "memory_supersede", arguments)
    assert first["isError"] is False, first
    assert retry["isError"] is False, retry
    assert retry["structuredContent"]["id"] == first["structuredContent"]["id"]


def test_mcp_supersede_applies_the_admission_mode(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    old = _fact(db, "Deploy window opens at 14:00 on weekdays")
    secret = "AKIA" + "Q7RZ2MXWPLK4VNTB"
    for mode in ("content", "strict"):
        blocked = _call(
            db,
            "memory_supersede",
            {"memory_id": old, "content": f"The deploy key is {secret}"},
            "--admission",
            mode,
        )
        assert blocked["isError"] is True
        assert secret not in blocked["content"][0]["text"]
    moved = _call(
        db,
        "memory_supersede",
        {"memory_id": old, "content": "Deploy window opens at 15:00 on weekdays"},
        "--admission",
        "strict",
    )
    assert moved["isError"] is False, moved


def test_mcp_supersede_supports_non_episode_kinds_and_rejects_episodes(
    tmp_path: Path,
) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        ep = memory.remember("Deployment happened on Friday.", kind=MemoryKind.EPISODE)
        ids = {
            kind: memory.remember(f"Initial {kind.value} value.", kind=kind).id
            for kind in MemoryKind
            if kind is not MemoryKind.EPISODE
        }

    blocked = _call(
        db,
        "memory_supersede",
        {"memory_id": ep.id, "content": "Deployment happened on Saturday."},
    )
    assert blocked["isError"] is True
    assert "episode" in blocked["content"][0]["text"].lower()

    for kind, memory_id in ids.items():
        replaced = _call(
            db,
            "memory_supersede",
            {"memory_id": memory_id, "content": f"Updated {kind.value} value."},
        )
        assert replaced["isError"] is False, (kind, replaced)
        body = json.loads(replaced["content"][0]["text"])
        assert body["kind"] == kind.value
        assert body["superseded_id"] == memory_id


def test_strict_admission_names_the_duplicate(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    old = _fact(db, "Deploy window opens at 14:00 on weekdays in Stockholm")
    result = _call(
        db,
        "memory_remember",
        {
            "content": "Deploy window opens at 14:00 on weekdays in Stockholm",
            "kind": "fact",
        },
        "--admission",
        "strict",
    )
    assert result["isError"] is False
    assert result["structuredContent"] == {"id": old, "already_stored": True}


def test_mcp_remember_accepts_a_validity_interval(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    result = _call(
        db,
        "memory_remember",
        {
            "content": "Office lease runs in Uppsala",
            "kind": "fact",
            "valid_from": "2025-01-01T00:00:00Z",
            "valid_to": "2027-01-01T00:00:00Z",
        },
        "--response-format",
        "full",
    )
    record = result["structuredContent"]
    assert record["valid_from"].startswith("2025-01-01")
    assert record["valid_to"].startswith("2027-01-01")
    bad = _call(db, "memory_remember", {"content": "x y z", "valid_from": 7})
    assert bad["isError"] is True and "valid_from" in bad["content"][0]["text"]


def test_cli_supersede_get_and_forget(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    old = _fact(db, "Support line is open until 16")
    code, out, err = _cli(
        db, "--json", "supersede", old, "Support line is open until 18"
    )
    assert code == 0, err
    new = json.loads(out)
    assert new["superseded_id"] == old

    code, out, _ = _cli(db, "--json", "get", new["id"])
    assert code == 0 and json.loads(out)["content"] == "Support line is open until 18"

    code, out, _ = _cli(
        db, "--json", "forget", new["id"], "--reason", "no longer offered"
    )
    assert code == 0 and json.loads(out)["status"] == "forgotten"
    code, out, _ = _cli(db, "--json", "recall", "support line open")
    assert code == 0 and new["id"] not in out

    code, _, err = _cli(db, "get", "no-such-id")
    assert code == 1 and err.startswith("Error:")


# ---------------------------------------------------------------- verification


def _tamper(db: Path, memory_id: str) -> None:
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute(
            "UPDATE memories SET content = ? WHERE id = ?", ("tampered", memory_id)
        )


def test_mcp_verify_reports_content_edited_behind_the_journal(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    memory_id = _fact(db, "Backups are kept for 30 days")
    clean = _call(db, "memory_verify", {})["structuredContent"]
    assert clean["valid"] is True and clean["chain_valid"] is True

    _tamper(db, memory_id)
    broken = _call(db, "memory_verify", {})["structuredContent"]
    assert broken["chain_valid"] is True
    assert broken["valid"] is False
    assert broken["commitments"]["mismatched_ids"] == [memory_id]
    assert broken["commitments"]["mismatched_ids_count"] == 1


# ---------------------------------------------------------------- protocol


def test_protocol_versions_annotations_and_instructions(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    for version in sorted(SUPPORTED_PROTOCOL_VERSIONS):
        reply = _rpc(
            db,
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": version},
                }
            ],
        )[0]["result"]
        assert reply["protocolVersion"] == version
    assert PROTOCOL_VERSION == max(SUPPORTED_PROTOCOL_VERSIONS)
    assert "memory_search" in reply["instructions"]
    assert "memory_supersede" not in reply["instructions"]

    replies = _rpc(
        db,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        ],
        "--allow-write",
        "--tools=all",
    )
    assert "memory_supersede" in replies[0]["result"]["instructions"]
    tools = {tool["name"]: tool for tool in replies[1]["result"]["tools"]}
    for name in READ_ONLY_TOOL_NAMES:
        assert tools[name]["annotations"]["readOnlyHint"] is True, name
    for name in WRITE_TOOL_NAMES:
        assert tools[name]["annotations"]["readOnlyHint"] is False, name
    assert tools["memory_forget"]["annotations"]["destructiveHint"] is True
    assert tools["memory_remember"]["annotations"]["destructiveHint"] is False


def test_stdio_server_survives_unencodable_and_oversized_values(tmp_path: Path) -> None:
    lines = [
        b'{"jsonrpc":"2.0","id":"\\ud800","method":"ping"}',
        b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":'
        b'{"name":"memory_stats","arguments":{"\\ud800":1}}}',
        b'{"jsonrpc":"2.0","id":' + b"9" * 5000 + b',"method":"ping"}',
        b'{"jsonrpc":"2.0","id":4,"method":"ping"}',
    ]
    out = io.BytesIO()
    code = mcp_main(
        ["--db", str(tmp_path / "m.db")],
        stdin=io.BytesIO(b"\n".join(lines) + b"\n"),
        stdout=out,
    )
    assert code == 0
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert len(replies) == 4
    assert replies[0]["result"] == {}
    assert replies[1]["result"]["isError"] is True
    assert replies[2]["error"]["code"] == -32700
    assert replies[3] == {"jsonrpc": "2.0", "id": 4, "result": {}}


# ---------------------------------------------------------------- text and paths


def _piped_cli(*args: str) -> subprocess.CompletedProcess[bytes]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING",)}
    env["PYTHONUTF8"] = "0"
    return subprocess.run(
        [sys.executable, "-m", "mnemocore.cli.v3_cli", *args],
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
    )


def test_piped_cli_output_is_utf8(tmp_path: Path) -> None:
    db = str(tmp_path / "m.db")
    text = "Mötet flyttades \u2192 torsdag \U0001f680"
    stored = _piped_cli("--db", db, "remember", text)
    assert stored.returncode == 0, stored.stderr
    exported = _piped_cli("--db", db, "export", "--format", "jsonl")
    assert exported.returncode == 0, exported.stderr
    assert json.loads(exported.stdout.decode("utf-8"))["content"] == text


def test_import_accepts_a_byte_order_mark(tmp_path: Path) -> None:
    source, target = tmp_path / "a.db", tmp_path / "b.db"
    _fact(source, "Invoices are sent on the first weekday")
    bundle = tmp_path / "bundle.json"
    assert _cli(source, "export", "--output", str(bundle))[0] == 0
    bundle.write_bytes(b"\xef\xbb\xbf" + bundle.read_bytes())
    code, _, err = _cli(target, "import", str(bundle))
    assert code == 0, err


@pytest.mark.parametrize(
    "arguments",
    [
        ("export",),
        ("history", "x"),
        ("get", "x"),
        ("forget", "x"),
        ("supersede", "x", "y"),
    ],
)
def test_commands_that_need_a_database_do_not_create_one(
    tmp_path: Path, arguments: tuple[str, ...]
) -> None:
    db = tmp_path / "mistyped.db"
    code, _, err = _cli(db, *arguments)
    assert code == 1 and "does not exist" in err
    assert not db.exists()


def test_recall_says_when_the_database_is_new(tmp_path: Path) -> None:
    code, _, err = _cli(tmp_path / "new.db", "recall", "anything")
    assert code == 0 and "no database at" in err


# ---------------------------------------------------------------- shared behaviour


def test_context_compile_reads_histories_in_one_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        ids = [memory.remember(f"Rule {i} about logging").id for i in range(5)]
        memory.quarantine(ids[2], reason="checking the source")
        memory.restore(ids[2])

    from mnemocore.agent_memory import AgentMemory

    async def _refuse(self: AgentMemory, memory_id: str) -> Any:
        raise AssertionError("history() must not be called once per record")

    monkeypatch.setattr(AgentMemory, "history", _refuse)
    payload = _call(db, "memory_compile_cache_context", {})["structuredContent"]
    prefix = payload["stable_prefix"]
    assert prefix.count("quarantined:") == 1
    assert "checking the source" in prefix


def test_cli_and_mcp_rank_the_same_way(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember("Lunch order was pizza", observed_at="2024-01-01T00:00:00Z")
        memory.remember("Lunch order prefers vegetarian", kind=MemoryKind.PREFERENCE)
        memory.remember("Lunch order was sushi")
    code, out, _ = _cli(db, "--json", "recall", "lunch order")
    assert code == 0
    mcp = _call(
        db, "memory_search", {"query": "lunch order", "response_format": "full"}
    )["structuredContent"]
    cli = json.loads(out)["results"]
    assert [h["id"] for h in cli] == [h["id"] for h in mcp["results"]]
    for left, right in zip(cli, mcp["results"], strict=True):
        assert left["score"] == pytest.approx(right["score"], abs=1e-3)

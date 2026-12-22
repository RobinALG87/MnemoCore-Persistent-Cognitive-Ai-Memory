"""Bundles give back what was exported, and stored history stays replayable."""

from __future__ import annotations

import copy
import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import mnemocore.agent_memory.sqlite_provenance as provenance_module
import mnemocore.agent_memory.sqlite_writes as writes_module
from mnemocore.agent_memory import (
    BundleError,
    MemoryConflictError,
    MemoryKind,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
    ValidationError,
)
from mnemocore.agent_memory.canonical import canonical_sha256
from mnemocore.agent_memory.fts_rows import delete_fts_rows_for_ids

SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="writer")
KEY = "a-signing-key-of-32-characters-!"
END_OF_TIME = "9999-12-31T23:59:59.999999Z"


@pytest.fixture
def store(tmp_path: Path) -> Any:
    opened: list[SyncAgentMemory] = []

    def _open(name: str, scope: MemoryScope = SCOPE) -> SyncAgentMemory:
        memory = SyncAgentMemory.open(tmp_path / name, scope=scope)
        opened.append(memory)
        return memory

    yield _open
    for memory in opened:
        memory.close()


def _wire(bundle: Any) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(json.dumps(bundle))
    return result


def _edited(bundle: Any, edit: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    changed = copy.deepcopy(_wire(bundle))
    edit(changed["body"])
    changed["body_sha256"] = canonical_sha256(changed["body"])
    return changed


def test_metadata_floats_survive_a_round_trip(store: Any) -> None:
    metadata = {
        "ratio": 0.123456789,
        "third": 1 / 3,
        "sum": 0.1 + 0.2,
        "tiny": 1.2345e-9,
        "nanoseconds": 1.7e18,
        "large": 9.5e15,
        "negative": -273.15,
        "half": 0.5,
        "nested": {"values": [2.718281828459045, 1.0]},
    }
    source, target = store("a.db"), store("b.db")
    source.remember("measurements", metadata=metadata)
    bundle = _wire(source.export_bundle())
    target.import_bundle(bundle)
    imported = target.list()[0].metadata
    assert {k: imported[k] for k in metadata if k != "nested"} == {
        k: v for k, v in metadata.items() if k != "nested"
    }
    assert list(imported["nested"]["values"]) == [2.718281828459045, 1.0]
    encoded = bundle["body"]["memories"][0]["metadata"]
    # Values older releases could already carry keep their encoding.
    assert encoded["half"] == {"__mnemocore_milli__": 500}


@pytest.mark.parametrize("text", ["nan", "inf", "1e999", "0x10", "1_000", " 1.0", 5])
def test_malformed_float_text_is_refused(store: Any, text: Any) -> None:
    source, target = store("a.db"), store("b.db")
    source.remember("measurement", metadata={"ratio": 0.123456789})

    def _edit(body: dict[str, Any]) -> None:
        body["memories"][0]["metadata"]["ratio"] = {"__mnemocore_float__": text}

    with pytest.raises(BundleError):
        target.import_bundle(_edited(source.export_bundle(), _edit))
    assert target.list() == []


def test_long_metadata_text_is_exported_and_still_scanned(store: Any) -> None:
    long_text = "word " * 25_000
    source, target = store("a.db"), store("b.db")
    source.remember("a long log", metadata={"log": long_text})
    target.import_bundle(_wire(source.export_bundle()))
    assert target.list()[0].metadata["log"] == long_text

    secret = "AKIA" + "Q7RZ2MXWPLK4VNTB"
    for position in (0, 99_990, 100_000, 120_000):
        leaky = store(f"leak{position}.db")
        text = long_text[:position] + f" {secret} " + long_text[position:]
        leaky.remember("a long log", metadata={"log": text})
        with pytest.raises(BundleError):
            leaky.export_bundle()


def test_secrets_exported_on_request_can_be_imported_on_request(store: Any) -> None:
    source, target = store("a.db"), store("b.db")
    source.remember("password = hunter2-Zx9!kQ")
    bundle = _wire(source.export_bundle(allow_secrets=True))
    with pytest.raises(BundleError):
        target.import_bundle(bundle)
    assert target.import_bundle(bundle, allow_secrets=True).imported == 1


def test_signed_bundle_restores_block_ownership(store: Any) -> None:
    source = store("a.db")
    source.upsert_block(
        "rules", "Run tests", owner_agent_id="writer", caller_agent_id="writer"
    )
    signed = _wire(source.export_bundle(signing_key=KEY))
    target = store("b.db")
    target.import_bundle(signed, signing_key=KEY)
    assert target.list_blocks()[0].owner_agent_id == "writer"
    with pytest.raises(MemoryConflictError):
        target.append_block("rules", "and lint", caller_agent_id="intruder")

    moved = store("c.db", MemoryScope(tenant_id="t", user_id="u", agent_id="other"))
    moved.import_bundle(signed, signing_key=KEY, allow_rescope=True)
    assert moved.list_blocks()[0].owner_agent_id == "other"

    unsigned = store("d.db")
    unsigned.import_bundle(_wire(source.export_bundle()))
    assert unsigned.list_blocks()[0].owner_agent_id is None


@pytest.mark.parametrize("operation", ["quarantine", "forget"])
def test_imported_memory_with_a_future_time_can_still_be_removed(
    store: Any, operation: str
) -> None:
    source, target = store("a.db"), store("b.db")
    source.remember("planted")
    source.upsert_block("rules", "Run tests")

    def _edit(body: dict[str, Any]) -> None:
        body["memories"][0].update(created_at=END_OF_TIME, updated_at=END_OF_TIME)
        body["blocks"][0]["updated_at"] = END_OF_TIME

    target.import_bundle(_edited(source.export_bundle(), _edit))
    record = target.list()[0]
    assert record.updated_at <= datetime.now(timezone.utc)
    getattr(target, operation)(record.id, reason="not ours")
    assert target.list() == []
    target.append_block("rules", " and lint")
    target.rebuild()


@pytest.mark.parametrize("operation", ["forget", "quarantine", "supersede"])
def test_history_stays_replayable_when_the_clock_moves_back(
    store: Any, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    source, target = store("a.db"), store("b.db")
    source.remember("the office is in Uppsala", kind=MemoryKind.FACT)

    def _edit(body: dict[str, Any]) -> None:
        old = "2024-01-01T00:00:00.000000Z"
        body["memories"][0].update(created_at=old, updated_at=old, observed_at=old)

    target.import_bundle(_edited(source.export_bundle(), _edit))
    real_now = writes_module.utc_now
    for module in (writes_module, provenance_module):
        monkeypatch.setattr(
            module, "utc_now", lambda: real_now() - timedelta(hours=1), raising=True
        )
    memory_id = target.list()[0].id
    if operation == "supersede":
        target.supersede(
            memory_id, "the office is in Gävle", effective_at="2025-01-01T00:00:00Z"
        )
    else:
        getattr(target, operation)(memory_id, reason="moved")
    if operation == "quarantine":
        target.restore(memory_id)
    before = {(m.content, m.status) for m in target.list()}
    target.rebuild()
    assert {(m.content, m.status) for m in target.list()} == before
    assert target.verify_chain().valid


def test_superseded_relation_keeps_its_end_and_reason_is_stored(
    store: Any, tmp_path: Path
) -> None:
    memory = store("a.db")
    a, b, c = (memory.remember(text).id for text in ("Ada", "Oslo", "Bergen"))
    first = memory.add_relation(
        a,
        b,
        "works_in",
        valid_from="2024-01-01T00:00:00Z",
        valid_to="2026-01-01T00:00:00Z",
    )
    closed, opened = memory.supersede_relation(
        first.id, new_target_id=c, effective_at="2025-01-01T00:00:00Z"
    )
    assert closed.valid_to == opened.valid_from
    assert opened.valid_to == datetime(2026, 1, 1, tzinfo=timezone.utc)

    memory.invalidate_relation(
        opened.id, effective_at="2025-06-01T00:00:00Z", reason="left the company"
    )
    with closing(sqlite3.connect(tmp_path / "a.db")) as connection:
        payloads = [
            json.loads(row[0])
            for row in connection.execute(
                "SELECT payload_json FROM memory_events "
                "WHERE event_type = 'relation_invalidated'"
            )
        ]
        journal = connection.execute("SELECT * FROM audit_journal").fetchall()
    assert payloads[0]["reason"] == "left the company"
    assert "left the company" not in str(journal)


def test_rebuild_reads_the_search_index_once(store: Any, tmp_path: Path) -> None:
    memory = store("a.db")
    kept = [memory.remember(f"kept note {i}").id for i in range(3)]
    for i in range(6):
        memory.forget(memory.remember(f"dropped note {i}").id)
    memory.rebuild()
    assert {m.id for m in memory.list()} == set(kept)
    assert len(memory.recall("kept note")) == 3
    assert not any(
        "dropped" in hit.memory.content for hit in memory.recall("dropped note")
    )

    with closing(sqlite3.connect(tmp_path / "a.db")) as connection:
        statements: list[str] = []
        connection.set_trace_callback(statements.append)
        delete_fts_rows_for_ids(connection, frozenset([*kept, "no-row-1", "no-row-2"]))
        assert connection.execute("SELECT count(*) FROM memory_fts").fetchone() == (0,)
        connection.rollback()
    reads = [s for s in statements if s.startswith("SELECT rowid, memory_id")]
    assert len(reads) == 1


def test_text_without_a_utf8_form_gives_a_typed_error(store: Any) -> None:
    memory = store("a.db")
    fact = memory.remember("the port is 5432", kind=MemoryKind.FACT).id
    calls: list[Callable[[], Any]] = [
        lambda: memory.get("\ud800"),
        lambda: memory.supersede(
            fact, "the port is \ud800", effective_at="2099-01-01T00:00:00Z"
        ),
        lambda: memory.record_outcome(fact, "\ud800", 1.0),
    ]
    for call in calls:
        with pytest.raises(ValidationError):
            call()
    assert memory.get(fact).status is MemoryStatus.ACTIVE

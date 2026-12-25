from __future__ import annotations

import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from mnemocore.agent_memory import MemoryKind, MemoryScope
from mnemocore.agent_memory.client import AgentMemory, SyncAgentMemory
from mnemocore.agent_memory.hashchain import (
    REVALIDATED_EVENT_TYPE,
    append_journal_entry,
    revalidation_ancestry_digest,
    salted_commitment,
    verify_commitments,
)
from mnemocore.agent_memory.portable import export_bundle, import_bundle
from mnemocore.cli import v3_cli
from tests.agent_memory.test_schema_v2 import _create_v2_database

SCOPE = MemoryScope(tenant_id="acme", user_id="alice", agent_id="assistant")


def _populate(db: Path) -> tuple[str, str, str]:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        first = memory.remember("Alpha fact about deployments.", kind=MemoryKind.FACT)
        second = memory.remember("Beta fact about rollbacks.")
        replacement = memory.supersede(
            first.id,
            "Alpha fact, corrected.",
            effective_at="2026-07-01T00:00:00.000000Z",
        )
        memory.quarantine(second.id, reason="suspicious")
        memory.restore(second.id, reason="reviewed")
    return first.id, second.id, replacement.id


def _verify(db: Path):
    with closing(sqlite3.connect(db)) as conn:
        return verify_commitments(conn, SCOPE.scope_key)


def _exec(db: Path, sql: str, params: tuple = ()) -> None:
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(sql, params)
        conn.commit()


def test_untouched_store_verifies(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    _populate(db)
    result = _verify(db)
    assert result.valid is True
    assert result.checked_count == 3
    assert result.mismatched_ids == ()
    assert result.missing_ids == ()
    assert result.unanchored_ids == ()


def test_content_tamper_detected(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        rec = memory.remember("Original content.")
    _exec(db, "UPDATE memories SET content='forged' WHERE id=?", (rec.id,))
    result = _verify(db)
    assert result.valid is False
    assert result.mismatched_ids == (rec.id,)


def test_metadata_trust_escalation_detected(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        rec = memory.remember("Untrusted claim.")
    with closing(sqlite3.connect(db)) as conn:
        raw = conn.execute(
            "SELECT metadata_json FROM memories WHERE id=?", (rec.id,)
        ).fetchone()[0]
        meta = json.loads(raw)
        meta["provenance"] = {"source_trust": "user_direct", "attested": True}
        conn.execute(
            "UPDATE memories SET metadata_json=? WHERE id=?",
            (json.dumps(meta, sort_keys=True), rec.id),
        )
        conn.commit()
    result = _verify(db)
    assert result.valid is False
    assert result.mismatched_ids == (rec.id,)


def test_recomputed_commitment_row_caught_by_journal_anchor(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        rec = memory.remember("Original content.")
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE memories SET content='forged' WHERE id=?", (rec.id,))
        salt = conn.execute(
            "SELECT content_salt FROM memory_commitments WHERE memory_id=?",
            (rec.id,),
        ).fetchone()[0]
        conn.execute(
            "UPDATE memory_commitments SET content_hash=? WHERE memory_id=?",
            (salted_commitment(salt, "forged"), rec.id),
        )
        conn.commit()
    result = _verify(db)
    assert result.valid is False
    assert result.mismatched_ids == (rec.id,)


def test_missing_commitment_row_is_invalid(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        rec = memory.remember("Some content.")
    _exec(db, "DELETE FROM memory_commitments WHERE memory_id=?", (rec.id,))
    result = _verify(db)
    assert result.valid is False
    assert result.missing_ids == (rec.id,)


def test_bundle_imported_memories_are_unanchored_not_invalid(tmp_path: Path) -> None:
    src_path = tmp_path / "src.db"
    dst_path = tmp_path / "dst.db"
    dst_scope = MemoryScope(
        tenant_id="acme", user_id="alice_copy", agent_id="assistant"
    )
    with SyncAgentMemory.open(src_path, scope=SCOPE) as src:
        r1 = src.remember("Checklists help code reviews.")
        r2 = src.remember("Pipelines run unit suites first.")
    with closing(sqlite3.connect(src_path)) as src_conn:
        bundle = export_bundle(src_conn, SCOPE)
    with SyncAgentMemory.open(dst_path, scope=dst_scope):
        pass
    with closing(sqlite3.connect(dst_path)) as dst_conn:
        report = import_bundle(dst_conn, dst_scope, bundle, allow_rescope=True)
        assert report.imported == 2
        result = verify_commitments(dst_conn, dst_scope.scope_key)
    assert result.valid is True
    assert result.checked_count == 2
    assert set(result.unanchored_ids) == {r1.id, r2.id}


def test_erase_then_reimport_is_valid_and_unanchored(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        first = memory.remember("Alpha secret fact.", metadata={"k": "v"})
        second = memory.remember("Beta fact.")
        assert memory.verify_commitments().valid is True
        bundle = memory.export_bundle()
        memory.erase([first.id])
        # import_bundle() refuses to resurrect erased tombstones.
        report = memory.import_bundle(bundle)
        assert report.skipped_erased == 1
        assert report.imported == 0
        result = memory.verify_commitments()
    assert result.valid is True
    assert result.mismatched_ids == ()
    assert second.id not in result.unanchored_ids
    # Defense-in-depth: even if an erased ID is re-inserted directly, the
    # pre-erasure journal anchor is discarded.
    with closing(sqlite3.connect(db)) as conn:
        from mnemocore.agent_memory.hashchain import _commitment_anchors

        anchors = _commitment_anchors(conn, SCOPE.scope_key)
        assert first.id not in anchors
        assert second.id in anchors


def test_lifecycle_entries_do_not_anchor_bundle_imported_memory(
    tmp_path: Path,
) -> None:
    src_path = tmp_path / "src.db"
    dst_path = tmp_path / "dst.db"
    with SyncAgentMemory.open(src_path, scope=SCOPE) as src:
        rec = src.remember("Checklists help code reviews.")
        bundle = src.export_bundle()
    with SyncAgentMemory.open(dst_path, scope=SCOPE) as dst:
        dst.import_bundle(bundle)
        dst.quarantine(rec.id, reason="suspicious")
        dst.restore(rec.id, reason="reviewed")
        result = dst.verify_commitments()
    assert result.valid is True
    assert result.unanchored_ids == (rec.id,)


def test_journal_metadata_hash_anchor_catches_recomputed_metadata(
    tmp_path: Path,
) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        rec = memory.remember("Untrusted claim.")
    with closing(sqlite3.connect(db)) as conn:
        raw = conn.execute(
            "SELECT metadata_json FROM memories WHERE id=?", (rec.id,)
        ).fetchone()[0]
        meta = json.loads(raw)
        meta["provenance"] = {"source_trust": "user_direct", "attested": True}
        forged = json.dumps(meta, sort_keys=True)
        salt = conn.execute(
            "SELECT content_salt FROM memory_commitments WHERE memory_id=?",
            (rec.id,),
        ).fetchone()[0]
        conn.execute("UPDATE memories SET metadata_json=? WHERE id=?", (forged, rec.id))
        conn.execute(
            "UPDATE memory_commitments SET metadata_hash=? WHERE memory_id=?",
            (salted_commitment(salt, forged), rec.id),
        )
        conn.commit()
    result = _verify(db)
    assert result.valid is False
    assert result.mismatched_ids == (rec.id,)


def test_v2_migrated_memories_are_unanchored_not_invalid(tmp_path: Path) -> None:
    db = tmp_path / "v2.db"
    scope = _create_v2_database(db)
    with SyncAgentMemory.open(db, scope=scope):
        pass
    with closing(sqlite3.connect(db)) as conn:
        result = verify_commitments(conn, scope.scope_key)
    assert result.valid is True
    assert result.checked_count == 2
    assert set(result.unanchored_ids) == {"v2-mem-1", "v2-mem-2"}


def test_client_wrappers_expose_verify_commitments(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember("Wrapper check.")
        sync_result = memory.verify_commitments()
    assert sync_result.valid is True
    assert sync_result.checked_count == 1


async def test_async_client_verify_commitments(tmp_path: Path) -> None:
    memory = await AgentMemory.open(tmp_path / "m.db", scope=SCOPE)
    try:
        await memory.remember("Async wrapper check.")
        result = await memory.verify_commitments()
    finally:
        await memory.close()
    assert result.valid is True
    assert result.checked_count == 1


def test_cli_verify_fails_on_tampered_content(tmp_path: Path) -> None:
    db = tmp_path / "cli.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        rec = memory.remember("Original content.")
    _exec(db, "UPDATE memories SET content='forged' WHERE id=?", (rec.id,))
    out = io.StringIO()
    rc = v3_cli.main(
        [
            "--db",
            str(db),
            "--tenant",
            SCOPE.tenant_id,
            "--user",
            SCOPE.user_id,
            "--agent",
            SCOPE.agent_id,
            "--json",
            "verify",
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc == 1
    payload = json.loads(out.getvalue())
    assert payload["chain"]["valid"] is True
    assert payload["commitments"]["valid"] is False
    assert payload["commitments"]["mismatched_ids"] == [rec.id]


def test_verify_commitments_reads_one_snapshot_and_leaves_no_transaction(
    tmp_path: Path,
) -> None:
    db = tmp_path / "snapshot.db"
    _populate(db)
    with closing(sqlite3.connect(db)) as conn:
        assert verify_commitments(conn, SCOPE.scope_key).valid
        assert not conn.in_transaction
        conn.execute("BEGIN")
        assert verify_commitments(conn, SCOPE.scope_key).valid
        assert conn.in_transaction  # a caller-owned transaction is left open
        conn.rollback()


# ---------------------------------------------------------------------------
# Revalidation entries are bound to the memory's content commitment
# ---------------------------------------------------------------------------


def _derived_pair(memory: SyncAgentMemory) -> tuple[str, str]:
    fact = memory.remember("Atlas listens on 47319.", kind=MemoryKind.FACT)
    note = memory.remember_derived(
        "Handoff: Atlas on 47319.", source_memory_ids=[fact.id]
    )
    memory.supersede(
        fact.id, "Atlas listens on 51842.", effective_at="2026-12-01T00:00:00Z"
    )
    return fact.id, note.id


def _forge_revalidation(db: Path, memory_id: str, **payload_overrides) -> None:
    """Append a forged ``revalidated`` entry the way a DB writer without the key could."""
    with closing(sqlite3.connect(db)) as conn:
        content_hash = conn.execute(
            "SELECT content_hash FROM memory_commitments WHERE memory_id = ?",
            (memory_id,),
        ).fetchone()[0]
        ancestors = {"forged-ancestor": "forged-ancestor"}
        payload = {
            "status": "active",
            "ancestors": ancestors,
            "ancestry_digest": revalidation_ancestry_digest(ancestors),
        }
        payload.update(payload_overrides)
        commitment = payload.pop("commitment", content_hash)
        append_journal_entry(
            conn,
            scope_key=SCOPE.scope_key,
            event_type=REVALIDATED_EVENT_TYPE,
            memory_id=memory_id,
            commitment=commitment,
            payload=payload,
        )
        conn.commit()


def test_revalidation_is_checked_and_valid(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        _, note_id = _derived_pair(memory)
        memory.revalidate(note_id, reason="checked")
        result = memory.verify_commitments()
    assert result.valid is True
    assert result.revalidation_checked_count == 1
    assert result.revalidation_mismatched_ids == ()


def test_revalidation_bound_to_another_commitment_is_caught(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        _, note_id = _derived_pair(memory)
    _forge_revalidation(db, note_id, commitment="0" * 64)
    result = _verify(db)
    assert result.valid is False
    assert result.revalidation_mismatched_ids == (note_id,)
    assert result.mismatched_ids == ()
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        assert memory.source_revisions([note_id])[note_id].revalidated is False


def test_revalidation_with_inconsistent_digest_is_reported(tmp_path: Path) -> None:
    # ancestry_digest is an unkeyed consistency check, not forgery protection:
    # an entry whose map and digest disagree is reported, nothing more.
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        fact_id, note_id = _derived_pair(memory)
    _forge_revalidation(db, note_id, ancestry_digest="0" * 64)
    result = _verify(db)
    assert result.valid is False
    assert result.revalidation_mismatched_ids == (note_id,)
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        verdict = memory.source_revisions([note_id])[note_id]
        assert verdict.revalidated is False
        assert verdict.stale_source_ids == (fact_id,)


def test_revalidation_does_not_survive_erase_and_reimport(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        fact_id, note_id = _derived_pair(memory)
        bundle = memory.export_bundle()
        memory.revalidate(note_id)
        assert memory.source_revisions([note_id])[note_id].revalidated is True
        memory.erase([fact_id], cascade=True)
        # import_bundle() refuses to resurrect erased IDs.
        report = memory.import_bundle(bundle)
        assert report.skipped_erased == 2
        verdicts = memory.source_revisions([note_id])
        result = memory.verify_commitments()
    assert verdicts == {}
    assert result.valid is True
    assert result.revalidation_checked_count == 0
    # Defense-in-depth: pre-erasure revalidation anchors are discarded in journal.
    with closing(sqlite3.connect(db)) as conn:
        from mnemocore.agent_memory.hashchain import _revalidation_anchors

        assert note_id not in _revalidation_anchors(conn, SCOPE.scope_key)

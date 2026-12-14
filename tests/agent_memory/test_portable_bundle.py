from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory.admission import AdmissionConfig, AdmissionFilter
from mnemocore.agent_memory.blocks import list_blocks, upsert_block
from mnemocore.agent_memory.client import SyncAgentMemory
from mnemocore.agent_memory.hashchain import canonical_sha256, verify_chain
from mnemocore.agent_memory.models import MemoryKind, MemoryScope
from mnemocore.agent_memory.portable import (
    BUNDLE_FORMAT,
    BundleError,
    export_bundle,
    import_bundle,
    verify_bundle,
)


def _scope(user_id: str = "alice", agent_id: str = "assistant") -> MemoryScope:
    return MemoryScope(tenant_id="acme", user_id=user_id, agent_id=agent_id)


def _walk_values(node: Any) -> list[Any]:
    values: list[Any] = [node]
    if isinstance(node, dict):
        for v in node.values():
            values.extend(_walk_values(v))
    elif isinstance(node, list):
        for v in node:
            values.extend(_walk_values(v))
    return values


def _synthetic_openai_token() -> str:
    return "sk-" + "proj-" + ("AbCdEfGh1234567890" * 2)


def _synthetic_aws_key() -> str:
    return "AKIA" + "IOSFODNN7EXAMPLE"


def _insert_test_relation(
    conn: sqlite3.Connection,
    scope: MemoryScope,
    rel_id: str,
    source_id: str,
    target_id: str,
    relation_type: str,
    confidence: float = 0.75,
) -> None:
    row = conn.execute(
        "SELECT id FROM memory_events WHERE memory_id = ? AND scope_key = ? LIMIT 1",
        (source_id, scope.scope_key),
    ).fetchone()
    assert row is not None
    conn.execute(
        """
        INSERT INTO memory_relations (
            id, scope_key, source_id, target_id, relation_type,
            valid_from, valid_to, confidence, event_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            rel_id,
            scope.scope_key,
            source_id,
            target_id,
            relation_type,
            None,
            None,
            confidence,
            str(row[0]),
            "2026-01-01T00:00:00.000000Z",
        ),
    )
    conn.commit()


def test_export_verify_import_roundtrip_and_rebuild(tmp_path: Path) -> None:
    src_path = tmp_path / "src.db"
    dst_path = tmp_path / "dst.db"
    src_scope = _scope("alice")
    dst_scope = _scope("alice_copy")

    with SyncAgentMemory.open(src_path, scope=src_scope) as src:
        r1 = src.remember(
            "User prefers structured checklists for code reviews.",
            kind=MemoryKind.PREFERENCE,
            metadata={"score": 0.875, "nested": {"weights": [0.25, 0.5]}},
            confidence=0.925,
        )
        r2 = src.remember(
            "Release pipeline validates unit suites before packaging.",
            kind=MemoryKind.FACT,
            metadata={"stage": "ci"},
            confidence=0.8,
        )

    with sqlite3.connect(src_path) as src_conn:
        _insert_test_relation(
            src_conn, src_scope, "rel-1", r1.id, r2.id, "supports", confidence=0.75
        )
        upsert_block(
            src_conn,
            src_scope,
            "persona",
            "Concise systems assistant.",
            description="Core assistant persona",
            char_limit=200,
        )
        upsert_block(
            src_conn,
            src_scope,
            "directives",
            "Never leak credentials.",
            read_only=True,
        )
        bundle = export_bundle(src_conn, src_scope)
        src_salt_row = src_conn.execute(
            "SELECT content_salt FROM memory_commitments WHERE memory_id = ?",
            (r1.id,),
        ).fetchone()

    assert bundle["format"] == BUNDLE_FORMAT
    assert bundle["body_sha256"] == canonical_sha256(bundle["body"])
    # Zero raw JSON floats anywhere in body (deterministic across platforms).
    assert not any(isinstance(v, float) for v in _walk_values(bundle["body"]))
    # Commitment salts must never appear in exported JSON.
    if src_salt_row is not None:
        assert str(src_salt_row[0]) not in json.dumps(bundle)

    verified = verify_bundle(bundle)
    assert len(verified["memories"]) == 2
    assert len(verified["relations"]) == 1
    assert len(verified["blocks"]) == 2

    # Initialize target store schema, then import into dst_scope.
    with SyncAgentMemory.open(dst_path, scope=dst_scope):
        pass

    with sqlite3.connect(dst_path) as dst_conn:
        report = import_bundle(dst_conn, dst_scope, bundle)
        assert report.imported == 2
        assert report.skipped_existing == 0
        assert report.blocks_imported == 2
        assert report.body_sha256 == bundle["body_sha256"]
        assert report.journal_head is not None

        chain = verify_chain(dst_conn, dst_scope.scope_key)
        assert chain.valid is True
        assert chain.head_hash == report.journal_head

        dst_blocks = list_blocks(dst_conn, dst_scope)
        assert [b.label for b in dst_blocks] == ["directives", "persona"]
        assert dst_blocks[0].read_only is True

        rel_rows = dst_conn.execute(
            "SELECT id, source_id, target_id, relation_type, confidence "
            "FROM memory_relations WHERE scope_key = ?",
            (dst_scope.scope_key,),
        ).fetchall()
        assert len(rel_rows) == 1
        assert rel_rows[0][0] == "rel-1"
        assert float(rel_rows[0][4]) == pytest.approx(0.75, abs=1e-3)

        dst_salt_row = dst_conn.execute(
            "SELECT content_salt FROM memory_commitments WHERE memory_id = ?",
            (r1.id,),
        ).fetchone()
        assert dst_salt_row is not None
        if src_salt_row is not None:
            assert str(dst_salt_row[0]) != str(src_salt_row[0])

        # Re-importing the exact same bundle into the same scope is idempotent.
        report_again = import_bundle(dst_conn, dst_scope, bundle)
        assert report_again.imported == 0
        assert report_again.skipped_existing == 2
        assert report_again.blocks_imported == 0

    with SyncAgentMemory.open(dst_path, scope=dst_scope) as dst:
        listed = dst.list()
        assert len(listed) == 2
        by_id = {rec.id: rec for rec in listed}
        assert by_id[r1.id].confidence == pytest.approx(0.925, abs=1e-3)
        assert by_id[r1.id].metadata["score"] == pytest.approx(0.875, abs=1e-3)
        assert by_id[r1.id].metadata["nested"]["weights"][0] == pytest.approx(
            0.25, abs=1e-3
        )
        hits = dst.recall("checklists")
        assert any(hit.memory.id == r1.id for hit in hits)
        rebuilt_count = dst.rebuild()
        assert rebuilt_count == 2


def test_export_excludes_forgotten_and_superseded(tmp_path: Path) -> None:
    db_path = tmp_path / "erased.db"
    scope = _scope("bob")

    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        keep = mem.remember("Keep active architecture note.")
        to_forget = mem.remember("Temporary note to be forgotten.")
        old_fact = mem.remember("Service listens on port 8000.", kind=MemoryKind.FACT)
        mem.supersede(
            old_fact.id,
            "Service listens on port 9000.",
            effective_at="2026-01-02T00:00:00Z",
        )
        mem.forget(to_forget.id)

    with sqlite3.connect(db_path) as conn:
        _insert_test_relation(
            conn, scope, "rel-forgotten", keep.id, to_forget.id, "ref"
        )
        bundle = export_bundle(conn, scope)

    exported_ids = {m["id"] for m in bundle["body"]["memories"]}
    assert keep.id in exported_ids
    assert to_forget.id not in exported_ids
    assert old_fact.id not in exported_ids
    # Relations pointing to excluded memories are omitted too.
    assert bundle["body"]["relations"] == []


def test_verify_and_tamper_rejection(tmp_path: Path) -> None:
    db_path = tmp_path / "tamper.db"
    scope = _scope("carol")
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        mem.remember("Deterministic bundle content.")
    with sqlite3.connect(db_path) as conn:
        bundle = export_bundle(conn, scope)

    tampered_content = copy.deepcopy(bundle)
    tampered_content["body"]["memories"][0]["content"] = "Tampered content!"
    with pytest.raises(BundleError):
        verify_bundle(tampered_content)

    bad_format = copy.deepcopy(bundle)
    bad_format["format"] = "mnemocore.portable/999"
    with pytest.raises(BundleError):
        verify_bundle(bad_format)

    raw_float_body = copy.deepcopy(bundle)
    raw_float_body["body"]["memories"][0]["metadata"]["raw"] = 0.5
    raw_float_body["body_sha256"] = canonical_sha256(raw_float_body["body"])
    with pytest.raises(BundleError):
        verify_bundle(raw_float_body)


def test_import_rejects_secrets_and_admission_atomically(tmp_path: Path) -> None:
    src_path = tmp_path / "secret_src.db"
    dst_path = tmp_path / "secret_dst.db"
    scope = _scope("dave")

    with SyncAgentMemory.open(src_path, scope=scope) as mem:
        mem.remember("Clean memory that would precede a poisoned item.")
        mem.remember("Second memory whose metadata will hold a synthetic secret.")
    with sqlite3.connect(src_path) as conn:
        base_bundle = export_bundle(conn, scope)

    with SyncAgentMemory.open(dst_path, scope=scope):
        pass

    # Case 1: Secret hidden inside nested metadata on 2nd memory -> zero writes!
    meta_poison = copy.deepcopy(base_bundle)
    meta_poison["body"]["memories"][1]["metadata"] = {
        "token": _synthetic_openai_token()
    }
    meta_poison["body_sha256"] = canonical_sha256(meta_poison["body"])
    with sqlite3.connect(dst_path) as dst_conn:
        with pytest.raises(BundleError):
            import_bundle(dst_conn, scope, meta_poison)
        count = dst_conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert count == 0

    # Case 2: Secret inside a memory block -> zero writes!
    block_poison = copy.deepcopy(base_bundle)
    block_poison["body"]["blocks"] = [
        {
            "label": "creds",
            "value": f"aws={_synthetic_aws_key()}",
            "description": "poison block",
            "char_limit": 500,
            "read_only": False,
            "version": 1,
            "updated_at": block_poison["body"]["memories"][0]["created_at"],
        }
    ]
    block_poison["body_sha256"] = canonical_sha256(block_poison["body"])
    with sqlite3.connect(dst_path) as dst_conn:
        with pytest.raises(BundleError):
            import_bundle(dst_conn, scope, block_poison)
        assert dst_conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
        assert dst_conn.execute("SELECT COUNT(*) FROM memory_blocks").fetchone()[0] == 0

    # Case 3: Custom AdmissionFilter rejection -> zero writes!
    strict_filter = AdmissionFilter(AdmissionConfig(min_length=200))
    with sqlite3.connect(dst_path) as dst_conn:
        with pytest.raises(BundleError):
            import_bundle(dst_conn, scope, base_bundle, admission_filter=strict_filter)
        assert dst_conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0


def test_trust_ledger_flag_and_cross_scope_conflict(tmp_path: Path) -> None:
    src_path = tmp_path / "util_src.db"
    dst_path = tmp_path / "util_dst.db"
    src_scope = _scope("eve")
    other_scope = _scope("frank")

    with SyncAgentMemory.open(src_path, scope=src_scope) as mem:
        rec = mem.remember("High-utility troubleshooting recipe.")

    with sqlite3.connect(src_path) as src_conn:
        src_conn.execute(
            """
            INSERT INTO memory_utility (
                memory_id, scope_key, alpha, beta, helped_count,
                harmed_count, neutral_count, retrieval_count, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.id,
                src_scope.scope_key,
                5.25,
                1.5,
                4,
                0,
                1,
                5,
                "2026-01-01T00:00:00.000000Z",
            ),
        )
        src_conn.commit()
        bundle = export_bundle(src_conn, src_scope)

    assert len(bundle["body"]["utility"]) == 1

    # By default trust_ledger=False ignores incoming utility rows.
    with SyncAgentMemory.open(dst_path, scope=src_scope):
        pass
    with sqlite3.connect(dst_path) as dst_conn:
        import_bundle(dst_conn, src_scope, bundle, trust_ledger=False)
        assert (
            dst_conn.execute(
                "SELECT COUNT(*) FROM memory_utility WHERE scope_key = ?",
                (src_scope.scope_key,),
            ).fetchone()[0]
            == 0
        )

        # With trust_ledger=True, utility is restored cleanly in target scope.
        import_bundle(dst_conn, src_scope, bundle, trust_ledger=True)
        util_row = dst_conn.execute(
            "SELECT alpha, beta, helped_count FROM memory_utility WHERE memory_id = ?",
            (rec.id,),
        ).fetchone()
        assert util_row is not None
        assert float(util_row[0]) == pytest.approx(5.25, abs=1e-3)
        assert float(util_row[1]) == pytest.approx(1.5, abs=1e-3)
        assert int(util_row[2]) == 4

        # Cross-scope memory ID hijack is rejected without modifying DB.
        with pytest.raises(BundleError):
            import_bundle(dst_conn, other_scope, bundle)
        assert (
            dst_conn.execute(
                "SELECT COUNT(*) FROM memories WHERE scope_key = ?",
                (other_scope.scope_key,),
            ).fetchone()[0]
            == 0
        )

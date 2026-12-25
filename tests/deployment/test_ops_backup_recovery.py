"""Operational verification tests for backup, restore, sidecar rebuild, FTS5 fallback,
schema-version rollback guard, and concurrent WAL access (P0-5).
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryScope,
    StorageError,
    SyncAgentMemory,
    export_bundle,
    import_bundle,
    verify_bundle,
)
from mnemocore.hybrid import ScopedFTSIndex, SyncHybridMemoryRuntime


def _scope(tag: str = "ops") -> MemoryScope:
    return MemoryScope(
        tenant_id="acme",
        user_id="ops-user",
        agent_id=f"agent-{tag}",
        project_id="prod",
    )


def test_online_wal_backup_and_restore_preserves_chain_and_commitments(
    tmp_path: Path,
) -> None:
    scope = _scope("wal")
    src_db = tmp_path / "live.db"
    backup_db = tmp_path / "backup_online.db"
    restored_db = tmp_path / "restored.db"

    with SyncAgentMemory.open(src_db, scope=scope) as mem:
        r1 = mem.remember("Primary PostgreSQL runs on port 5432.", kind=MemoryKind.FACT)
        r2 = mem.remember("WAL backups run every hour.", kind=MemoryKind.FACT)
        mem.upsert_block("runbook", "Always verify chain after restore.")

        # Perform online SQLite backup while live store is open in WAL mode.
        src_conn = sqlite3.connect(src_db)
        dst_conn = sqlite3.connect(backup_db)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()

    # Copy single-file snapshot to a fresh restore path (no WAL/SHM needed).
    restored_db.write_bytes(backup_db.read_bytes())

    with SyncAgentMemory.open(restored_db, scope=scope) as restored:
        assert restored.verify_chain().valid is True
        assert restored.verify_commitments().valid is True
        assert restored.get(r1.id).content == r1.content
        assert restored.get(r2.id).content == r2.content
        blk = restored.get_block("runbook")
        assert blk is not None and blk.value == "Always verify chain after restore."


def test_vacuum_into_snapshot_backup_and_restore(tmp_path: Path) -> None:
    scope = _scope("vacuum")
    src_db = tmp_path / "src.db"
    snap_db = tmp_path / "snapshot.db"

    with SyncAgentMemory.open(src_db, scope=scope) as mem:
        rec = mem.remember("Snapshot verification record.", kind=MemoryKind.FACT)
        conn = sqlite3.connect(src_db)
        try:
            conn.execute("VACUUM INTO ?", (str(snap_db),))
        finally:
            conn.close()

    with SyncAgentMemory.open(snap_db, scope=scope) as restored:
        assert restored.verify_chain().valid is True
        assert restored.verify_commitments().valid is True
        assert restored.get(rec.id).content == rec.content


def test_signed_portable_bundle_backup_restore_and_verify(tmp_path: Path) -> None:
    scope = _scope("bundle")
    key = b"ops-bundle-hmac-key-32-bytes-001"
    src_db = tmp_path / "src_bundle.db"
    dst_db = tmp_path / "dst_bundle.db"

    with SyncAgentMemory.open(src_db, scope=scope) as mem:
        mem.remember("Disaster recovery RTO is 15 minutes.", kind=MemoryKind.FACT)
        mem.upsert_block("policy", "Keep offline signed backups.", read_only=True)

    src_conn = sqlite3.connect(src_db)
    try:
        bundle = export_bundle(src_conn, scope, signing_key=key)
    finally:
        src_conn.close()

    verify_bundle(bundle, signing_key=key)

    with SyncAgentMemory.open(dst_db, scope=scope) as _:
        pass
    dst_conn = sqlite3.connect(dst_db)
    try:
        report = import_bundle(dst_conn, scope, bundle, signing_key=key)
    finally:
        dst_conn.close()

    assert report.imported == 1
    assert report.blocks_imported == 1
    with SyncAgentMemory.open(dst_db, scope=scope) as restored:
        assert restored.verify_chain().valid is True
        assert restored.verify_commitments().valid is True
        blk = restored.get_block("policy")
        assert blk is not None and blk.read_only is True


def test_sidecar_delete_and_automatic_rebuild(tmp_path: Path) -> None:
    scope = _scope("sidecar")
    db_path = tmp_path / "main.db"
    sidecar = Path(f"{db_path}.hybrid.db")

    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        mem.remember(
            "ServiceAlpha connects to ServiceBeta on port 7000.", kind=MemoryKind.FACT
        )
        mem.remember(
            "ServiceBeta connects to ServiceGamma for metrics.", kind=MemoryKind.FACT
        )
        rt = SyncHybridMemoryRuntime(
            mem, scope=scope, enable_ppr=True, persist_projections=True
        )
        try:
            hits_before = rt.recall(scope, "ServiceAlpha ServiceBeta", limit=5)
            assert hits_before
        finally:
            rt.close()

    assert sidecar.exists()
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{sidecar}{suffix}")
        if candidate.exists():
            candidate.unlink()
    assert not sidecar.exists()

    # Reopening with persist_projections=True rebuilds the sidecar cleanly from main.db.
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        rt = SyncHybridMemoryRuntime(
            mem, scope=scope, enable_ppr=True, persist_projections=True
        )
        try:
            hits_after = rt.recall(scope, "ServiceAlpha ServiceBeta", limit=5)
            assert hits_after
            assert hits_after[0].memory.id == hits_before[0].memory.id
        finally:
            rt.close()
    assert sidecar.exists()


def test_unknown_future_schema_version_fails_closed_for_safe_rollback(
    tmp_path: Path,
) -> None:
    scope = _scope("schema")
    db_path = tmp_path / "future.db"
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        mem.remember("Baseline v3 row")

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA user_version = 99")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(StorageError):
        with SyncAgentMemory.open(db_path, scope=scope) as mem:
            mem.list(limit=10)


def test_scoped_fts_pure_python_fallback_preserves_scope_and_ranking(
    tmp_path: Path,
) -> None:
    scope_a = _scope("fts_a")
    scope_b = _scope("fts_b")
    db_path = tmp_path / "fts_fallback.db"

    with SyncAgentMemory.open(db_path, scope=scope_a) as mem_a:
        rec_a = mem_a.remember(
            "PostgreSQL WAL archiving runs on port 5432.", kind=MemoryKind.FACT
        )
    with SyncAgentMemory.open(db_path, scope=scope_b) as mem_b:
        rec_b = mem_b.remember(
            "PostgreSQL WAL archiving runs on port 9999.", kind=MemoryKind.FACT
        )

    index_a = ScopedFTSIndex(scope_a, use_fts5=False)
    assert index_a.backend != "fts5"
    index_a.rebuild([rec_a])
    # Foreign-scope records must be rejected by exact-scope FTS index.
    with pytest.raises(Exception):
        index_a.upsert(rec_b)
    scored = index_a.search(scope_a, "PostgreSQL WAL port 5432", limit=5)
    assert scored and scored[0].memory_id == rec_a.id
    with pytest.raises(Exception):
        index_a.search(scope_b, "PostgreSQL", limit=5)


def test_concurrent_wal_readers_and_writer_with_online_backup(tmp_path: Path) -> None:
    scope = _scope("conc")
    db_path = tmp_path / "conc.db"
    backup_path = tmp_path / "conc_backup.db"
    errors: list[Exception] = []

    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        mem.remember("Initial seeded fact for concurrent readers.")

        def writer() -> None:
            try:
                for i in range(12):
                    mem.remember(f"Concurrent writer fact #{i} alpha")
            except Exception as exc:  # pragma: no cover - asserted empty
                errors.append(exc)

        def reader() -> None:
            try:
                for _ in range(15):
                    mem.recall("Concurrent writer alpha", limit=5)
            except Exception as exc:  # pragma: no cover - asserted empty
                errors.append(exc)

        def backuper() -> None:
            try:
                src = sqlite3.connect(db_path, timeout=10)
                dst = sqlite3.connect(backup_path)
                try:
                    src.backup(dst)
                finally:
                    dst.close()
                    src.close()
            except Exception as exc:  # pragma: no cover - asserted empty
                errors.append(exc)

        threads = [
            threading.Thread(target=writer),
            threading.Thread(target=reader),
            threading.Thread(target=reader),
            threading.Thread(target=backuper),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert not errors, errors
        assert mem.verify_chain().valid is True
        assert mem.verify_commitments().valid is True

    with SyncAgentMemory.open(backup_path, scope=scope) as snap:
        assert snap.verify_chain().valid is True
        assert snap.verify_commitments().valid is True

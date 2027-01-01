"""Tests for P1-9 pre-compaction flush and persistent reviewed-proposal queue."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryConflictError,
    MemoryKind,
    MemoryNotFoundError,
    MemoryScope,
    SyncAgentMemory,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.integrations.bridge import (
    AgentMemoryBridge,
    IntegrationError,
    IntegrationPolicy,
)


def _scope(user: str = "u1") -> MemoryScope:
    return MemoryScope(tenant_id="pq", user_id=user, agent_id="a1", project_id="p1")


def test_persistent_review_proposal_queue_lifecycle_scope_revision_and_erasure(
    tmp_path: Path,
) -> None:
    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "queue.db"
    scope_a = _scope("alice")
    scope_b = _scope("bob")

    with SyncAgentMemory.open(db, scope=scope_a) as mem_a:
        target = mem_a.remember("Service port is 8080.", kind=MemoryKind.FACT)

    queue = PersistentProposalQueue(db)

    # 1. Submit idempotently in scope A.
    p1 = queue.submit(
        scope_a,
        content="Backup runs at 03:00 UTC.",
        kind=MemoryKind.FACT,
        metadata={"source": "compaction"},
    )
    p1_dup = queue.submit(
        scope_a,
        content="Backup runs at 03:00 UTC.",
        kind=MemoryKind.FACT,
        metadata={"source": "compaction"},
    )
    assert p1.id == p1_dup.id
    assert p1.status == "pending"

    # 2. Cross-scope visibility/approval/apply must fail closed.
    assert queue.list_proposals(scope_b) == ()
    with pytest.raises(MemoryNotFoundError):
        queue.approve(scope_b, p1.id, reviewer_id="bob")

    # 3. Unapproved proposal CANNOT be applied (no silent writes).
    with SyncAgentMemory.open(db, scope=scope_a) as mem_a:
        with pytest.raises(MemoryConflictError, match="approved"):
            queue.apply(scope_a, p1.id, memory=mem_a)

    # 4. Approve then apply atomically -> writes memory and records applied_memory_id.
    approved = queue.approve(scope_a, p1.id, reviewer_id="alice")
    assert approved.status == "approved"
    with SyncAgentMemory.open(db, scope=scope_a) as mem_a:
        applied, record = queue.apply(scope_a, p1.id, memory=mem_a)
        assert applied.status == "applied"
        assert applied.applied_memory_id == record.id
        assert mem_a.get(record.id).content == "Backup runs at 03:00 UTC."

        # Re-applying already-applied proposal fails closed.
        with pytest.raises(MemoryConflictError):
            queue.apply(scope_a, p1.id, memory=mem_a)

    # 5. Stale revision check on target_memory_id fails closed!
    p_stale = queue.submit(
        scope_a,
        content="Service port is 9090.",
        kind=MemoryKind.FACT,
        target_memory_id=target.id,
        expected_target_updated_at="2020-01-01T00:00:00+00:00",
    )
    queue.approve(scope_a, p_stale.id, reviewer_id="alice")
    with SyncAgentMemory.open(db, scope=scope_a) as mem_a:
        with pytest.raises(MemoryConflictError, match="revision"):
            queue.apply(scope_a, p_stale.id, memory=mem_a)

    # 6. Revoke prevents future apply.
    p_rev = queue.submit(
        scope_a, content="Revoked proposal note.", kind=MemoryKind.OBSERVATION
    )
    revoked = queue.revoke(scope_a, p_rev.id, reviewer_id="alice")
    assert revoked.status == "revoked"
    with pytest.raises(MemoryConflictError):
        queue.approve(scope_a, p_rev.id, reviewer_id="alice")

    # 7. Physical erasure removes proposals in scope A and keeps audit chain valid!
    erased_count = queue.erase_proposals(scope_a)
    assert erased_count == 3
    assert queue.list_proposals(scope_a) == ()
    with SyncAgentMemory.open(db, scope=scope_a) as mem_a:
        assert mem_a.verify_chain().valid is True


def test_bridge_pre_compaction_flush_direct_assisted_idempotent_and_bounded(
    tmp_path: Path,
) -> None:
    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "flush.db"
    scope = _scope("flush_user")

    async def _run() -> None:
        store = await SQLiteMemoryStore.open(db)
        try:
            mem = AgentMemory(store, scope)

            # 1. Read-only policy without proposal_queue fails closed.
            ro_bridge = AgentMemoryBridge(
                mem, policy=IntegrationPolicy(allow_writes=False)
            )
            with pytest.raises(IntegrationError):
                await ro_bridge.pre_compaction_flush(["turn 1"], flush_id="f0")

            # 2. Assisted review mode queues proposals without writing to memories!
            queue = PersistentProposalQueue(db)
            receipt_q = await ro_bridge.pre_compaction_flush(
                ["Turn A: remember port 5432", "Turn B: keep backups"],
                flush_id="flush-assisted-1",
                max_items=1,
                proposal_queue=queue,
            )
            assert receipt_q.mode == "assisted_queue"
            assert receipt_q.written_ids == ()
            assert len(receipt_q.queued_proposal_ids) == 1
            assert receipt_q.truncated_items == 1
            assert await mem.list(limit=50) == []

            # 3. Direct write mode with allow_writes=True uses atomic remember_many
            #    and is idempotent on flush_id!
            rw_bridge = AgentMemoryBridge(
                mem, policy=IntegrationPolicy(allow_writes=True)
            )
            receipt_w1 = await rw_bridge.pre_compaction_flush(
                ["Important decision 1", "Important decision 2"],
                flush_id="flush-direct-1",
                max_item_chars=50,
            )
            assert receipt_w1.mode == "direct_write"
            assert len(receipt_w1.written_ids) == 2
            assert receipt_w1.skipped_duplicate is False

            # Idempotent retry with same flush_id writes zero duplicates.
            receipt_w2 = await rw_bridge.pre_compaction_flush(
                ["Important decision 1", "Important decision 2"],
                flush_id="flush-direct-1",
                max_item_chars=50,
            )
            assert receipt_w2.skipped_duplicate is True
            assert receipt_w2.written_ids == receipt_w1.written_ids
            assert len(await mem.list(limit=50)) == 2
            assert (await mem.verify_chain()).valid is True
        finally:
            await store.close()

    asyncio.run(_run())


def _approved(queue, scope: MemoryScope, content: str, **kwargs):
    proposal = queue.submit(scope, content=content, **kwargs)
    return queue.approve(scope, proposal.id, reviewer_id="reviewer")


def test_apply_claims_proposal_so_concurrent_apply_and_revoke_lose(
    tmp_path: Path,
) -> None:
    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "claim.db"
    scope = _scope()
    with SyncAgentMemory.open(db, scope=scope) as mem:
        queue = PersistentProposalQueue.for_memory(mem)
        proposal = _approved(queue, scope, "User prefers dark mode.")
        original_remember = mem.remember
        racing_errors: list[Exception] = []

        def racing_remember(*args, **kwargs):
            # A second apply and a revoke arrive while the first write runs.
            for racer in (
                lambda: queue.apply(scope, proposal.id, memory=mem),
                lambda: queue.revoke(scope, proposal.id, reviewer_id="sec"),
            ):
                try:
                    racer()
                except MemoryConflictError as error:
                    racing_errors.append(error)
            return original_remember(*args, **kwargs)

        mem.remember = racing_remember  # type: ignore[method-assign]
        applied, record = queue.apply(scope, proposal.id, memory=mem)

        assert len(racing_errors) == 2
        assert applied.status == "applied"
        assert applied.applied_memory_id == record.id
        assert [r.id for r in mem.list(limit=10)] == [record.id]
        assert record.metadata["review_proposal_id"] == proposal.id


def test_apply_rejects_memory_bound_to_another_scope(tmp_path: Path) -> None:
    from mnemocore.agent_memory import ValidationError
    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "scope.db"
    scope_a, scope_b = _scope("alice"), _scope("bob")
    with SyncAgentMemory.open(db, scope=scope_a) as mem_a:
        queue = PersistentProposalQueue.for_memory(mem_a)
        proposal = _approved(queue, scope_a, "Alice-only fact.")
    with SyncAgentMemory.open(db, scope=scope_b) as mem_b:
        with pytest.raises(ValidationError, match="same exact scope"):
            queue.apply(scope_a, proposal.id, memory=mem_b)
        assert mem_b.list(limit=10) == []
    assert queue.list_proposals(scope_a)[0].status == "approved"


def test_failed_apply_releases_claim_and_recover_interrupted(tmp_path: Path) -> None:
    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "recover.db"
    scope = _scope()
    with SyncAgentMemory.open(db, scope=scope) as mem:
        queue = PersistentProposalQueue.for_memory(mem)

        failing = _approved(queue, scope, "Write that fails.")

        def boom(*args, **kwargs):
            raise RuntimeError("disk full")

        original_remember = mem.remember
        mem.remember = boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError):
            queue.apply(scope, failing.id, memory=mem)
        mem.remember = original_remember  # type: ignore[method-assign]
        assert queue.list_proposals(scope, status="approved")[0].id == failing.id

        # Crash after the claim and the write, before the final status update.
        crashed = _approved(queue, scope, "Write that landed.")
        claimed = queue._set_status(
            scope,
            crashed.id,
            from_status="approved",
            to_status="applying",
            event_type=None,
        )
        written = queue._write_memory(claimed, mem)
        with pytest.raises(MemoryConflictError):
            queue.apply(scope, crashed.id, memory=mem)
        recovered = queue.recover_interrupted(scope, crashed.id, memory=mem)
        assert recovered.status == "applied"
        assert recovered.applied_memory_id == written.id

        # Crash after the claim but before any write: back to approved.
        lost = _approved(queue, scope, "Write that never landed.")
        queue._set_status(
            scope,
            lost.id,
            from_status="approved",
            to_status="applying",
            event_type=None,
        )
        assert queue.recover_interrupted(scope, lost.id, memory=mem).status == (
            "approved"
        )
        assert mem.verify_chain().valid is True


def test_queue_refuses_uninitialized_database(tmp_path: Path) -> None:
    from mnemocore.agent_memory import StorageError
    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    missing = tmp_path / "missing.db"
    with pytest.raises(StorageError):
        PersistentProposalQueue(missing).submit(_scope(), content="x")
    assert not missing.exists()


def test_submit_validates_revision_target_early(tmp_path: Path) -> None:
    from mnemocore.agent_memory import ValidationError
    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "validate.db"
    scope = _scope()
    with SyncAgentMemory.open(db, scope=scope) as mem:
        target = mem.remember("Port is 8080.", kind=MemoryKind.FACT)
        queue = PersistentProposalQueue.for_memory(mem)
    with pytest.raises(ValidationError):
        queue.submit(
            scope,
            content="Port is 9090.",
            target_memory_id=target.id,
            expected_target_updated_at="garbage",
        )
    with pytest.raises(ValidationError):
        queue.submit(scope, content="x", target_memory_id="bad id with spaces")
    with pytest.raises(ValidationError):
        queue.submit(scope, content="x", metadata={"review_proposal_id": "spoof"})


def test_queue_for_memory_keeps_keyed_hash_chain_valid(tmp_path: Path) -> None:
    import sqlite3

    from mnemocore.agent_memory.hashchain import verify_chain
    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "keyed.db"
    scope = _scope()
    key = b"k" * 32
    loop = asyncio.new_event_loop()
    store = loop.run_until_complete(SQLiteMemoryStore.open(db, hmac_key=key))
    mem = SyncAgentMemory(AgentMemory(store, scope), loop)
    try:
        mem.remember("Keyed chain entry.")
        queue = PersistentProposalQueue.for_memory(mem)
        proposal = _approved(queue, scope, "Queued under the same key.")
        queue.apply(scope, proposal.id, memory=mem)

        # A queue built without the store's key must not append to its chain.
        from mnemocore.agent_memory import ValidationError

        unkeyed = PersistentProposalQueue(db)
        with pytest.raises(ValidationError, match="hmac_key"):
            unkeyed.apply(scope, proposal.id, memory=mem)
    finally:
        mem.close()
    conn = sqlite3.connect(db)
    try:
        result = verify_chain(conn, scope.scope_key, hmac_key=key)
    finally:
        conn.close()
    assert result.valid is True, result.error
    assert result.keyed is True


def test_erase_removes_proposals_holding_erased_content(tmp_path: Path) -> None:
    import sqlite3

    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "erase.db"
    scope = _scope()
    with SyncAgentMemory.open(db, scope=scope) as mem:
        target = mem.remember("Phone is 555-0101.", kind=MemoryKind.FACT)
        queue = PersistentProposalQueue.for_memory(mem)
        applied_proposal = _approved(
            queue, scope, "Phone is 555-0199.", target_memory_id=target.id
        )
        _, revision = queue.apply(scope, applied_proposal.id, memory=mem)
        mem.erase([target.id, revision.id], cascade=True)
    conn = sqlite3.connect(db)
    try:
        left = conn.execute("SELECT COUNT(*) FROM review_proposals").fetchone()[0]
    finally:
        conn.close()
    assert left == 0
    raw = db.read_bytes()
    assert b"555-0199" not in raw
    assert b"555-0101" not in raw


def test_recover_interrupted_reconciles_non_active_memories(tmp_path: Path) -> None:
    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "recover_non_active.db"
    scope = _scope()
    with SyncAgentMemory.open(db, scope=scope) as mem:
        queue = PersistentProposalQueue.for_memory(mem)

        # Memory written before crash, then forgotten before recovery runs.
        p_forgotten = _approved(queue, scope, "Forgotten before recovery.")
        claimed_f = queue._set_status(
            scope,
            p_forgotten.id,
            from_status="approved",
            to_status="applying",
            event_type=None,
        )
        written_f = queue._write_memory(claimed_f, mem)
        mem.forget(written_f.id, reason="cleanup")
        rec_f = queue.recover_interrupted(scope, p_forgotten.id, memory=mem)
        assert rec_f.status == "applied"
        assert rec_f.applied_memory_id == written_f.id

        # Memory written before crash, then quarantined before recovery runs.
        p_quarantined = _approved(queue, scope, "Quarantined before recovery.")
        claimed_q = queue._set_status(
            scope,
            p_quarantined.id,
            from_status="approved",
            to_status="applying",
            event_type=None,
        )
        written_q = queue._write_memory(claimed_q, mem)
        mem.quarantine(written_q.id, reason="review")
        rec_q = queue.recover_interrupted(scope, p_quarantined.id, memory=mem)
        assert rec_q.status == "applied"
        assert rec_q.applied_memory_id == written_q.id
        assert mem.verify_chain().valid is True


def test_erase_scrubs_orphan_applying_proposal_bytes(tmp_path: Path) -> None:
    import sqlite3

    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "erase_orphan.db"
    scope = _scope()
    secret = "ORPHAN-SECRET-998877"
    with SyncAgentMemory.open(db, scope=scope) as mem:
        queue = PersistentProposalQueue.for_memory(mem)
        proposal = _approved(queue, scope, f"Customer token {secret}")
        claimed = queue._set_status(
            scope,
            proposal.id,
            from_status="approved",
            to_status="applying",
            event_type=None,
        )
        written = queue._write_memory(claimed, mem)
        # applied_memory_id is still NULL in review_proposals (simulated crash).
        mem.erase([written.id])
    conn = sqlite3.connect(db)
    try:
        left = conn.execute("SELECT COUNT(*) FROM review_proposals").fetchone()[0]
    finally:
        conn.close()
    assert left == 0
    assert secret.encode("utf-8") not in db.read_bytes()


def test_revoke_rejects_already_revoked_and_submit_dedupes_applying(
    tmp_path: Path,
) -> None:
    from mnemocore.agent_memory import MemoryConflictError
    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "revoke_and_dedupe.db"
    scope = _scope()
    with SyncAgentMemory.open(db, scope=scope) as mem:
        queue = PersistentProposalQueue.for_memory(mem)
        p1 = queue.submit(scope, content="Revoke once.")
        queue.revoke(scope, p1.id, reviewer_id="rev-1")
        with pytest.raises(MemoryConflictError):
            queue.revoke(scope, p1.id, reviewer_id="rev-2")

        p2 = _approved(queue, scope, "In-flight content.")
        queue._set_status(
            scope,
            p2.id,
            from_status="approved",
            to_status="applying",
            event_type=None,
        )
        resubmitted = queue.submit(scope, content="In-flight content.")
        assert resubmitted.id == p2.id
        assert resubmitted.status == "applying"


def test_apply_post_commit_exception_never_double_writes(tmp_path: Path) -> None:
    import sqlite3

    from mnemocore.agent_memory import MemoryConflictError
    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "post_commit_crash.db"
    scope = _scope()
    with SyncAgentMemory.open(db, scope=scope) as mem:
        queue = PersistentProposalQueue.for_memory(mem)

        # 1. Remember path: commits then raises KeyboardInterrupt.
        p_new = _approved(queue, scope, "Remember committed then interrupted.")
        orig_remember = mem.remember

        def flaky_remember(*args: object, **kwargs: object) -> object:
            orig_remember(*args, **kwargs)  # type: ignore[arg-type]
            raise KeyboardInterrupt()

        mem.remember = flaky_remember  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt):
            queue.apply(scope, p_new.id, memory=mem)
        mem.remember = orig_remember  # type: ignore[method-assign]
        assert queue.list_proposals(scope, status="applied")[0].id == p_new.id
        with pytest.raises(MemoryConflictError):
            queue.apply(scope, p_new.id, memory=mem)

        # 2. Supersede path: commits then raises KeyboardInterrupt.
        target = mem.remember("Original target fact.", kind=MemoryKind.FACT)
        p_sup = _approved(
            queue,
            scope,
            "Superseding fact committed then interrupted.",
            target_memory_id=target.id,
            expected_target_updated_at=target.updated_at.isoformat(),
        )
        orig_supersede = mem.supersede

        def flaky_supersede(*args: object, **kwargs: object) -> object:
            orig_supersede(*args, **kwargs)  # type: ignore[arg-type]
            raise KeyboardInterrupt()

        mem.supersede = flaky_supersede  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt):
            queue.apply(scope, p_sup.id, memory=mem)
        mem.supersede = orig_supersede  # type: ignore[method-assign]
        applied_ids = {p.id for p in queue.list_proposals(scope, status="applied")}
        assert p_sup.id in applied_ids
        with pytest.raises(MemoryConflictError):
            queue.apply(scope, p_sup.id, memory=mem)
        assert mem.verify_chain().valid is True

    conn = sqlite3.connect(db)
    try:
        n_new = conn.execute(
            "SELECT COUNT(*) FROM memories WHERE instr(metadata_json, ?) > 0",
            (p_new.id,),
        ).fetchone()[0]
        n_sup = conn.execute(
            "SELECT COUNT(*) FROM memories WHERE instr(metadata_json, ?) > 0",
            (p_sup.id,),
        ).fetchone()[0]
    finally:
        conn.close()
    assert n_new == 1
    assert n_sup == 1


def test_erase_proposals_physically_scrubs_raw_bytes_and_salts(
    tmp_path: Path,
) -> None:
    import glob
    import sqlite3

    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    # A 201-character database path used to push the proposal rewrite's
    # SQLite journal past the Windows path limit.
    name = "erase_proposals_raw.db"
    db = tmp_path / name.rjust(201 - len(str(tmp_path)) - 1, "x")
    scope = _scope()
    with SyncAgentMemory.open(db, scope=scope) as mem:
        queue = PersistentProposalQueue.for_memory(mem)
        for i in range(25):
            queue.submit(scope, content=f"SECRETQUEUE-4242 item {i} " + "x" * 250)
        erased = queue.erase_proposals(scope)
        assert erased == 25
        assert mem.verify_chain().valid is True
    raw = b"".join(Path(p).read_bytes() for p in glob.glob(str(db) + "*"))
    assert b"SECRETQUEUE-4242" not in raw
    conn = sqlite3.connect(db)
    try:
        salts_left = conn.execute(
            "SELECT COUNT(*) FROM review_proposal_salts"
        ).fetchone()[0]
    finally:
        conn.close()
    assert salts_left == 0


def test_erase_scrubs_unlinked_same_content_proposal_and_salted_journal(
    tmp_path: Path,
) -> None:
    import glob
    import sqlite3

    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "erase_unlinked_and_salt.db"
    scope = _scope()
    with SyncAgentMemory.open(db, scope=scope) as mem:
        queue = PersistentProposalQueue.for_memory(mem)
        pending = queue.submit(scope, content="SECRETPENDING-9911 ssn")
        mem_rec = mem.remember("SECRETPENDING-9911 ssn")
        mem.erase([mem_rec.id], cascade=True)
        assert mem.verify_chain().valid is True
    raw = b"".join(Path(p).read_bytes() for p in glob.glob(str(db) + "*"))
    assert b"SECRETPENDING-9911" not in raw
    conn = sqlite3.connect(db)
    try:
        journal_rows = conn.execute(
            "SELECT event_type, payload_json FROM audit_journal"
        ).fetchall()
        salts_left = conn.execute(
            "SELECT COUNT(*) FROM review_proposal_salts"
        ).fetchone()[0]
    finally:
        conn.close()
    assert salts_left == 0
    assert not any(pending.proposal_hash in str(r) for r in journal_rows)
    assert any(
        ev == "proposal_submitted" and "proposal_commitment" in payload
        for ev, payload in journal_rows
    )


def test_caller_cannot_spoof_proposal_stamp_or_bypass_revision_check(
    tmp_path: Path,
) -> None:
    from mnemocore.agent_memory import (
        MemoryConflictError,
        MemoryWrite,
        ValidationError,
    )
    from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

    db = tmp_path / "no_spoof.db"
    scope = _scope()
    with SyncAgentMemory.open(db, scope=scope) as mem:
        queue = PersistentProposalQueue.for_memory(mem)
        target = mem.remember("target v1", kind=MemoryKind.FACT)
        stale_prop = _approved(
            queue,
            scope,
            "reviewed replacement",
            target_memory_id=target.id,
            expected_target_updated_at="2020-01-01T00:00:00+00:00",
        )
        session = mem.start_session(session_id="sess-spoof")

        # 1. Spoofing via metadata['review_proposal_id'] or proposal:* idempotency_key
        #    is rejected across all public write APIs.
        with pytest.raises(ValidationError, match="review_proposal_id"):
            mem.remember("spoof", metadata={"review_proposal_id": stale_prop.id})
        with pytest.raises(ValidationError, match="proposal:"):
            mem.remember("spoof", idempotency_key=f"proposal:{stale_prop.id}")
        with pytest.raises(ValidationError, match="review_proposal_id"):
            mem.remember_many(
                [
                    MemoryWrite(
                        content="spoof",
                        kind=MemoryKind.OBSERVATION,
                        confidence=1.0,
                        metadata={"review_proposal_id": stale_prop.id},
                    )
                ]
            )
        with pytest.raises(ValidationError, match="review_proposal_id"):
            mem.remember_derived(
                "spoof",
                source_memory_ids=[target.id],
                metadata={"review_proposal_id": stale_prop.id},
            )
        with pytest.raises(ValidationError, match="proposal:"):
            mem.remember_derived(
                "spoof",
                source_memory_ids=[target.id],
                idempotency_key=f"proposal:{stale_prop.id}",
            )
        with pytest.raises(ValidationError, match="review_proposal_id"):
            mem.supersede(
                target.id,
                "spoof",
                effective_at="2026-12-20T00:00:00+00:00",
                metadata={"review_proposal_id": stale_prop.id},
            )
        with pytest.raises(ValidationError, match="proposal:"):
            mem.supersede(
                target.id,
                "spoof",
                effective_at="2026-12-20T00:00:00+00:00",
                idempotency_key=f"proposal:{stale_prop.id}",
            )
        with pytest.raises(ValidationError, match="review_proposal_id"):
            session.remember("spoof", metadata={"review_proposal_id": stale_prop.id})
        with pytest.raises(ValidationError, match="proposal:"):
            session.remember("spoof", idempotency_key=f"proposal:{stale_prop.id}")

        # 2. Consequence #1 (revision-check bypass): stale expected_target_updated_at
        #    still raises MemoryConflictError and leaves target untouched.
        with pytest.raises(MemoryConflictError, match="revision"):
            queue.apply(scope, stale_prop.id, memory=mem)
        assert mem.get(target.id).content == "target v1"

        # 3. Consequence #2 (false `applied` on crash-before-write): spoof attempts
        #    for a pending proposal fail, and an interrupted apply returns it to
        #    `approved` with no applied_memory_id.
        pending = _approved(queue, scope, "real proposal content")
        with pytest.raises(ValidationError, match="review_proposal_id"):
            mem.remember("spoof", metadata={"review_proposal_id": pending.id})
        with pytest.raises(ValidationError, match="proposal:"):
            mem.remember("spoof", idempotency_key=f"proposal:{pending.id}")
        orig = mem.remember
        mem.remember = lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt())  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt):
            queue.apply(scope, pending.id, memory=mem)
        mem.remember = orig  # type: ignore[method-assign]
        by_id = {p.id: p for p in queue.list_proposals(scope)}
        assert by_id[pending.id].status == "approved"
        assert by_id[pending.id].applied_memory_id is None

        # 4. Consequence #3 (foreign-proposal deletion via erase()): caller cannot
        #    stamp an unrelated memory with another proposal's ID, so erasing an
        #    unrelated memory leaves the foreign pending proposal intact.
        foreign = queue.submit(scope, content="important pending proposal")
        with pytest.raises(ValidationError, match="review_proposal_id"):
            mem.remember("spoof", metadata={"review_proposal_id": foreign.id})
        decoy = mem.remember("unrelated decoy memory")
        mem.erase([decoy.id], cascade=True)
        by_id_after_erase = {p.id: p for p in queue.list_proposals(scope)}
        assert foreign.id in by_id_after_erase
        assert by_id_after_erase[foreign.id].status == "pending"
        assert by_id_after_erase[foreign.id].content == "important pending proposal"

        # 5. Authorized PersistentProposalQueue.apply() still succeeds cleanly on
        #    BOTH the remember and supersede paths.
        applied_rem, rem_rec = queue.apply(scope, pending.id, memory=mem)
        assert applied_rem.status == "applied"
        assert applied_rem.applied_memory_id == rem_rec.id
        assert rem_rec.metadata["review_proposal_id"] == pending.id
        assert mem.get(rem_rec.id).content == "real proposal content"

        fresh_sup = _approved(
            queue,
            scope,
            "target v2",
            kind=MemoryKind.FACT,
            target_memory_id=target.id,
            expected_target_updated_at=target.updated_at.isoformat(),
        )
        applied_sup, sup_rec = queue.apply(scope, fresh_sup.id, memory=mem)
        assert applied_sup.status == "applied"
        assert applied_sup.applied_memory_id == sup_rec.id
        assert sup_rec.metadata["review_proposal_id"] == fresh_sup.id
        assert mem.get(sup_rec.id).content == "target v2"
        assert mem.verify_chain().valid is True

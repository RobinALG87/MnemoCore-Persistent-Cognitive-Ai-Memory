"""Tests for P1-7 source-state and traceable ingestion adapter."""

from __future__ import annotations

from pathlib import Path

from mnemocore.agent_memory import MemoryScope, SyncAgentMemory


def _scope() -> MemoryScope:
    return MemoryScope(tenant_id="ing", user_id="u1", agent_id="a1", project_id="docs")


def test_source_state_ingestion_idempotent_change_detection_spans_and_neighbors(
    tmp_path: Path,
) -> None:
    from mnemocore.integrations.ingestion import SourceStateIngestor

    db = tmp_path / "ingest.db"
    doc_v1 = (
        "Section 1: PostgreSQL runs on port 5432 with WAL enabled.\n\n"
        "Section 2: Backups execute every night at 02:00 UTC.\n\n"
        "Section 3: Restore verification checks hash chain and commitments."
    )
    doc_v2 = (
        "Section 1: PostgreSQL runs on port 5433 with WAL enabled.\n\n"
        "Section 2: Backups execute every hour with online snapshots."
    )

    with SyncAgentMemory.open(db, scope=_scope()) as mem:
        ingestor = SourceStateIngestor(mem, max_chunk_chars=80)

        # 1. Initial ingest creates traced chunks with exact spans, next_chunk relations,
        #    and a completeness marker in main SQLite.
        r1 = ingestor.ingest_document(
            "docs/ops.md", doc_v1, parser_version="p1", chunker_version="c1"
        )
        assert r1.status == "completed"
        assert len(r1.memory_ids) == 3
        assert len(r1.relation_ids) == 2
        assert ingestor.detect_incomplete_sources() == ()

        # Verify exact source spans reconstruct every chunk verbatim.
        for mid in r1.memory_ids:
            rec = mem.get(mid)
            span = rec.metadata["source_span"]
            assert doc_v1[span["start_char"] : span["end_char"]] == rec.content
            assert rec.metadata["source_sha256"] == r1.content_sha256
            assert rec.metadata["parser_version"] == "p1"
            assert rec.metadata["chunker_version"] == "c1"

        # Verify bounded previous/next neighbor retrieval around middle chunk.
        neighbors = ingestor.neighbor_context(r1.memory_ids[1], max_chars=200)
        assert neighbors["previous"] is not None
        assert neighbors["next"] is not None
        assert neighbors["total_chars"] <= 200

        # 2. Idempotent replay with identical content + versions writes ZERO duplicates.
        count_before = len(mem.list(limit=200))
        r2 = ingestor.ingest_document(
            "docs/ops.md", doc_v1, parser_version="p1", chunker_version="c1"
        )
        assert r2.status == "skipped_unchanged"
        assert r2.memory_ids == r1.memory_ids
        assert len(mem.list(limit=200)) == count_before

        # 3. Same content but bumped chunker_version triggers clean replay.
        r3 = ingestor.ingest_document(
            "docs/ops.md", doc_v1, parser_version="p1", chunker_version="c2"
        )
        assert r3.status == "replayed_changed"
        assert r3.chunker_version == "c2"

        # 4. Changed content SHA-256 replaces old active chunks without silent partial state.
        r4 = ingestor.ingest_document(
            "docs/ops.md", doc_v2, parser_version="p1", chunker_version="c2"
        )
        assert r4.status == "replayed_changed"
        assert r4.content_sha256 != r1.content_sha256
        assert len(r4.memory_ids) == 2
        assert ingestor.detect_incomplete_sources() == ()

        # 5. Simulate interrupted ingestion (forget completeness marker): detected and safely replayed.
        mem.forget(r4.completeness_marker_id, reason="simulated_crash")
        assert "docs/ops.md" in ingestor.detect_incomplete_sources()
        r5 = ingestor.ingest_document(
            "docs/ops.md", doc_v2, parser_version="p1", chunker_version="c2"
        )
        assert r5.status == "replayed_incomplete"
        assert ingestor.detect_incomplete_sources() == ()
        assert mem.verify_chain().valid is True
        assert mem.verify_commitments().valid is True


def test_ingestion_stays_idempotent_beyond_one_list_page(tmp_path: Path) -> None:
    import pytest

    from mnemocore.agent_memory import MemoryKind, MemoryNotFoundError, MemoryWrite
    from mnemocore.integrations.ingestion import SourceStateIngestor

    with SyncAgentMemory.open(tmp_path / "paged.db", scope=_scope()) as mem:
        ingestor = SourceStateIngestor(mem)
        first = ingestor.ingest_document("file://doc", "para one\n\npara two")
        for batch in range(11):
            mem.remember_many(
                [
                    MemoryWrite(
                        content=f"filler {batch}-{i} unique text",
                        kind=MemoryKind.OBSERVATION,
                        confidence=1.0,
                    )
                    for i in range(100)
                ]
            )
        again = ingestor.ingest_document("file://doc", "para one\n\npara two")
        assert again.status == "skipped_unchanged"
        assert again.memory_ids == first.memory_ids

        changed = ingestor.ingest_document("file://doc", "para one\n\npara three")
        assert changed.status == "replayed_changed"
        for old_id in first.memory_ids:
            # Retired chunks are forgotten, so they are no longer readable.
            with pytest.raises(MemoryNotFoundError):
                mem.get(old_id)


def test_ingestion_rejects_unsafe_source_uri(tmp_path: Path) -> None:
    import pytest

    from mnemocore.agent_memory import ValidationError
    from mnemocore.integrations.ingestion import SourceStateIngestor

    with SyncAgentMemory.open(tmp_path / "uri.db", scope=_scope()) as mem:
        ingestor = SourceStateIngestor(mem)
        for bad in (
            "file://x\x00y",
            "file://\u202eevil",
            "file://" + "a" * 5000,
            "https://user:secret@example.com/doc.md",
            "https://token@example.com/doc.md",
            "//user:pw@host/x",
            "user:pw@host/x",
            "\\\\user:pw@host\\x",
            "https:/user:pw@host/x",
            "https:user:pw@host/x",
            "https://host/x?token=SECRET",
            "https://host/x?api_key=SECRET",
            "https://host/x?bearer=abc",
            "https://host/x?session=abc",
            "https://host/x?jwt=abc",
            "https://host/x?token%3Dabc",
            "https://host/x?%74oken=abc",
            "https://host/x;token=abc",
            "https://host/x#user:pw@frag",
            "https://host/x#access_token=SECRET",
        ):
            with pytest.raises(ValidationError):
                ingestor.ingest_document(bad, "body text")
        # Benign relative paths, mailto, and non-credential query strings remain valid.
        for good in (
            "https://host/docs/ops.md?version=2",
            "mailto:someone@example.org",
            "C:\\dir\\a@b.md",
        ):
            ok = ingestor.ingest_document(good, f"body text for {good}")
            assert ok.status == "completed"


def test_neighbor_context_skips_forgotten_neighbor(tmp_path: Path) -> None:
    from mnemocore.integrations.ingestion import SourceStateIngestor

    doc = (
        "Chunk one alpha content.\n\n"
        "Chunk two beta content.\n\n"
        "Chunk three gamma content."
    )
    with SyncAgentMemory.open(tmp_path / "neighbor.db", scope=_scope()) as mem:
        ingestor = SourceStateIngestor(mem, max_chunk_chars=60)
        receipt = ingestor.ingest_document("docs/n.md", doc)
        assert len(receipt.memory_ids) == 3
        mem.forget(receipt.memory_ids[0], reason="retired")
        ctx = ingestor.neighbor_context(receipt.memory_ids[1], max_chars=200)
        assert ctx["previous_id"] is None
        assert ctx["previous"] is None
        assert ctx["next_id"] == receipt.memory_ids[2]
        assert ctx["next"] is not None

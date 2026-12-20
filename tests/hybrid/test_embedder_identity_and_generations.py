"""Tests for embedder identity validation & generation-based sidecar publication (P1-8)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from mnemocore.agent_memory import MemoryScope
from mnemocore.hybrid.projection_store import ScopedProjectionStore


def _scope() -> MemoryScope:
    return MemoryScope(tenant_id="p18", user_id="u1", agent_id="a1")


def test_embedder_identity_mismatch_fails_closed_with_actionable_error(
    tmp_path: Path,
) -> None:
    from mnemocore.hybrid.projection_store import EmbedderMismatchError

    scope = _scope()
    sidecar = tmp_path / "m.db.hybrid.db"
    store = ScopedProjectionStore(scope, db_path=sidecar, read_only=False)
    try:
        gen = store.validate_embedder_identity(
            model_id="BAAI/bge-small-en-v1.5", dim=384, normalizer="l2_unit_sign1bit"
        )
        assert gen == 1

        # Identical identity passes cleanly.
        assert (
            store.validate_embedder_identity(
                model_id="BAAI/bge-small-en-v1.5",
                dim=384,
                normalizer="l2_unit_sign1bit",
            )
            == 1
        )

        # Model swap fails closed with actionable error.
        with pytest.raises(EmbedderMismatchError, match="rebuild"):
            store.validate_embedder_identity(
                model_id="BAAI/bge-large-en-v1.5",
                dim=384,
                normalizer="l2_unit_sign1bit",
            )

        # Dimension mismatch fails closed.
        with pytest.raises(EmbedderMismatchError, match="dim"):
            store.validate_embedder_identity(
                model_id="BAAI/bge-small-en-v1.5",
                dim=768,
                normalizer="l2_unit_sign1bit",
            )

        # Normalizer mismatch fails closed.
        with pytest.raises(EmbedderMismatchError, match="normalizer"):
            store.validate_embedder_identity(
                model_id="BAAI/bge-small-en-v1.5", dim=384, normalizer="raw_cosine"
            )
    finally:
        store.close()


def test_generation_based_sidecar_publish_preserves_prior_on_error_and_promotes_atomically(
    tmp_path: Path,
) -> None:
    scope = _scope()
    sidecar = tmp_path / "gen.db.hybrid.db"
    store = ScopedProjectionStore(scope, db_path=sidecar, read_only=False)
    try:
        # Generation 1 populated with model A.
        store.validate_embedder_identity(
            model_id="model-A", dim=4, normalizer="l2_unit_sign1bit"
        )
        store.upsert_embedding(
            key=("m1", "2026-12-19T00:00:00+00:00", "sha1", "model-A"),
            unit_vec=(0.5, 0.5, 0.5, 0.5),
            binary_int=0b1111,
            dim=4,
            is_zero_norm=False,
        )

        # 1. Aborted rebuild must leave generation 1 completely intact!
        def _failing_builder(cand: ScopedProjectionStore) -> None:
            cand.validate_embedder_identity(
                model_id="model-B", dim=8, normalizer="l2_unit_sign1bit"
            )
            raise RuntimeError("simulated mid-rebuild crash")

        with pytest.raises(RuntimeError, match="simulated mid-rebuild crash"):
            store.publish_candidate_generation(_failing_builder)

        # Prior generation 1 still active and intact.
        assert (
            store.validate_embedder_identity(
                model_id="model-A", dim=4, normalizer="l2_unit_sign1bit"
            )
            == 1
        )
        assert "m1" in store.load_embeddings("model-A")

        # 2. Successful candidate generation rebuild atomically promotes to generation 2
        #    while cooperating with reader leases on Windows.
        def _good_builder(cand: ScopedProjectionStore) -> None:
            cand.validate_embedder_identity(
                model_id="model-B",
                dim=4,
                normalizer="l2_unit_sign1bit",
                generation=2,
            )
            cand.upsert_embedding(
                key=("m1", "2026-12-19T00:00:00+00:00", "sha1", "model-B"),
                unit_vec=(1.0, 0.0, 0.0, 0.0),
                binary_int=0b1000,
                dim=4,
                is_zero_norm=False,
            )

        with store.reader_lease():
            # Inside lease, generation 1 is readable cleanly.
            assert "m1" in store.load_embeddings("model-A")

        new_gen = store.publish_candidate_generation(_good_builder)
        assert new_gen == 2

        # Live sidecar is now generation 2 with model-B and valid SQLite integrity.
        assert (
            store.validate_embedder_identity(
                model_id="model-B", dim=4, normalizer="l2_unit_sign1bit"
            )
            == 2
        )
        assert "m1" in store.load_embeddings("model-B")
        assert store.load_embeddings("model-A") == {}

        conn = sqlite3.connect(sidecar)
        try:
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            conn.close()
    finally:
        store.close()


def test_publish_candidate_generation_keeps_other_scopes_in_shared_sidecar(
    tmp_path: Path,
) -> None:
    """One scope's promotion must not wipe sibling scopes of <db>.hybrid.db."""
    scope_a = MemoryScope(tenant_id="p18", user_id="alice", agent_id="a1")
    scope_b = MemoryScope(tenant_id="p18", user_id="bob", agent_id="a1")
    main_db = tmp_path / "memory.db"
    vec = [0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]

    def _seed(scope: MemoryScope, memory_id: str, model: str) -> None:
        store = ScopedProjectionStore.for_main_db(main_db, scope=scope)
        try:
            store.validate_embedder_identity(model_id=model, dim=8)
            store.upsert_embedding(
                key=(memory_id, "2026-12-19T00:00:00+00:00", "sha1", "emb"),
                unit_vec=vec,
                binary_int=15,
                dim=8,
                is_zero_norm=False,
            )
        finally:
            store.close()

    _seed(scope_b, "mem_b", "model-b")
    _seed(scope_a, "mem_a_old", "model-a")

    store_a = ScopedProjectionStore.for_main_db(main_db, scope=scope_a)
    try:

        def _builder(candidate: ScopedProjectionStore) -> None:
            candidate.validate_embedder_identity(
                model_id="model-a2", dim=8, generation=2
            )

        assert store_a.publish_candidate_generation(_builder) == 2
    finally:
        store_a.close()

    conn = sqlite3.connect(Path(f"{main_db}.hybrid.db"))
    try:
        rows = conn.execute(
            "SELECT scope_key, memory_id FROM quantized_embeddings ORDER BY memory_id"
        ).fetchall()
        identities = dict(
            conn.execute("SELECT scope_key, model_id FROM embedder_identity").fetchall()
        )
    finally:
        conn.close()
    # Scope B is carried forward verbatim; scope A is exactly what its builder wrote.
    assert rows == [(scope_b.scope_key, "mem_b")]
    assert identities == {scope_b.scope_key: "model-b", scope_a.scope_key: "model-a2"}


def test_publish_keeps_sibling_scope_writes_made_during_the_build(
    tmp_path: Path,
) -> None:
    scope_a = MemoryScope(tenant_id="p18", user_id="alice", agent_id="a1")
    scope_b = MemoryScope(tenant_id="p18", user_id="bob", agent_id="a1")
    main_db = tmp_path / "memory.db"
    store_a = ScopedProjectionStore.for_main_db(main_db, scope=scope_a)
    store_b = ScopedProjectionStore.for_main_db(main_db, scope=scope_b)
    try:

        def _builder(candidate: ScopedProjectionStore) -> None:
            candidate.validate_embedder_identity(model_id="model-a", dim=4)
            # Scope B writes to the live sidecar while A's candidate is built.
            store_b.upsert_embedding(
                key=("mem_b_late", "2026-12-19T00:00:00+00:00", "sha1", "emb"),
                unit_vec=(0.5, 0.5, 0.5, 0.5),
                binary_int=0b1111,
                dim=4,
                is_zero_norm=False,
            )

        store_a.publish_candidate_generation(_builder)
        assert "mem_b_late" in store_b.load_embeddings("emb")
    finally:
        store_a.close()
        store_b.close()

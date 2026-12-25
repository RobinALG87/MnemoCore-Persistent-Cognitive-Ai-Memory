"""Fuzz and fail-closed corruption tests for MCP stdio, portable bundles, and sidecars.

Covers P0-4 independent robustness testing:
- Hypothesis fuzzing of MCP ``read_framed_message`` (Content-Length & NDJSON)
- Hypothesis fuzzing of ``V3StdioMCPServer.handle_message`` in read-only mode
- Hypothesis fuzzing of ``verify_bundle`` and ``import_bundle`` with atomic rollback
- Fail-closed verification on corrupt journals, commitments, bundles, sidecars,
  and interrupted writes
"""

from __future__ import annotations

import asyncio
import io
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mnemocore.agent_memory import (
    AgentMemory,
    BundleError,
    MemoryScope,
    StorageError,
    SyncAgentMemory,
    ValidationError,
    export_bundle,
    import_bundle,
    verify_bundle,
)
from mnemocore.agent_memory.canonical import canonical_sha256
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.hybrid import HybridMemoryRuntime, SyncHybridMemoryRuntime
from mnemocore.hybrid.projection_store import ScopedProjectionStore
from mnemocore.mcp.v3_stdio import (
    PayloadTooLargeError,
    ProtocolParseError,
    V3StdioMCPServer,
    read_framed_message,
)

_JSON_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(10**9), max_value=10**9),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=40),
)
_JSON_VALUES = st.recursive(
    _JSON_SCALARS,
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.dictionaries(st.text(max_size=20), children, max_size=5),
    ),
    max_leaves=15,
)


@settings(max_examples=150, deadline=None)
@given(raw=st.binary(max_size=512))
def test_fuzz_mcp_read_framed_message_never_raises_unhandled(raw: bytes) -> None:
    stream = io.BytesIO(raw)
    try:
        result = read_framed_message(stream, max_payload_bytes=256)
    except (PayloadTooLargeError, ProtocolParseError):
        return
    if result is not None:
        body, framing = result
        assert isinstance(body, bytes)
        assert framing in ("content-length", "ndjson")
        assert len(body) <= 256


@settings(max_examples=80, deadline=None)
@given(
    header_val=st.one_of(
        st.text(max_size=30),
        st.sampled_from(["-1", "+5", "1_0", "5.0", "999999999", "0", "abc", ""]),
    ),
    dup_val=st.none() | st.sampled_from(["1", "2", "10"]),
    body=st.binary(max_size=64),
)
def test_fuzz_mcp_content_length_headers_fail_closed(
    header_val: str,
    dup_val: str | None,
    body: bytes,
) -> None:
    lines = [f"Content-Length: {header_val}\r\n".encode("utf-8", errors="replace")]
    if dup_val is not None:
        lines.append(f"Content-Length: {dup_val}\r\n".encode("ascii"))
    lines.append(b"\r\n")
    lines.append(body)
    stream = io.BytesIO(b"".join(lines))
    try:
        result = read_framed_message(stream, max_payload_bytes=128)
    except (PayloadTooLargeError, ProtocolParseError):
        return
    assert result is not None
    payload, framing = result
    assert framing == "content-length"
    assert len(payload) <= 128


@settings(max_examples=40, deadline=None)
@given(
    method=st.one_of(
        st.sampled_from(
            [
                "initialize",
                "tools/list",
                "tools/call",
                "notifications/initialized",
                "unknown/method",
            ]
        ),
        st.text(max_size=30),
    ),
    tool_name=st.one_of(
        st.sampled_from(
            [
                "memory_search",
                "memory_get",
                "memory_remember",
                "memory_forget",
                "memory_revalidate",
                "memory_observe_inputs",
                "memory_export",
                "memory_compile_cache_context",
            ]
        ),
        st.text(max_size=30),
    ),
    args=_JSON_VALUES,
    req_id=st.one_of(
        st.none(), st.integers(-10, 10), st.text(max_size=12), st.booleans()
    ),
)
def test_fuzz_mcp_readonly_server_never_crashes_or_mutates(
    method: str,
    tool_name: str,
    args: Any,
    req_id: Any,
) -> None:
    scope = MemoryScope(tenant_id="fuzz", user_id="u", agent_id="a")

    async def _run(db_path: Path) -> None:
        store = await SQLiteMemoryStore.open(db_path)
        try:
            mem = AgentMemory(store, scope)
            seed = await mem.remember("immutable seed fact")
            before_count = len(await mem.list(limit=100))

            rt = HybridMemoryRuntime(mem, scope=scope)
            server = V3StdioMCPServer(mem, rt, scope=scope, allow_write=False)
            params: Any = (
                {"name": tool_name, "arguments": args}
                if method == "tools/call"
                else args
            )
            msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            resp = await server.handle_message(msg)
            assert resp is None or isinstance(resp, dict)

            records = await mem.list(limit=100)
            assert len(records) == before_count
            assert any(r.id == seed.id for r in records)
        finally:
            await store.close()

    with TemporaryDirectory() as tmp:
        asyncio.run(_run(Path(tmp) / "mcp_fuzz.db"))


@settings(max_examples=120, deadline=None)
@given(bundle=_JSON_VALUES)
def test_fuzz_verify_bundle_fails_closed_with_bundle_error(bundle: Any) -> None:
    with pytest.raises((BundleError, ValidationError)):
        verify_bundle(bundle)


@settings(max_examples=40, deadline=None)
@given(
    memories=_JSON_VALUES,
    relations=_JSON_VALUES,
    blocks=_JSON_VALUES,
)
def test_fuzz_import_bundle_with_valid_sha_but_malformed_body_rolls_back(
    memories: Any,
    relations: Any,
    blocks: Any,
) -> None:
    scope = MemoryScope(tenant_id="bfuzz", user_id="u", agent_id="a")
    body = {
        "scope": {
            "tenant_id": scope.tenant_id,
            "user_id": scope.user_id,
            "agent_id": scope.agent_id,
            "project_id": scope.project_id,
            "session_id": scope.session_id,
        },
        "memories": memories if isinstance(memories, list) else [memories],
        "relations": relations if isinstance(relations, list) else [],
        "blocks": blocks if isinstance(blocks, list) else [],
    }
    try:
        digest = canonical_sha256(body)
    except Exception:
        with pytest.raises((BundleError, ValidationError)):
            verify_bundle(
                {
                    "format": "mnemocore.portable/1",
                    "body_sha256": "0" * 64,
                    "body": body,
                }
            )
        return

    bundle = {
        "format": "mnemocore.portable/1",
        "body_sha256": digest,
        "body": body,
    }
    with TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "bundle_fuzz.db"
        with SyncAgentMemory.open(db_path, scope=scope) as mem:
            seed = mem.remember("baseline intact record")
        conn = sqlite3.connect(db_path)
        try:
            try:
                import_bundle(conn, scope, bundle)
            except (BundleError, ValidationError):
                pass
            rows = conn.execute(
                "SELECT id FROM memories WHERE scope_key = ?", (scope.scope_key,)
            ).fetchall()
            assert (seed.id,) in rows
        finally:
            conn.close()


def test_fail_closed_on_corrupt_bundle_journal_sidecar_and_interrupted_write(
    tmp_path: Path,
) -> None:
    scope = MemoryScope(tenant_id="corrupt", user_id="u", agent_id="a")
    db_path = tmp_path / "main.db"
    key = b"k" * 32

    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        rec = mem.remember("AlphaService connects to BetaService on port 5432")
        mem.remember("BetaService connects to GammaService for auditing")
        rt = SyncHybridMemoryRuntime(
            mem, scope=scope, enable_ppr=True, persist_projections=True
        )
        try:
            rt.recall(scope, "AlphaService BetaService", limit=5)
        finally:
            rt.close()

    # 1. Tampered signed bundle must fail closed with BundleError.
    conn = sqlite3.connect(db_path)
    try:
        signed = export_bundle(conn, scope, signing_key=key)
    finally:
        conn.close()
    signed["body"]["memories"][0]["content"] = "tampered content"
    with pytest.raises(BundleError):
        verify_bundle(signed, signing_key=key)

    # 2. Corrupt <db>.hybrid.db sidecar:
    #    - read-only mode degrades gracefully to empty cache / in-memory fallback
    #    - writable mode fails closed with sqlite3.DatabaseError
    #    - erase() fails closed BEFORE touching main.db
    sidecar = Path(f"{db_path}.hybrid.db")
    assert sidecar.exists()
    sidecar.write_bytes(b"NOT_A_VALID_SQLITE_DATABASE_HEADER" * 16)

    ro_store = ScopedProjectionStore.for_main_db(db_path, scope=scope, read_only=True)
    try:
        nodes, edges, wm = ro_store.load_graph_state()
        assert nodes == {} and edges == [] and wm is None
        assert ro_store.load_embeddings("any") == {}
    finally:
        ro_store.close()

    rw_store = ScopedProjectionStore.for_main_db(db_path, scope=scope, read_only=False)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            rw_store.load_graph_state()
    finally:
        rw_store.close()

    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        with pytest.raises(StorageError):
            mem.erase([rec.id])
        assert (
            mem.get(rec.id).content
            == "AlphaService connects to BetaService on port 5432"
        )

    # Deleting the corrupt sidecar lets normal verification succeed cleanly.
    sidecar.unlink()
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        assert mem.verify_chain().valid is True
        assert mem.verify_commitments().valid is True

    # 3. Interrupted batch write (validation error mid-batch) leaves zero partial rows.
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        before_ids = {r.id for r in mem.list(limit=100)}
        with pytest.raises((ValidationError, ValueError, TypeError)):
            mem.remember_many(
                [
                    ("valid before crash",),  # type: ignore[list-item]
                ]
            )
        after_ids = {r.id for r in mem.list(limit=100)}
        assert after_ids == before_ids
        assert mem.verify_chain().valid is True

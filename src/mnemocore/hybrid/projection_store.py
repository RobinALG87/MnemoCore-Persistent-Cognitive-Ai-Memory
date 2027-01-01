"""Rebuildable exact-scope SQLite sidecar store for hybrid projections.

Stores ephemeral, rebuildable derived projections in a co-located sidecar
SQLite file (``<db>.hybrid.db``) rather than mutating the authoritative
bitemporal ``memory.db``:

- ``quantized_embeddings``: 1-bit sign-quantized binary vectors + unit-norm
  ``float32`` vectors for two-stage semantic retrieval.
- ``graph_nodes`` & ``graph_edges``: incremental entity/HDV/session graph state
  for :class:`ScopedGraphIndex`.
- ``projection_meta``: exact-scope monotonic watermark for incremental sync.

Read-only callers (such as ``mnemocore-mcp`` without ``--allow-write``) never
mutate the sidecar and degrade cleanly when no sidecar exists.  All sidecar
handles register with :mod:`mnemocore.agent_memory.erasure` so physical GDPR
``erase()`` closes open handles and atomically scrubs erased records and bytes
from ``<db>.hybrid.db`` too.
"""

from __future__ import annotations

import functools
import json
import sqlite3
import struct
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from mnemocore._paths import sqlite_file_uri
from mnemocore.agent_memory import MemoryScope
from mnemocore.agent_memory.erasure import (
    _restrict_file_permissions,
    database_operation_lock,
    register_sidecar_closer,
    unregister_sidecar_closer,
)

from .associative import RelationEdge
from .contracts import ExactScopeError

_SIDECAR_SUFFIX = ".hybrid.db"
_SCOPED_SIDECAR_TABLES = (
    "quantized_embeddings",
    "graph_nodes",
    "graph_edges",
    "projection_meta",
    "embedder_identity",
)


class EmbedderMismatchError(ValueError):
    """Raised when persisted sidecar embedder identity disagrees with the active embedder."""


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS quantized_embeddings (
    scope_key TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    embedder_id TEXT NOT NULL,
    dim INTEGER NOT NULL,
    is_zero_norm INTEGER NOT NULL,
    binary_blob BLOB NOT NULL,
    float_blob BLOB NOT NULL,
    PRIMARY KEY (scope_key, memory_id, embedder_id)
);
CREATE TABLE IF NOT EXISTS graph_nodes (
    scope_key TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    status TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    valid_from TEXT,
    valid_to TEXT,
    session_id TEXT,
    entities_json TEXT NOT NULL,
    hdv_hex TEXT NOT NULL,
    PRIMARY KEY (scope_key, memory_id)
);
CREATE TABLE IF NOT EXISTS graph_edges (
    scope_key TEXT NOT NULL,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    confidence REAL NOT NULL,
    valid_from TEXT,
    valid_to TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (scope_key, source_id, target_id, relation_type)
);
CREATE INDEX IF NOT EXISTS ix_graph_edges_scope_target
    ON graph_edges(scope_key, target_id);
CREATE TABLE IF NOT EXISTS projection_meta (
    scope_key TEXT PRIMARY KEY,
    watermark_event_seq INTEGER NOT NULL,
    watermark_active_count INTEGER NOT NULL,
    watermark_updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embedder_identity (
    scope_key TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    dim INTEGER NOT NULL,
    normalizer TEXT NOT NULL,
    generation INTEGER NOT NULL
);
"""


def _pack_binary_int(bitvec: int, dim: int) -> bytes:
    n_bytes = max(1, (dim + 7) // 8)
    return int(bitvec).to_bytes(n_bytes, "big")


def _unpack_binary_int(blob: bytes, dim: int) -> int:
    if not blob:
        return 0
    val = int.from_bytes(blob, "big")
    mask = (1 << dim) - 1
    return val & mask


def _pack_unit_float32(unit_vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(unit_vec)}f", *unit_vec)


def _unpack_unit_float32(blob: bytes, dim: int) -> tuple[float, ...]:
    expected = dim * 4
    if len(blob) != expected:
        raise ValueError(
            f"corrupt float32 blob: expected {expected} bytes, got {len(blob)}"
        )
    return struct.unpack(f"<{dim}f", blob)


def _dt_to_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc).isoformat()
    return value.astimezone(timezone.utc).isoformat()


@functools.lru_cache(maxsize=4096)
def _iso_to_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _check_sidecar_symlinks(path: Path) -> None:
    """Reject symlinked sidecar database or WAL/SHM auxiliary files."""
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked projection sidecar: {path}")
    for suffix in ("-wal", "-shm"):
        aux = Path(f"{path}{suffix}")
        if aux.is_symlink():
            raise ValueError(
                f"Refusing symlinked projection sidecar auxiliary file: {aux}"
            )


def _restrict_sidecar_permissions(path: Path) -> None:
    """Restrict permissions on the sidecar DB and any existing WAL/SHM files."""
    _restrict_file_permissions(path)
    for suffix in ("-wal", "-shm"):
        aux = Path(f"{path}{suffix}")
        if aux.exists() and not aux.is_symlink():
            _restrict_file_permissions(aux)


class _SidecarConnHolder:
    """Mutable holder owning one SQLite connection for a projection sidecar."""

    __slots__ = ("path", "read_only", "conn", "__weakref__")

    def __init__(self, path: Path | str, *, read_only: bool) -> None:
        self.path = path
        self.read_only = read_only
        self.conn: sqlite3.Connection | None = None

    def get_or_open(self) -> sqlite3.Connection | None:
        if self.conn is not None:
            return self.conn
        if isinstance(self.path, str) and self.path == ":memory:":
            if self.read_only:
                return None
            conn = sqlite3.connect(":memory:", timeout=10, check_same_thread=False)
            conn.executescript(_SCHEMA_SQL)
            self.conn = conn
            return conn

        fs_path = Path(self.path)
        _check_sidecar_symlinks(fs_path)
        if self.read_only:
            if not fs_path.exists():
                return None
            uri = sqlite_file_uri(fs_path)
            conn = sqlite3.connect(uri, uri=True, timeout=10, check_same_thread=False)
            self.conn = conn
            return conn

        fs_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(fs_path, timeout=10, check_same_thread=False)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA busy_timeout=10000")
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
        except sqlite3.Error:
            conn.close()
            raise
        _restrict_sidecar_permissions(fs_path)
        self.conn = conn
        return conn

    def close(self) -> None:
        conn, self.conn = self.conn, None
        if conn is not None:
            try:
                if conn.in_transaction:
                    conn.rollback()
            except sqlite3.Error:
                pass
            try:
                conn.close()
            except sqlite3.Error:
                pass


class _LockedSidecarCloser:
    """Lock-coordinated closer registered with erasure.py to prevent mid-query closes."""

    __slots__ = ("_lock", "_holder", "__weakref__")

    def __init__(self, lock: threading.RLock, holder: _SidecarConnHolder) -> None:
        self._lock = lock
        self._holder = holder

    def close(self) -> None:
        with self._lock:
            self._holder.close()


class ScopedProjectionStore:
    """Exact-scope SQLite sidecar projection store (``<db>.hybrid.db``)."""

    def __init__(
        self,
        scope: MemoryScope,
        *,
        db_path: str | Path = ":memory:",
        read_only: bool = False,
    ) -> None:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        self._scope = scope
        self._read_only = bool(read_only)
        self._lock = threading.RLock()
        if str(db_path) == ":memory:":
            self._path: Path | str = ":memory:"
            self._holder = _SidecarConnHolder(":memory:", read_only=self._read_only)
            self._closer = _LockedSidecarCloser(self._lock, self._holder)
        else:
            raw_path = Path(db_path).expanduser()
            _check_sidecar_symlinks(raw_path)
            resolved = raw_path.resolve()
            _check_sidecar_symlinks(resolved)
            self._path = resolved
            self._holder = _SidecarConnHolder(resolved, read_only=self._read_only)
            self._closer = _LockedSidecarCloser(self._lock, self._holder)
            register_sidecar_closer(self._path, self._closer)
        self._finalizer = weakref.finalize(
            self, _LockedSidecarCloser.close, self._closer
        )
        self._closed = False
        self._lease_cond = threading.Condition(self._lock)
        self._active_leases = 0

    @classmethod
    def for_main_db(
        cls,
        main_db_path: str | Path,
        *,
        scope: MemoryScope,
        read_only: bool = False,
    ) -> "ScopedProjectionStore":
        if str(main_db_path) == ":memory:":
            raise ValueError("Cannot derive sidecar path for ':memory:' database")
        raw_main = Path(main_db_path).expanduser()
        if raw_main.is_symlink():
            raise ValueError(f"Refusing symlinked main database: {raw_main}")
        resolved = raw_main.resolve()
        sidecar_path = Path(f"{resolved}.hybrid.db")
        _check_sidecar_symlinks(sidecar_path)
        return cls(scope, db_path=sidecar_path, read_only=read_only)

    @property
    def scope(self) -> MemoryScope:
        return self._scope

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def db_path(self) -> Path | str:
        return self._path

    def _conn(self) -> sqlite3.Connection | None:
        if self._closed:
            return None
        try:
            return self._holder.get_or_open()
        except sqlite3.OperationalError:
            if self._read_only:
                return None
            raise

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if isinstance(self._path, Path):
                unregister_sidecar_closer(self._path, self._closer)
            self._holder.close()
            self._finalizer.detach()

    # ── Quantized Embeddings ─────────────────────────────────────────────────

    def load_embeddings(
        self, embedder_id: str
    ) -> dict[
        str,
        tuple[tuple[str, str, str, str], tuple[float, ...], int, int, bool],
    ]:
        """Load cached quantized + unit-norm float32 embeddings for *embedder_id*."""
        if not embedder_id:
            return {}
        with self._lock:
            conn = self._conn()
            if conn is None:
                return {}
            try:
                rows = conn.execute(
                    """
                    SELECT memory_id, updated_at, content_sha256, embedder_id,
                           dim, is_zero_norm, binary_blob, float_blob
                    FROM quantized_embeddings
                    WHERE scope_key = ? AND embedder_id = ?
                    """,
                    (self._scope.scope_key, embedder_id),
                ).fetchall()
            except sqlite3.Error:
                return {}

            loaded: dict[
                str,
                tuple[tuple[str, str, str, str], tuple[float, ...], int, int, bool],
            ] = {}
            for (
                memory_id,
                updated_at,
                content_sha256,
                stored_eid,
                dim,
                is_zero_norm,
                binary_blob,
                float_blob,
            ) in rows:
                try:
                    dim_int = int(dim)
                    if dim_int <= 0:
                        continue
                    zero_flag = bool(is_zero_norm)
                    bin_int = _unpack_binary_int(bytes(binary_blob), dim_int)
                    unit_vec = _unpack_unit_float32(bytes(float_blob), dim_int)
                    key = (
                        str(memory_id),
                        str(updated_at),
                        str(content_sha256),
                        str(stored_eid),
                    )
                    loaded[str(memory_id)] = (
                        key,
                        unit_vec,
                        bin_int,
                        dim_int,
                        zero_flag,
                    )
                except (ValueError, struct.error, TypeError):
                    continue
            return loaded

    def upsert_embedding(
        self,
        *,
        key: tuple[str, str, str, str],
        unit_vec: Sequence[float],
        binary_int: int,
        dim: int,
        is_zero_norm: bool,
    ) -> None:
        """Persist one quantized + unit-norm embedding if writable."""
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim must be a positive integer")
        if len(unit_vec) != dim:
            raise ValueError(
                f"unit_vec length ({len(unit_vec)}) must equal dim ({dim})"
            )
        if (
            isinstance(binary_int, bool)
            or not isinstance(binary_int, int)
            or not (0 <= binary_int < (1 << dim))
        ):
            raise ValueError(f"binary_int must be an unsigned {dim}-bit integer")
        if self._read_only or not key[3]:
            return
        memory_id, updated_at, content_sha256, embedder_id = key
        with self._lock:
            conn = self._conn()
            if conn is None:
                return
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO quantized_embeddings (
                            scope_key, memory_id, updated_at, content_sha256,
                            embedder_id, dim, is_zero_norm, binary_blob, float_blob
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            self._scope.scope_key,
                            memory_id,
                            updated_at,
                            content_sha256,
                            embedder_id,
                            dim,
                            1 if is_zero_norm else 0,
                            _pack_binary_int(binary_int, dim),
                            _pack_unit_float32(unit_vec),
                        ),
                    )
                if isinstance(self._path, Path):
                    _restrict_sidecar_permissions(self._path)
            except sqlite3.OperationalError:
                # Degrade gracefully on read-only mounts.
                return

    def delete_embedding(self, memory_id: str) -> None:
        """Delete any cached embeddings for *memory_id* in this scope."""
        if self._read_only or not memory_id:
            return
        with self._lock:
            conn = self._conn()
            if conn is None:
                return
            try:
                with conn:
                    conn.execute(
                        "DELETE FROM quantized_embeddings WHERE scope_key = ? AND memory_id = ?",
                        (self._scope.scope_key, memory_id),
                    )
                if isinstance(self._path, Path):
                    _restrict_sidecar_permissions(self._path)
            except sqlite3.OperationalError:
                return

    def sync_embeddings(self, active_ids: Iterable[str]) -> int:
        """Remove any cached embeddings in this scope not present in *active_ids*."""
        if self._read_only:
            return 0
        keep = set(active_ids)
        with self._lock:
            conn = self._conn()
            if conn is None:
                return 0
            try:
                existing = {
                    row[0]
                    for row in conn.execute(
                        "SELECT DISTINCT memory_id FROM quantized_embeddings WHERE scope_key = ?",
                        (self._scope.scope_key,),
                    )
                }
                stale = sorted(existing - keep)
                if not stale:
                    return 0
                with conn:
                    for start in range(0, len(stale), 399):
                        chunk = stale[start : start + 399]
                        marks = ",".join("?" for _ in chunk)
                        conn.execute(
                            f"DELETE FROM quantized_embeddings WHERE scope_key = ? AND memory_id IN ({marks})",
                            (self._scope.scope_key, *chunk),
                        )
                if isinstance(self._path, Path):
                    _restrict_sidecar_permissions(self._path)
                return len(stale)
            except sqlite3.OperationalError:
                return 0

    # ── Incremental Graph Projection ─────────────────────────────────────────

    def delete_graph_node(self, memory_id: str) -> bool:
        """Delete *memory_id*, its incident edges, and persisted watermark in this scope.

        Returns False when the write failed and the node is still stored.
        """
        if self._read_only or not memory_id:
            return True
        with self._lock:
            conn = self._conn()
            if conn is None:
                return True
            skey = self._scope.scope_key
            try:
                with conn:
                    conn.execute(
                        "DELETE FROM graph_nodes WHERE scope_key = ? AND memory_id = ?",
                        (skey, memory_id),
                    )
                    conn.execute(
                        "DELETE FROM graph_edges WHERE scope_key = ? "
                        "AND (source_id = ? OR target_id = ?)",
                        (skey, memory_id, memory_id),
                    )
                    conn.execute(
                        "DELETE FROM projection_meta WHERE scope_key = ?",
                        (skey,),
                    )
                if isinstance(self._path, Path):
                    _restrict_sidecar_permissions(self._path)
            except sqlite3.OperationalError:
                return False
            return True

    def load_graph_state(
        self,
    ) -> tuple[
        dict[str, dict[str, Any]],
        list[RelationEdge],
        tuple[int, int, str] | None,
    ]:
        """Load persisted graph nodes, edges, and watermark for this scope."""
        with self._lock:
            conn = self._conn()
            if conn is None:
                return {}, [], None
            try:
                meta_row = conn.execute(
                    """
                    SELECT watermark_event_seq, watermark_active_count, watermark_updated_at
                    FROM projection_meta
                    WHERE scope_key = ?
                    """,
                    (self._scope.scope_key,),
                ).fetchone()
                watermark = (
                    (int(meta_row[0]), int(meta_row[1]), str(meta_row[2]))
                    if meta_row is not None
                    else None
                )
                node_rows = conn.execute(
                    """
                    SELECT memory_id, updated_at, content_sha256, status,
                           observed_at, created_at, valid_from, valid_to,
                           session_id, entities_json, hdv_hex
                    FROM graph_nodes
                    WHERE scope_key = ?
                    """,
                    (self._scope.scope_key,),
                ).fetchall()
                nodes: dict[str, dict[str, Any]] = {}
                for (
                    memory_id,
                    updated_at,
                    content_sha256,
                    status,
                    observed_at,
                    created_at,
                    valid_from,
                    valid_to,
                    session_id,
                    entities_json,
                    hdv_hex,
                ) in node_rows:
                    obs_dt = _iso_to_dt(
                        str(observed_at) if observed_at is not None else None
                    )
                    cre_dt = _iso_to_dt(
                        str(created_at) if created_at is not None else None
                    )
                    if obs_dt is None or cre_dt is None:
                        raise ValueError("corrupt node timestamps in graph_nodes")
                    raw_entities = json.loads(str(entities_json))
                    if not isinstance(raw_entities, list) or not all(
                        isinstance(e, str) for e in raw_entities
                    ):
                        raise ValueError("corrupt entities_json in graph_nodes")
                    hdv_val = int(str(hdv_hex), 16)
                    if not isinstance(hdv_val, int) or not (0 <= hdv_val < (1 << 256)):
                        raise ValueError("corrupt hdv_hex in graph_nodes")
                    nodes[str(memory_id)] = {
                        "memory_id": str(memory_id),
                        "updated_at": str(updated_at),
                        "content_sha256": str(content_sha256),
                        "status": str(status),
                        "observed_at": obs_dt,
                        "created_at": cre_dt,
                        "valid_from": _iso_to_dt(valid_from),
                        "valid_to": _iso_to_dt(valid_to),
                        "session_id": (
                            str(session_id) if session_id is not None else None
                        ),
                        "entities": tuple(raw_entities),
                        "hdv": hdv_val,
                    }

                edge_rows = conn.execute(
                    """
                    SELECT source_id, target_id, relation_type, confidence,
                           valid_from, valid_to, created_at
                    FROM graph_edges
                    WHERE scope_key = ?
                    ORDER BY source_id ASC, confidence DESC, relation_type ASC, target_id ASC
                    """,
                    (self._scope.scope_key,),
                ).fetchall()
                edges = [
                    RelationEdge(
                        source_id=str(source_id),
                        target_id=str(target_id),
                        relation_type=str(relation_type),
                        confidence=float(confidence),
                        valid_from=_iso_to_dt(valid_from),
                        valid_to=_iso_to_dt(valid_to),
                        created_at=_iso_to_dt(created_at),
                        scope_key=self._scope.scope_key,
                    )
                    for (
                        source_id,
                        target_id,
                        relation_type,
                        confidence,
                        valid_from,
                        valid_to,
                        created_at,
                    ) in edge_rows
                ]
                return nodes, edges, watermark
            except (sqlite3.Error, ValueError, TypeError):
                return {}, [], None

    def save_graph_snapshot(
        self,
        *,
        upserted_nodes: Sequence[Mapping[str, Any]],
        removed_node_ids: Sequence[str],
        edges: Sequence[RelationEdge],
        watermark: tuple[int, int, str] | None,
        full_edge_replace: bool = True,
        touched_node_ids: Sequence[str] = (),
    ) -> bool:
        """Persist incremental node deltas and current scope edges.

        Returns False when the write failed (a locked or full disk, for example),
        so the caller knows that the sidecar misses this change. A read-only or
        closed store has nothing to keep up to date and returns True.
        """
        if self._read_only:
            return True
        with self._lock:
            conn = self._conn()
            if conn is None:
                return True
            skey = self._scope.scope_key
            try:
                with conn:
                    for start in range(0, len(removed_node_ids), 399):
                        chunk = removed_node_ids[start : start + 399]
                        marks = ",".join("?" for _ in chunk)
                        conn.execute(
                            f"DELETE FROM graph_nodes WHERE scope_key = ? AND memory_id IN ({marks})",
                            (skey, *chunk),
                        )
                    if upserted_nodes:
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO graph_nodes (
                                scope_key, memory_id, updated_at, content_sha256,
                                status, observed_at, created_at, valid_from, valid_to,
                                session_id, entities_json, hdv_hex
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            [
                                (
                                    skey,
                                    str(node["memory_id"]),
                                    str(node["updated_at"]),
                                    str(node["content_sha256"]),
                                    str(node["status"]),
                                    _dt_to_iso(node["observed_at"]),
                                    _dt_to_iso(node["created_at"]),
                                    _dt_to_iso(node["valid_from"]),
                                    _dt_to_iso(node["valid_to"]),
                                    node["session_id"],
                                    json.dumps(list(node["entities"])),
                                    hex(int(node["hdv"])),
                                )
                                for node in upserted_nodes
                            ],
                        )
                    if full_edge_replace:
                        conn.execute(
                            "DELETE FROM graph_edges WHERE scope_key = ?", (skey,)
                        )
                    else:
                        edge_drop_ids = tuple(
                            dict.fromkeys((*removed_node_ids, *touched_node_ids))
                        )
                        for start in range(0, len(edge_drop_ids), 199):
                            chunk = edge_drop_ids[start : start + 199]
                            marks = ",".join("?" for _ in chunk)
                            conn.execute(
                                f"DELETE FROM graph_edges WHERE scope_key = ? "
                                f"AND (source_id IN ({marks}) OR target_id IN ({marks}))",
                                (skey, *chunk, *chunk),
                            )
                    if edges:
                        for edge in edges:
                            if edge.scope_key is not None and edge.scope_key != skey:
                                raise ExactScopeError(
                                    "edge scope_key does not match ScopedProjectionStore scope"
                                )
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO graph_edges (
                                scope_key, source_id, target_id, relation_type,
                                confidence, valid_from, valid_to, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            [
                                (
                                    skey,
                                    edge.source_id,
                                    edge.target_id,
                                    edge.relation_type,
                                    float(edge.confidence),
                                    _dt_to_iso(edge.valid_from),
                                    _dt_to_iso(edge.valid_to),
                                    _dt_to_iso(edge.created_at) or "",
                                )
                                for edge in edges
                            ],
                        )
                    if watermark is not None:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO projection_meta (
                                scope_key, watermark_event_seq,
                                watermark_active_count, watermark_updated_at
                            ) VALUES (?, ?, ?, ?)
                            """,
                            (
                                skey,
                                int(watermark[0]),
                                int(watermark[1]),
                                str(watermark[2]),
                            ),
                        )
                if isinstance(self._path, Path):
                    _restrict_sidecar_permissions(self._path)
            except sqlite3.OperationalError:
                return False
            return True

    # ── Embedder Identity & Generation-Based Publication (P1-8) ──────────────

    def validate_embedder_identity(
        self,
        *,
        model_id: str,
        dim: int,
        normalizer: str = "l2_unit_sign1bit",
        generation: int = 1,
    ) -> int:
        """Validate persisted ``(model_id, dim, normalizer)`` before hydration/scoring.

        Raises :class:`EmbedderMismatchError` with an actionable rebuild message
        on any mismatch rather than mixing vectors from different models or spaces.
        """
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim must be a positive integer")
        if not isinstance(normalizer, str) or not normalizer.strip():
            raise ValueError("normalizer must be a non-empty string")
        if (
            isinstance(generation, bool)
            or not isinstance(generation, int)
            or generation < 1
        ):
            raise ValueError("generation must be a positive integer")

        req_model = model_id.strip()
        req_norm = normalizer.strip()
        with self._lock:
            conn = self._conn()
            if conn is None:
                return generation
            row = conn.execute(
                """
                SELECT model_id, dim, normalizer, generation
                FROM embedder_identity
                WHERE scope_key = ?
                """,
                (self._scope.scope_key,),
            ).fetchone()
            if row is None:
                if self._read_only:
                    return generation
                with conn:
                    conn.execute(
                        """
                        INSERT INTO embedder_identity (
                            scope_key, model_id, dim, normalizer, generation
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (self._scope.scope_key, req_model, dim, req_norm, generation),
                    )
                if isinstance(self._path, Path):
                    _restrict_sidecar_permissions(self._path)
                return generation

            stored_model, stored_dim, stored_norm, stored_gen = (
                str(row[0]),
                int(row[1]),
                str(row[2]),
                int(row[3]),
            )
            mismatches: list[str] = []
            if stored_model != req_model:
                mismatches.append(f"model_id ({stored_model!r} != {req_model!r})")
            if stored_dim != dim:
                mismatches.append(f"dim ({stored_dim} != {dim})")
            if stored_norm != req_norm:
                mismatches.append(f"normalizer ({stored_norm!r} != {req_norm!r})")
            if mismatches:
                raise EmbedderMismatchError(
                    "Persisted sidecar embedder identity mismatch on "
                    + ", ".join(mismatches)
                    + "; run explicit sidecar generation rebuild via publish_candidate_generation()."
                )
            return stored_gen

    @contextmanager
    def reader_lease(self) -> Iterator[None]:
        """Acquire a cooperative reader lease preventing mid-read promotion swaps."""
        with self._lease_cond:
            self._active_leases += 1
        try:
            yield
        finally:
            with self._lease_cond:
                self._active_leases = max(0, self._active_leases - 1)
                if self._active_leases == 0:
                    self._lease_cond.notify_all()

    def publish_candidate_generation(
        self,
        builder: Callable[[ScopedProjectionStore], None],
        *,
        lease_timeout_s: float = 5.0,
    ) -> int:
        """Build, verify, and atomically promote this scope's next sidecar generation.

        *builder* populates an empty, private candidate database for this exact
        scope. After ``PRAGMA integrity_check`` the candidate's rows replace
        this scope's rows in the live ``<db>.hybrid.db`` inside one
        ``BEGIN IMMEDIATE`` transaction. Other scopes sharing the sidecar are
        never copied or rewritten, so their concurrent writes cannot be lost.
        Any exception in *builder*, the integrity check, or the promotion
        leaves the previous generation untouched.
        """
        if self._read_only:
            raise ValueError("Cannot publish sidecar generation on a read-only store")
        if not isinstance(self._path, Path):
            raise ValueError("Generation publication requires a file-backed sidecar")

        target_path = self._path
        _check_sidecar_symlinks(target_path)
        candidate_path = target_path.with_name(
            f".{target_path.name}.gen-{uuid4().hex}.tmp"
        )
        scope_key = self._scope.scope_key
        main_db_path = (
            Path(str(target_path)[: -len(_SIDECAR_SUFFIX)])
            if target_path.name.endswith(_SIDECAR_SUFFIX)
            else None
        )
        guard = ExitStack()
        try:
            # Same cooperative lock physical erasure holds while it rewrites
            # the sidecar, so a promotion can never race an erasure.
            if main_db_path is not None:
                guard.enter_context(database_operation_lock(main_db_path))
            cand_store = ScopedProjectionStore(
                self._scope, db_path=candidate_path, read_only=False
            )
            try:
                builder(cand_store)
                # Materialize the schema even if the builder wrote nothing.
                cand_store._conn()
            finally:
                cand_store.close()

            with closing(sqlite3.connect(candidate_path, timeout=10)) as chk:
                integrity = chk.execute("PRAGMA integrity_check").fetchone()
                if integrity is None or integrity[0] != "ok":
                    raise sqlite3.DatabaseError(
                        "Candidate sidecar generation failed PRAGMA integrity_check"
                    )
                gen_row = chk.execute(
                    "SELECT generation FROM embedder_identity WHERE scope_key = ?",
                    (scope_key,),
                ).fetchone()
                new_gen = int(gen_row[0]) if gen_row is not None else 1

            # Wait for in-process reader leases, then swap this scope's rows.
            with self._lease_cond:
                if self._active_leases > 0:
                    if not self._lease_cond.wait_for(
                        lambda: self._active_leases == 0, timeout=lease_timeout_s
                    ):
                        raise TimeoutError(
                            "Timed out waiting for active sidecar reader leases to release"
                        )
                conn = self._conn()
                if conn is None:
                    raise ValueError("Live sidecar is not writable")
                _promote_scope_rows(conn, candidate_path, scope_key)
                _restrict_sidecar_permissions(target_path)
            return new_gen
        finally:
            try:
                for leftover in (
                    candidate_path,
                    Path(f"{candidate_path}-wal"),
                    Path(f"{candidate_path}-shm"),
                    Path(f"{candidate_path}-journal"),
                ):
                    try:
                        leftover.unlink(missing_ok=True)
                    except OSError:
                        pass
            finally:
                guard.close()


def _promote_scope_rows(
    conn: sqlite3.Connection, candidate_path: Path, scope_key: str
) -> None:
    """Replace *scope_key*'s rows in the live sidecar with the candidate's, atomically."""
    conn.executescript(_SCHEMA_SQL)
    conn.execute("ATTACH DATABASE ? AS candidate", (str(candidate_path),))
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            for table in _SCOPED_SIDECAR_TABLES:
                candidate_cols = [
                    str(row[1])
                    for row in conn.execute(f"PRAGMA candidate.table_info({table})")
                ]
                live_cols = {
                    str(row[1])
                    for row in conn.execute(f"PRAGMA main.table_info({table})")
                }
                cols = ", ".join(f'"{c}"' for c in candidate_cols if c in live_cols)
                conn.execute(
                    f"DELETE FROM main.{table} WHERE scope_key = ?",  # nosec B608
                    (scope_key,),
                )
                conn.execute(
                    f"INSERT INTO main.{table} ({cols}) "  # nosec B608
                    f"SELECT {cols} FROM candidate.{table} WHERE scope_key = ?",
                    (scope_key,),
                )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.execute("DETACH DATABASE candidate")


__all__ = ["EmbedderMismatchError", "ScopedProjectionStore"]

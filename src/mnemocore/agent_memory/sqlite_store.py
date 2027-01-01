"""Versioned SQLite storage foundation for agent memory."""

from __future__ import annotations

import asyncio
import builtins
import re
import sqlite3
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, TypeVar, cast

from .blocks import (
    MemoryBlock,
)
from .blocks import append_block as _append_block
from .blocks import delete_block as _delete_block
from .blocks import get_block as _get_block
from .blocks import list_blocks as _list_blocks
from .blocks import replace_block as _replace_block
from .blocks import upsert_block as _upsert_block
from .context import CONTEXT_LEVELS, holds_now
from .erasure import ErasureReceipt, database_operation_lock, physically_erase
from .errors import (
    ClosedStoreError,
    MemoryNotFoundError,
    StorageError,
    ValidationError,
)
from .fingerprint import fingerprint_similarity
from .hashchain import (
    ChainVerificationResult,
    CommitmentVerificationResult,
    _normalize_hmac_key,
)
from .hashchain import verify_chain as _verify_chain
from .hashchain import verify_commitments as _verify_commitments
from .manifest import StoreManifest
from .manifest import build_manifest as _build_manifest
from .models import (
    MemoryHistoryEntry,
    MemoryKind,
    MemoryReceipt,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    RecallResult,
    SourceRevision,
)
from .observation import MemoryInputObservations
from .provenance import DownstreamBlastRadius, SourceTrust
from .sqlite_codecs import _row_to_lifecycle_record
from .sqlite_explain import _explain
from .sqlite_observation import _observe_memory_inputs_sqlite
from .sqlite_provenance import (
    _quarantine,
    _remember_derived_sqlite,
    _restore,
    _trace_downstream_sqlite,
)
from .sqlite_rebuild import _rebuild
from .sqlite_recall import _lexical_candidates, _recall, _recall_keyword_ids
from .sqlite_relations import (
    MemoryRelation,
    add_relation_sync,
    invalidate_relation_sync,
    relation_timeline_sync,
    supersede_relation_sync,
)
from .sqlite_revision import (
    DEFAULT_MAX_LINEAGE_DEPTH,
    _compute_source_revisions,
    _revalidate_sqlite,
    _source_revisions_sqlite,
    _validate_max_depth,
)
from .sqlite_writes import (
    _active_changes,
    _active_quarantine_histories,
    _bind_connection,
    _canonical_json,
    _close_cached_connections,
    _connect,
    _connection_scope,
    _ConnectionHolder,
    _counts,
    _forget,
    _get,
    _history,
    _initialize_schema,
    _invalidate_connection_caches,
    _invalidate_file_caches,
    _list,
    _register_connection_holder,
    _remember,
    _remember_many,
    _replaced_after,
    _resolve_id_prefix,
    _revision_ids,
    _supersede,
    _thaw_json,
    _unique_short_ids,
    _unregister_connection_holder,
    _written_with_key,
)
from .store import MemoryStore, MemoryWrite
from .utility import OutcomeSource, PrunePolicy, UtilityLedger, UtilityStats

if TYPE_CHECKING:
    from .admission import AdmissionFilter
    from .portable import ImportReport

_T = TypeVar("_T")


def _checkpoint_after_write(connection: sqlite3.Connection) -> None:
    """Try truncation without waiting for readers under the operation lock.

    Every later write retries. Restore the pooled connection's timeout for
    regular transactions. Physical erasure has its own mandatory checkpoints.
    """
    timeout = int(connection.execute("PRAGMA busy_timeout").fetchone()[0])
    try:
        connection.execute("PRAGMA busy_timeout=0")
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    finally:
        connection.execute(f"PRAGMA busy_timeout={timeout}")


def _with_conn(
    path: Path,
    operation: Callable[[sqlite3.Connection], _T],
) -> _T:
    with _connection_scope(path) as connection:
        return operation(connection)


def _scope_watermark(
    conn: sqlite3.Connection, scope: MemoryScope
) -> tuple[int, int, str]:
    # Mostly the newest events hold one of this scope; only if they do not is the
    # whole scope read.
    row = conn.execute(
        """
        SELECT
            COALESCE(
                (SELECT MAX(newest.number) FROM (
                    SELECT rowid AS number, scope_key FROM memory_events
                    ORDER BY rowid DESC LIMIT 32
                ) AS newest WHERE newest.scope_key = ?),
                (SELECT MAX(rowid) FROM memory_events WHERE scope_key = ?),
                0
            ),
            (SELECT COUNT(*) FROM memories WHERE scope_key = ? AND status = ?),
            COALESCE((
                SELECT entry_hash FROM audit_journal
                WHERE scope_key = ? ORDER BY seq DESC LIMIT 1
            ), '')
        """,
        (
            scope.scope_key,
            scope.scope_key,
            scope.scope_key,
            MemoryStatus.ACTIVE.value,
            scope.scope_key,
        ),
    ).fetchone()
    return (int(row[0]), int(row[1]), str(row[2]))


_LEADING_SQL_SKIP_RE = re.compile(
    r"(?:\s+|;|/\*.*?\*/|--[^\r\n]*(?:\r?\n|$))+", re.DOTALL
)
_BLOCKED_SNAPSHOT_KEYWORDS = frozenset({"COMMIT", "END", "ROLLBACK"})


def _check_snapshot_sql(sql: Any) -> None:
    if not isinstance(sql, str):
        return
    pos = 0
    while match := _LEADING_SQL_SKIP_RE.match(sql, pos):
        pos = match.end()
    keyword_match = re.match(r"([A-Za-z]+)", sql[pos:])
    if keyword_match is not None:
        keyword = keyword_match.group(1).upper()
        if keyword in _BLOCKED_SNAPSHOT_KEYWORDS:
            raise RuntimeError(f"Snapshot connection forbids {keyword} statements")


class _SnapshotConnection:
    """Keep inner read helpers inside one caller-owned SQLite read snapshot."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    @property
    def in_transaction(self) -> bool:
        return True

    @property
    def row_factory(self) -> Any:
        return self._connection.row_factory

    @row_factory.setter
    def row_factory(self, value: Any) -> None:
        self._connection.row_factory = value

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        if isinstance(sql, str) and sql.strip().upper() == "BEGIN":
            return None
        _check_snapshot_sql(sql)
        return self._connection.execute(sql, parameters)

    def executemany(self, sql: str, seq_of_parameters: Any) -> Any:
        _check_snapshot_sql(sql)
        return self._connection.executemany(sql, seq_of_parameters)

    def executescript(self, sql_script: str) -> Any:
        raise RuntimeError("Snapshot connection forbids executescript()")

    def cursor(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Snapshot connection forbids cursor()")

    def close(self) -> None:
        raise RuntimeError("Snapshot connection forbids close()")

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


@contextmanager
def _read_snapshot(path: Path) -> Iterator[sqlite3.Connection]:
    """Run multiple read helpers inside one rolled-back SQLite read transaction."""
    with _connection_scope(path) as connection:
        own_transaction = not connection.in_transaction
        if own_transaction:
            connection.execute("BEGIN")
        proxy = cast(sqlite3.Connection, _SnapshotConnection(connection))
        try:
            with _bind_connection(path, proxy):
                yield connection
        finally:
            if own_transaction and connection.in_transaction:
                connection.execute("ROLLBACK")


def _explain_with_source_revision(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    *,
    valid_at: Optional[str],
    known_at: Optional[str],
) -> MemoryReceipt:
    """Explain a memory and, for a present-time query, stamp its staleness.

    The source-revision verdict describes the store as it is now, so it is
    stamped only when neither ``valid_at`` nor ``known_at`` asks about the past.
    For a present-time query, both the receipt and the verdict are read inside
    one SQLite read snapshot (``BEGIN..ROLLBACK``).
    """
    if valid_at is not None or known_at is not None:
        return _explain(path, scope, memory_id, valid_at=valid_at, known_at=known_at)
    try:
        with _read_snapshot(path) as connection:
            receipt = _explain(
                path, scope, memory_id, valid_at=valid_at, known_at=known_at
            )
            if receipt.memory is None:
                return receipt
            revision = _compute_source_revisions(
                connection,
                scope.scope_key,
                (receipt.memory.id,),
                DEFAULT_MAX_LINEAGE_DEPTH,
            ).get(receipt.memory.id)
    except sqlite3.Error as error:
        raise StorageError(f"Failed to explain memory in {path}: {error}") from error
    if revision is None:
        raise StorageError(
            f"Source-revision verdict missing for explained memory {receipt.memory.id!r}"
        )
    return replace(
        receipt,
        source_revised_since_derivation=revision.source_revised_since_derivation,
        stale_source_ids=revision.stale_source_ids,
        revalidated=revision.revalidated,
        unavailable_source_ids=revision.unavailable_source_ids,
        source_revision_checked=True,
        eligibility_changed_since_review=revision.eligibility_changed_since_review,
    )


def _compile_context_sqlite(
    path: Path,
    scope: MemoryScope,
    query: str,
    *,
    include_ancestors: bool,
    max_depth: int,
) -> tuple[dict[str, builtins.list[RecallResult]], dict[str, SourceRevision]]:
    """Recall every context level and compute verdicts in one SQLite snapshot."""
    depth = _validate_max_depth(max_depth)
    results_by_level: dict[str, builtins.list[RecallResult]] = {}
    revisions: dict[str, SourceRevision] = {}
    try:
        with _read_snapshot(path) as connection:
            for level, kinds in CONTEXT_LEVELS:
                results_by_level[level] = _recall(
                    path,
                    scope,
                    query,
                    kinds=kinds,
                    limit=10,
                    as_of=None,
                    include_ancestors=include_ancestors,
                )
            ids_by_scope: dict[MemoryScope, dict[str, None]] = {}
            for results in results_by_level.values():
                for result in results:
                    if holds_now(result.memory):
                        ids_by_scope.setdefault(result.memory.scope, {})[
                            result.memory.id
                        ] = None
            for memory_scope, memory_ids in ids_by_scope.items():
                revisions.update(
                    _compute_source_revisions(
                        connection,
                        memory_scope.scope_key,
                        tuple(memory_ids),
                        depth,
                    )
                )
    except sqlite3.Error as error:
        raise StorageError(f"Failed to compile context in {path}: {error}") from error
    return (results_by_level, revisions)


class SQLiteMemoryStore:
    """SQLite store lifecycle and versioned schema initialization."""

    def __init__(self, path: Path, *, hmac_key: bytes | str | None = None) -> None:
        self._path = path
        self._hmac_key: bytes | None = _normalize_hmac_key(hmac_key)
        self._closed = False
        self._lifecycle_lock = asyncio.Lock()
        self._conn_holder = _ConnectionHolder(path)
        _register_connection_holder(self._conn_holder)
        self._conn_finalizer = weakref.finalize(
            self, _ConnectionHolder.close, self._conn_holder
        )

    @classmethod
    async def open(
        cls, path: str | Path, *, hmac_key: bytes | str | None = None
    ) -> SQLiteMemoryStore:
        if str(path) == ":memory:":
            raise ValidationError(
                "':memory:' is not a supported database path for SQLiteMemoryStore; "
                "use a persistent filesystem path (an in-memory database cannot "
                "be sidecar-locked or reopened)"
            )
        normalized_hmac_key = _normalize_hmac_key(hmac_key)
        resolved_path = Path(path).expanduser().resolve()
        # Do NOT close pooled connections here: this runs outside
        # database_operation_lock and would race with other live stores on the
        # same file. File caches are dropped and _ConnectionHolder.get_or_open
        # revalidates the file identity, reopening if it was replaced.
        _invalidate_file_caches(resolved_path)
        await asyncio.to_thread(_initialize_schema, resolved_path)
        return cls(resolved_path, hmac_key=normalized_hmac_key)

    async def close(self) -> None:
        async with self._lifecycle_lock:
            self._closed = True
            _unregister_connection_holder(self._conn_holder)
            await asyncio.to_thread(self._conn_holder.close)
            self._conn_finalizer.detach()

    async def _run(
        self,
        worker: Callable[..., _T],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> _T:
        async with self._lifecycle_lock:
            if self._closed:
                raise ClosedStoreError("SQLite memory store is closed")

            def run_locked() -> _T:
                with database_operation_lock(self._path):
                    conn = self._conn_holder.get_or_open()
                    before_changes = conn.total_changes
                    with _bind_connection(self._path, conn):
                        try:
                            result = worker(self._path, *args, **kwargs)
                        except UnicodeEncodeError as error:
                            raise ValidationError(
                                "text must not contain lone UTF-16 surrogates"
                            ) from error
                    if (
                        self._conn_holder.conn is conn
                        and conn.total_changes != before_changes
                        and not conn.in_transaction
                    ):
                        try:
                            _checkpoint_after_write(conn)
                        except sqlite3.Error:
                            # The write already committed. Retire the connection
                            # in case even restoring its busy timeout failed.
                            self._conn_holder.close()
                    return result

            worker_task = asyncio.create_task(asyncio.to_thread(run_locked))
            try:
                return await asyncio.shield(worker_task)
            except asyncio.CancelledError as cancellation:
                while not worker_task.done():
                    try:
                        await asyncio.shield(worker_task)
                    except asyncio.CancelledError:
                        continue
                    except BaseException:
                        break
                try:
                    worker_task.result()
                except BaseException:
                    # Cancellation remains caller-visible, but the worker is
                    # observed before the lifecycle lock is released.
                    pass
                raise cancellation

    async def remember(
        self,
        scope: MemoryScope,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: Optional[Mapping[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        confidence: float = 1.0,
        observed_at: Optional[str] = None,
        valid_from: Optional[str] = None,
        valid_to: Optional[str] = None,
    ) -> MemoryRecord:
        return await self._run(
            _remember,
            scope,
            content,
            kind=kind,
            metadata=metadata,
            idempotency_key=idempotency_key,
            confidence=confidence,
            observed_at=observed_at,
            valid_from=valid_from,
            valid_to=valid_to,
            hmac_key=self._hmac_key,
        )

    async def remember_many(
        self, scope: MemoryScope, writes: Sequence[MemoryWrite]
    ) -> builtins.list[MemoryRecord]:
        return await self._run(_remember_many, scope, writes, hmac_key=self._hmac_key)

    async def remember_many_with_active_sources(
        self,
        scope: MemoryScope,
        writes: Sequence[MemoryWrite],
        *,
        source_memory_ids: Sequence[str],
    ) -> builtins.list[MemoryRecord]:
        return await self._run(
            _remember_many,
            scope,
            writes,
            active_source_ids=source_memory_ids,
            hmac_key=self._hmac_key,
        )

    async def get(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        include_forgotten: bool = False,
        include_quarantined: bool = False,
    ) -> MemoryRecord:
        record = await self._run(
            _get,
            scope,
            memory_id,
            include_forgotten=include_forgotten,
        )
        if not include_quarantined and record.status is MemoryStatus.QUARANTINED:
            raise MemoryNotFoundError(
                f"Memory {memory_id!r} was not found in this scope"
            )
        return record

    async def resolve_id_prefix(self, scope: MemoryScope, memory_id: str) -> str:
        """Resolve a unique 8..31-char lowercase hex prefix in *scope* (fail closed)."""
        return await self._run(_resolve_id_prefix, scope, memory_id)

    async def unique_short_ids(
        self,
        scope: MemoryScope,
        memory_ids: Sequence[str],
        *,
        min_len: int = 8,
    ) -> dict[str, str]:
        """Compute exact-scope collision-free short handles for 32-char hex IDs."""
        return await self._run(_unique_short_ids, scope, memory_ids, min_len=min_len)

    async def list(
        self,
        scope: MemoryScope,
        *,
        kind: Optional[MemoryKind] = None,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        limit: int = 100,
        offset: int = 0,
    ) -> builtins.list[MemoryRecord]:
        return await self._run(
            _list,
            scope,
            kind=kind,
            status=status,
            limit=limit,
            offset=offset,
        )

    async def active_changes(
        self, scope: MemoryScope, known: Mapping[str, int], *, limit: int
    ) -> builtins.list[tuple[str, int, Optional[MemoryRecord]]]:
        """Return the newest *limit* active rows as ``(id, mark, record)``.

        For keeping an in-memory copy current: *record* is ``None`` for each row
        whose mark equals the one in *known*, so only changed rows are decoded.
        """
        return await self._run(_active_changes, scope, known, limit=limit)

    async def counts(
        self, scope: MemoryScope
    ) -> builtins.list[tuple[MemoryStatus, MemoryKind, int]]:
        """Return how many records the scope has of each status and kind."""
        return await self._run(_counts, scope)

    async def written_with_key(
        self, scope: MemoryScope, idempotency_key: str, *, superseding: bool = False
    ) -> Optional[MemoryRecord]:
        """Return the memory that a write with *idempotency_key* made, or ``None``.

        With *superseding*, one that ``supersede()`` made counts as well.
        """
        return await self._run(
            _written_with_key, scope, idempotency_key, superseding=superseding
        )

    async def replaced_after(
        self, scope: MemoryScope, moment: datetime, *, limit: Optional[int] = None
    ) -> builtins.list[tuple[MemoryRecord, tuple[str, ...]]]:
        """Return superseded records whose validity ends after *moment*.

        A correction can be made ahead of time: until it takes effect the old
        record holds. Each record comes with the ids of its replacements. When
        *limit* is ``None`` (the default), all matching rows are returned so
        future-dated corrections are never silently truncated. When an integer
        *limit* is given, records ending soonest are returned first.
        """
        return await self._run(_replaced_after, scope, moment, limit=limit)

    async def lexical_candidates(
        self,
        scope: MemoryScope,
        terms: Sequence[str],
        *,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        kind: Optional[MemoryKind] = None,
        limit: int = 200,
        prefixes: Sequence[str] = (),
        keyword_ids: Optional[Sequence[str]] = None,
    ) -> builtins.list[MemoryRecord]:
        """Search the whole exact scope for records matching any of *terms*.

        Candidate generation for the hybrid runtime, not a ranking: up to
        *limit* content matches plus up to *limit* recall-keyword matches.
        Words that begin with one of *prefixes* match too; without any, longer
        terms are used as beginnings themselves. A term of several words matches
        only where they stand side by side. *keyword_ids*, from
        :meth:`recall_keyword_ids`, saves reading every record for its keywords.
        """
        return await self._run(
            _lexical_candidates,
            scope,
            terms,
            status=status,
            kind=kind,
            limit=limit,
            prefixes=prefixes,
            keyword_ids=keyword_ids,
        )

    async def recall_keyword_ids(
        self, scope: MemoryScope, status: MemoryStatus, *, limit: int
    ) -> builtins.list[str]:
        """Return up to *limit* ids of the records with write-time recall keywords."""
        return await self._run(_recall_keyword_ids, scope, status, limit=limit)

    async def history(
        self,
        scope: MemoryScope,
        memory_id: str,
    ) -> builtins.list[MemoryHistoryEntry]:
        return await self._run(_history, scope, memory_id)

    async def revision_ids(
        self, scope: MemoryScope, memory_id: str
    ) -> builtins.list[str]:
        """Return the ids of every version of a memory, newest first."""
        return await self._run(_revision_ids, scope, memory_id)

    async def active_quarantine_histories(
        self, scope: MemoryScope
    ) -> dict[str, builtins.list[MemoryHistoryEntry]]:
        """Return quarantine entries of active memories, keyed by memory id."""
        return await self._run(_active_quarantine_histories, scope)

    async def forget(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        return await self._run(
            _forget,
            scope,
            memory_id,
            reason=reason,
            hmac_key=self._hmac_key,
        )

    async def quarantine(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        reason: str,
    ) -> MemoryRecord:
        return await self._run(
            _quarantine,
            scope,
            memory_id,
            reason=reason,
            hmac_key=self._hmac_key,
        )

    async def restore(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        return await self._run(
            _restore,
            scope,
            memory_id,
            reason=reason,
            hmac_key=self._hmac_key,
        )

    async def remember_derived(
        self,
        scope: MemoryScope,
        content: str,
        *,
        source_memory_ids: Sequence[str],
        kind: MemoryKind = MemoryKind.SUMMARY,
        requested_trust: SourceTrust = SourceTrust.DERIVED_SUMMARY,
        origin: str | None = None,
        caveats: Sequence[str] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        confidence: float = 1.0,
        idempotency_key: Optional[str] = None,
    ) -> MemoryRecord:
        return await self._run(
            _remember_derived_sqlite,
            scope,
            content,
            source_memory_ids=source_memory_ids,
            kind=kind,
            requested_trust=requested_trust,
            origin=origin,
            caveats=caveats,
            metadata=metadata,
            confidence=confidence,
            idempotency_key=idempotency_key,
            hmac_key=self._hmac_key,
        )

    async def trace_downstream(
        self,
        scope: MemoryScope,
        memory_id: str,
    ) -> DownstreamBlastRadius:
        return await self._run(_trace_downstream_sqlite, scope, memory_id)

    async def trace_dependents(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        replaced_by: str | None = None,
    ) -> DownstreamBlastRadius:
        """Trace what a change to this value makes out of date."""
        return await self._run(
            _trace_downstream_sqlite,
            scope,
            memory_id,
            of_value=True,
            replaced_by=replaced_by,
        )

    async def source_revisions(
        self,
        scope: MemoryScope,
        memory_ids: Sequence[str],
        *,
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> dict[str, SourceRevision]:
        return await self._run(
            _source_revisions_sqlite, scope, memory_ids, max_depth=max_depth
        )

    async def observe_memory_inputs(
        self,
        scope: MemoryScope,
        memory_ids: Sequence[str],
        *,
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> MemoryInputObservations:
        return await self._run(
            _observe_memory_inputs_sqlite, scope, memory_ids, max_depth=max_depth
        )

    async def compile_context_snapshot(
        self,
        scope: MemoryScope,
        query: str,
        *,
        include_ancestors: bool = False,
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> tuple[dict[str, builtins.list[RecallResult]], dict[str, SourceRevision]]:
        """Recall all context levels and read source-revision verdicts in one snapshot."""
        return await self._run(
            _compile_context_sqlite,
            scope,
            query,
            include_ancestors=include_ancestors,
            max_depth=max_depth,
        )

    async def revalidate(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        reason: str = "",
        actor: str = "",
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> SourceRevision:
        return await self._run(
            _revalidate_sqlite,
            scope,
            memory_id,
            reason=reason,
            actor=actor,
            max_depth=max_depth,
            hmac_key=self._hmac_key,
        )

    async def supersede(
        self,
        scope: MemoryScope,
        memory_id: str,
        content: str,
        *,
        effective_at: str,
        reason: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        confidence: float = 1.0,
        idempotency_key: Optional[str] = None,
    ) -> MemoryRecord:
        return await self._run(
            _supersede,
            scope,
            memory_id,
            content,
            effective_at=effective_at,
            reason=reason,
            metadata=metadata,
            confidence=confidence,
            idempotency_key=idempotency_key,
            hmac_key=self._hmac_key,
        )

    async def supersede_with(
        self,
        scope: MemoryScope,
        memory_id: str,
        replacement_id: str,
        *,
        effective_at: Optional[str] = None,
        reason: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> MemoryRecord:
        """Supersede *memory_id* with the text of another active memory.

        One transaction replaces the old memory and forgets *replacement_id*, so
        that one active copy is left. It starts to hold at *effective_at*, else when
        *replacement_id* does, else now.
        """
        return await self._run(
            _supersede,
            scope,
            memory_id,
            "",
            effective_at=effective_at,
            reason=reason,
            metadata=None,
            confidence=1.0,
            idempotency_key=idempotency_key,
            hmac_key=self._hmac_key,
            merge_id=replacement_id,
        )

    async def rebuild(self, scope: MemoryScope) -> int:
        return await self._run(_rebuild, scope)

    async def scope_watermark(self, scope: MemoryScope) -> tuple[int, int, str]:
        """Return a content-free change marker for *scope*.

        The marker combines the newest ``memory_events`` rowid, the active
        memory count, and the head hash of the audit journal. It changes with
        every journaled write in the scope, block writes included. It does not
        change when rows are edited outside this API or when ``rebuild()``
        repairs such an edit, because neither is journaled. It is not
        monotonic: ``physically_erase()`` rewrites the database file and rowids
        are not preserved.
        """
        return await self._run(_with_conn, lambda conn: _scope_watermark(conn, scope))

    async def erase(
        self,
        scope: MemoryScope,
        memory_ids: Sequence[str],
        *,
        cascade: bool = False,
        erase_blocks: bool = False,
    ) -> ErasureReceipt:
        def _erase_and_invalidate(
            path: Path,
            scope_key: str,
            ids: Sequence[str],
            *,
            cascade: bool,
            erase_blocks: bool,
        ) -> ErasureReceipt:
            _close_cached_connections(path)
            try:
                return physically_erase(
                    path,
                    scope_key,
                    ids,
                    cascade=cascade,
                    erase_blocks=erase_blocks,
                    hmac_key=self._hmac_key,
                )
            finally:
                # Always invalidate WAL/permission caches after atomic file swap
                # because physically_erase sets DELETE mode before os.replace().
                _invalidate_connection_caches(path)

        return await self._run(
            _erase_and_invalidate,
            scope.scope_key,
            memory_ids,
            cascade=cascade,
            erase_blocks=erase_blocks,
        )

    async def recall(
        self,
        scope: MemoryScope,
        query: str,
        *,
        kinds: Sequence[MemoryKind] = (),
        limit: int = 10,
        as_of: Optional[str] = None,
        use_hdv_rerank: bool = False,
        embedder: Optional[Callable[[str], Any]] = None,
        include_ancestors: bool = False,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> builtins.list[RecallResult]:
        if embedder is not None:
            raise ValidationError("embedder is not supported by SQLiteMemoryStore")
        return await self._run(
            _recall,
            scope,
            query,
            kinds=kinds,
            limit=limit,
            as_of=as_of,
            use_hdv_rerank=use_hdv_rerank,
            include_ancestors=include_ancestors,
            valid_at=valid_at,
            known_at=known_at,
        )

    async def explain(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> MemoryReceipt:
        return await self._run(
            _explain_with_source_revision,
            scope,
            memory_id,
            valid_at=valid_at,
            known_at=known_at,
        )

    async def upsert_block(
        self,
        scope: MemoryScope,
        label: str,
        value: str,
        *,
        description: str = "",
        char_limit: int = 4000,
        read_only: bool = False,
        owner_agent_id: str | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        return await self._run(
            _with_conn,
            lambda conn: _upsert_block(
                conn,
                scope,
                label,
                value,
                description=description,
                char_limit=char_limit,
                read_only=read_only,
                owner_agent_id=owner_agent_id,
                caller_agent_id=caller_agent_id,
                hmac_key=self._hmac_key,
            ),
        )

    async def get_block(
        self,
        scope: MemoryScope,
        label: str,
    ) -> MemoryBlock | None:
        return await self._run(
            _with_conn,
            lambda conn: _get_block(conn, scope, label),
        )

    async def list_blocks(
        self,
        scope: MemoryScope,
    ) -> builtins.list[MemoryBlock]:
        return await self._run(
            _with_conn,
            lambda conn: _list_blocks(conn, scope),
        )

    async def append_block(
        self,
        scope: MemoryScope,
        label: str,
        text: str,
        *,
        separator: str = "\n",
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        return await self._run(
            _with_conn,
            lambda conn: _append_block(
                conn,
                scope,
                label,
                text,
                separator=separator,
                expected_version=expected_version,
                caller_agent_id=caller_agent_id,
                hmac_key=self._hmac_key,
            ),
        )

    async def replace_block(
        self,
        scope: MemoryScope,
        label: str,
        old_text: str,
        new_text: str,
        *,
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        return await self._run(
            _with_conn,
            lambda conn: _replace_block(
                conn,
                scope,
                label,
                old_text,
                new_text,
                expected_version=expected_version,
                caller_agent_id=caller_agent_id,
                hmac_key=self._hmac_key,
            ),
        )

    async def delete_block(
        self,
        scope: MemoryScope,
        label: str,
        *,
        caller_agent_id: str | None = None,
    ) -> bool:
        return await self._run(
            _with_conn,
            lambda conn: _delete_block(
                conn,
                scope,
                label,
                caller_agent_id=caller_agent_id,
                hmac_key=self._hmac_key,
            ),
        )

    async def verify_chain(
        self,
        scope: MemoryScope,
        *,
        hmac_key: bytes | str | None = None,
        expected_head_hash: str | None = None,
        expected_head_seq: int | None = None,
        verify_triggers: bool = True,
    ) -> ChainVerificationResult:
        effective_key = self._hmac_key if hmac_key is None else hmac_key
        return await self._run(
            _with_conn,
            lambda conn: _verify_chain(
                conn,
                scope.scope_key,
                hmac_key=effective_key,
                expected_head_hash=expected_head_hash,
                expected_head_seq=expected_head_seq,
                verify_triggers=verify_triggers,
            ),
        )

    async def verify_commitments(
        self, scope: MemoryScope
    ) -> CommitmentVerificationResult:
        return await self._run(
            _with_conn,
            lambda conn: _verify_commitments(conn, scope.scope_key),
        )

    async def manifest(
        self,
        scope: MemoryScope,
        *,
        hmac_key: bytes | str | None = None,
    ) -> StoreManifest:
        effective_key = self._hmac_key if hmac_key is None else hmac_key
        return await self._run(
            _with_conn,
            lambda conn: _build_manifest(conn, scope, hmac_key=effective_key),
        )

    async def export_bundle(
        self,
        scope: MemoryScope,
        *,
        include_blocks: bool = True,
        include_utility: bool = True,
        allow_secrets: bool = False,
        signing_key: bytes | str | None = None,
    ) -> dict[str, Any]:
        from .portable import export_bundle as _export_bundle

        return await self._run(
            _with_conn,
            lambda conn: _export_bundle(
                conn,
                scope,
                include_blocks=include_blocks,
                include_utility=include_utility,
                allow_secrets=allow_secrets,
                signing_key=signing_key,
            ),
        )

    async def export_jsonl_records(
        self,
        scope: MemoryScope,
        *,
        allow_secrets: bool = False,
    ) -> builtins.list[dict[str, Any]]:
        from .portable import export_jsonl_records as _export_jsonl_records

        return await self._run(
            _with_conn,
            lambda conn: _export_jsonl_records(
                conn,
                scope,
                allow_secrets=allow_secrets,
            ),
        )

    async def import_bundle(
        self,
        scope: MemoryScope,
        bundle: Mapping[str, Any],
        *,
        admission_filter: AdmissionFilter | None = None,
        trust_ledger: bool = False,
        allow_rescope: bool = False,
        allow_secrets: bool = False,
        signing_key: bytes | str | None = None,
        overwrite_blocks: bool = False,
    ) -> ImportReport:
        from .portable import import_bundle as _import_bundle

        return await self._run(
            _with_conn,
            lambda conn: _import_bundle(
                conn,
                scope,
                bundle,
                admission_filter=admission_filter,
                trust_ledger=trust_ledger,
                allow_rescope=allow_rescope,
                allow_secrets=allow_secrets,
                signing_key=signing_key,
                journal_hmac_key=self._hmac_key,
                overwrite_blocks=overwrite_blocks,
            ),
        )

    async def record_outcome(
        self,
        scope: MemoryScope,
        memory_id: str,
        task_id: str,
        delta: float,
        *,
        source: OutcomeSource = OutcomeSource.COUNTERFACTUAL,
        situation_key: str = "",
        model_id: str = "",
        agent_id: str = "",
        verdict: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        policy: PrunePolicy | None = None,
    ) -> bool:
        return await self._run(
            _with_conn,
            lambda conn: UtilityLedger(conn, ensure_schema=False).record_outcome(
                scope,
                memory_id,
                task_id,
                delta,
                source=source,
                situation_key=situation_key,
                model_id=model_id,
                agent_id=agent_id,
                verdict=verdict,
                idempotency_key=idempotency_key,
                policy=policy,
            ),
        )

    async def utility_stats(
        self,
        scope: MemoryScope,
        memory_id: str,
    ) -> UtilityStats:
        return await self._run(
            _with_conn,
            lambda conn: UtilityLedger(conn, ensure_schema=False).stats(
                scope, memory_id
            ),
        )

    async def hidden_for(
        self,
        scope: MemoryScope,
        model_id: str,
        memory_ids: Sequence[str] | None = None,
        *,
        policy: PrunePolicy | None = None,
    ) -> set[str]:
        def _op(conn: sqlite3.Connection) -> set[str]:
            if memory_ids is None:
                normalized_model = model_id.strip() if isinstance(model_id, str) else ""
                rows = conn.execute(
                    """
                    SELECT DISTINCT memory_id FROM memory_utility_context
                    WHERE scope_key = ? AND model_id = ?
                    UNION
                    SELECT DISTINCT memory_id FROM memory_outcome_observations
                    WHERE scope_key = ? AND model_id = ?
                    """,
                    (
                        scope.scope_key,
                        normalized_model,
                        scope.scope_key,
                        normalized_model,
                    ),
                ).fetchall()
                target_ids: Sequence[str] = [str(row[0]) for row in rows]
            else:
                target_ids = memory_ids
            return UtilityLedger(conn, ensure_schema=False).hidden_for(
                scope,
                model_id,
                target_ids,
                policy=policy,
            )

        return await self._run(_with_conn, _op)

    async def unretire(
        self,
        scope: MemoryScope,
        memory_id: str,
        model_id: str | None = None,
    ) -> None:
        normalized_model = "" if model_id is None else model_id

        def _op(conn: sqlite3.Connection) -> None:
            UtilityLedger(conn, ensure_schema=False).unretire(
                scope,
                memory_id,
                model_id=normalized_model,
            )

        await self._run(_with_conn, _op)

    async def add_relation(
        self,
        scope: MemoryScope,
        source_id: str,
        target_id: str,
        relation_type: str,
        *,
        valid_from: datetime | str | None = None,
        valid_to: datetime | str | None = None,
        confidence: float = 1.0,
    ) -> MemoryRelation:
        return await self._run(
            lambda p: add_relation_sync(
                _connect,
                p,
                scope,
                source_id,
                target_id,
                relation_type,
                valid_from=valid_from,
                valid_to=valid_to,
                confidence=confidence,
                hmac_key=self._hmac_key,
            )
        )

    async def invalidate_relation(
        self,
        scope: MemoryScope,
        relation_id: str,
        *,
        effective_at: datetime | str,
        reason: str | None = None,
    ) -> MemoryRelation:
        return await self._run(
            lambda p: invalidate_relation_sync(
                _connect,
                p,
                scope,
                relation_id,
                effective_at=effective_at,
                reason=reason,
                hmac_key=self._hmac_key,
            )
        )

    async def supersede_relation(
        self,
        scope: MemoryScope,
        relation_id: str,
        *,
        new_target_id: str,
        effective_at: datetime | str,
        relation_type: str | None = None,
        confidence: float = 1.0,
    ) -> tuple[MemoryRelation, MemoryRelation]:
        return await self._run(
            lambda p: supersede_relation_sync(
                _connect,
                p,
                scope,
                relation_id,
                new_target_id=new_target_id,
                effective_at=effective_at,
                relation_type=relation_type,
                confidence=confidence,
                hmac_key=self._hmac_key,
            )
        )

    async def relation_timeline(
        self,
        scope: MemoryScope,
        *,
        memory_id: str | None = None,
        relation_type: str | None = None,
        valid_at: datetime | str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[MemoryRelation, ...]:
        return await self._run(
            lambda p: relation_timeline_sync(
                _connect,
                p,
                scope,
                memory_id=memory_id,
                relation_type=relation_type,
                valid_at=valid_at,
                limit=limit,
                offset=offset,
            )
        )


__all__ = [
    "SQLiteMemoryStore",
    "_canonical_json",
    "_connect",
    "_initialize_schema",
    "_row_to_lifecycle_record",
    "_thaw_json",
    "fingerprint_similarity",
]


def store_read(store: MemoryStore, name: str) -> Callable[..., Any] | None:
    """Return the store's optional read method *name*, or ``None``.

    :class:`SQLiteMemoryStore` reads its tables directly there. When ``list()`` is
    overridden, to hide records for example, those reads would go around it.
    """
    method = getattr(store, name, None)
    if not callable(method):
        return None
    native = getattr(method, "__func__", None) is getattr(SQLiteMemoryStore, name)
    list_is_native = getattr(
        store.list, "__func__", None
    ) is SQLiteMemoryStore.list and getattr(store.list, "__self__", None) is getattr(
        method, "__self__", None
    )
    return method if list_is_native or not native else None

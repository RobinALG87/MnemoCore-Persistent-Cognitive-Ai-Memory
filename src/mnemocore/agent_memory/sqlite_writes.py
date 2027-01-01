"""SQLite connection, JSON serialization, and write/read ledger operations."""

from __future__ import annotations

import builtins
import json
import os
import re
import sqlite3
import stat
import threading
import unicodedata
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional
from uuid import uuid4

if TYPE_CHECKING:
    from .provenance import Provenance

from .erasure import (
    _restrict_file_permissions,
    database_operation_lock,
    remove_stale_erasure_files,
)
from .errors import (
    MemoryConflictError,
    MemoryNotFoundError,
    StorageError,
    ValidationError,
)
from .fts_rows import delete_fts_rows, insert_fts_row
from .hashchain import append_journal_entry, generate_salt, salted_commitment
from .models import (
    MAX_IDENTIFIER_LENGTH,
    MemoryEvent,
    MemoryEventType,
    MemoryHistoryEntry,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    _coerce_enum,
    utc_now,
)
from .recall_keywords import validate_recall_keywords_metadata
from .schema import initialize_or_migrate
from .sqlite_codecs import (
    _row_to_event,
    _row_to_history,
    _row_to_record,
    _timestamp_from_input,
    _timestamp_from_storage,
    _timestamp_to_storage,
)
from .store import MemoryWrite
from .timeline import build_superseded_payload, parse_superseded_payload
from .tx import write_tx

# Process-wide caches keyed by file identity (st_dev, st_ino[, st_mode]) to avoid
# redundant `PRAGMA journal_mode=WAL` header checks and `chmod 0o600` syscalls on
# every short-lived connection. Safe across `erase()` because `physically_erase()`
# atomically replaces the DB file via `os.replace()` (changing `st_ino`) and
# `SQLiteMemoryStore.erase()` / `open()` also explicitly invalidate this cache.
_CACHE_LOCK = threading.Lock()
_MAX_PATH_CACHE_ENTRIES = 4096
_WAL_VERIFIED_FILES: dict[str, tuple[int, int]] = {}
_RESTRICTED_FILE_CACHE: dict[str, tuple[int, int, int]] = {}
_THREAD_ACTIVE_CONNS = threading.local()
_CONNECTION_HOLDERS_BY_PATH: dict[str, list[weakref.ref[Any]]] = {}


class _ConnectionHolder:
    """Mutable container owning one reusable SQLite connection for a store."""

    __slots__ = ("path", "path_key", "conn", "identity", "__weakref__")

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path_key = _canonical_path_key(path)
        self.conn: sqlite3.Connection | None = None
        self.identity: tuple[int, int] | None = None

    def get_or_open(self) -> sqlite3.Connection:
        if self.conn is not None:
            # The database file may have been atomically replaced by another
            # process (e.g. physical erasure). Reopen on the new inode instead
            # of serving stale reads from the old one.
            current = _stat_identity(self.path)
            if current is not None and current != self.identity:
                self.close()
        if self.conn is None:
            self.conn = _connect(self.path, check_same_thread=False)
            self.identity = _stat_identity(self.path)
        return self.conn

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


def _register_connection_holder(holder: _ConnectionHolder) -> None:
    if str(holder.path) == ":memory:":
        return
    with _CACHE_LOCK:
        bucket = _CONNECTION_HOLDERS_BY_PATH.setdefault(holder.path_key, [])
        bucket[:] = [ref for ref in bucket if ref() is not None]
        bucket.append(weakref.ref(holder))


def _unregister_connection_holder(holder: _ConnectionHolder) -> None:
    if str(holder.path) == ":memory:":
        return
    with _CACHE_LOCK:
        bucket = _CONNECTION_HOLDERS_BY_PATH.get(holder.path_key)
        if not bucket:
            return
        remaining = [
            ref for ref in bucket if (obj := ref()) is not None and obj is not holder
        ]
        if remaining:
            _CONNECTION_HOLDERS_BY_PATH[holder.path_key] = remaining
        else:
            _CONNECTION_HOLDERS_BY_PATH.pop(holder.path_key, None)


def _close_cached_connections(path: Path) -> None:
    """Close any open pooled connections targeting *path* (safe before os.replace)."""
    if str(path) == ":memory:":
        return
    key = _canonical_path_key(path)
    with _CACHE_LOCK:
        refs = list(_CONNECTION_HOLDERS_BY_PATH.get(key, ()))
    for ref in refs:
        holder = ref()
        if holder is not None:
            holder.close()


@contextmanager
def _bind_connection(
    path: Path, connection: sqlite3.Connection
) -> Iterator[sqlite3.Connection]:
    key = _canonical_path_key(path) if str(path) != ":memory:" else ":memory:"
    by_path: dict[str, sqlite3.Connection] | None = getattr(
        _THREAD_ACTIVE_CONNS, "by_path", None
    )
    if by_path is None:
        by_path = {}
        _THREAD_ACTIVE_CONNS.by_path = by_path
    previous = by_path.get(key)
    by_path[key] = connection
    try:
        yield connection
    finally:
        if previous is None:
            by_path.pop(key, None)
        else:
            by_path[key] = previous


@contextmanager
def _connection_scope(path: Path) -> Iterator[sqlite3.Connection]:
    """Yield a thread-bound reusable SQLite connection or open a short-lived one."""
    key = _canonical_path_key(path) if str(path) != ":memory:" else ":memory:"
    by_path: dict[str, sqlite3.Connection] | None = getattr(
        _THREAD_ACTIVE_CONNS, "by_path", None
    )
    reused = by_path.get(key) if by_path is not None else None
    if reused is not None:
        prev_row_factory = reused.row_factory
        try:
            yield reused
        except BaseException:
            if reused.in_transaction:
                try:
                    reused.rollback()
                except sqlite3.Error:
                    pass
            raise
        finally:
            try:
                reused.row_factory = prev_row_factory
            except sqlite3.Error:
                pass
        return

    connection = _connect(path)
    try:
        yield connection
    finally:
        connection.close()


def _canonical_path_key(path: Path) -> str:
    return os.path.abspath(os.fspath(path))


def _stat_identity(path: Path) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    if st.st_ino == 0:
        return None
    return (st.st_dev, st.st_ino)


def _invalidate_file_caches(path: Path) -> None:
    """Drop cached WAL and permission state for *path* (never closes connections)."""
    if str(path) == ":memory:":
        return
    keys = (
        _canonical_path_key(path),
        _canonical_path_key(Path(f"{path}-wal")),
        _canonical_path_key(Path(f"{path}-shm")),
    )
    with _CACHE_LOCK:
        _WAL_VERIFIED_FILES.pop(keys[0], None)
        for key in keys:
            _RESTRICTED_FILE_CACHE.pop(key, None)


def _invalidate_connection_caches(path: Path) -> None:
    """Drop cached WAL, permission state, and pooled connections for *path*.

    Only call this while holding ``database_operation_lock(path)`` (e.g. during
    physical erasure): closing pooled connections outside the lock would race
    with other live stores using them. Outside the lock, use
    ``_invalidate_file_caches``; ``_ConnectionHolder.get_or_open`` revalidates
    the file identity and reopens lazily if the file was replaced.
    """
    if str(path) == ":memory:":
        return
    _close_cached_connections(path)
    _invalidate_file_caches(path)


def _restrict_database_files(path: Path) -> None:
    """Apply owner-only 0o600 on POSIX, caching verified `(st_dev, st_ino, 0o600)`."""
    if str(path) == ":memory:" or os.name == "nt":
        return
    for candidate in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        try:
            st = os.stat(candidate)
        except OSError:
            continue
        mode = stat.S_IMODE(st.st_mode)
        cache_key = _canonical_path_key(candidate)
        identity = (st.st_dev, st.st_ino, mode) if st.st_ino != 0 else None
        if identity is not None and mode == 0o600:
            with _CACHE_LOCK:
                if _RESTRICTED_FILE_CACHE.get(cache_key) == identity:
                    continue
        _restrict_file_permissions(candidate)
        try:
            after = os.stat(candidate)
        except OSError:
            continue
        after_mode = stat.S_IMODE(after.st_mode)
        if after.st_ino != 0 and after_mode == 0o600:
            with _CACHE_LOCK:
                if len(_RESTRICTED_FILE_CACHE) >= _MAX_PATH_CACHE_ENTRIES:
                    _RESTRICTED_FILE_CACHE.clear()
                _RESTRICTED_FILE_CACHE[cache_key] = (
                    after.st_dev,
                    after.st_ino,
                    after_mode,
                )


def _connect(path: Path, *, check_same_thread: bool = True) -> sqlite3.Connection:
    is_memory = str(path) == ":memory:"
    path_key: str | None = None
    needs_wal = True
    if not is_memory:
        path_key = _canonical_path_key(path)
        identity = _stat_identity(path)
        if identity is not None:
            with _CACHE_LOCK:
                if _WAL_VERIFIED_FILES.get(path_key) == identity:
                    needs_wal = False

    connection = sqlite3.connect(path, timeout=10, check_same_thread=check_same_thread)
    try:
        if needs_wal:
            row = connection.execute("PRAGMA journal_mode=WAL").fetchone()
            if (
                not is_memory
                and path_key is not None
                and row is not None
                and str(row[0]).lower() == "wal"
            ):
                post_identity = _stat_identity(path)
                if post_identity is not None:
                    with _CACHE_LOCK:
                        if len(_WAL_VERIFIED_FILES) >= _MAX_PATH_CACHE_ENTRIES:
                            _WAL_VERIFIED_FILES.clear()
                        _WAL_VERIFIED_FILES[path_key] = post_identity
        if not is_memory:
            connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute("PRAGMA cache_size=-16384")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=10000")
        _restrict_database_files(path)
    except BaseException:
        connection.close()
        raise
    return connection


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        thawed: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValidationError("JSON mapping keys must be strings")
            thawed[key] = _thaw_json(item)
        return thawed
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    if isinstance(value, list):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            _thaw_json(value),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise ValidationError(
            "value must contain only JSON-compatible values"
        ) from error


def _record_observation_payload(record: MemoryRecord) -> dict[str, Any]:
    """Return the normalized event payload needed to rebuild a projection."""
    return {
        "memory_id": record.id,
        "observation": {
            "kind": record.kind.value,
            "content": record.content,
            "metadata": record.metadata,
            "status": record.status.value,
            "confidence": record.confidence,
            "observed_at": _timestamp_to_storage(record.observed_at),
            "valid_from": (
                _timestamp_to_storage(record.valid_from)
                if record.valid_from is not None
                else None
            ),
            "valid_to": (
                _timestamp_to_storage(record.valid_to)
                if record.valid_to is not None
                else None
            ),
            "created_at": _timestamp_to_storage(record.created_at),
            "updated_at": _timestamp_to_storage(record.updated_at),
        },
    }


def _record_commitment(
    connection: sqlite3.Connection,
    *,
    memory_id: str,
    scope_key: str,
    content: str,
    metadata_json: str,
    timestamp: str,
) -> tuple[str, str]:
    salt = generate_salt()
    content_hash = salted_commitment(salt, content)
    metadata_hash = salted_commitment(salt, metadata_json)
    connection.execute(
        """
        INSERT INTO memory_commitments (
            memory_id, scope_key, content_salt, content_hash,
            metadata_hash, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            memory_id,
            scope_key,
            salt,
            content_hash,
            metadata_hash,
            "committed",
            timestamp,
        ),
    )
    return content_hash, metadata_hash


def _initialize_schema(path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with database_operation_lock(path):
            remove_stale_erasure_files(path)
            with closing(_connect(path)) as connection:
                initialize_or_migrate(connection, path)
            _restrict_database_files(path)
    except (OSError, sqlite3.Error) as error:
        raise StorageError(
            f"Failed to initialize SQLite database at {path}: {error}"
        ) from error


def _next_event_time(
    connection: sqlite3.Connection,
    scope: MemoryScope,
    record: MemoryRecord,
    now: datetime,
) -> datetime:
    """Return *now*, or just after the latest change to *record* if that is later.

    Events are replayed in time order, so one that follows another must not
    carry an earlier time when the clock has been set back. An imported record
    keeps its old ``updated_at``, which is why the open interval counts too.
    """
    latest = record.updated_at
    row = connection.execute(
        """
        SELECT known_from FROM memory_lifecycle
        WHERE memory_id = ? AND +scope_key = ? AND known_to IS NULL
        """,
        (record.id, scope.scope_key),
    ).fetchone()
    if row is not None:
        latest = max(latest, _timestamp_from_storage(row[0], "known_from"))
    return now if now > latest else latest + timedelta(microseconds=1)


def _reject_caller_provenance(metadata: Optional[Mapping[str, Any]]) -> None:
    """Fail closed when a caller tries to assert provenance via metadata.

    Provenance is minted only by ``remember_derived()`` (through the internal
    ``minted_provenance`` parameter) or by a signing-key-verified bundle import.
    """
    if metadata is not None and "provenance" in metadata:
        raise ValidationError(
            "caller-supplied metadata['provenance'] is rejected; provenance is "
            "minted only via remember_derived() or a verified signed bundle import"
        )


def _validate_idempotency_key(value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValidationError("idempotency_key must be a string or None")
    normalized = value.strip()
    if not normalized:
        raise ValidationError("idempotency_key must not be blank")
    if normalized != value:
        raise ValidationError("idempotency_key must be normalized")
    if len(normalized) > MAX_IDENTIFIER_LENGTH:
        raise ValidationError(
            f"idempotency_key must be at most {MAX_IDENTIFIER_LENGTH} characters"
        )
    if any(unicodedata.category(ch) == "Cc" for ch in normalized):
        raise ValidationError("idempotency_key must not contain control characters")
    try:
        normalized.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValidationError(
            "idempotency_key must not contain lone UTF-16 surrogates"
        ) from error
    return normalized


def _check_retry(
    record: MemoryRecord,
    content: str,
    kind: MemoryKind,
    confidence: float,
    metadata: Mapping[str, Any] | None,
    *,
    minted: bool = False,
) -> None:
    """Compare caller fields, excluding provenance minted by a derived write."""
    stored = dict(record.metadata)
    if minted:
        stored.pop("provenance", None)
    if (
        record.content != content
        or record.kind != kind
        or record.confidence != confidence
        or isinstance(confidence, bool)
        or _canonical_json(stored) != _canonical_json(metadata or {})
    ):
        raise MemoryConflictError(
            "idempotency_key already used with a different payload"
        )


def _remember_on_conn(
    connection: sqlite3.Connection,
    path: Path,
    scope: MemoryScope,
    content: str,
    *,
    kind: MemoryKind,
    metadata: Optional[Mapping[str, Any]],
    idempotency_key: Optional[str],
    confidence: float,
    observed_at: Optional[str],
    valid_from: Optional[str],
    valid_to: Optional[str],
    minted_provenance: Optional[Mapping[str, Any]] = None,
    derived_options_digest: str | None = None,
    hmac_key: bytes | str | None = None,
) -> MemoryRecord:
    """Insert one REMEMBERED event and its projections on an open transaction.

    The caller owns ``BEGIN``/``COMMIT``/``ROLLBACK`` so multi-step writers can
    stay atomic. Caller-supplied ``metadata['provenance']`` is always rejected;
    server-minted provenance passed via ``minted_provenance`` is re-validated
    fail-closed with ``Provenance.from_mapping`` before persistence.
    """
    _reject_caller_provenance(metadata)
    metadata = validate_recall_keywords_metadata(metadata)
    normalized_idempotency_key = _validate_idempotency_key(idempotency_key)
    metadata_dict: dict[str, Any] = dict(metadata) if metadata is not None else {}
    if minted_provenance is not None:
        # Lazy import: the provenance module imports this module at load time.
        from .provenance import Provenance

        metadata_dict["provenance"] = Provenance.from_mapping(
            minted_provenance
        ).to_dict()

    connection.row_factory = sqlite3.Row
    if normalized_idempotency_key is not None:
        existing = connection.execute(
            """
            SELECT memory_id, event_type, payload_json
            FROM memory_events
            WHERE scope_key = ? AND idempotency_key = ?
            """,
            (scope.scope_key, normalized_idempotency_key),
        ).fetchone()
        if existing is not None:
            if existing["event_type"] != MemoryEventType.REMEMBERED.value:
                raise MemoryConflictError(
                    "idempotency_key is already used by another memory event"
                )
            existing_record = connection.execute(
                "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                (scope.scope_key, existing["memory_id"]),
            ).fetchone()
            if existing_record is None:
                raise StorageError(
                    "Idempotency event refers to a missing memory projection"
                )
            saved = _row_to_record(path, existing_record)
            _check_retry(saved, content, kind, confidence, metadata_dict)
            # A later supersession may have closed the projection's interval.
            original = json.loads(existing["payload_json"])["observation"]
            for name, value in (
                ("observed_at", observed_at),
                ("valid_from", valid_from),
                ("valid_to", valid_to),
            ):
                if name == "observed_at" and value is None:
                    continue
                requested = _timestamp_from_input(value, name)
                previous = _timestamp_from_input(original.get(name), name)
                if requested != previous:
                    raise MemoryConflictError(
                        f"idempotency_key already used with different {name}"
                    )
            return saved

    try:
        normalized_kind = MemoryKind(kind)
    except (TypeError, ValueError) as error:
        raise ValidationError("kind must be a valid MemoryKind") from error

    now = utc_now()
    memory_id = uuid4().hex
    metadata_json = _canonical_json(metadata_dict)
    record = MemoryRecord(
        id=memory_id,
        scope=scope,
        kind=normalized_kind,
        content=content,
        metadata=json.loads(metadata_json),
        confidence=confidence,
        observed_at=_timestamp_from_input(observed_at, "observed_at") or now,
        valid_from=_timestamp_from_input(valid_from, "valid_from"),
        valid_to=_timestamp_from_input(valid_to, "valid_to"),
        created_at=now,
        updated_at=now,
    )
    event = MemoryEvent(
        id=uuid4().hex,
        memory_id=memory_id,
        scope=scope,
        event_type=MemoryEventType.REMEMBERED,
        payload={
            **_record_observation_payload(record),
            **(
                {"derived_options_digest": derived_options_digest}
                if derived_options_digest is not None
                else {}
            ),
        },
        idempotency_key=normalized_idempotency_key,
        occurred_at=now,
        created_at=now,
    )
    history_id = f"{event.id}:history"
    payload_json = _canonical_json(event.payload)
    details_json = _canonical_json({})
    timestamp = _timestamp_to_storage(now)
    observed_timestamp = _timestamp_to_storage(record.observed_at)
    valid_from_timestamp = (
        _timestamp_to_storage(record.valid_from)
        if record.valid_from is not None
        else None
    )
    valid_to_timestamp = (
        _timestamp_to_storage(record.valid_to) if record.valid_to is not None else None
    )

    connection.execute(
        """
        INSERT INTO memory_events (
            id, memory_id, scope_key, tenant_id, user_id, agent_id,
            project_id, session_id, event_type, payload_json,
            idempotency_key, occurred_at, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event.id,
            memory_id,
            scope.scope_key,
            scope.tenant_id,
            scope.user_id,
            scope.agent_id,
            scope.project_id,
            scope.session_id,
            event.event_type.value,
            payload_json,
            normalized_idempotency_key,
            timestamp,
            timestamp,
        ),
    )
    connection.execute(
        """
        INSERT INTO memories (
            id, scope_key, tenant_id, user_id, agent_id, project_id,
            session_id, kind, content, metadata_json, status,
            confidence, observed_at, valid_from, valid_to, created_at,
            updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            memory_id,
            scope.scope_key,
            scope.tenant_id,
            scope.user_id,
            scope.agent_id,
            scope.project_id,
            scope.session_id,
            record.kind.value,
            record.content,
            metadata_json,
            record.status.value,
            record.confidence,
            observed_timestamp,
            valid_from_timestamp,
            valid_to_timestamp,
            timestamp,
            timestamp,
        ),
    )
    connection.execute(
        """
        INSERT INTO memory_lifecycle (
            memory_id, scope_key, status, known_from, known_to,
            valid_from, valid_to, event_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            memory_id,
            scope.scope_key,
            MemoryStatus.ACTIVE.value,
            timestamp,
            None,
            valid_from_timestamp,
            valid_to_timestamp,
            event.id,
            timestamp,
        ),
    )
    connection.execute(
        """
        INSERT INTO memory_history (
            id, memory_id, event_id, action, status, details_json,
            created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            history_id,
            memory_id,
            event.id,
            event.event_type.value,
            record.status.value,
            details_json,
            timestamp,
        ),
    )
    insert_fts_row(connection, memory_id, record.content)
    content_hash, metadata_hash = _record_commitment(
        connection,
        memory_id=memory_id,
        scope_key=scope.scope_key,
        content=record.content,
        metadata_json=metadata_json,
        timestamp=timestamp,
    )
    append_journal_entry(
        connection,
        scope_key=scope.scope_key,
        event_type=MemoryEventType.REMEMBERED.value,
        memory_id=memory_id,
        commitment=content_hash,
        payload={
            "event_id": event.id,
            "kind": record.kind.value,
            "metadata_hash": metadata_hash,
            "status": record.status.value,
        },
        created_at=timestamp,
        hmac_key=hmac_key,
    )
    return record


def _remember(
    path: Path,
    scope: MemoryScope,
    content: str,
    *,
    kind: MemoryKind,
    metadata: Optional[Mapping[str, Any]],
    idempotency_key: Optional[str],
    confidence: float,
    observed_at: Optional[str],
    valid_from: Optional[str],
    valid_to: Optional[str],
    hmac_key: bytes | str | None = None,
) -> MemoryRecord:
    try:
        with _connection_scope(path) as connection:
            with write_tx(connection, allow_nested=False):
                record = _remember_on_conn(
                    connection,
                    path,
                    scope,
                    content,
                    kind=kind,
                    metadata=metadata,
                    idempotency_key=idempotency_key,
                    confidence=confidence,
                    observed_at=observed_at,
                    valid_from=valid_from,
                    valid_to=valid_to,
                    hmac_key=hmac_key,
                )
                return record
    except sqlite3.Error as error:
        raise StorageError(f"Failed to remember memory in {path}: {error}") from error


def _remember_many(
    path: Path,
    scope: MemoryScope,
    writes: Sequence[MemoryWrite],
    *,
    active_source_ids: Sequence[str] = (),
    hmac_key: bytes | str | None = None,
) -> builtins.list[MemoryRecord]:
    """Persist remember-only writes in one SQLite transaction."""
    if not writes:
        raise ValidationError("writes must not be empty")
    if any(not isinstance(write, MemoryWrite) for write in writes):
        raise ValidationError("writes must contain only MemoryWrite")
    checked_metadata: builtins.list[Mapping[str, Any] | None] = []
    for write in writes:
        _reject_caller_provenance(write.metadata)
        checked_metadata.append(validate_recall_keywords_metadata(write.metadata))
    if isinstance(active_source_ids, (str, bytes)) or not isinstance(
        active_source_ids, Sequence
    ):
        raise ValidationError("source_memory_ids must be a sequence of strings")
    source_ids = tuple(dict.fromkeys(active_source_ids))
    for write in writes:
        if not set(write.derived_from).issubset(source_ids):
            raise ValidationError("derived_from requires active source preconditions")
    if any(
        not isinstance(memory_id, str) or not memory_id.strip()
        for memory_id in source_ids
    ):
        raise ValidationError("source_memory_ids must contain non-blank strings")
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            with write_tx(connection, allow_nested=False):
                for source_id in source_ids:
                    source = connection.execute(
                        "SELECT status FROM memories WHERE scope_key = ? AND id = ?",
                        (scope.scope_key, source_id),
                    ).fetchone()
                    if source is None:
                        raise MemoryNotFoundError(
                            f"Memory {source_id!r} was not found in this scope"
                        )
                    if source["status"] != MemoryStatus.ACTIVE.value:
                        # Same conflict semantics as remember_derived/restore: the
                        # source exists but its lifecycle state forbids the write.
                        raise MemoryConflictError(
                            f"plan source must be active, found {source['status']!r}"
                        )
                records: builtins.list[MemoryRecord] = []
                for write, write_metadata in zip(writes, checked_metadata):
                    now = utc_now()
                    memory_id = uuid4().hex
                    record = MemoryRecord(
                        id=memory_id,
                        scope=scope,
                        kind=write.kind,
                        content=write.content,
                        metadata={} if write_metadata is None else write_metadata,
                        confidence=write.confidence,
                        observed_at=(
                            _timestamp_from_input(write.observed_at, "observed_at")
                            or now
                        ),
                        valid_from=_timestamp_from_input(
                            write.valid_from, "valid_from"
                        ),
                        valid_to=_timestamp_from_input(write.valid_to, "valid_to"),
                        created_at=now,
                        updated_at=now,
                    )
                    payload = _record_observation_payload(record)
                    if write.derived_from:
                        payload["derived_from"] = tuple(
                            dict.fromkeys(write.derived_from)
                        )
                    event = MemoryEvent(
                        id=uuid4().hex,
                        memory_id=memory_id,
                        scope=scope,
                        event_type=MemoryEventType.REMEMBERED,
                        payload=payload,
                        occurred_at=now,
                        created_at=now,
                    )
                    timestamp = _timestamp_to_storage(now)
                    observed_timestamp = _timestamp_to_storage(record.observed_at)
                    valid_from_timestamp = (
                        _timestamp_to_storage(record.valid_from)
                        if record.valid_from is not None
                        else None
                    )
                    valid_to_timestamp = (
                        _timestamp_to_storage(record.valid_to)
                        if record.valid_to is not None
                        else None
                    )
                    connection.execute(
                        """INSERT INTO memory_events (
                            id, memory_id, scope_key, tenant_id, user_id, agent_id,
                            project_id, session_id, event_type, payload_json,
                            idempotency_key, occurred_at, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            event.id,
                            memory_id,
                            scope.scope_key,
                            scope.tenant_id,
                            scope.user_id,
                            scope.agent_id,
                            scope.project_id,
                            scope.session_id,
                            event.event_type.value,
                            _canonical_json(event.payload),
                            None,
                            timestamp,
                            timestamp,
                        ),
                    )
                    metadata_json = _canonical_json(record.metadata)
                    connection.execute(
                        """INSERT INTO memories (
                            id, scope_key, tenant_id, user_id, agent_id, project_id,
                            session_id, kind, content, metadata_json, status, confidence,
                            observed_at, valid_from, valid_to, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            memory_id,
                            scope.scope_key,
                            scope.tenant_id,
                            scope.user_id,
                            scope.agent_id,
                            scope.project_id,
                            scope.session_id,
                            record.kind.value,
                            record.content,
                            metadata_json,
                            record.status.value,
                            record.confidence,
                            observed_timestamp,
                            valid_from_timestamp,
                            valid_to_timestamp,
                            timestamp,
                            timestamp,
                        ),
                    )
                    connection.execute(
                        """INSERT INTO memory_lifecycle (
                            memory_id, scope_key, status, known_from, known_to,
                            valid_from, valid_to, event_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            memory_id,
                            scope.scope_key,
                            MemoryStatus.ACTIVE.value,
                            timestamp,
                            None,
                            valid_from_timestamp,
                            valid_to_timestamp,
                            event.id,
                            timestamp,
                        ),
                    )
                    connection.execute(
                        """INSERT INTO memory_history (
                            id, memory_id, event_id, action, status, details_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (
                            f"{event.id}:history",
                            memory_id,
                            event.id,
                            event.event_type.value,
                            record.status.value,
                            "{}",
                            timestamp,
                        ),
                    )
                    insert_fts_row(connection, memory_id, record.content)
                    content_hash, metadata_hash = _record_commitment(
                        connection,
                        memory_id=memory_id,
                        scope_key=scope.scope_key,
                        content=record.content,
                        metadata_json=metadata_json,
                        timestamp=timestamp,
                    )
                    append_journal_entry(
                        connection,
                        scope_key=scope.scope_key,
                        event_type=MemoryEventType.REMEMBERED.value,
                        memory_id=memory_id,
                        commitment=content_hash,
                        payload={
                            "event_id": event.id,
                            "kind": record.kind.value,
                            "metadata_hash": metadata_hash,
                            "status": record.status.value,
                        },
                        created_at=timestamp,
                        hmac_key=hmac_key,
                    )
                    for parent in dict.fromkeys(write.derived_from):
                        connection.execute(
                            """INSERT INTO memory_relations (
                                id, scope_key, source_id, target_id, relation_type,
                                valid_from, valid_to, confidence, event_id, created_at
                            ) VALUES (?, ?, ?, ?, 'derived_from', ?, NULL, ?, ?, ?)""",
                            (
                                f"{memory_id}:derived_from:{parent}",
                                scope.scope_key,
                                memory_id,
                                parent,
                                valid_from_timestamp,
                                record.confidence,
                                event.id,
                                timestamp,
                            ),
                        )
                    records.append(record)
                return records
    except sqlite3.Error as error:
        raise StorageError(f"Failed to remember memories in {path}: {error}") from error


# A supersession closes exactly one active lifecycle at the same instant
# that the source row is updated. Keep the original end, including SQL NULL.
# Unary plus keeps the planner off the (scope_key, status) lifecycle index, which
# scans every active row in the scope per record; memory_id is the selective key.
_SELECT_WITH_PRIOR_INTERVAL = """
    SELECT m.*, prior.known_to AS superseded_at, prior.valid_to AS previous_valid_to
    FROM memories AS m
    LEFT JOIN memory_lifecycle AS prior
      ON m.status = 'superseded'
     AND prior.memory_id = m.id AND +prior.scope_key = m.scope_key
     AND +prior.status = 'active' AND prior.known_to = m.updated_at
"""


def _get(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    *,
    include_forgotten: bool,
) -> MemoryRecord:
    sql = _SELECT_WITH_PRIOR_INTERVAL + " WHERE m.scope_key = ? AND m.id = ?"
    parameters: list[Any] = [scope.scope_key, memory_id]
    if not include_forgotten:
        sql += " AND m.status != ?"
        parameters.append(MemoryStatus.FORGOTTEN.value)
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(sql, parameters).fetchone()
    except sqlite3.Error as error:
        raise StorageError(f"Failed to get memory from {path}: {error}") from error
    if row is None:
        raise MemoryNotFoundError(f"Memory {memory_id!r} was not found in this scope")
    return _row_to_record(path, row)


def _forget(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    *,
    reason: Optional[str],
    hmac_key: bytes | str | None = None,
) -> MemoryRecord:
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            with write_tx(connection, allow_nested=False):
                return _forget_in_tx(
                    connection,
                    path,
                    scope,
                    memory_id,
                    reason=reason,
                    hmac_key=hmac_key,
                )
    except sqlite3.Error as error:
        raise StorageError(f"Failed to forget memory in {path}: {error}") from error


def _forget_in_tx(
    connection: sqlite3.Connection,
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    *,
    reason: Optional[str],
    hmac_key: bytes | str | None,
    merged_into: Optional[str] = None,
) -> MemoryRecord:
    """Forget one memory inside the caller's write transaction.

    *merged_into* names the memory that now holds the same text. It goes into the
    event, so that physical erasure of one finds the other.
    """
    existing = connection.execute(
        "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
        (scope.scope_key, memory_id),
    ).fetchone()
    if existing is None:
        raise MemoryNotFoundError(f"Memory {memory_id!r} was not found in this scope")

    record = _row_to_record(path, existing)
    if record.status is MemoryStatus.FORGOTTEN:
        return record
    if record.status not in (MemoryStatus.ACTIVE, MemoryStatus.SUPERSEDED):
        raise MemoryConflictError(
            f"Memory {memory_id!r} cannot be forgotten because its status is "
            f"{record.status.value!r}"
        )
    prior_status = record.status

    now = _next_event_time(connection, scope, record, utc_now())
    timestamp = _timestamp_to_storage(now)
    payload = {"memory_id": memory_id, "reason": reason}
    if merged_into is not None:
        payload["merged_into"] = merged_into
    event = MemoryEvent(
        id=uuid4().hex,
        memory_id=memory_id,
        scope=scope,
        event_type=MemoryEventType.FORGOTTEN,
        payload=payload,
        occurred_at=now,
        created_at=now,
    )

    connection.execute(
        """
        INSERT INTO memory_events (
            id, memory_id, scope_key, tenant_id, user_id, agent_id,
            project_id, session_id, event_type, payload_json,
            idempotency_key, occurred_at, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event.id,
            memory_id,
            scope.scope_key,
            scope.tenant_id,
            scope.user_id,
            scope.agent_id,
            scope.project_id,
            scope.session_id,
            event.event_type.value,
            _canonical_json(event.payload),
            None,
            timestamp,
            timestamp,
        ),
    )
    updated = connection.execute(
        """
        UPDATE memories
        SET status = ?, updated_at = ?
        WHERE scope_key = ? AND id = ? AND status = ?
        """,
        (
            MemoryStatus.FORGOTTEN.value,
            timestamp,
            scope.scope_key,
            memory_id,
            prior_status.value,
        ),
    )
    if updated.rowcount != 1:
        raise sqlite3.DatabaseError("memory projection changed during forget")
    lifecycle_updated = connection.execute(
        """
        UPDATE memory_lifecycle
        SET known_to = ?
        WHERE memory_id = ? AND +scope_key = ? AND +status = ?
          AND known_to IS NULL
        """,
        (
            timestamp,
            memory_id,
            scope.scope_key,
            prior_status.value,
        ),
    )
    if lifecycle_updated.rowcount != 1:
        raise sqlite3.DatabaseError("memory lifecycle changed during forget")
    connection.execute(
        """
        INSERT INTO memory_lifecycle (
            memory_id, scope_key, status, known_from, known_to,
            valid_from, valid_to, event_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            memory_id,
            scope.scope_key,
            MemoryStatus.FORGOTTEN.value,
            timestamp,
            None,
            (
                _timestamp_to_storage(record.valid_from)
                if record.valid_from is not None
                else None
            ),
            (
                _timestamp_to_storage(record.valid_to)
                if record.valid_to is not None
                else None
            ),
            event.id,
            timestamp,
        ),
    )
    connection.execute(
        """
        INSERT INTO memory_history (
            id, memory_id, event_id, action, status, details_json,
            created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            f"{event.id}:history",
            memory_id,
            event.id,
            event.event_type.value,
            MemoryStatus.FORGOTTEN.value,
            _canonical_json({"reason": reason}),
            timestamp,
        ),
    )
    # memory_fts has no scope_key column (SCHEMA_VERSION 3 is frozen),
    # so gate the delete on this exact scope and on cross-scope id
    # uniqueness (defense-in-depth).
    delete_fts_rows(connection, memory_id, scope_key=scope.scope_key)
    commitment_row = connection.execute(
        "SELECT content_hash FROM memory_commitments WHERE scope_key = ? AND memory_id = ?",
        (scope.scope_key, memory_id),
    ).fetchone()
    append_journal_entry(
        connection,
        scope_key=scope.scope_key,
        event_type=MemoryEventType.FORGOTTEN.value,
        memory_id=memory_id,
        commitment=(
            None if commitment_row is None else str(commitment_row["content_hash"])
        ),
        payload={
            "event_id": event.id,
            "status": MemoryStatus.FORGOTTEN.value,
        },
        created_at=timestamp,
        hmac_key=hmac_key,
    )
    forgotten = connection.execute(
        "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
        (scope.scope_key, memory_id),
    ).fetchone()
    if forgotten is None:
        raise sqlite3.DatabaseError(
            "forgotten memory projection disappeared during forget"
        )
    return _row_to_record(path, forgotten)


def _validate_supersede_idempotency_key(value: Any) -> Optional[str]:
    return _validate_idempotency_key(value)


def _derive_supersede_provenance(
    source: MemoryRecord,
    merged: Optional[MemoryRecord] = None,
    merged_sources: Sequence[str] = (),
) -> "Provenance":
    """Mint replacement provenance for a superseding memory.

    A replacement is new, caller-supplied content, so it never inherits the
    source's trust or attestation: it is always ``EXTERNAL_UNTRUSTED`` (the
    same as a plain ``remember``) and ``attested=False``. It still records
    ``derived_from=(source.id,)`` and carries the source caveats so the
    lineage stays traceable. Caller-asserted provenance never reaches this
    path: ``_reject_caller_provenance`` runs first in ``_supersede``.

    The text of a *merged* memory comes with its caveats and with what it was
    derived from. Its own id stays out: it is forgotten, and a replacement that
    names a forgotten source would count as out of date from the start.
    """
    # Lazy import: the provenance module imports this module at load time.
    from .provenance import SourceTrust, derive_provenance

    provenance = derive_provenance(
        [source] if merged is None else [source, merged],
        requested_trust=SourceTrust.EXTERNAL_UNTRUSTED,
    )
    derived_from = tuple(dict.fromkeys((source.id, *merged_sources)))
    return replace(provenance, attested=False, derived_from=derived_from)


def _load_merged(
    connection: sqlite3.Connection,
    path: Path,
    scope: MemoryScope,
    source: MemoryRecord,
    memory_id: str,
) -> tuple[MemoryRecord, tuple[str, ...]]:
    """Return the active memory to merge and the memories it was derived from."""
    # Lazy import: the revision module imports this module at load time.
    from .sqlite_revision import derivation_lineage

    if memory_id == source.id:
        raise ValidationError("A memory cannot replace itself")
    row = connection.execute(
        "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
        (scope.scope_key, memory_id),
    ).fetchone()
    if row is None:
        raise MemoryNotFoundError(f"Memory {memory_id!r} was not found in this scope")
    merged = _row_to_record(path, row)
    if merged.kind is MemoryKind.EPISODE:
        raise MemoryConflictError("Episode memories cannot be used as a replacement")
    if merged.status is not MemoryStatus.ACTIVE:
        raise MemoryConflictError(f"Memory {memory_id!r} is no longer active")
    if merged.kind is not source.kind:
        # A replacement has the kind of what it replaces, in every version.
        raise MemoryConflictError(
            f"Memory {memory_id!r} is of kind {merged.kind.value} and would turn into "
            f"{source.kind.value}; forget {source.id!r} instead"
        )
    _predecessors, parents = derivation_lineage(
        connection, scope.scope_key, [memory_id]
    )[memory_id]
    return merged, parents


def _merge_boundary(
    source: MemoryRecord, merged: MemoryRecord, now: datetime
) -> datetime:
    """Return when the merged value starts to hold: its own start, or else *now*."""
    starts = source.valid_from
    if merged.valid_from is not None and (starts is None or merged.valid_from > starts):
        return merged.valid_from
    if starts is not None and timedelta(0) <= starts - now < timedelta(seconds=1):
        return starts + timedelta(microseconds=1)
    return now


def _supersede(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    content: str,
    *,
    effective_at: Optional[str],
    reason: Optional[str],
    metadata: Optional[Mapping[str, Any]],
    confidence: float,
    idempotency_key: Optional[str],
    hmac_key: bytes | str | None = None,
    merge_id: Optional[str] = None,
) -> MemoryRecord:
    """Atomically supersede one active non-episode memory in one exact scope.

    With *merge_id* the replacement takes its text, metadata, confidence and end
    from that active memory, which is forgotten in the same transaction.
    """
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            with write_tx(connection, allow_nested=False):
                # Compare the original event, even when a later correction has
                # changed the replacement's projected validity.
                if isinstance(idempotency_key, str):
                    existing_event_row = connection.execute(
                        """
                        SELECT * FROM memory_events
                        WHERE scope_key = ? AND idempotency_key = ?
                        """,
                        (scope.scope_key, idempotency_key),
                    ).fetchone()
                    if existing_event_row is not None:
                        existing_event = _row_to_event(path, existing_event_row)
                        if existing_event.event_type is not MemoryEventType.SUPERSEDED:
                            raise MemoryConflictError(
                                "idempotency_key is already used by another memory event"
                            )
                        replay = parse_superseded_payload(existing_event, path=path)
                        if replay.source.id != memory_id or replay.reason != (
                            (reason or "").strip() or None
                        ):
                            raise MemoryConflictError(
                                "idempotency_key already used with another source or reason"
                            )
                        if merge_id is None:
                            _check_retry(
                                replay.replacement,
                                content,
                                replay.replacement.kind,
                                confidence,
                                validate_recall_keywords_metadata(metadata),
                                minted=True,
                            )
                        else:
                            prior_merge = connection.execute(
                                "SELECT payload_json FROM memory_events WHERE scope_key=? "
                                "AND memory_id=? AND event_type='forgotten'",
                                (scope.scope_key, merge_id),
                            ).fetchone()
                            if (
                                prior_merge is None
                                or json.loads(prior_merge[0]).get("merged_into")
                                != replay.replacement.id
                            ):
                                raise MemoryConflictError(
                                    "idempotency_key already used with another replacement"
                                )
                        if (merge_id is None or effective_at is not None) and (
                            _timestamp_from_input(effective_at, "effective_at")
                            != replay.effective_at
                        ):
                            raise MemoryConflictError(
                                "idempotency_key already used with another effective_at"
                            )
                        replacement_row = connection.execute(
                            "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                            (scope.scope_key, replay.replacement.id),
                        ).fetchone()
                        if replacement_row is None:
                            raise StorageError(
                                "Idempotent supersession refers to a missing replacement projection"
                            )
                        replacement = _row_to_record(path, replacement_row)
                        return replacement

                normalized_idempotency_key = _validate_supersede_idempotency_key(
                    idempotency_key
                )
                if not isinstance(memory_id, str) or not memory_id.strip():
                    raise ValidationError("memory_id must be a nonblank string")
                if memory_id != memory_id.strip():
                    raise ValidationError("memory_id must be normalized")

                source_row = connection.execute(
                    "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                    (scope.scope_key, memory_id),
                ).fetchone()
                if source_row is None:
                    raise MemoryNotFoundError(
                        f"Memory {memory_id!r} was not found in this scope"
                    )
                source_before = _row_to_record(path, source_row)
                if source_before.kind is MemoryKind.EPISODE:
                    raise MemoryConflictError("Episode memories cannot be superseded")
                if source_before.status is not MemoryStatus.ACTIVE:
                    raise MemoryConflictError(
                        f"Memory {memory_id!r} is no longer active"
                    )

                merged: Optional[MemoryRecord] = None
                merged_sources: tuple[str, ...] = ()
                inherited_valid_to = source_before.valid_to
                if merge_id is not None:
                    merged, merged_sources = _load_merged(
                        connection, path, scope, source_before, merge_id
                    )
                    content, confidence = merged.content, merged.confidence
                    metadata = {
                        key: value
                        for key, value in _thaw_json(merged.metadata).items()
                        if key != "provenance"
                    }
                    inherited_valid_to = merged.valid_to

                now = _next_event_time(connection, scope, source_before, utc_now())
                boundary = _timestamp_from_input(effective_at, "effective_at")
                if boundary is None and merged is not None:
                    boundary = _merge_boundary(source_before, merged, now)
                if boundary is None:
                    raise ValidationError("effective_at is required")
                if (
                    source_before.valid_from is not None
                    and boundary <= source_before.valid_from
                ):
                    raise MemoryConflictError(
                        "effective_at must be after the source valid_from boundary"
                    )
                if (
                    source_before.valid_to is not None
                    and boundary >= source_before.valid_to
                ):
                    raise MemoryConflictError(
                        "effective_at must be before the source valid_to boundary"
                    )
                if (
                    merged is not None
                    and merged.valid_to is not None
                    and merged.valid_to <= max(boundary, now)
                ):
                    raise MemoryConflictError(
                        f"Memory {merged.id!r} has ended by then and cannot replace "
                        "another one"
                    )

                timestamp = _timestamp_to_storage(now)
                effective_timestamp = _timestamp_to_storage(boundary)
                event_id = uuid4().hex
                replacement_id = uuid4().hex
                relation_id = f"{event_id}:relation:supersedes"

                source = replace(
                    source_before,
                    status=MemoryStatus.SUPERSEDED,
                    valid_to=boundary,
                    updated_at=now,
                )
                # The replacement can never launder trust: its provenance is
                # derived from the superseded source, not from caller metadata.
                _reject_caller_provenance(metadata)
                # Keywords describe the old text; they are never carried over.
                # The replacement gets only the keywords the caller passes.
                metadata = validate_recall_keywords_metadata(metadata)
                replacement_metadata: dict[str, Any] = (
                    dict(metadata) if metadata is not None else {}
                )
                replacement_metadata["provenance"] = _derive_supersede_provenance(
                    source_before, merged, merged_sources
                ).to_dict()
                metadata_json = _canonical_json(replacement_metadata)
                replacement = MemoryRecord(
                    id=replacement_id,
                    scope=scope,
                    kind=source_before.kind,
                    content=content,
                    metadata=json.loads(metadata_json),
                    status=MemoryStatus.ACTIVE,
                    confidence=confidence,
                    observed_at=now,
                    valid_from=boundary,
                    valid_to=inherited_valid_to,
                    created_at=now,
                    updated_at=now,
                )
                payload = build_superseded_payload(
                    source,
                    replacement,
                    reason=reason,
                    relation_id=relation_id,
                )
                event = MemoryEvent(
                    id=event_id,
                    memory_id=source.id,
                    scope=scope,
                    event_type=MemoryEventType.SUPERSEDED,
                    payload=payload,
                    idempotency_key=normalized_idempotency_key,
                    occurred_at=now,
                    created_at=now,
                )
                payload_json = _canonical_json(event.payload)
                reason_json = _canonical_json(
                    {
                        "reason": event.payload["reason"],
                        "replacement_memory_id": replacement.id,
                        "role": "source",
                    }
                )
                replacement_details_json = _canonical_json(
                    {
                        "reason": event.payload["reason"],
                        "source_memory_id": source.id,
                        "role": "replacement",
                    }
                )
                source_valid_from = (
                    _timestamp_to_storage(source.valid_from)
                    if source.valid_from is not None
                    else None
                )
                replacement_valid_to = (
                    _timestamp_to_storage(replacement.valid_to)
                    if replacement.valid_to is not None
                    else None
                )

                connection.execute(
                    """
                    INSERT INTO memory_events (
                        id, memory_id, scope_key, tenant_id, user_id, agent_id,
                        project_id, session_id, event_type, payload_json,
                        idempotency_key, occurred_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.id,
                        source.id,
                        scope.scope_key,
                        scope.tenant_id,
                        scope.user_id,
                        scope.agent_id,
                        scope.project_id,
                        scope.session_id,
                        event.event_type.value,
                        payload_json,
                        normalized_idempotency_key,
                        timestamp,
                        timestamp,
                    ),
                )
                updated = connection.execute(
                    """
                    UPDATE memories
                    SET status = ?, valid_to = ?, updated_at = ?
                    WHERE scope_key = ? AND id = ? AND kind = ? AND status = ?
                    """,
                    (
                        MemoryStatus.SUPERSEDED.value,
                        effective_timestamp,
                        timestamp,
                        scope.scope_key,
                        source.id,
                        source_before.kind.value,
                        MemoryStatus.ACTIVE.value,
                    ),
                )
                if updated.rowcount != 1:
                    raise MemoryConflictError(
                        f"Memory {source.id!r} changed during supersession"
                    )
                connection.execute(
                    """
                    INSERT INTO memories (
                        id, scope_key, tenant_id, user_id, agent_id, project_id,
                        session_id, kind, content, metadata_json, status,
                        confidence, observed_at, valid_from, valid_to, created_at,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        replacement.id,
                        scope.scope_key,
                        scope.tenant_id,
                        scope.user_id,
                        scope.agent_id,
                        scope.project_id,
                        scope.session_id,
                        replacement.kind.value,
                        replacement.content,
                        metadata_json,
                        replacement.status.value,
                        replacement.confidence,
                        timestamp,
                        effective_timestamp,
                        replacement_valid_to,
                        timestamp,
                        timestamp,
                    ),
                )
                lifecycle_updated = connection.execute(
                    """
                    UPDATE memory_lifecycle
                    SET known_to = ?
                    WHERE memory_id = ? AND +scope_key = ? AND +status = ?
                      AND known_to IS NULL
                    """,
                    (
                        timestamp,
                        source.id,
                        scope.scope_key,
                        MemoryStatus.ACTIVE.value,
                    ),
                )
                if lifecycle_updated.rowcount != 1:
                    raise StorageError(
                        "active memory lifecycle changed during supersession"
                    )
                connection.execute(
                    """
                    INSERT INTO memory_lifecycle (
                        memory_id, scope_key, status, known_from, known_to,
                        valid_from, valid_to, event_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        source.id,
                        scope.scope_key,
                        MemoryStatus.SUPERSEDED.value,
                        timestamp,
                        None,
                        source_valid_from,
                        effective_timestamp,
                        event.id,
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_lifecycle (
                        memory_id, scope_key, status, known_from, known_to,
                        valid_from, valid_to, event_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        replacement.id,
                        scope.scope_key,
                        MemoryStatus.ACTIVE.value,
                        timestamp,
                        None,
                        effective_timestamp,
                        replacement_valid_to,
                        event.id,
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_history (
                        id, memory_id, event_id, action, status, details_json,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"{event.id}:history:source",
                        source.id,
                        event.id,
                        event.event_type.value,
                        MemoryStatus.SUPERSEDED.value,
                        reason_json,
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_history (
                        id, memory_id, event_id, action, status, details_json,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"{event.id}:history:replacement",
                        replacement.id,
                        event.id,
                        event.event_type.value,
                        MemoryStatus.ACTIVE.value,
                        replacement_details_json,
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_evidence (
                        memory_id, source_memory_id, event_id, scope_key,
                        relation, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        replacement.id,
                        source.id,
                        event.id,
                        scope.scope_key,
                        "supersedes",
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_relations (
                        id, scope_key, source_id, target_id, relation_type,
                        valid_from, valid_to, confidence, event_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        relation_id,
                        scope.scope_key,
                        replacement.id,
                        source.id,
                        "supersedes",
                        effective_timestamp,
                        None,
                        replacement.confidence,
                        event.id,
                        timestamp,
                    ),
                )
                insert_fts_row(connection, replacement.id, replacement.content)
                replacement_hash, replacement_meta_hash = _record_commitment(
                    connection,
                    memory_id=replacement.id,
                    scope_key=scope.scope_key,
                    content=replacement.content,
                    metadata_json=metadata_json,
                    timestamp=timestamp,
                )
                append_journal_entry(
                    connection,
                    scope_key=scope.scope_key,
                    event_type=MemoryEventType.SUPERSEDED.value,
                    memory_id=replacement.id,
                    commitment=replacement_hash,
                    payload={
                        "event_id": event.id,
                        "metadata_hash": replacement_meta_hash,
                        "replacement_memory_id": replacement.id,
                        "source_memory_id": source.id,
                        "status": MemoryStatus.ACTIVE.value,
                    },
                    created_at=timestamp,
                    hmac_key=hmac_key,
                )
                if merged is not None:
                    _forget_in_tx(
                        connection,
                        path,
                        scope,
                        merged.id,
                        reason=f"merged into {replacement.id}",
                        hmac_key=hmac_key,
                        merged_into=replacement.id,
                    )
                return replacement
    except sqlite3.Error as error:
        raise StorageError(f"Failed to supersede memory in {path}: {error}") from error


def _list(
    path: Path,
    scope: MemoryScope,
    *,
    kind: Optional[MemoryKind],
    status: MemoryStatus,
    limit: int,
    offset: int,
) -> list[MemoryRecord]:
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1000:
        raise ValidationError("limit must be between 1 and 1000")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValidationError("offset must be a non-negative integer")
    normalized_status = _coerce_enum(status, MemoryStatus, "status")
    normalized_kind = (
        _coerce_enum(kind, MemoryKind, "kind") if kind is not None else None
    )
    # Page over narrow rows first, so the sort never carries full contents.
    page = "SELECT id FROM memories WHERE scope_key = ? AND status = ?"
    parameters: list[Any] = [scope.scope_key, normalized_status.value]
    if normalized_kind is not None:
        page += " AND kind = ?"
        parameters.append(normalized_kind.value)
    page += " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"
    parameters.extend((limit, offset))
    select = (
        _SELECT_WITH_PRIOR_INTERVAL
        if normalized_status == MemoryStatus.SUPERSEDED
        else "SELECT m.* FROM memories AS m"
    )
    sql = f"{select} WHERE m.id IN ({page}) ORDER BY m.created_at DESC, m.id DESC"
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(sql, parameters).fetchall()
    except sqlite3.Error as error:
        raise StorageError(f"Failed to list memories from {path}: {error}") from error
    return [_row_to_record(path, row) for row in rows]


def _counts(
    path: Path, scope: MemoryScope
) -> list[tuple[MemoryStatus, MemoryKind, int]]:
    """Count the records of *scope* by status and kind."""
    try:
        with _connection_scope(path) as connection:
            rows = connection.execute(
                "SELECT status, kind, COUNT(*) FROM memories "
                "WHERE scope_key = ? GROUP BY status, kind",
                (scope.scope_key,),
            ).fetchall()
    except sqlite3.Error as error:
        raise StorageError(f"Failed to count memories in {path}: {error}") from error
    try:
        return [(MemoryStatus(row[0]), MemoryKind(row[1]), row[2]) for row in rows]
    except ValueError as error:
        raise StorageError(f"Unknown status or kind in {path}: {error}") from error


def _written_with_key(
    path: Path, scope: MemoryScope, idempotency_key: str, *, superseding: bool
) -> Optional[MemoryRecord]:
    """Return the memory that an earlier write with *idempotency_key* made."""
    key = _validate_idempotency_key(idempotency_key)
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM memory_events "
                "WHERE scope_key = ? AND idempotency_key = ?",
                (scope.scope_key, key),
            ).fetchone()
            if row is None:
                return None
            event = _row_to_event(path, row)
            memory_id = event.memory_id
            if event.event_type is MemoryEventType.SUPERSEDED and superseding:
                memory_id = parse_superseded_payload(event, path=path).replacement.id
            elif event.event_type is not MemoryEventType.REMEMBERED:
                return None
            written = connection.execute(
                "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                (scope.scope_key, memory_id),
            ).fetchone()
    except sqlite3.Error as error:
        raise StorageError(f"Failed to read memories in {path}: {error}") from error
    return None if written is None else _row_to_record(path, written)


def _replaced_after(
    path: Path, scope: MemoryScope, moment: datetime, *, limit: Optional[int] = None
) -> list[tuple[MemoryRecord, tuple[str, ...]]]:
    """Read the superseded records that hold beyond *moment*, earliest end first.

    Each comes with the ids of the records that replace it. When *limit* is
    ``None``, all matching rows are returned so future-dated corrections are
    never silently truncated.
    """
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
    ):
        raise ValidationError("limit must be a non-negative integer")
    # Stored offsets differ, so the text comparison leaves a margin of two days.
    try:
        margin = moment.astimezone(timezone.utc) - timedelta(days=2)
    except OverflowError:  # Next to the first or last year there is.
        margin = moment.replace(tzinfo=timezone.utc)
    from_day = margin.date().isoformat()
    sql = f"""{_SELECT_WITH_PRIOR_INTERVAL}
        WHERE m.scope_key = ? AND m.status = ? AND m.valid_to >= ?
        ORDER BY m.valid_to ASC, m.id ASC
    """
    parameters: list[Any] = [scope.scope_key, MemoryStatus.SUPERSEDED.value, from_day]
    if limit is not None:
        sql += " LIMIT ?"
        parameters.append(limit)
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(sql, parameters).fetchall()
            records = [_row_to_record(path, row) for row in rows]
            return [
                (
                    record,
                    tuple(
                        row["source_id"]
                        for row in connection.execute(
                            "SELECT source_id FROM memory_relations WHERE scope_key = ? "
                            "AND target_id = ? AND relation_type = 'supersedes'",
                            (scope.scope_key, record.id),
                        )
                    ),
                )
                for record in records
                if record.valid_to is not None and record.valid_to > moment
            ]
    except sqlite3.Error as error:
        raise StorageError(f"Failed to list memories in {path}: {error}") from error


def _active_changes(
    path: Path, scope: MemoryScope, known: Mapping[str, int], *, limit: int
) -> list[tuple[str, int, Optional[MemoryRecord]]]:
    """Read the newest *limit* active rows, decoding only those not in *known*.

    Returns ``(id, mark, record)`` in :func:`_list` order. A mark covers every
    column of the row, so it changes with any edit and does not depend on
    timestamps or event numbers. *record* is ``None`` when the mark is the known
    one. Marks are only comparable within one process.
    """
    # The index holds created_at but not id, so finding the oldest time that can
    # take part first keeps the sort from reading every row of the scope.
    sql = """
        SELECT m.* FROM memories AS m WHERE m.id IN (
            SELECT id FROM memories WHERE scope_key = ? AND status = ?
              AND created_at >= COALESCE((
                  SELECT created_at FROM memories WHERE scope_key = ? AND status = ?
                  ORDER BY created_at DESC LIMIT 1 OFFSET ?
              ), '')
            ORDER BY created_at DESC, id DESC LIMIT ?
        ) ORDER BY m.created_at DESC, m.id DESC
    """
    of_scope = (scope.scope_key, MemoryStatus.ACTIVE.value)
    changes: list[tuple[str, int, Optional[MemoryRecord]]] = []
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            for row in connection.execute(
                sql, (*of_scope, *of_scope, max(limit, 1) - 1, limit)
            ):
                memory_id, mark = row["id"], hash(tuple(row))
                record = (
                    None if known.get(memory_id) == mark else _row_to_record(path, row)
                )
                changes.append((memory_id, mark, record))
    except sqlite3.Error as error:
        raise StorageError(f"Failed to list memories in {path}: {error}") from error
    return changes


def _history(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
) -> list[MemoryHistoryEntry]:
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            exists = connection.execute(
                "SELECT 1 FROM memories WHERE scope_key = ? AND id = ?",
                (scope.scope_key, memory_id),
            ).fetchone()
            if exists is None:
                raise MemoryNotFoundError(
                    f"Memory {memory_id!r} was not found in this scope"
                )
            rows = connection.execute(
                """
                SELECT history.*
                FROM memory_history AS history
                JOIN memories AS memory ON memory.id = history.memory_id
                WHERE memory.scope_key = ? AND history.memory_id = ?
                ORDER BY history.created_at ASC, history.id ASC
                """,
                (scope.scope_key, memory_id),
            ).fetchall()
    except sqlite3.Error as error:
        raise StorageError(
            f"Failed to read memory history from {path}: {error}"
        ) from error
    return [_row_to_history(path, row) for row in rows]


def supersede_neighbors(
    entries: Sequence[MemoryHistoryEntry],
) -> tuple[str | None, str | None]:
    """Return ``(older_source_id, newer_replacement_id)`` from history entries."""
    older: str | None = None
    newer: str | None = None
    for entry in entries:
        if entry.action is not MemoryEventType.SUPERSEDED:
            continue
        if older is None:
            source = entry.details.get("source_memory_id")
            if isinstance(source, str) and source.strip():
                older = source.strip()
        if newer is None:
            replacement = entry.details.get("replacement_memory_id")
            if isinstance(replacement, str) and replacement.strip():
                newer = replacement.strip()
    return older, newer


def _revision_ids(path: Path, scope: MemoryScope, memory_id: str) -> list[str]:
    """Return the ids of every version of *memory_id* in this scope, newest first."""
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row

            def neighbors(node: str) -> tuple[str | None, str | None]:
                rows = connection.execute(
                    """
                    SELECT history.*
                    FROM memory_history AS history
                    JOIN memories AS memory ON memory.id = history.memory_id
                    WHERE memory.scope_key = ? AND history.memory_id = ?
                    ORDER BY history.created_at ASC, history.id ASC
                    """,
                    (scope.scope_key, node),
                ).fetchall()
                return supersede_neighbors([_row_to_history(path, row) for row in rows])

            seen = {memory_id}
            older, newer = neighbors(memory_id)
            newer_ids: list[str] = []
            while newer is not None and newer not in seen:
                seen.add(newer)
                newer_ids.append(newer)
                newer = neighbors(newer)[1]
            older_ids: list[str] = []
            while older is not None and older not in seen:
                seen.add(older)
                older_ids.append(older)
                older = neighbors(older)[0]
    except sqlite3.Error as error:
        raise StorageError(
            f"Failed to read memory history from {path}: {error}"
        ) from error
    return [*reversed(newer_ids), memory_id, *older_ids]


def _active_quarantine_histories(
    path: Path, scope: MemoryScope
) -> dict[str, list[MemoryHistoryEntry]]:
    """Quarantine entries of every active (restored) memory in *scope*."""
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT history.*
                FROM memories AS memory
                CROSS JOIN memory_history AS history
                    ON history.memory_id = memory.id
                WHERE memory.scope_key = ? AND memory.status = ?
                  AND history.action = ?
                ORDER BY history.created_at ASC, history.id ASC
                """,
                (
                    scope.scope_key,
                    MemoryStatus.ACTIVE.value,
                    MemoryEventType.QUARANTINED.value,
                ),
            ).fetchall()
    except sqlite3.Error as error:
        raise StorageError(
            f"Failed to read memory history from {path}: {error}"
        ) from error
    histories: dict[str, list[MemoryHistoryEntry]] = {}
    for row in rows:
        entry = _row_to_history(path, row)
        histories.setdefault(entry.memory_id, []).append(entry)
    return histories


_HEX_PREFIX_RE = re.compile(r"\A[0-9a-f]{8,32}\Z")


def _query_hex_prefix_matches(
    connection: sqlite3.Connection, scope_key: str, prefix: str
) -> list[str]:
    """Return up to two ids in the scope that start with *prefix*.

    Ids are compared as text, and imported ones need not be hexadecimal. So the
    range ends at the next character, not at the next hexadecimal number: "z-1"
    comes after "ffffffff", and "1234567A" between "12345679" and "1234567a".
    An id equal to *prefix* sorts first, so the limit never leaves it out.
    """
    upper = prefix[:-1] + chr(ord(prefix[-1]) + 1)
    rows = connection.execute(
        # The unary plus keeps SQLite on the primary key. With the scope index it
        # reads every row of the scope, and a search resolves many short ids.
        "SELECT id FROM memories WHERE +scope_key = ? AND id >= ? AND id < ? "
        "ORDER BY id ASC LIMIT 2",
        (scope_key, prefix, upper),
    ).fetchall()
    return [str(row[0]) for row in rows]


def _resolve_id_prefix(path: Path, scope: MemoryScope, memory_id: str) -> str:
    """Resolve a unique lowercase hex prefix (8..31 chars) inside *scope*.

    Full 32-char IDs and non-hex custom IDs return unchanged with zero extra SQL.
    Fails closed with :class:`ValueError` when more than one record in *scope*
    matches the prefix. Never inspects or falls back to any other scope.
    """
    if (
        not isinstance(memory_id, str)
        or len(memory_id) == 32
        or not _HEX_PREFIX_RE.fullmatch(memory_id)
    ):
        return memory_id
    try:
        with _connection_scope(path) as connection:
            matches = _query_hex_prefix_matches(connection, scope.scope_key, memory_id)
    except sqlite3.Error as error:
        raise StorageError(f"Failed to resolve memory id in {path}: {error}") from error
    if memory_id in matches:
        return memory_id
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous memory_id prefix {memory_id!r}; supply a longer or full id"
        )
    return memory_id


def _unique_short_ids(
    path: Path,
    scope: MemoryScope,
    memory_ids: Sequence[str],
    *,
    min_len: int = 8,
) -> dict[str, str]:
    """Return collision-free short prefixes (``>= min_len``) for 32-char hex IDs in *scope*.

    Non-UUID / non-hex IDs stay untouched. Every shortened handle is checked
    against both *memory_ids* and all rows in *scope* so it resolves uniquely.
    """
    unique = list(dict.fromkeys(memory_ids))
    hex32 = [mid for mid in unique if len(mid) == 32 and _HEX_PREFIX_RE.fullmatch(mid)]
    if not hex32:
        return {mid: mid for mid in unique}
    floor = max(8, min(min_len, 32))
    mapping: dict[str, str] = {mid: mid for mid in unique}
    try:
        with _connection_scope(path) as connection:
            for mid in hex32:
                length = floor
                while length < 32:
                    prefix = mid[:length]
                    local_hits = sum(1 for other in unique if other.startswith(prefix))
                    if local_hits == 1:
                        db_matches = _query_hex_prefix_matches(
                            connection, scope.scope_key, prefix
                        )
                        if len(db_matches) == 0 or (
                            len(db_matches) == 1 and db_matches[0] == mid
                        ):
                            mapping[mid] = prefix
                            break
                    length += 2
    except sqlite3.Error as error:
        raise StorageError(
            f"Failed to compute short memory ids in {path}: {error}"
        ) from error
    return mapping

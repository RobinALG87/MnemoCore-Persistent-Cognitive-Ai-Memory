"""Persistent reviewed-proposal queue with exact scope, revision check & audit (P1-9).

Pure stdlib, zero LLM calls, ``SCHEMA_VERSION == 3`` frozen (uses optional table
``review_proposals`` in ``_OPTIONAL_TABLES_V3``). Every proposal must be
explicitly reviewed and approved before atomic application; no silent writes.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from mnemocore._paths import sqlite_file_uri

from ._util import format_utc_micro
from .canonical import canonical_sha256
from .client import SyncAgentMemory, _authorize_proposal_apply
from .erasure import database_operation_lock, physically_erase_proposals
from .errors import (
    MemoryConflictError,
    MemoryNotFoundError,
    StorageError,
    ValidationError,
)
from .hashchain import (
    _normalize_hmac_key,
    append_journal_entry,
    generate_salt,
    salted_commitment,
)
from .metadata_validation import validate_bounded_metadata
from .models import (
    MAX_CONTENT_LENGTH,
    MAX_IDENTIFIER_LENGTH,
    MEMORY_ID_PATTERN,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    utc_now,
)
from .sqlite_codecs import _timestamp_from_input, _timestamp_from_storage
from .sqlite_writes import _close_cached_connections, _invalidate_connection_caches
from .tx import write_tx

#: Metadata key stamped on every memory written by :meth:`PersistentProposalQueue.apply`
#: so an interrupted apply can be reconciled without writing twice.
PROPOSAL_ID_METADATA_KEY = "review_proposal_id"

_SELECT_COLUMNS = """
    SELECT id, scope_key, proposal_hash, kind, content, metadata_json,
           target_memory_id, expected_target_updated_at, status,
           reviewer_id, applied_memory_id, created_at, updated_at
    FROM review_proposals
"""

_CREATE_PROPOSALS_SQL = """
CREATE TABLE IF NOT EXISTS review_proposals (
    id TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL,
    proposal_hash TEXT NOT NULL,
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    target_memory_id TEXT,
    expected_target_updated_at TEXT,
    status TEXT NOT NULL,
    reviewer_id TEXT,
    applied_memory_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_review_proposals_scope_status
    ON review_proposals(scope_key, status, created_at);
CREATE TABLE IF NOT EXISTS review_proposal_salts (
    scope_key TEXT NOT NULL,
    proposal_id TEXT NOT NULL,
    salt TEXT NOT NULL,
    PRIMARY KEY (scope_key, proposal_id)
);
"""

_VALID_PROPOSAL_STATUSES = frozenset(
    {"pending", "approved", "applying", "applied", "revoked"}
)


@dataclass(frozen=True, slots=True)
class ReviewProposal:
    """One persistent proposed memory write awaiting explicit human/host approval."""

    id: str
    scope: MemoryScope
    proposal_hash: str
    kind: MemoryKind
    content: str
    metadata: Mapping[str, Any]
    target_memory_id: str | None
    expected_target_updated_at: str | None
    status: str  # "pending" | "approved" | "applying" | "applied" | "revoked"
    reviewer_id: str | None
    applied_memory_id: str | None
    created_at: str
    updated_at: str


def _row_to_proposal(row: tuple[Any, ...], scope: MemoryScope) -> ReviewProposal:
    (
        pid,
        _scope_key,
        phash,
        kind_val,
        content,
        meta_json,
        target_id,
        exp_updated,
        status_val,
        reviewer_id,
        applied_id,
        created_at,
        updated_at,
    ) = row
    return ReviewProposal(
        id=str(pid),
        scope=scope,
        proposal_hash=str(phash),
        kind=MemoryKind(str(kind_val)),
        content=str(content),
        metadata=json.loads(str(meta_json)),
        target_memory_id=str(target_id) if target_id is not None else None,
        expected_target_updated_at=str(exp_updated)
        if exp_updated is not None
        else None,
        status=str(status_val),
        reviewer_id=str(reviewer_id) if reviewer_id is not None else None,
        applied_memory_id=str(applied_id) if applied_id is not None else None,
        created_at=str(created_at),
        updated_at=str(updated_at),
    )


class PersistentProposalQueue:
    """Exact-scope SQLite queue for reviewed proposals with audit & physical erasure."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        hmac_key: bytes | str | None = None,
    ) -> None:
        self._path = Path(db_path).expanduser().resolve()
        self._hmac_key = _normalize_hmac_key(hmac_key)

    @classmethod
    def for_memory(cls, memory: SyncAgentMemory) -> PersistentProposalQueue:
        """Open the queue on *memory*'s database with its journal HMAC key.

        Prefer this over the bare constructor: audit entries written without
        the store's ``hmac_key`` would break a keyed :func:`verify_chain`.
        """
        path, hmac_key = _memory_binding(memory)[1:]
        return cls(path, hmac_key=hmac_key)

    def _connect(self) -> sqlite3.Connection:
        # mode=rw: never create a fresh, unprotected, schema-less database file.
        try:
            conn = sqlite3.connect(
                sqlite_file_uri(self._path, writable=True), uri=True, timeout=10
            )
        except sqlite3.OperationalError as error:
            raise StorageError(
                f"proposal queue database {self._path} does not exist or is not "
                "writable; open it with AgentMemory first"
            ) from error
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 10000")
            has_journal = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'audit_journal'"
            ).fetchone()
            if has_journal is None:
                raise StorageError(
                    f"{self._path} is not an initialized MnemoCore database "
                    "(missing audit_journal); open it with AgentMemory first"
                )
            conn.executescript(_CREATE_PROPOSALS_SQL)
        except BaseException:
            conn.close()
            raise
        return conn

    def _fetch(
        self, conn: sqlite3.Connection, scope: MemoryScope, proposal_id: str
    ) -> tuple[Any, ...]:
        row = conn.execute(
            _SELECT_COLUMNS + " WHERE id = ? AND scope_key = ?",
            (proposal_id, scope.scope_key),
        ).fetchone()
        if row is None:
            raise MemoryNotFoundError(f"proposal {proposal_id!r} not found in scope")
        return tuple(row)

    def _set_status(
        self,
        scope: MemoryScope,
        proposal_id: str,
        *,
        from_status: str,
        to_status: str,
        event_type: str | None,
        applied_memory_id: str | None = None,
    ) -> ReviewProposal:
        """Compare-and-set a proposal status; raise if it is not *from_status*."""
        now_iso = format_utc_micro(utc_now())
        with database_operation_lock(self._path):
            conn = self._connect()
            try:
                with write_tx(conn, allow_nested=False):
                    cur = conn.execute(
                        """
                        UPDATE review_proposals
                        SET status = ?, updated_at = ?,
                            applied_memory_id = COALESCE(?, applied_memory_id)
                        WHERE id = ? AND scope_key = ? AND status = ?
                        """,
                        (
                            to_status,
                            now_iso,
                            applied_memory_id,
                            proposal_id,
                            scope.scope_key,
                            from_status,
                        ),
                    )
                    if cur.rowcount != 1:
                        current = self._fetch(conn, scope, proposal_id)
                        raise MemoryConflictError(
                            f"proposal {proposal_id!r} must be in {from_status!r} "
                            f"status (current status: {current[8]!r})"
                        )
                    if event_type is not None:
                        append_journal_entry(
                            conn,
                            scope_key=scope.scope_key,
                            event_type=event_type,
                            memory_id=applied_memory_id,
                            payload={
                                "proposal_id": proposal_id,
                                "applied_memory_id": applied_memory_id,
                            },
                            hmac_key=self._hmac_key,
                        )
                    return _row_to_proposal(
                        self._fetch(conn, scope, proposal_id), scope
                    )
            finally:
                conn.close()

    def submit(
        self,
        scope: MemoryScope,
        *,
        content: str,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: Mapping[str, Any] | None = None,
        target_memory_id: str | None = None,
        expected_target_updated_at: str | None = None,
    ) -> ReviewProposal:
        """Idempotently enqueue a pending proposal inside *scope*."""
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if not isinstance(content, str) or not content.strip():
            raise ValidationError("proposal content must not be blank")
        if len(content) > MAX_CONTENT_LENGTH:
            raise ValidationError("proposal content exceeds MAX_CONTENT_LENGTH")
        if not isinstance(kind, MemoryKind):
            raise ValidationError("kind must be a MemoryKind")
        clean_meta = (
            validate_bounded_metadata(dict(metadata)) if metadata is not None else {}
        )
        if PROPOSAL_ID_METADATA_KEY in clean_meta:
            raise ValidationError(
                f"metadata key {PROPOSAL_ID_METADATA_KEY!r} is reserved"
            )
        if target_memory_id is not None and (
            not isinstance(target_memory_id, str)
            or len(target_memory_id) > MAX_IDENTIFIER_LENGTH
            or MEMORY_ID_PATTERN.fullmatch(target_memory_id) is None
        ):
            raise ValidationError("target_memory_id must be a valid memory identifier")
        if expected_target_updated_at is not None:
            if target_memory_id is None:
                raise ValidationError(
                    "expected_target_updated_at requires target_memory_id"
                )
            expected_target_updated_at = format_utc_micro(
                _timestamp_from_input(
                    expected_target_updated_at, "expected_target_updated_at"
                )
            )

        phash = canonical_sha256(
            {
                "scope_key": scope.scope_key,
                "kind": kind.value,
                "content": content,
                "metadata": clean_meta,
                "target_memory_id": target_memory_id,
                "expected_target_updated_at": expected_target_updated_at,
            }
        )
        now_iso = format_utc_micro(utc_now())

        with database_operation_lock(self._path):
            conn = self._connect()
            try:
                with write_tx(conn, allow_nested=False):
                    existing = conn.execute(
                        """
                        SELECT id, scope_key, proposal_hash, kind, content, metadata_json,
                               target_memory_id, expected_target_updated_at, status,
                               reviewer_id, applied_memory_id, created_at, updated_at
                        FROM review_proposals
                        WHERE scope_key = ? AND proposal_hash = ? AND status IN ('pending', 'approved', 'applying')
                        LIMIT 1
                        """,
                        (scope.scope_key, phash),
                    ).fetchone()
                    if existing is not None:
                        return _row_to_proposal(existing, scope)

                    pid = f"prop_{uuid4().hex}"
                    meta_json = json.dumps(
                        clean_meta, sort_keys=True, separators=(",", ":")
                    )
                    conn.execute(
                        """
                        INSERT INTO review_proposals (
                            id, scope_key, proposal_hash, kind, content, metadata_json,
                            target_memory_id, expected_target_updated_at, status,
                            reviewer_id, applied_memory_id, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', NULL, NULL, ?, ?)
                        """,
                        (
                            pid,
                            scope.scope_key,
                            phash,
                            kind.value,
                            content,
                            meta_json,
                            target_memory_id,
                            expected_target_updated_at,
                            now_iso,
                            now_iso,
                        ),
                    )
                    salt = generate_salt()
                    conn.execute(
                        """
                        INSERT INTO review_proposal_salts (scope_key, proposal_id, salt)
                        VALUES (?, ?, ?)
                        """,
                        (scope.scope_key, pid, salt),
                    )
                    proposal_commitment = salted_commitment(salt, phash)
                    append_journal_entry(
                        conn,
                        scope_key=scope.scope_key,
                        event_type="proposal_submitted",
                        memory_id=target_memory_id,
                        commitment=proposal_commitment,
                        payload={
                            "proposal_id": pid,
                            "proposal_commitment": proposal_commitment,
                        },
                        hmac_key=self._hmac_key,
                    )
                    row = conn.execute(
                        """
                        SELECT id, scope_key, proposal_hash, kind, content, metadata_json,
                               target_memory_id, expected_target_updated_at, status,
                               reviewer_id, applied_memory_id, created_at, updated_at
                        FROM review_proposals WHERE id = ?
                        """,
                        (pid,),
                    ).fetchone()
                    assert row is not None
                    return _row_to_proposal(row, scope)
            finally:
                conn.close()

    def list_proposals(
        self,
        scope: MemoryScope,
        *,
        status: str | None = None,
        limit: int = 100,
    ) -> tuple[ReviewProposal, ...]:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if status is not None and (
            not isinstance(status, str) or status not in _VALID_PROPOSAL_STATUSES
        ):
            raise ValidationError(
                "status must be one of: " + ", ".join(sorted(_VALID_PROPOSAL_STATUSES))
            )
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 500
        ):
            raise ValidationError("limit must be an integer in [1, 500]")
        with database_operation_lock(self._path):
            conn = self._connect()
            try:
                if status is not None:
                    rows = conn.execute(
                        """
                        SELECT id, scope_key, proposal_hash, kind, content, metadata_json,
                               target_memory_id, expected_target_updated_at, status,
                               reviewer_id, applied_memory_id, created_at, updated_at
                        FROM review_proposals
                        WHERE scope_key = ? AND status = ?
                        ORDER BY created_at ASC, id ASC
                        LIMIT ?
                        """,
                        (scope.scope_key, status, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT id, scope_key, proposal_hash, kind, content, metadata_json,
                               target_memory_id, expected_target_updated_at, status,
                               reviewer_id, applied_memory_id, created_at, updated_at
                        FROM review_proposals
                        WHERE scope_key = ?
                        ORDER BY created_at ASC, id ASC
                        LIMIT ?
                        """,
                        (scope.scope_key, limit),
                    ).fetchall()
                return tuple(_row_to_proposal(r, scope) for r in rows)
            finally:
                conn.close()

    def approve(
        self, scope: MemoryScope, proposal_id: str, *, reviewer_id: str
    ) -> ReviewProposal:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if not isinstance(reviewer_id, str) or not reviewer_id.strip():
            raise ValidationError("reviewer_id must be a non-empty string")
        now_iso = format_utc_micro(utc_now())
        with database_operation_lock(self._path):
            conn = self._connect()
            try:
                with write_tx(conn, allow_nested=False):
                    row = conn.execute(
                        """
                        SELECT id, scope_key, proposal_hash, kind, content, metadata_json,
                               target_memory_id, expected_target_updated_at, status,
                               reviewer_id, applied_memory_id, created_at, updated_at
                        FROM review_proposals WHERE id = ? AND scope_key = ?
                        """,
                        (proposal_id, scope.scope_key),
                    ).fetchone()
                    if row is None:
                        raise MemoryNotFoundError(
                            f"proposal {proposal_id!r} not found in scope"
                        )
                    if str(row[8]) != "pending":
                        raise MemoryConflictError(
                            f"proposal {proposal_id!r} cannot be approved from status {row[8]!r}"
                        )
                    conn.execute(
                        """
                        UPDATE review_proposals
                        SET status = 'approved', reviewer_id = ?, updated_at = ?
                        WHERE id = ? AND scope_key = ?
                        """,
                        (reviewer_id.strip(), now_iso, proposal_id, scope.scope_key),
                    )
                    append_journal_entry(
                        conn,
                        scope_key=scope.scope_key,
                        event_type="proposal_approved",
                        memory_id=str(row[6]) if row[6] is not None else None,
                        payload={"proposal_id": proposal_id},
                        hmac_key=self._hmac_key,
                    )
                    updated = conn.execute(
                        """
                        SELECT id, scope_key, proposal_hash, kind, content, metadata_json,
                               target_memory_id, expected_target_updated_at, status,
                               reviewer_id, applied_memory_id, created_at, updated_at
                        FROM review_proposals WHERE id = ?
                        """,
                        (proposal_id,),
                    ).fetchone()
                    assert updated is not None
                    return _row_to_proposal(updated, scope)
            finally:
                conn.close()

    def revoke(
        self, scope: MemoryScope, proposal_id: str, *, reviewer_id: str
    ) -> ReviewProposal:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if not isinstance(reviewer_id, str) or not reviewer_id.strip():
            raise ValidationError("reviewer_id must be a non-empty string")
        now_iso = format_utc_micro(utc_now())
        with database_operation_lock(self._path):
            conn = self._connect()
            try:
                with write_tx(conn, allow_nested=False):
                    row = conn.execute(
                        """
                        SELECT id, scope_key, proposal_hash, kind, content, metadata_json,
                               target_memory_id, expected_target_updated_at, status,
                               reviewer_id, applied_memory_id, created_at, updated_at
                        FROM review_proposals WHERE id = ? AND scope_key = ?
                        """,
                        (proposal_id, scope.scope_key),
                    ).fetchone()
                    if row is None:
                        raise MemoryNotFoundError(
                            f"proposal {proposal_id!r} not found in scope"
                        )
                    if str(row[8]) in ("applied", "applying", "revoked"):
                        raise MemoryConflictError(
                            f"proposal in status {row[8]!r} cannot be revoked"
                        )
                    conn.execute(
                        """
                        UPDATE review_proposals
                        SET status = 'revoked', reviewer_id = ?, updated_at = ?
                        WHERE id = ? AND scope_key = ?
                        """,
                        (reviewer_id.strip(), now_iso, proposal_id, scope.scope_key),
                    )
                    append_journal_entry(
                        conn,
                        scope_key=scope.scope_key,
                        event_type="proposal_revoked",
                        memory_id=str(row[6]) if row[6] is not None else None,
                        payload={"proposal_id": proposal_id},
                        hmac_key=self._hmac_key,
                    )
                    updated = conn.execute(
                        """
                        SELECT id, scope_key, proposal_hash, kind, content, metadata_json,
                               target_memory_id, expected_target_updated_at, status,
                               reviewer_id, applied_memory_id, created_at, updated_at
                        FROM review_proposals WHERE id = ?
                        """,
                        (proposal_id,),
                    ).fetchone()
                    assert updated is not None
                    return _row_to_proposal(updated, scope)
            finally:
                conn.close()

    def apply(
        self,
        scope: MemoryScope,
        proposal_id: str,
        *,
        memory: SyncAgentMemory,
    ) -> tuple[ReviewProposal, MemoryRecord]:
        """Apply an explicitly approved proposal exactly once.

        The proposal is first claimed (``approved -> applying``) by a
        compare-and-set, so concurrent ``apply()`` calls and a racing
        ``revoke()`` cannot both win. *memory* must be bound to the same exact
        scope and database as the queue. The written memory carries
        ``metadata[PROPOSAL_ID_METADATA_KEY]`` so an interrupted apply can be
        reconciled with :meth:`recover_interrupted` instead of written twice.
        """
        self._check_memory_binding(scope, memory)
        proposal = self._set_status(
            scope,
            proposal_id,
            from_status="approved",
            to_status="applying",
            event_type=None,
        )
        try:
            written = self._write_memory(proposal, memory)
        except BaseException:
            # Reconcile under lock: if the memory write already committed
            # before the exception (e.g. KeyboardInterrupt), finalize it as
            # `applied` so neither a retry nor a racing `revoke()` can corrupt
            # state. Only release back to `approved` if no memory landed.
            try:
                self._reconcile_applying(scope, proposal_id)
            except Exception:
                # Best effort only: leave in `applying` for recover_interrupted()
                # and re-raise the original error below.
                pass
            raise
        final = self._set_status(
            scope,
            proposal_id,
            from_status="applying",
            to_status="applied",
            event_type="proposal_applied",
            applied_memory_id=written.id,
        )
        return final, written

    def _reconcile_applying(
        self, scope: MemoryScope, proposal_id: str
    ) -> ReviewProposal:
        """Atomically reconcile an ``applying`` proposal against persisted memories."""
        now_iso = format_utc_micro(utc_now())
        with database_operation_lock(self._path):
            conn = self._connect()
            try:
                with write_tx(conn, allow_nested=False):
                    current = self._fetch(conn, scope, proposal_id)
                    if str(current[8]) != "applying":
                        raise MemoryConflictError(
                            f"proposal {proposal_id!r} must be in 'applying' "
                            f"status (current status: {current[8]!r})"
                        )
                    written_id = _find_applied_memory_id_in_db(
                        conn, scope.scope_key, proposal_id
                    )
                    if written_id is None:
                        conn.execute(
                            """
                            UPDATE review_proposals
                            SET status = 'approved', updated_at = ?
                            WHERE id = ? AND scope_key = ? AND status = 'applying'
                            """,
                            (now_iso, proposal_id, scope.scope_key),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE review_proposals
                            SET status = 'applied', updated_at = ?,
                                applied_memory_id = COALESCE(?, applied_memory_id)
                            WHERE id = ? AND scope_key = ? AND status = 'applying'
                            """,
                            (now_iso, written_id, proposal_id, scope.scope_key),
                        )
                        append_journal_entry(
                            conn,
                            scope_key=scope.scope_key,
                            event_type="proposal_applied",
                            memory_id=written_id,
                            payload={
                                "proposal_id": proposal_id,
                                "applied_memory_id": written_id,
                            },
                            hmac_key=self._hmac_key,
                        )
                    return _row_to_proposal(
                        self._fetch(conn, scope, proposal_id), scope
                    )
            finally:
                conn.close()

    def recover_interrupted(
        self,
        scope: MemoryScope,
        proposal_id: str,
        *,
        memory: SyncAgentMemory,
    ) -> ReviewProposal:
        """Reconcile a proposal left in ``applying`` by a crashed ``apply()``.

        Call only when no other ``apply()`` of this proposal can still be
        running. Checks all memories in *scope* regardless of lifecycle status
        (including forgotten, quarantined, or superseded records) so a landed
        write is never duplicated on retry. If the memory write landed, the
        proposal becomes ``applied``; otherwise it returns to ``approved``.
        """
        self._check_memory_binding(scope, memory)
        return self._reconcile_applying(scope, proposal_id)

    def _check_memory_binding(
        self, scope: MemoryScope, memory: SyncAgentMemory
    ) -> None:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        memory_scope, memory_path, memory_key = _memory_binding(memory)
        if memory_scope != scope:
            raise ValidationError(
                "memory must be bound to the same exact scope as the proposal"
            )
        if memory_path is None or memory_path != self._path:
            raise ValidationError(
                "memory must be bound to the same database as the proposal queue"
            )
        if memory_key != self._hmac_key:
            # Unkeyed queue entries would break the store's keyed hash chain.
            raise ValidationError(
                "proposal queue hmac_key does not match the memory store's journal "
                "key; use PersistentProposalQueue.for_memory()"
            )

    def _write_memory(
        self, proposal: ReviewProposal, memory: SyncAgentMemory
    ) -> MemoryRecord:
        metadata = dict(proposal.metadata)
        metadata[PROPOSAL_ID_METADATA_KEY] = proposal.id
        idem_key = f"proposal:{proposal.id}"
        if proposal.target_memory_id is None:
            with _authorize_proposal_apply(proposal.scope.scope_key, proposal.id):
                return memory.remember(
                    proposal.content,
                    kind=proposal.kind,
                    metadata=metadata,
                    idempotency_key=idem_key,
                )
        # Check if this proposal already landed before validating target
        # revision (a committed supersede bumps the target's status/updated_at).
        with database_operation_lock(self._path):
            conn = self._connect()
            try:
                already_landed = _find_applied_memory_id_in_db(
                    conn, proposal.scope.scope_key, proposal.id
                )
            finally:
                conn.close()
        if already_landed is None:
            # Revision check on target memory before mutating store.
            live = memory.get(proposal.target_memory_id)
            if proposal.expected_target_updated_at is not None:
                expected_dt = _timestamp_from_storage(
                    proposal.expected_target_updated_at, "expected_target_updated_at"
                )
                if live.updated_at != expected_dt:
                    raise MemoryConflictError(
                        f"target memory {proposal.target_memory_id!r} revision changed "
                        "since proposal creation"
                    )
        with _authorize_proposal_apply(proposal.scope.scope_key, proposal.id):
            return memory.supersede(
                proposal.target_memory_id,
                proposal.content,
                effective_at=utc_now().isoformat(),
                metadata=metadata,
                idempotency_key=idem_key,
            )

    def erase_proposals(self, scope: MemoryScope) -> int:
        """Physically erase all proposals in *scope* (rewrite + VACUUM) with audit.

        While ``AgentMemory.erase()`` physically removes proposals linked by
        memory ID or matching exact erased memory content, callers that need to
        wipe unrelated or substring-containing proposals in *scope* must call
        this method.
        """
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        with database_operation_lock(self._path):
            _close_cached_connections(self._path)
            try:
                return physically_erase_proposals(
                    self._path, scope.scope_key, hmac_key=self._hmac_key
                )
            finally:
                _invalidate_connection_caches(self._path)


def _memory_binding(
    memory: SyncAgentMemory,
) -> tuple[MemoryScope, Path | None, bytes | None]:
    """Return ``(scope, resolved db path, journal hmac key)`` of *memory*."""
    if not isinstance(memory, SyncAgentMemory):
        raise TypeError("memory must be a SyncAgentMemory")
    client = memory._client
    store = client._store
    raw_path = getattr(store, "_path", None)
    path = Path(raw_path).expanduser().resolve() if raw_path is not None else None
    hmac_key = getattr(store, "_hmac_key", None)
    return client._scope, path, hmac_key


def _find_applied_memory_id_in_db(
    conn: sqlite3.Connection, scope_key: str, proposal_id: str
) -> str | None:
    """Locate a memory in *scope_key* written by *proposal_id* (any lifecycle status).

    Requires a matching ``memory_events`` entry carrying ``idempotency_key ==
    f"proposal:{proposal_id}"`` so a spoofed metadata key alone can never match.
    """
    idem_key = f"proposal:{proposal_id}"
    ev = conn.execute(
        """
        SELECT event_type, memory_id, payload_json
        FROM memory_events
        WHERE scope_key = ? AND idempotency_key = ?
        LIMIT 1
        """,
        (scope_key, idem_key),
    ).fetchone()
    if ev is None:
        return None
    event_type, memory_id, payload_json = str(ev[0]), ev[1], ev[2]
    if event_type == "remembered" and memory_id is not None:
        return str(memory_id)
    if event_type == "superseded" and isinstance(payload_json, str):
        try:
            payload = json.loads(payload_json)
        except ValueError:
            payload = None
        if isinstance(payload, Mapping):
            replacement = payload.get("replacement")
            if isinstance(replacement, Mapping) and isinstance(
                replacement.get("id"), str
            ):
                return str(replacement["id"])
    return None

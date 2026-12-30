"""Pure-SQLite, strictly read-only SessionStart brief generator for MnemoCore.

Produces a compact, byte-stable, OWASP-ASI06-framed summary of pinned core
blocks and active standing rules (``preference``, ``decision``, ``procedure``)
for coding-agent ``SessionStart`` hooks and operators.

By default, unrelated ``observation`` and ``fact`` writes are excluded so the
rendered prefix stays 100% byte-identical across turns (prompt-cache friendly).
Pass ``include_all=True`` (CLI ``--include-all``) to include all active records
that fit within ``max_chars``.

Opens SQLite strictly read-only (``?mode=ro``), mutates zero database bytes,
and never imports ``mnemocore.hybrid``.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from mnemocore._surface import (
    DEFAULT_MAX_LINEAGE_DEPTH,
    DEFAULT_SESSION_BRIEF_MAX_CHARS,
    SESSION_BRIEF_RULE_KINDS,
    brief_ids_to_check,
    render_session_brief_data,
    validate_max_lineage_depth,
)
from mnemocore.agent_memory.blocks import MemoryBlock
from mnemocore.agent_memory.errors import ScopeError
from mnemocore.agent_memory.models import (
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SourceRevision,
    utc_now,
)
from mnemocore.agent_memory.schema import SCHEMA_VERSION, _is_up_to_date
from mnemocore.agent_memory.sqlite_codecs import _row_to_record, _timestamp_to_storage
from mnemocore.agent_memory.sqlite_explain import _legacy_compatible_timestamp_sql
from mnemocore.agent_memory.sqlite_revision import _compute_source_revisions

_ENV_SQLITE_CODES = frozenset({3, 5, 6, 8, 14})
_SHM_IOERR_SQLITE_CODES = frozenset({4618, 4874, 5130, 5386})
_ENV_SQLITE_TERMS = (
    "locked",
    "busy",
    "readonly",
    "read-only",
    "permission",
    "unable to open",
)


def _readonly_sqlite_uri(db_path: str | Path) -> str:
    encoded = quote(Path(db_path).resolve().as_posix())
    return f"file://{'' if encoded.startswith('/') else '/'}{encoded}?mode=ro"


def _is_env_sqlite_error(error: sqlite3.Error) -> bool:
    code = getattr(error, "sqlite_errorcode", None)
    if isinstance(code, int) and (
        code in _SHM_IOERR_SQLITE_CODES or (code & 0xFF) in _ENV_SQLITE_CODES
    ):
        return True
    message = str(error).lower()
    return any(term in message for term in _ENV_SQLITE_TERMS)


def is_ready_readonly(db_path: str | Path) -> bool:
    """Return whether *db_path* is an up-to-date v3 DB without mutating bytes."""
    path = Path(db_path)
    with open(path, "rb") as handle:
        header = handle.read(64)
    if not header.startswith(b"SQLite format 3\0"):
        return False
    version = int.from_bytes(header[60:64], "big")
    wal = Path(f"{db_path}-wal")
    has_wal = wal.is_file() and wal.stat().st_size > 0
    if not has_wal and version != SCHEMA_VERSION:
        return False
    try:
        with closing(
            sqlite3.connect(_readonly_sqlite_uri(path), uri=True, timeout=2)
        ) as conn:
            return _is_up_to_date(conn, require_optional_indexes=False)
    except sqlite3.Error as error:
        if _is_env_sqlite_error(error):
            raise
        return False


def _parse_utc(raw: Any) -> datetime:
    text = str(raw)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _read_blocks_readonly(
    conn: sqlite3.Connection, scope_key: str
) -> list[MemoryBlock]:
    has_blocks = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memory_blocks'"
    ).fetchone()
    if has_blocks is None:
        return []
    rows = conn.execute(
        """
        SELECT scope_key, label, value, description, char_limit, read_only, version, updated_at
        FROM memory_blocks
        WHERE scope_key = ?
        ORDER BY label ASC
        """,
        (scope_key,),
    ).fetchall()
    return [
        MemoryBlock(
            scope_key=str(row["scope_key"]),
            label=str(row["label"]),
            value=str(row["value"]),
            description=str(row["description"] or ""),
            char_limit=int(row["char_limit"]),
            read_only=bool(row["read_only"]),
            version=int(row["version"]),
            updated_at=_parse_utc(row["updated_at"]),
        )
        for row in rows
    ]


def _read_live_records_readonly(
    conn: sqlite3.Connection,
    db_path: Path,
    scope: MemoryScope,
    moment: datetime,
    *,
    include_all: bool,
) -> tuple[list[MemoryRecord], int]:
    # supersede() writes the same boundary to the old valid_to and the new
    # valid_from. The half-open intervals select exactly one version, even
    # for chains of scheduled corrections. Storage uses UTC microseconds, with
    # legacy 20-char ``...Z`` timestamps normalized to match Python parity.
    valid_from_sql = _legacy_compatible_timestamp_sql("valid_from")
    valid_to_sql = _legacy_compatible_timestamp_sql("valid_to")
    where = f"""
        WHERE scope_key = ? AND status IN (?, ?)
          AND (valid_from IS NULL OR {valid_from_sql} <= ?)
          AND (
              (valid_to IS NOT NULL AND {valid_to_sql} > ?)
              OR (valid_to IS NULL AND status = ?)
          )
    """
    now = _timestamp_to_storage(moment)
    active = MemoryStatus.ACTIVE.value
    params: tuple[str, ...] = (
        scope.scope_key,
        active,
        MemoryStatus.SUPERSEDED.value,
        now,
        now,
        active,
    )
    total = None
    if not include_all:
        # Count without decoding unrelated facts, observations or their metadata.
        total = conn.execute(
            "SELECT COUNT(*) FROM memories " + where, params
        ).fetchone()[0]
        kinds = tuple(kind.value for kind in SESSION_BRIEF_RULE_KINDS)
        where += " AND kind IN (" + ",".join("?" for _ in kinds) + ")"
        params = (*params, *kinds)
    rows = conn.execute("SELECT * FROM memories " + where, params)
    records: list[MemoryRecord] = []
    for row in rows:
        record = _row_to_record(db_path, row, expected_scope=scope)
        if record.scope != scope:
            raise ScopeError("inconsistent memory scope")
        records.append(record)
    return records, len(records) if total is None else total


def _brief_from_snapshot(
    conn: sqlite3.Connection,
    db_path: Path,
    scope: MemoryScope,
    *,
    max_chars: int,
    include_all: bool,
    max_depth: int,
) -> dict[str, Any]:
    """Read blocks, effective records and all revision passes in one transaction."""
    conn.row_factory = sqlite3.Row
    moment = utc_now()
    blocks = _read_blocks_readonly(conn, scope.scope_key)
    records, total = _read_live_records_readonly(
        conn, db_path, scope, moment, include_all=include_all
    )
    passes = 0
    checked: set[str] = set()
    revisions: dict[str, SourceRevision] = {}
    while True:
        brief = render_session_brief_data(
            blocks,
            records,
            revisions=revisions,
            max_chars=max_chars,
            include_all=include_all,
            total_active_count=total,
            moment=moment,
        )
        passes += 1
        unchecked = brief_ids_to_check(brief, records, checked, passes)
        if not unchecked:
            return brief
        revisions.update(
            _compute_source_revisions(conn, scope.scope_key, unchecked, max_depth)
        )
        checked.update(unchecked)


def generate_session_brief_readonly(
    db_path: str | Path,
    scope: MemoryScope,
    *,
    max_chars: int = DEFAULT_SESSION_BRIEF_MAX_CHARS,
    include_all: bool = False,
    max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
) -> dict[str, Any]:
    """Build a session brief directly from SQLite in ``?mode=ro`` (0 bytes written)."""
    depth = validate_max_lineage_depth(max_depth, "max_depth")
    resolved = Path(db_path).resolve()
    with closing(
        sqlite3.connect(_readonly_sqlite_uri(resolved), uri=True, timeout=2)
    ) as conn:
        # sqlite3 does not implicitly begin a transaction for SELECT. Closing
        # this read-only connection releases the snapshot on every exit path.
        conn.execute("BEGIN")
        return _brief_from_snapshot(
            conn,
            resolved,
            scope,
            max_chars=max_chars,
            include_all=include_all,
            max_depth=depth,
        )

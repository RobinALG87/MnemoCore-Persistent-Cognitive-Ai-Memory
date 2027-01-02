"""Build a damaged full-text index again from the memories.

The index is the only part of a database that the rest of it can replace. The memories
and their audit journal are checked first and never changed; if they are damaged too,
only a backup helps.
"""

from __future__ import annotations

import glob
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mnemocore.agent_memory.erasure import database_operation_lock
from mnemocore.agent_memory.fts_rows import insert_fts_row
from mnemocore.agent_memory.models import MemoryStatus
from mnemocore.agent_memory.schema import _is_up_to_date
from mnemocore.cli.adopt import ADOPT_FOLDER, ledger_holds
from mnemocore.cli.doctor import _find_damage, _readonly_sqlite_uri, is_index_damage
from mnemocore.cli.plain_errors import is_damage

RESTORE = "Restore a backup, or import an exported bundle into a new database."
_BUSY_SECONDS = 5.0
_COPY_MARK = ".before-repair-"
_REBUILD = "INSERT INTO memory_fts(memory_fts) VALUES('rebuild')"


def _open(path: Path, mode: str) -> sqlite3.Connection:
    uri = _readonly_sqlite_uri(path).removesuffix("ro") + mode
    return sqlite3.connect(uri, uri=True, timeout=_BUSY_SECONDS, isolation_level=None)


def _rows_to_change(
    conn: sqlite3.Connection,
) -> tuple[list[tuple[int]], list[tuple[str, str]]]:
    """Return the index rows that no memory has, and the memories without a row.

    A forgotten or quarantined memory has no row, and an erased one is gone: text
    that only the index still holds must not become searchable again.
    """
    missing = {
        str(key): str(content)
        for key, content in conn.execute(
            "SELECT id, content FROM memories WHERE status NOT IN (?, ?)",
            (MemoryStatus.FORGOTTEN.value, MemoryStatus.QUARANTINED.value),
        )
    }
    extra = []
    for rowid, key, content in conn.execute(
        "SELECT rowid, memory_id, content FROM memory_fts"
    ):
        if missing.get(key) == content:
            del missing[key]
        else:
            extra.append((rowid,))
    return extra, list(missing.items())


def _index_fault(conn: sqlite3.Connection) -> str | None:
    """Return what is wrong with the index, in a transaction that may write."""
    try:
        conn.execute("INSERT INTO memory_fts(memory_fts) VALUES('integrity-check')")
    except sqlite3.DatabaseError as error:
        if not is_damage(error):
            raise
        return "it does not match its own rows"
    extra, missing = _rows_to_change(conn)
    if extra or missing:
        return f"{len(missing)} memories are missing in it and {len(extra)} rows are left over"
    return None


def _examine(conn: sqlite3.Connection, path: Path) -> str | None:
    """Return what is wrong with the index, and refuse any other damage."""
    try:
        damage = _find_damage(conn)
        if damage is not None and not is_index_damage(damage):
            raise ValueError(f"{path} is damaged outside its search index. {RESTORE}")
        if not _is_up_to_date(conn, require_optional_indexes=False):
            raise ValueError(
                f"{path} is not a database of this version. 'mnemocore stats' "
                "upgrades an older one"
            )
        if not ledger_holds(conn):
            raise ValueError(
                f"the memories in {path} do not match their audit journal, so nothing "
                f"was changed. 'mnemocore verify' says what is wrong. {RESTORE}"
            )
        return _index_fault(conn) or damage
    except sqlite3.DatabaseError as error:
        if not is_damage(error) or not str(error):
            raise
        raise ValueError(
            f"{path} cannot be read to the end: {error}. {RESTORE}"
        ) from error


def _reset_corrupt_fts_shadow_tables(conn: sqlite3.Connection) -> None:
    """Re-initialize empty FTS5 shadow tables in place when xConnect fails.

    Keeps ``sqlite_master`` and all table rootpages unchanged while writing a valid
    empty FTS5 structure record matching the active SQLite runtime so ``rebuild``
    and row reinsertion can proceed.
    """
    with closing(sqlite3.connect(":memory:")) as fresh:
        fresh.execute(
            "CREATE VIRTUAL TABLE memory_fts USING fts5("
            "memory_id UNINDEXED, content, tokenize='unicode61')"
        )
        config_rows = fresh.execute("SELECT k, v FROM memory_fts_config").fetchall()
        data_rows = fresh.execute("SELECT id, block FROM memory_fts_data").fetchall()
    conn.execute("DELETE FROM memory_fts_content")
    conn.execute("DELETE FROM memory_fts_docsize")
    conn.execute("DELETE FROM memory_fts_idx")
    conn.execute("DELETE FROM memory_fts_data")
    conn.execute("DELETE FROM memory_fts_config")
    conn.executemany("INSERT INTO memory_fts_config(k, v) VALUES(?, ?)", config_rows)
    conn.executemany("INSERT INTO memory_fts_data(id, block) VALUES(?, ?)", data_rows)


def _rebuild(conn: sqlite3.Connection, path: Path) -> int:
    """Build the index again, check all of it, and return how many rows it has."""
    try:
        try:
            conn.execute(_REBUILD)
        except sqlite3.DatabaseError as error:
            if not is_index_damage(str(error)):
                raise
            _reset_corrupt_fts_shadow_tables(conn)
            conn.execute(_REBUILD)
        extra, missing = _rows_to_change(conn)
        conn.executemany("DELETE FROM memory_fts WHERE rowid = ?", extra)
        for key, content in missing:
            insert_fts_row(conn, key, content)
        if extra:
            # A deleted row leaves its words in the index until that is built again.
            conn.execute(_REBUILD)
        left = _index_fault(conn) or _find_damage(conn)
    except sqlite3.DatabaseError as error:
        if not is_damage(error):
            raise
        left = str(error)
    if left is not None:
        raise ValueError(
            f"the search index of {path} could not be built again ({left}), and "
            f"nothing was changed. {RESTORE}"
        )
    return int(conn.execute("SELECT count(*) FROM memory_fts").fetchone()[0])


def _save_copy(path: Path) -> Path:
    """Copy the database as it is, for its owner only, and return where."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    copy = path.with_name(f"{path.stem}{_COPY_MARK}{stamp}{path.suffix}")
    os.close(os.open(copy, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    try:
        with closing(_open(path, "ro")) as source, closing(_open(copy, "rw")) as made:
            source.backup(made)
    except BaseException:
        copy.unlink(missing_ok=True)
        raise
    return copy


def copies_left(path: Path) -> list[str]:
    """Return the copies beside *path* that hold all its text.

    A repair leaves one on purpose, and an adopt that was killed leaves its own.
    """
    path = path.resolve()
    pattern = f"{glob.escape(path.stem)}{_COPY_MARK}*{glob.escape(path.suffix)}"
    return sorted(
        str(found)
        for pattern in (pattern, f"{ADOPT_FOLDER}*/memory.db")
        for found in path.parent.glob(pattern)
    )


def _rehearse(path: Path) -> tuple[str | None, int]:
    """Do the whole repair on a copy in memory."""
    with (
        closing(_open(path, "ro")) as source,
        closing(sqlite3.connect(":memory:", isolation_level=None)) as trial,
    ):
        # A backup waits without end for a locked database. A read gives up in time,
        # and its transaction lets the backup in.
        source.execute("BEGIN")
        source.execute("SELECT count(*) FROM sqlite_master").fetchone()
        source.backup(trial)
        trial.execute("BEGIN")
        fault = _examine(trial, path)
        return fault, 0 if fault is None else _rebuild(trial, path)


def repair(
    db_path: str, *, dry_run: bool = False, keep_copy: bool = False
) -> dict[str, Any]:
    """Build the full-text index of *db_path* again if it is damaged."""
    # Like the store, which puts its lock file beside the file that a link leads to.
    path = Path(db_path).resolve()
    report: dict[str, Any] = {
        "action": "nothing_to_do",
        "database": str(path),
        "fault": None,
        "indexed": 0,
        "copy": None,
    }
    if dry_run:
        report["fault"], report["indexed"] = _rehearse(path)
        if report["fault"] is not None:
            report["action"] = "would_rebuild"
        return report
    with database_operation_lock(path), closing(_open(path, "rw")) as conn:
        # The old index can hold words of text that is gone from the memories.
        conn.execute("PRAGMA secure_delete=ON")
        # Nobody else can write until the new index is checked.
        conn.execute("BEGIN IMMEDIATE")
        report["fault"] = _examine(conn, path)
        if report["fault"] is None:
            return report
        copy = _save_copy(path)
        try:
            report["indexed"] = _rebuild(conn, path)
            conn.execute("COMMIT")
        except BaseException:
            # The transaction is undone, so the copy is the database once more.
            conn.close()
            copy.unlink(missing_ok=True)
            raise
        try:
            # Move the new index into the file, over the old one that it replaces.
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            with closing(_open(path, "ro")) as again:
                damage = _find_damage(again)
        except (sqlite3.Error, UnicodeDecodeError) as error:
            damage = str(error)
    if damage is not None:
        raise ValueError(
            f"{path} did not pass the check after the repair: {damage}. {RESTORE} "
            + _about_copy(str(copy))
        )
    report["action"] = "rebuilt"
    if not keep_copy:
        try:
            copy.unlink()
            return report
        except OSError:
            pass  # Another program reads it, so the report says that it is there.
    report["copy"] = str(copy)
    return report


def _about_copy(copy: str) -> str:
    return (
        f"A copy from before the repair is at {copy}. It holds all text of the "
        "database, and 'mnemocore erase' does not reach it: delete it when you no "
        "longer need it."
    )


def format_report(report: dict[str, Any]) -> list[str]:
    """Render what was done, or would be."""
    path, count = report["database"], report["indexed"]
    if report["action"] == "nothing_to_do":
        return [f"Nothing to repair: the search index of {path} matches its memories."]
    checked = "The memories and their audit journal are intact"
    if report["action"] == "would_rebuild":
        return [
            f"The search index of {path} is damaged: {report['fault']}. {checked}.",
            f"Would build it again from {count} memories; on a copy in memory that "
            "worked. Nothing was written.",
            "For the real repair, a copy of the database is made beside it, and "
            "removed when the result is checked. --keep-copy leaves it there.",
        ]
    return [
        f"Built the search index of {path} again from {count} memories. {checked}, "
        "and were not changed.",
        (
            _about_copy(report["copy"])
            if report["copy"]
            else "The copy made before the repair is removed again."
        ),
    ]

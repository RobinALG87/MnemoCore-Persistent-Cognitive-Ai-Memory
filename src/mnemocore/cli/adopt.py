"""Take the memories of an older database file into the one that is in use.

Until 8.x each program had its own default file, often in the project folder. The old
file is only ever read, and the user runs this by hand: a file that came with a cloned
repository is not followed on its own.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

from mnemocore._paths import prepare_default_folder
from mnemocore.agent_memory import MemoryScope, MemoryStatus, SyncAgentMemory
from mnemocore.agent_memory.erasure import database_operation_lock
from mnemocore.agent_memory.errors import StorageError
from mnemocore.agent_memory.hashchain import (
    _erased_memory_ids,
    verify_chain,
    verify_commitments,
)
from mnemocore.agent_memory.portable import IMPORTED_UNTRUSTED_CAVEAT
from mnemocore.agent_memory.schema import (
    _ALLOWED_SQLITE_INTERNAL_TABLES,
    _OPTIONAL_TABLES_V3,
    _TABLES_V3,
)
from mnemocore.cli.doctor import (
    _find_damage,
    _readonly_sqlite_uri,
    is_index_damage,
)
from mnemocore.cli.setup_client import for_a_shell

_ACTIVE = MemoryStatus.ACTIVE.value
ADOPT_FOLDER = ".adopt-"
_MARKED = (
    f"Each carries the mark '{IMPORTED_UNTRUSTED_CAVEAT}', because the file may "
    "come from someone else."
)
#: Table and column of everything that is kept of a scope, the audit journal included.
_SCOPED_TABLES = ("memories", "memory_blocks", "audit_journal")
_OWN_TABLES = _TABLES_V3 | _OPTIONAL_TABLES_V3 | _ALLOWED_SQLITE_INTERNAL_TABLES


def _tables(connection: sqlite3.Connection) -> set[str]:
    rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {str(row[0]) for row in rows}


def _scope_keys(connection: sqlite3.Connection) -> set[str]:
    """Return the scopes that have left anything in the database, erased ones too."""
    there = _tables(connection)
    return {
        str(row[0])
        for table in _SCOPED_TABLES
        if table in there
        for row in connection.execute(f"SELECT DISTINCT scope_key FROM {table}")
    }


def _entries(connection: sqlite3.Connection) -> dict[str, tuple[str, str]]:
    """Return the scope and status of each memory, and of each pinned block."""
    there = _tables(connection)
    found: dict[str, tuple[str, str]] = {}
    if "memories" in there:
        for key, scope_key, status in connection.execute(
            "SELECT id, scope_key, status FROM memories"
        ):
            found[str(key)] = (str(scope_key), str(status))
    if "memory_blocks" in there:
        for scope_key, label in connection.execute(
            "SELECT scope_key, label FROM memory_blocks"
        ):
            found[f"block {scope_key} {label}"] = (str(scope_key), "block")
    return found


def _erased(connection: sqlite3.Connection, scope: MemoryScope) -> set[str]:
    """Return the memories that were erased from *scope* for good."""
    if "audit_journal" not in _tables(connection):
        return set()
    rows = connection.execute(
        "SELECT payload_json FROM audit_journal "
        "WHERE scope_key = ? AND event_type = 'erased'",
        (scope.scope_key,),
    )
    return {key for (payload,) in rows for key in _erased_memory_ids(payload)}


def ledger_holds(connection: sqlite3.Connection) -> bool:
    """Whether the memories of every scope match an unbroken audit journal."""
    return all(
        verify_chain(connection, scope_key).valid
        and verify_commitments(connection, scope_key).valid
        for scope_key in sorted(_scope_keys(connection))
    )


def _read(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(_readonly_sqlite_uri(path), uri=True, timeout=10)


def _look_at_old(old: Path) -> dict[str, tuple[str, str]]:
    """Return what *old* holds, and refuse a file that is no memory database."""
    if not old.is_file():
        raise ValueError(f"there is no database file at {old}")
    try:
        with closing(_read(old)) as connection:
            if "memories" not in _tables(connection):
                raise ValueError(f"{old} is not a MnemoCore database")
            found = _entries(connection)
    except sqlite3.DatabaseError as error:
        raise ValueError(f"{old} cannot be read as a database: {error}") from error
    if not found:
        raise ValueError(f"{old} holds no memories")
    return found


def _look_at_target(
    target: Path, scope: MemoryScope
) -> tuple[bool, dict[str, tuple[str, str]], set[str]]:
    """Return whether *target* can be replaced, what it holds, and what it erased.

    A file with other tables belongs to another program, and is refused.
    """
    if not target.exists():
        return True, {}, set()
    with closing(_read(target)) as connection:
        foreign = _tables(connection) - _OWN_TABLES
        if foreign:
            raise ValueError(
                f"{target} is not a MnemoCore database: it has a table {min(foreign)!r}"
            )
        return (
            not _scope_keys(connection),
            _entries(connection),
            _erased(connection, scope),
        )


def _checked_copy(old: Path, copy: Path, scope: MemoryScope) -> None:
    """Copy *old* as it is at one moment, upgrade the copy, and check all of it."""
    with closing(_read(old)) as source, closing(sqlite3.connect(copy)) as made:
        source.backup(made)
        damage = _find_damage(made)
    if damage is not None and is_index_damage(damage):
        command = for_a_shell(["mnemocore", "--db", str(old), "repair"])
        raise ValueError(
            f"the search index of {old} is damaged. Build it again with the next "
            f"command, and then run this one again: {command}"
        )
    if damage is not None:
        raise ValueError(f"{old} is damaged: {damage}")
    with SyncAgentMemory.open(copy, scope=scope):
        pass
    with closing(sqlite3.connect(copy)) as made:
        if not ledger_holds(made):
            raise ValueError(
                f"{old} does not match its own audit journal, so nothing was "
                "copied. 'mnemocore verify' says what is wrong in one scope"
            )
        # One file without a log beside it, which can be moved as it is.
        made.execute("PRAGMA journal_mode=DELETE")


def _put_in_place(copy: Path, target: Path) -> None:
    """Move *copy* to *target*, which must be missing or still without memories."""
    in_use = f"{target} is in use. Close the clients that use it and run this again"
    with database_operation_lock(target):
        if target.exists():
            try:
                with closing(sqlite3.connect(target, timeout=2)) as current:
                    if _scope_keys(current):
                        raise ValueError(f"{target} got memories in the meantime")
                    # This needs the file for itself, and leaves no log behind that
                    # SQLite would apply to the new file.
                    current.execute("PRAGMA journal_mode=DELETE")
            except sqlite3.OperationalError as error:
                raise ValueError(in_use) from error
        for log in (Path(f"{target}-wal"), Path(f"{target}-journal")):
            if log.exists() and log.stat().st_size:
                raise ValueError(
                    f"{log} belongs to another database; move it away first"
                )
        try:
            os.replace(copy, target)
        except PermissionError as error:
            raise ValueError(in_use) from error


def _merge(copy: Path, target: Path, scope: MemoryScope, *, allow_secrets: bool) -> int:
    """Import the active memories of *scope*, and return how many were new."""
    with SyncAgentMemory.open(copy, scope=scope) as memory:
        bundle = memory.export_bundle(
            include_blocks=False, include_utility=False, allow_secrets=allow_secrets
        )
    with SyncAgentMemory.open(target, scope=scope) as memory:
        return memory.import_bundle(bundle, allow_secrets=allow_secrets).imported


def _count(entries: Iterable[tuple[str, str]], scope: MemoryScope) -> dict[str, int]:
    """Count what *entries* are, as seen from *scope*."""
    counts = {
        "active": 0,
        "old_values": 0,
        "forgotten": 0,
        "quarantined": 0,
        "blocks": 0,
        "other_scopes": 0,
    }
    for scope_key, status in entries:
        if scope_key != scope.scope_key:
            counts["other_scopes"] += 1
        elif status == "block":
            counts["blocks"] += 1
        else:
            counts[status if status in counts else "old_values"] += 1
    return counts


def _not_active(counts: dict[str, int]) -> str:
    """Name what a scope holds beside active memories and pinned blocks."""
    hidden = [f"{counts[k]} {k}" for k in ("forgotten", "quarantined") if counts[k]]
    return ", ".join([f"{counts['old_values']} old values", *hidden])


def adopt(
    old_db: str,
    target_db: str,
    scope: MemoryScope,
    *,
    merge: bool = False,
    allow_secrets: bool = False,
) -> dict[str, Any]:
    """Copy *old_db* to *target_db*, or merge one scope of it into what is there."""
    old, target = Path(old_db).expanduser(), Path(target_db).resolve()
    entries = _look_at_old(old)
    if target.exists() and os.path.samefile(old, target):
        raise ValueError(f"{old} is the database in use; there is nothing to adopt")
    replaceable, present, erased = _look_at_target(target, scope)
    wanted = {
        key
        for key, entry in entries.items()
        if not merge or entry == (scope.scope_key, _ACTIVE)
    }
    counts = _count(entries.values(), scope)
    merging = merge and not replaceable
    if merging and not wanted:
        raise ValueError(
            f"{old} has no active memories in this scope; {counts['other_scopes']} "
            "entries are in other scopes. Name one with --workspace, --agent, --user "
            "or --tenant"
        )
    not_again = wanted & erased if merging else set()
    report: dict[str, Any] = {
        "action": "nothing_to_do",
        "source": str(old),
        "target": str(target),
        "merged": 0,
        "erased_before": len(not_again),
        "source_counts": counts,
    }
    if not replaceable and wanted <= present.keys() | not_again:
        return report
    if not replaceable and not merge:
        raise ValueError(
            f"{target} already has memories, or the record of erased ones, so {old} "
            "was not copied over it. Add --merge to import the active memories of "
            f"this scope. {_MARKED} To bring your own without the mark, use 'export' "
            "and 'import' with the same --signing-key-env instead"
        )
    prepare_default_folder(target_db)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=ADOPT_FOLDER, dir=target.parent) as folder:
        copy = Path(folder) / "memory.db"
        try:
            _checked_copy(old, copy, scope)
        except (StorageError, sqlite3.Error) as error:
            raise ValueError(f"{old} could not be copied: {error}") from error
        if replaceable:
            _put_in_place(copy, target)
            report["action"] = "copied"
        else:
            report["merged"] = _merge(copy, target, scope, allow_secrets=allow_secrets)
            report["action"] = "merged"
    return report


def format_report(report: dict[str, Any]) -> list[str]:
    """Render *report*, always with what is left in the old file."""
    source, target, counts = (
        report["source"],
        report["target"],
        report["source_counts"],
    )
    elsewhere = counts["other_scopes"]
    if report["action"] == "nothing_to_do":
        lines = [f"Nothing to do: {target} already has these memories of {source}."]
    elif report["action"] == "copied":
        lines = [
            f"Copied {source} to {target}: {counts['active']} active memories, "
            f"{_not_active(counts)} and {counts['blocks']} pinned blocks "
            "in this scope."
        ]
        if elsewhere:
            lines.append(
                f"{elsewhere} more are in other scopes; name one with --workspace, "
                "--agent, --user or --tenant to see it."
            )
    else:
        lines = [
            f"Imported {report['merged']} active memories of {source} to {target}. "
            f"{_MARKED} A signed export and import brings memories without the mark, "
            "but skips those that are here already.",
            f"Left behind in {source}: {_not_active(counts)}, "
            f"{counts['blocks']} pinned blocks, and {elsewhere} entries of other scopes.",
        ]
    if report["erased_before"]:
        lines.append(
            f"{report['erased_before']} were erased from {target} earlier and were "
            "not brought back."
        )
    lines.append(
        f"{source} is unchanged and still holds its text. Delete it yourself when you "
        "no longer need it."
    )
    return lines

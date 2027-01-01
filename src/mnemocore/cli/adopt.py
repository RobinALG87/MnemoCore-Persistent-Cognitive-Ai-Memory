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
from mnemocore.agent_memory.hashchain import verify_chain, verify_commitments
from mnemocore.cli.doctor import _find_damage, _readonly_sqlite_uri

_ACTIVE = MemoryStatus.ACTIVE.value
#: Table and column of everything that is kept of a scope, the audit journal included.
_SCOPED_TABLES = ("memories", "memory_blocks", "audit_journal")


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


def _look_at_target(target: Path) -> tuple[bool, dict[str, tuple[str, str]]]:
    """Return whether *target* can be replaced, and what it holds."""
    if not target.exists():
        return True, {}
    with closing(_read(target)) as connection:
        return not _scope_keys(connection), _entries(connection)


def _checked_copy(old: Path, copy: Path, scope: MemoryScope) -> None:
    """Copy *old* as it is at one moment, upgrade the copy, and check all of it."""
    with closing(_read(old)) as source, closing(sqlite3.connect(copy)) as made:
        source.backup(made)
        damage = _find_damage(made)
    if damage is not None:
        raise ValueError(f"{old} is damaged: {damage}")
    with SyncAgentMemory.open(copy, scope=scope):
        pass
    with closing(sqlite3.connect(copy)) as made:
        for scope_key in sorted(_scope_keys(made)):
            if not (
                verify_chain(made, scope_key).valid
                and verify_commitments(made, scope_key).valid
            ):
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
        log = Path(f"{target}-wal")
        if log.exists() and log.stat().st_size:
            raise ValueError(f"{log} belongs to another database; move it away first")
        try:
            os.replace(copy, target)
        except PermissionError as error:
            raise ValueError(in_use) from error


def _merge(
    copy: Path, target: Path, scope: MemoryScope, *, allow_secrets: bool
) -> tuple[int, int]:
    """Import the active memories of *scope*; return how many, and how many were erased."""
    with SyncAgentMemory.open(copy, scope=scope) as memory:
        bundle = memory.export_bundle(
            include_blocks=False, include_utility=False, allow_secrets=allow_secrets
        )
    with SyncAgentMemory.open(target, scope=scope) as memory:
        report = memory.import_bundle(bundle, allow_secrets=allow_secrets)
    return report.imported, report.skipped_erased


def _count(entries: Iterable[tuple[str, str]], scope: MemoryScope) -> dict[str, int]:
    """Count what *entries* are, as seen from *scope*."""
    counts = {"active": 0, "old_values": 0, "blocks": 0, "other_scopes": 0}
    for scope_key, status in entries:
        if scope_key != scope.scope_key:
            counts["other_scopes"] += 1
        elif status == "block":
            counts["blocks"] += 1
        else:
            counts["active" if status == _ACTIVE else "old_values"] += 1
    return counts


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
    replaceable, present = _look_at_target(target)
    wanted = {
        key
        for key, entry in entries.items()
        if not merge or entry == (scope.scope_key, _ACTIVE)
    }
    report: dict[str, Any] = {
        "action": "nothing_to_do",
        "source": str(old),
        "target": str(target),
        "merged": 0,
        "erased_before": 0,
        "source_counts": _count(entries.values(), scope),
    }
    if not replaceable and wanted <= present.keys():
        return report
    if not replaceable and not merge:
        raise ValueError(
            f"{target} already has memories, or the record of erased ones, so {old} "
            "was not copied over it. Add --merge to import the active memories of "
            "this scope"
        )
    prepare_default_folder(target_db)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".adopt-", dir=target.parent, ignore_cleanup_errors=True
    ) as folder:
        copy = Path(folder) / "memory.db"
        _checked_copy(old, copy, scope)
        if replaceable:
            _put_in_place(copy, target)
            report["action"] = "copied"
        else:
            merged, erased = _merge(copy, target, scope, allow_secrets=allow_secrets)
            report.update(action="merged", merged=merged, erased_before=erased)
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
            f"{counts['old_values']} old values and {counts['blocks']} pinned blocks "
            "in this scope."
        ]
        if elsewhere:
            lines.append(
                f"{elsewhere} more are in other scopes; name one with --workspace, "
                "--agent, --user or --tenant to see it."
            )
    else:
        lines = [
            f"Imported {report['merged']} active memories of {source} to {target}.",
            f"Left behind in {source}: {counts['old_values']} old values, "
            f"{counts['blocks']} pinned blocks, and {elsewhere} entries of other scopes.",
        ]
        if report["erased_before"]:
            lines.append(
                f"{report['erased_before']} were erased from {target} earlier and "
                "were not brought back."
            )
    lines.append(
        f"{source} is unchanged and still holds its text. Delete it yourself when you "
        "no longer need it."
    )
    return lines

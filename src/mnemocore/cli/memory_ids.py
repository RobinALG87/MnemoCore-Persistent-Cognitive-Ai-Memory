"""Accept a memory id as a person types or copies it."""

from __future__ import annotations

import argparse
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from mnemocore.agent_memory.errors import StorageError
from mnemocore.agent_memory.models import MemoryScope
from mnemocore.agent_memory.sqlite_writes import _bind_connection, _resolve_id_prefix
from mnemocore.cli.doctor import _readonly_sqlite_uri
from mnemocore.cli.plain_errors import is_busy

#: Every argument that names a memory. ``relation_id`` names something else.
_ID_ARGUMENTS = (
    "memory_id",
    "memory_ids",
    "previous_id",
    "replacement_id",
    "source_id",
    "target_id",
    "new_target",
    "sources",
)
_FULL_ID = re.compile(r"[0-9a-f]{32}")
_AROUND_AN_ID = " \t\r\n'\"`[](){}<>,;."
_SHOWN_CANDIDATES = 5


def tidy(typed: str) -> str:
    """Return *typed* without what stood around the id, in lower case if it is one."""
    bare = typed.strip(_AROUND_AN_ID)
    return bare.lower() if re.fullmatch(r"[0-9A-Fa-f]{8,32}", bare) else bare


def _candidates(conn: sqlite3.Connection, scope: MemoryScope, start: str) -> list[str]:
    rows = conn.execute(
        "SELECT id, kind, observed_at FROM memories "
        "WHERE scope_key = ? AND substr(id, 1, ?) = ? ORDER BY id LIMIT ?",
        (scope.scope_key, len(start), start, _SHOWN_CANDIDATES + 1),
    ).fetchall()
    shown = [f"  {key} [{kind} {str(seen)[:10]}]" for key, kind, seen in rows]
    if len(shown) > _SHOWN_CANDIDATES:
        shown[-1] = "  ..."
    return shown


def _full_id(
    conn: sqlite3.Connection, path: Path, scope: MemoryScope, typed: str
) -> str:
    """Return the id that *typed* means in this scope, or *typed* if it means none.

    An imported id can be any text, so one that fits as it was typed comes first.
    """
    for wanted in dict.fromkeys((typed, tidy(typed))):
        try:
            found = _resolve_id_prefix(path, scope, wanted)
        except ValueError as error:
            listed = "\n".join(_candidates(conn, scope, wanted))
            raise ValueError(
                f"'{wanted}' is the start of several ids. Type more of the one you "
                f"mean:\n{listed}"
            ) from error
        if conn.execute(
            "SELECT 1 FROM memories WHERE scope_key = ? AND id = ?",
            (scope.scope_key, found),
        ).fetchone():
            return found
    return typed


def resolve_ids(args: argparse.Namespace, db_path: str, scope: MemoryScope) -> None:
    """Replace each short or decorated memory id in *args* with the full one.

    The database is only read, with the resolver of the MCP server. What names no
    memory stays as it was typed, and the command itself says that it is unknown.
    ``erase`` cannot be undone, so a short id stays as it is there.
    """
    named = {
        name: value
        for name in _ID_ARGUMENTS
        if (value := getattr(args, name, None)) is not None
    }
    typed = [i for v in named.values() for i in (v if isinstance(v, list) else [v])]
    if all(_FULL_ID.fullmatch(word) for word in typed):
        return
    path = Path(db_path)
    full: dict[str, str] = {}
    try:
        with (
            closing(
                sqlite3.connect(_readonly_sqlite_uri(path), uri=True, timeout=10)
            ) as conn,
            _bind_connection(path, conn),
        ):
            for word in typed:
                short = not _FULL_ID.fullmatch(tidy(word))
                full[word] = (
                    word
                    if short and args.command == "erase"
                    else _full_id(conn, path, scope, word)
                )
    except (sqlite3.Error, StorageError, UnicodeEncodeError) as error:
        if is_busy(error):
            raise  # Once it is free, the command would call a short id unknown.
        return  # The command meets the same problem and explains it.
    for name, value in named.items():
        known = [full[i] for i in value] if isinstance(value, list) else full[value]
        setattr(args, name, known)

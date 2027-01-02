"""Say in the words of the command line what went wrong, and what helps."""

from __future__ import annotations

import argparse
import errno
import re
import sqlite3
from collections.abc import Iterator

from mnemocore.agent_memory.errors import MemoryNotFoundError, StorageError

_BUSY, _READ_ONLY, _DAMAGED, _FULL, _NOT_OPENED, _NO_DATABASE = 5, 8, 11, 13, 14, 26
#: Python 3.10 gives no error code, and one broken index says so only in words.
_CODE_IN_WORDS = (
    ("is locked", _BUSY),
    ("disk is full", _FULL),
    ("malformed", _DAMAGED),
    ("corruption found", _DAMAGED),
    ("Could not decode", _DAMAGED),
    ("invalid fts5 file format", _DAMAGED),
    ("vtable constructor failed", _DAMAGED),
    ("not a database", _NO_DATABASE),
    ("readonly database", _READ_ONLY),
    ("unable to open database", _NOT_OPENED),
)
#: What a code means for the database at ``{db}``, and what helps.
_ADVICE = {
    _BUSY: "{db} is in use by another program, so {result}. Try again in a moment, or "
    "close the clients that use it.",
    _FULL: "the disk is full, so {result}. Free some space for {db} and run the "
    "command again.",
    _DAMAGED: "{db} is damaged. 'mnemocore doctor'{same} says what is broken and what "
    "helps.",
    _NO_DATABASE: "{db} is not a database. Check the path.",
    _READ_ONLY: "{db} cannot be written. Check the rights on it and its folder.",
    _NOT_OPENED: "{db} cannot be opened. Check the path and the rights on it.",
}
#: Options of the library that have another name here.
_OTHER_NAMES = {
    "signing_key": "--signing-key-env",
    "similarity_threshold": "--similarity",
}
_SCOPE_OPTIONS = ("db", "tenant", "user", "agent", "workspace")
_SHORT_HEX = re.compile(r"[0-9a-f]{1,7}", re.IGNORECASE)
_WINDOWS_PATH_TOO_LONG = 206  # Python raises it as FileNotFoundError.


def _causes(error: BaseException | None) -> Iterator[BaseException]:
    while error is not None:
        yield error
        error = error.__cause__


def _sqlite_code(error: BaseException) -> int | None:
    """Return the primary SQLite error code behind *error*, if there is one."""
    for cause in _causes(error):
        if isinstance(cause, UnicodeDecodeError):
            # SQLite quotes a broken name in its message, which Python cannot read.
            words = cause.object.decode("utf-8", "replace")
        elif isinstance(cause, sqlite3.Error):
            words = str(cause)
            if type(cause) is sqlite3.DatabaseError and not words:
                # Python 3.10 raises an empty DatabaseError when a corrupt schema
                # error message contains non-UTF-8 bytes.
                return _DAMAGED
        else:
            continue
        for known, code in _CODE_IN_WORDS:
            if known in words:
                return code
        extended = getattr(cause, "sqlite_errorcode", None)
        if isinstance(extended, int):
            return extended & 0xFF
    return None


def is_damage(error: sqlite3.Error) -> bool:
    """Whether *error* means that the file is broken, not that it is in use or full."""
    return _sqlite_code(error) in (_DAMAGED, _NO_DATABASE)


def is_busy(error: BaseException) -> bool:
    """Whether another program held the database all the time that we waited."""
    if "wal_checkpoint returned busy" in str(error) or _sqlite_code(error) == _BUSY:
        return True
    return "database lock" in str(error) and any(
        isinstance(cause, OSError)
        and cause.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK)
        for cause in _causes(error)
    )


def same_options(args: argparse.Namespace) -> str:
    """Say which options a command named next needs, to reach the same memories."""
    given = [f"--{name}" for name in _SCOPE_OPTIONS if getattr(args, name) is not None]
    return f" with the same {' and '.join(given)}" if given else ""


def _storage_problem(
    error: BaseException, db_path: str, args: argparse.Namespace
) -> str | None:
    """Return one sentence for a database that cannot be used, and what to do."""
    if not isinstance(error, (StorageError, sqlite3.Error, UnicodeDecodeError)):
        return None
    if ".hybrid.db" in str(error):
        return None  # Another file, which the message names.
    advice = _ADVICE.get(_BUSY if is_busy(error) else _sqlite_code(error) or 0)
    # 'onboard --apply' saves one piece after the other. All others save all or nothing.
    part = getattr(args, "apply", False)
    return advice and advice.format(
        db=db_path,
        same=same_options(args),
        result="only a part may be saved" if part else "nothing was changed",
    )


def _options(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> dict[str, str]:
    """Return the options of the command in *args*, by the name the library uses."""
    found: dict[str, str] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            chosen = getattr(args, action.dest, None)
            if chosen in action.choices:
                found.update(_options(action.choices[chosen], args))
        elif action.option_strings:
            found[action.dest] = action.option_strings[0]
    return found


def _name_options(message: str, options: dict[str, str]) -> str:
    """Replace the arguments of the Python library in *message* with options."""
    for name, option in {**options, **_OTHER_NAMES}.items():
        message = re.sub(rf"\b{name}=True\b", option, message)
        if "_" in name:
            message = re.sub(
                rf"(?<![\w/\\.-])'?{name}\b(?:'|=(?=\s))?", option, message
            )
    return message.replace(
        "a valid timezone-aware ISO-8601 string",
        "a time with its zone, such as 2026-05-01T09:00:00Z",
    )


def explain(
    error: BaseException,
    *,
    db_path: str,
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> str:
    """Return what the user is told about *error*."""
    problem = _storage_problem(error, db_path, args)
    if problem is not None:
        return problem
    if getattr(error, "winerror", None) == _WINDOWS_PATH_TOO_LONG:
        return f"the path is too long for Windows: {getattr(error, 'filename', None)}"
    if isinstance(error, FileNotFoundError) and error.filename is not None:
        return f"there is no file at {error.filename}"
    message = _name_options(str(error), _options(parser, args))
    if isinstance(error, MemoryNotFoundError):
        typed = re.search(r"'([^']*)'", message)
        if args.command == "erase":
            return (
                f"{message}. erase needs each id in full, as 'mnemocore list'"
                f"{same_options(args)} shows it. Forgotten memories are listed with "
                "--status forgotten"
            )
        if typed and _SHORT_HEX.fullmatch(typed[1]):
            return f"{message}. A short id has at least 8 characters"
        listing = "blocks list" if args.command == "blocks" else "list"
        return (
            f"{message}. 'mnemocore {listing}'{same_options(args)} shows what is there"
        )
    if "contains_secret" in message and args.command in ("export", "import", "adopt"):
        return f"{message}. Add --allow-secrets to take it along anyway"
    return message

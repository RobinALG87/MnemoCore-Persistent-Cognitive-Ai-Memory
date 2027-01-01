"""Where MnemoCore keeps a memory database when nobody names one."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DB_PATH = "~/.mnemocore/memory.db"
DB_PATH_ENV = "MNEMOCORE_DB"
# The default until 8.x, relative to the folder the command started in.
OLD_DEFAULT_DB_PATH = "mnemocore_v3.db"


def sqlite_file_uri(path: Path, *, writable: bool = False) -> str:
    """Open an existing SQLite file, including UNC paths with an empty authority."""
    from urllib.parse import quote

    encoded = quote(path.resolve().as_posix())
    return f"file://{'' if encoded.startswith('/') else '/'}{encoded}?mode={'rw' if writable else 'ro'}"


def _named_db_path(option: str | None) -> str | None:
    return option if option is not None else os.environ.get(DB_PATH_ENV) or None


def resolve_db_path(option: str | None) -> tuple[str, str | None]:
    """Return the database to use and a note for stderr when there is one.

    The order is ``--db``, ``MNEMOCORE_DB``, and then one file in the user's home.
    A ``mnemocore_v3.db`` in this folder is named in the note and never read: a
    cloned repository can bring such a file, and its text would reach the model.
    """
    named = _named_db_path(option)
    if named is not None:
        return os.path.expanduser(named), None
    note = None
    if os.path.isfile(OLD_DEFAULT_DB_PATH):
        note = (
            f"Note: ./{OLD_DEFAULT_DB_PATH}, where MnemoCore 8 kept its memories, is "
            f"not read. 'mnemocore adopt ./{OLD_DEFAULT_DB_PATH}' copies it to "
            f"{DEFAULT_DB_PATH}. Do this only if the file is yours."
        )
    try:
        return str(Path(DEFAULT_DB_PATH).expanduser()), note
    except RuntimeError as error:  # A container can run as a user without a home.
        raise ValueError(
            f"{error} Name the database with --db or {DB_PATH_ENV}."
        ) from error


def db_path_source(option: str | None) -> str:
    """Return what named the database: ``--db``, ``MNEMOCORE_DB`` or ``default``."""
    if option is not None:
        return "--db"
    return DB_PATH_ENV if _named_db_path(None) is not None else "default"


def prepare_default_folder(db_path: str | Path) -> None:
    """Create ``~/.mnemocore`` for its owner only, if *db_path* is in it.

    Call this before something is saved, so that a read leaves no folder behind.
    """
    # os.path leaves "~" as it is for a user without a home; Path would raise.
    folder = Path(os.path.expanduser(DEFAULT_DB_PATH)).parent
    if Path(db_path).parent == folder:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)

"""Where MnemoCore keeps a memory database when nobody names one."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DB_PATH = "~/.mnemocore/memory.db"
DB_PATH_ENV = "MNEMOCORE_DB"
# The default until 8.x, relative to the folder the command started in.
OLD_DEFAULT_DB_PATH = "mnemocore_v3.db"


def resolve_db_path(option: str | None) -> tuple[str, str | None]:
    """Return the database to use and a note for stderr when the choice may surprise.

    The order is ``--db``, ``MNEMOCORE_DB``, a ``mnemocore_v3.db`` that an older
    version left in this folder, and then one file in the user's home.
    """
    named = option if option is not None else os.environ.get(DB_PATH_ENV) or None
    if named is not None:
        return os.path.expanduser(named), None
    old = Path(OLD_DEFAULT_DB_PATH)
    if old.is_file():
        return str(old), (
            f"Note: using {old.resolve()}, the default of MnemoCore 8. The default is "
            f"now {DEFAULT_DB_PATH}; pass --db or set {DB_PATH_ENV} to choose. This "
            "fallback ends in 10.0."
        )
    return str(Path(DEFAULT_DB_PATH).expanduser()), None

"""Strictly read-only CLI health diagnostics and Git-aware workspace resolution.

Provides:
- :func:`resolve_auto_workspace`: resolves ``--workspace auto`` to one stable,
  deterministic ID across git repo roots, nested subdirectories, and linked
  worktrees via ``git rev-parse --git-common-dir`` (compatible with Git <2.31),
  failing closed outside a git repository so subdirectories never silently split
  into separate scopes.
- :func:`run_doctor`: inspects Python, SQLite FTS5, schema version, WAL state,
  bound-scope counts, newest ``observed_at``, SHA-256 audit hash-chain and
  content commitments, and (strictly CLI-only) aggregate counts of records in
  other scopes when the bound scope is empty.  Opens SQLite strictly read-only
  (``?mode=ro``), mutates zero bytes, and never exposes foreign scope keys or
  record contents. With ``deep=True``, report scoped index coverage and
  memory review suggestions from the same read transaction.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import quote

from mnemocore._paths import OLD_DEFAULT_DB_PATH
from mnemocore._surface import serialize_scope
from mnemocore.agent_memory.errors import AgentMemoryError
from mnemocore.agent_memory.hashchain import verify_chain, verify_commitments
from mnemocore.agent_memory.models import MemoryScope, MemoryStatus
from mnemocore.agent_memory.schema import SCHEMA_VERSION, _is_up_to_date
from mnemocore.cli.plain_errors import is_damage

_SLUG_UNSAFE_RE = re.compile(r"[^a-z0-9._-]+")
_GIT_TIMEOUT_SECONDS = 3
#: Where versions before 9.0 kept memories in the working folder: the command line,
#: and the plugins of that time.
_OLD_DB_NAMES = (OLD_DEFAULT_DB_PATH, "memory.db")


def _readonly_sqlite_uri(db_path: str | Path) -> str:
    encoded = quote(Path(db_path).resolve().as_posix())
    return f"file://{'' if encoded.startswith('/') else '/'}{encoded}?mode=ro"


def _sanitize_slug(raw: str) -> str:
    cleaned = _SLUG_UNSAFE_RE.sub("-", raw.strip().lower()).strip("-._")
    return cleaned[:40] or "repo"


def _find_git() -> str | None:
    """Return the full path of ``git`` on ``PATH``, or ``None``.

    Windows looks in the current folder first when it is only given a name, so a
    ``git.exe`` in a downloaded folder would run. Relative ``PATH`` entries point
    into that folder too.
    """
    name = "git.exe" if os.name == "nt" else "git"
    for entry in os.environ.get("PATH", os.defpath).split(os.pathsep):
        folder = entry.strip('"')
        candidate = os.path.join(folder, name)
        if (
            os.path.isabs(folder)
            and os.path.isfile(candidate)
            and os.access(candidate, os.X_OK)
        ):
            return candidate
    return None


def resolve_auto_workspace(cwd: str | Path | None = None) -> str:
    """Resolve a deterministic workspace ID from the git common directory.

    Every subdirectory and linked worktree of the same repository shares the
    same ``git rev-parse --git-common-dir`` path, so they map to an identical
    workspace ID while two unrelated repositories with the same folder basename
    get distinct hashes.  Fails closed with :class:`ValueError` outside a git
    repository.
    """
    start = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()
    git = _find_git()
    if git is None:
        raise ValueError(
            "--workspace auto needs git, which is not on PATH. "
            "Pass an explicit --workspace <name>."
        )
    try:
        completed = subprocess.run(
            [git, "rev-parse", "--git-common-dir"],
            cwd=str(start),
            capture_output=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(
            f"--workspace auto failed to query git in {start}: {exc}. "
            "Pass an explicit --workspace <name>."
        ) from exc
    # Git writes UTF-8 on Windows too, where text mode would read the code page.
    answer = os.fsdecode(completed.stdout).strip()
    if completed.returncode != 0 or not answer:
        raise ValueError(
            f"--workspace auto requires a git repository (not found at {start}). "
            "Pass an explicit --workspace <name>."
        )
    raw_common = Path(answer)
    common_dir = (
        raw_common.resolve()
        if raw_common.is_absolute()
        else (start / raw_common).resolve()
    )
    repo_label = (
        common_dir.parent.name if common_dir.name == ".git" else common_dir.name
    )
    slug = _sanitize_slug(repo_label)
    normalized = os.path.normcase(str(common_dir)).replace("\\", "/")
    digest = hashlib.sha256(os.fsencode(normalized)).hexdigest()[:8]
    return f"{slug}-{digest}"


def _probe_fts5() -> bool:
    try:
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(content)")
            return True
    except sqlite3.Error:
        return False


#: ``integrity_check`` reads the full-text index from SQLite 3.44 on.
_CHECKS_INDEX = sqlite3.sqlite_version_info >= (3, 44)


def is_index_damage(damage: str) -> bool:
    """Whether *damage* is in the full-text index, which the memories can rebuild.

    SQLite 3.46 says 'vtable constructor failed: memory_fts', 3.49 says
    'malformed inverted index for FTS5 table main.memory_fts', and 3.53 also
    'fts5: corruption found reading blob 1 from table "memory_fts"'.
    """
    lower = damage.lower()
    return "memory_fts" in damage and (
        "fts5" in lower or "vtable constructor failed" in lower
    )


def _check_non_fts_tables(conn: sqlite3.Connection) -> str | None:
    """Check every real B-tree table when FTS5 xConnect aborts full integrity_check."""
    names = [
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name != 'memory_fts'"
        )
    ]
    for name in names:
        quoted = '"' + name.replace('"', '""') + '"'
        try:
            answers = [
                str(row[0]) for row in conn.execute(f"PRAGMA integrity_check({quoted})")
            ]
        except sqlite3.DatabaseError as error:
            return "\n".join(str(error).splitlines()[:2])
        if answers != ["ok"]:
            worst = (answers or ["no answer"])[0]
            return "\n".join(worst.splitlines()[:2])
    return None


def _find_damage(conn: sqlite3.Connection) -> str | None:
    """Return what SQLite says is wrong with the file, or ``None``.

    Damage elsewhere comes before damage in the full-text index. ``quick_check``
    takes a fifth of the time but skips the indexes, and missed two thirds of the
    single wrong bytes that this finds.
    """
    answers: list[str] = []
    try:
        for row in conn.execute("PRAGMA integrity_check(100)"):
            answers.append(str(row[0]))
    except sqlite3.DatabaseError as error:
        if is_index_damage(str(error)):
            other_damage = _check_non_fts_tables(conn)
            if other_damage is not None:
                return other_damage
            answers.append(str(error))
        elif not answers:
            raise
    if answers == ["ok"]:
        return (None if _CHECKS_INDEX else _read_index(conn)) or _find_no_words(conn)
    elsewhere = [answer for answer in answers if not is_index_damage(answer)]
    worst = (elsewhere or answers or ["no answer"])[0]
    return "\n".join(worst.splitlines()[:2])


def _read_index(conn: sqlite3.Connection) -> str | None:
    """Read the full-text index from end to end, and return what is wrong with it."""
    words = "temp.memory_fts_words"
    try:
        conn.execute(f"DROP TABLE IF EXISTS {words}")
        conn.execute(
            f"CREATE VIRTUAL TABLE {words} USING fts5vocab(main, memory_fts, row)"
        )
        conn.execute(f"SELECT count(*) FROM {words}").fetchone()
    except sqlite3.OperationalError:
        return None  # There is no such index, or no FTS5 to read it with.
    except sqlite3.DatabaseError:
        return "malformed inverted index for FTS5 table main.memory_fts"
    return None


def _find_no_words(conn: sqlite3.Connection) -> str | None:
    """Say whether the full-text index lost all its entry points.

    Every search is then empty, and ``integrity_check`` still says "ok": it only
    follows the entry points that are there.
    """
    try:
        lost = conn.execute(
            "SELECT EXISTS(SELECT 1 FROM memory_fts_data WHERE id > 10) "
            "AND NOT EXISTS(SELECT 1 FROM memory_fts_idx)"
        ).fetchone()[0]
    except sqlite3.OperationalError:
        return None  # There is no such index.
    return "memory_fts_idx of FTS5 table memory_fts is empty" if lost else None


def _file_info(path: Path) -> tuple[bool, int]:
    # SQLite can unlink the WAL between is_file() and a second stat().
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False, 0
    return (True, info.st_size) if stat.S_ISREG(info.st_mode) else (False, 0)


def _old_databases_here(db_path: Path) -> list[str]:
    """Return the older default files in this folder, by name only and unopened."""
    return [
        f"./{name}"
        for name in _OLD_DB_NAMES
        if os.path.isfile(name)
        and not (db_path.exists() and os.path.samefile(name, db_path))
    ]


def run_doctor(
    db_path: str | Path,
    scope: MemoryScope,
    *,
    deep: bool = False,
    db_source: str | None = None,
) -> dict[str, Any]:
    """Run strictly read-only health and integrity checks (0 DB bytes written).

    *db_source* says what named the database (see ``_paths.db_path_source``). A
    missing one is a fresh installation at the default place, and elsewhere more
    likely a wrong path.
    """
    path = Path(db_path)
    wal_path = Path(f"{db_path}-wal")
    py_ver = (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    python_ok = sys.version_info >= (3, 10)
    has_fts5 = _probe_fts5()
    db_exists, db_size_bytes = _file_info(path)
    wal_exists, wal_size_bytes = _file_info(wal_path)

    warnings: list[str] = []
    if not python_ok:
        warnings.append("python_too_old")
    if not has_fts5:
        warnings.append("fts5_unavailable")

    schema_version: int | None = None
    schema_ok = False
    by_status: dict[str, int] = {status.value: 0 for status in MemoryStatus}
    active_by_kind: dict[str, int] = {}
    bound_scope_total = 0
    blocks_count = 0
    newest_observed_at: str | None = None
    other_scopes_total = 0
    other_scopes_count = 0
    chain_valid: bool | None = None
    chain_entries = 0
    chain_error: str | None = None
    commitments_valid: bool | None = None
    commitments_checked = 0
    commitments_mismatched = 0
    db_error: str | None = None
    unreadable = False
    damage: str | None = None
    care: dict[str, Any] | None = None

    if not db_exists:
        warnings.append("database_missing")
    else:
        try:
            with closing(
                sqlite3.connect(_readonly_sqlite_uri(path), uri=True, timeout=2)
            ) as conn:
                conn.row_factory = sqlite3.Row
                # All checks see one snapshot, even during concurrent writes.
                conn.execute("BEGIN")
                (schema_version,) = conn.execute("PRAGMA user_version").fetchone()
                schema_ok = _is_up_to_date(conn, require_optional_indexes=False)
                if not schema_ok:
                    warnings.append("schema_outdated")
                damage = _find_damage(conn)
                if damage is not None:
                    warnings.append("database_damaged")

                tables = {
                    name
                    for (name,) in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                if "memories" in tables:
                    for status, kind, count in conn.execute(
                        """
                        SELECT status, kind, COUNT(*) FROM memories
                        WHERE scope_key = ? GROUP BY status, kind
                        """,
                        (scope.scope_key,),
                    ):
                        # A damaged file can return bytes here, which JSON cannot hold.
                        status, kind = str(status), str(kind)
                        by_status[status] = by_status.get(status, 0) + count
                        if status == MemoryStatus.ACTIVE.value:
                            active_by_kind[kind] = count
                    bound_scope_total = sum(by_status.values())
                    (newest,) = conn.execute(
                        "SELECT MAX(observed_at) FROM memories WHERE scope_key = ?",
                        (scope.scope_key,),
                    ).fetchone()
                    newest_observed_at = None if newest is None else str(newest)
                    # Counts only: the keys and the text of other scopes stay unseen.
                    other_scopes_total, other_scopes_count = conn.execute(
                        """
                        SELECT COUNT(*), COUNT(DISTINCT scope_key) FROM memories
                        WHERE scope_key != ?
                        """,
                        (scope.scope_key,),
                    ).fetchone()

                if "memory_blocks" in tables:
                    (blocks_count,) = conn.execute(
                        "SELECT COUNT(*) FROM memory_blocks WHERE scope_key = ?",
                        (scope.scope_key,),
                    ).fetchone()

                if "audit_journal" in tables:
                    chain_res = verify_chain(conn, scope.scope_key)
                    chain_valid = chain_res.valid
                    chain_entries = chain_res.entry_count
                    chain_error = chain_res.error
                    if not chain_res.valid:
                        warnings.append("chain_invalid")

                if "memories" in tables and "memory_commitments" in tables:
                    commit_res = verify_commitments(conn, scope.scope_key)
                    commitments_valid = commit_res.valid
                    commitments_checked = commit_res.checked_count
                    commitments_mismatched = (
                        len(commit_res.mismatched_ids)
                        + len(commit_res.missing_ids)
                        + len(commit_res.block_mismatched_labels)
                        + len(commit_res.revalidation_mismatched_ids)
                    )
                    if not commit_res.valid:
                        warnings.append("commitments_invalid")

                if bound_scope_total == 0 and blocks_count == 0:
                    warnings.append(
                        "scope_empty_other_scopes_present"
                        if other_scopes_total
                        else "scope_empty"
                    )

                if (
                    deep
                    and schema_ok
                    and not damage
                    and chain_valid
                    and commitments_valid
                ):
                    from .memory_care import scan_memory_care

                    try:
                        care = scan_memory_care(conn, path, scope)
                    except (AgentMemoryError, sqlite3.Error, UnicodeDecodeError):
                        # Row validation errors can quote stored text.
                        warnings.append("deep_scan_failed")
                    else:
                        if care["active_missing_from_index"]:
                            warnings.append("fts_coverage_incomplete")
                        if care["suggestions"]:
                            warnings.append("memory_review_suggested")
        except (sqlite3.Error, UnicodeDecodeError) as exc:
            # SQLite quotes broken bytes in its messages, which Python cannot decode.
            db_error = str(exc)
            unreadable = not isinstance(exc, sqlite3.Error) or is_damage(exc)
            warnings.append("database_error")

    fresh_install = not db_exists and db_source == "default"
    healthy = bool(
        python_ok
        and has_fts5
        and (db_exists or fresh_install)
        and db_error is None
        and damage is None
        and (schema_ok or fresh_install)
        and (chain_valid is not False)
        and (commitments_valid is not False)
        and (not deep or care is not None or fresh_install)
    )
    return {
        "healthy": healthy,
        "python_version": py_ver,
        "python_ok": python_ok,
        "sqlite_version": sqlite3.sqlite_version,
        "fts5_available": has_fts5,
        "db_path": str(path),
        "db_source": db_source,
        "fresh_install": fresh_install,
        "old_databases": _old_databases_here(path),
        "db_exists": db_exists,
        "db_size_bytes": db_size_bytes,
        "wal_exists": wal_exists,
        "wal_size_bytes": wal_size_bytes,
        "schema_version": schema_version,
        "expected_schema_version": SCHEMA_VERSION,
        "schema_ok": schema_ok,
        "db_error": db_error,
        "db_damage": damage,
        "db_unreadable": unreadable,
        "index_repairable": bool(
            chain_valid
            and commitments_valid
            and (
                is_index_damage(damage)
                if damage
                else care and care["active_missing_from_index"]
            )
        ),
        "scope": serialize_scope(scope),
        "bound_scope_total": bound_scope_total,
        "by_status": by_status,
        "active_by_kind": dict(sorted(active_by_kind.items())),
        "blocks_count": blocks_count,
        "newest_observed_at": newest_observed_at,
        "other_scopes_total": other_scopes_total,
        "other_scopes_count": other_scopes_count,
        "chain_valid": chain_valid,
        "chain_entries": chain_entries,
        "chain_error": chain_error,
        "commitments_valid": commitments_valid,
        "commitments_checked": commitments_checked,
        "commitments_mismatched": commitments_mismatched,
        "warnings": warnings,
        **({"deep": care} if deep else {}),
    }


def format_database_choice(report: dict[str, Any]) -> list[str]:
    """Say why this database is used, and which older files it leaves out."""
    source = report["db_source"]
    reason = (
        "the default, because neither --db nor MNEMOCORE_DB names one"
        if source == "default"
        else f"named by {source}"
    )
    lines = [f"Database chosen: {reason}"]
    if report["fresh_install"]:
        lines.append("No database yet: the first memory that is saved creates it.")
    same = " with the same --db" if source == "--db" else ""
    lines += [
        f"{name} lies in this folder and is not read. If it is an older memory "
        f"database of yours, 'mnemocore adopt {name}'{same} copies it to "
        f"{report['db_path']}."
        for name in report["old_databases"]
    ]
    return lines


def format_deep_report(report: dict[str, Any]) -> list[str]:
    """Render bounded review suggestions without content or free-form metadata."""
    care = report["deep"]
    if care is None and report["fresh_install"]:
        return []
    if care is None:
        return ["Deep scan unavailable. Check the database diagnostics."]
    lines = [
        f"FTS coverage: {care['active_indexed']}/{report['by_status']['active']} "
        "active records with matching index rows",
        f"Current records: {care['current_records']} | stale derived: {care['stale_derived']} "
        f"| eligibility changed since review: {care['eligibility_changed_since_review']} "
        f"| duplicate groups: {care['duplicate_groups']}",
        f"Potential contradictions: {care['potential_contradictions']} "
        f"(checked {care['contradiction_records_checked']}/"
        f"{care['contradiction_records_eligible']} eligible stateful records, newest first, "
        f"skipped {care['contradiction_records_too_long']} over "
        f"{care['contradiction_char_limit']} characters)",
    ]
    if care["suggestions"]:
        lines.append("Suggestions require human approval. No changes made.")
        for item in care["suggestions"]:
            ids = ", ".join(item["memory_ids"])
            if item["ids_omitted"]:
                ids += f" (+{item['ids_omitted']} more)"
            action = item["action"].replace("_", " ").capitalize()
            reason = item["reason"].replace("_", " ")
            lines.append(f"  {action} ({reason}): {ids}")
        if care["suggestions_omitted"]:
            lines.append(f"Additional suggestions: {care['suggestions_omitted']}")
    return lines

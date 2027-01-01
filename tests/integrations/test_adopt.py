"""``mnemocore adopt``: an older database file becomes the one that is in use."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import MemoryScope, SyncAgentMemory
from mnemocore.agent_memory.erasure import database_operation_lock
from mnemocore.cli.v3_cli import main

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
OTHER = MemoryScope(
    tenant_id="local", user_id="default", agent_id="default", project_id="shop"
)


def _run(*words: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(words), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def _adopt(old: Path, target: Path, *options: str) -> dict[str, Any]:
    code, output, errors = _run(
        "adopt", str(old), "--db", str(target), "--json", *options
    )
    assert code == 0, errors
    return json.loads(output)


def _save(db: Path, *texts: str, scope: MemoryScope = SCOPE) -> list[str]:
    with SyncAgentMemory.open(db, scope=scope) as memory:
        return [memory.remember(text).id for text in texts]


def _active(db: Path, scope: MemoryScope = SCOPE) -> set[str]:
    with SyncAgentMemory.open(db, scope=scope) as memory:
        return {record.content for record in memory.list(limit=100)}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def old(tmp_path: Path) -> Path:
    """An old file with a changed value, a pinned block and a second scope."""
    path = tmp_path / "project" / "mnemocore_v3.db"
    _save(path, "The API listens on port 8100.")
    with SyncAgentMemory.open(path, scope=SCOPE) as memory:
        first = memory.remember("The database is MySQL.", kind="fact")
        memory.supersede(
            first.id,
            "The database is PostgreSQL.",
            effective_at="2099-01-01T00:00:00Z",
        )
        memory.upsert_block("rules", "Run the tests before a merge.")
    _save(path, "The shop sells kilns.", scope=OTHER)
    return path


def _folder(path: Path) -> set[str]:
    return {entry.name for entry in path.iterdir()}


@pytest.mark.parametrize("before", ["missing", "zero bytes", "no memories"])
def test_a_target_without_memories_gets_the_whole_file(
    tmp_path: Path, old: Path, before: str
) -> None:
    target = tmp_path / "home" / "memory.db"
    if before != "missing":
        target.parent.mkdir()
        target.touch()
    if before == "no memories":
        SyncAgentMemory.open(target, scope=SCOPE).close()
    digest = _digest(old)

    report = _adopt(old, target)

    assert report["action"] == "copied"
    assert report["source_counts"] == {
        "active": 2,
        "old_values": 1,
        "forgotten": 0,
        "quarantined": 0,
        "blocks": 1,
        "other_scopes": 1,
    }
    assert _active(target) == {
        "The API listens on port 8100.",
        "The database is PostgreSQL.",
    }
    assert _active(target, OTHER) == {"The shop sells kilns."}
    with SyncAgentMemory.open(target, scope=SCOPE) as memory:
        (current,) = (r for r in memory.list() if "PostgreSQL" in r.content)
        assert len(memory.history(current.id)) >= 1
        assert memory.get_block("rules").value == "Run the tests before a merge."
    assert _run("verify", "--db", str(target))[0] == 0
    assert _digest(old) == digest
    assert _folder(target.parent) <= {
        "memory.db",
        "memory.db.lock",
        "memory.db-wal",
        "memory.db-shm",
    }


def test_a_second_run_changes_nothing(tmp_path: Path, old: Path) -> None:
    target = tmp_path / "home" / "memory.db"
    _adopt(old, target)
    digest = _digest(target)

    for options in ((), ("--merge",)):
        assert _adopt(old, target, *options)["action"] == "nothing_to_do"
        assert _digest(target) == digest


def test_a_target_with_memories_is_not_replaced(tmp_path: Path, old: Path) -> None:
    target = tmp_path / "memory.db"
    _save(target, "The office is in Lund.")
    digest = _digest(target)

    code, output, errors = _run("adopt", str(old), "--db", str(target))

    assert (code, output) == (1, "")
    assert "--merge" in errors
    assert _digest(target) == digest


@pytest.mark.parametrize("options", [(), ("--merge",)])
@pytest.mark.parametrize("extra", ["alone", "beside empty memory tables"])
def test_the_database_of_another_program_is_not_replaced(
    tmp_path: Path, old: Path, extra: str, options: tuple[str, ...]
) -> None:
    target = tmp_path / "app.db"
    if extra != "alone":
        SyncAgentMemory.open(target, scope=SCOPE).close()
    with closing(sqlite3.connect(target)) as connection, connection:
        connection.execute("CREATE TABLE notes (text)")
        connection.execute("INSERT INTO notes VALUES ('keep me')")

    code, _, errors = _run("adopt", str(old), "--db", str(target), *options)

    assert code == 1
    assert "notes" in errors
    with closing(sqlite3.connect(target)) as connection:
        assert connection.execute("SELECT text FROM notes").fetchall() == [("keep me",)]


def test_merge_imports_what_is_active_in_the_scope(tmp_path: Path, old: Path) -> None:
    target = tmp_path / "memory.db"
    _save(target, "The office is in Lund.")
    digest = _digest(old)

    code, output, errors = _run("adopt", str(old), "--merge", "--db", str(target))

    assert (code, errors) == (0, "")
    assert "Imported 2 active memories" in output
    assert "1 old values, 1 pinned blocks, and 1 entries of other scopes" in output
    assert "still holds its text" in output
    assert _active(target) == {
        "The office is in Lund.",
        "The API listens on port 8100.",
        "The database is PostgreSQL.",
    }
    assert _active(target, OTHER) == set()
    assert _run("verify", "--db", str(target))[0] == 0
    assert _digest(old) == digest

    after = _digest(target)
    assert _adopt(old, target, "--merge")["action"] == "nothing_to_do"
    assert _digest(target) == after


def test_merge_takes_the_scope_that_is_named(tmp_path: Path, old: Path) -> None:
    target = tmp_path / "memory.db"
    _save(target, "The office is in Lund.")

    report = _adopt(old, target, "--merge", "--workspace", "shop")

    assert (report["action"], report["merged"]) == ("merged", 1)
    assert _active(target, OTHER) == {"The shop sells kilns."}
    assert _active(target) == {"The office is in Lund."}


def test_merge_says_when_the_scope_has_nothing(tmp_path: Path) -> None:
    # "Nothing to do, delete the old file" would lose what is in the other scope.
    old, target = tmp_path / "old.db", tmp_path / "memory.db"
    _save(old, "The shop sells kilns.", scope=OTHER)
    _save(target, "The office is in Lund.")

    code, output, errors = _run("adopt", str(old), "--merge", "--db", str(target))

    assert (code, output) == (1, "")
    assert "no active memories in this scope" in errors
    assert "--workspace" in errors and "1 " in errors


def test_an_erased_memory_does_not_come_back(tmp_path: Path, old: Path) -> None:
    target = tmp_path / "memory.db"
    _adopt(old, target)
    with SyncAgentMemory.open(target, scope=SCOPE) as memory:
        (erased,) = (r.id for r in memory.list() if "8100" in r.content)
        memory.erase([erased])

    assert _run("adopt", str(old), "--db", str(target))[0] == 1
    report = _adopt(old, target, "--merge")

    assert (report["merged"], report["erased_before"]) == (0, 1)
    assert _active(target) == {"The database is PostgreSQL."}

    digest = _digest(target)
    assert _adopt(old, target, "--merge")["erased_before"] == 1
    assert _digest(target) == digest, "a second run changes nothing"
    assert (
        "were not brought back"
        in _run("adopt", str(old), "--merge", "--db", str(target))[1]
    )


def test_a_target_with_only_erased_memories_is_not_replaced(
    tmp_path: Path, old: Path
) -> None:
    # Its journal says what was erased, and would be lost with the file.
    target = tmp_path / "memory.db"
    with SyncAgentMemory.open(target, scope=SCOPE) as memory:
        memory.erase([memory.remember("The office is in Lund.").id])

    code, _, errors = _run("adopt", str(old), "--db", str(target))

    assert code == 1
    assert "record of erased ones" in errors


def test_secrets_are_merged_only_when_asked(tmp_path: Path) -> None:
    old, target = tmp_path / "old.db", tmp_path / "memory.db"
    _save(old, "The deploy key is ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8")
    _save(target, "The office is in Lund.")

    code, _, errors = _run("adopt", str(old), "--merge", "--db", str(target))
    assert code == 1 and "secret" in errors.lower()
    assert _active(target) == {"The office is in Lund."}

    assert _adopt(old, target, "--merge", "--allow-secrets")["merged"] == 1


@pytest.mark.parametrize("how", ["same path", "other spelling", "hard link"])
def test_the_database_in_use_is_not_adopted(
    tmp_path: Path, old: Path, how: str
) -> None:
    target = old
    if how == "other spelling":
        target = old.parent / ".." / old.parent.name / old.name
    elif how == "hard link":
        target = tmp_path / "link.db"
        os.link(old, target)
    digest = _digest(old)

    code, _, errors = _run("adopt", str(old), "--db", str(target))

    assert code == 1
    assert "is the database in use" in errors
    assert _digest(old) == digest


@pytest.mark.parametrize("what", ["nothing", "folder", "text", "other tables", "empty"])
def test_a_file_that_is_no_memory_database_is_refused(
    tmp_path: Path, what: str
) -> None:
    old, target = tmp_path / "old.db", tmp_path / "home" / "memory.db"
    if what == "folder":
        old.mkdir()
    elif what == "text":
        old.write_text("this is no database " * 100, encoding="utf-8")
    elif what == "other tables":
        with closing(sqlite3.connect(old)) as connection:
            connection.execute("CREATE TABLE notes (text)")
    elif what == "empty":
        SyncAgentMemory.open(old, scope=SCOPE).close()

    code, output, errors = _run("adopt", str(old), "--db", str(target))

    assert (code, output) == (1, "")
    assert errors.startswith("Error: ")
    assert not target.parent.exists(), "nothing is created for a file it cannot use"


def _tamper(path: Path, statement: str) -> None:
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(statement)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE memories SET content = 'The API listens on port 1.'",
        "CREATE TRIGGER planted AFTER INSERT ON memories BEGIN SELECT 1; END",
        "CREATE TABLE planted (text)",
        "PRAGMA user_version = 99",
    ],
)
def test_a_changed_file_is_refused(tmp_path: Path, old: Path, statement: str) -> None:
    _tamper(old, statement)
    target = tmp_path / "home" / "memory.db"

    code, _, errors = _run("adopt", str(old), "--db", str(target))

    assert code == 1 and errors
    assert not target.exists()
    assert not [name for name in _folder(target.parent) if name.startswith(".adopt")]


def test_a_damaged_file_is_refused(tmp_path: Path) -> None:
    old, target = tmp_path / "old.db", tmp_path / "memory.db"
    _save(old, *(f"Kiln {i} fires at {900 + i} degrees." for i in range(200)))
    with closing(sqlite3.connect(old)) as connection:
        connection.execute("PRAGMA journal_mode=DELETE")
    data = bytearray(old.read_bytes())
    middle = len(data) // 2
    data[middle : middle + 4096] = b"\xff" * 4096
    old.write_bytes(data)

    assert _run("adopt", str(old), "--db", str(target))[0] == 1
    assert not target.exists()


def test_changes_that_are_still_in_the_log_come_along(tmp_path: Path) -> None:
    old, target = tmp_path / "old.db", tmp_path / "memory.db"
    _save(old, "The API listens on port 8100.")
    with closing(sqlite3.connect(old)) as holder:
        holder.execute("PRAGMA wal_autocheckpoint=0")
        holder.execute("SELECT count(*) FROM memories").fetchone()
        holder.execute("BEGIN")
        holder.execute("SELECT count(*) FROM memories").fetchone()
        _save(old, "The kiln is broken.")
        holder.rollback()
        assert _adopt(old, target)["action"] == "copied"
    assert _active(target) == {"The API listens on port 8100.", "The kiln is broken."}


def test_an_open_target_is_not_replaced(tmp_path: Path, old: Path) -> None:
    target = tmp_path / "memory.db"
    with SyncAgentMemory.open(target, scope=SCOPE) as memory:
        assert memory.list() == []

        code, _, errors = _run("adopt", str(old), "--db", str(target))

        assert code == 1
        assert "is in use" in errors
        memory.remember("The office is in Lund.")
    assert _active(target) == {"The office is in Lund."}


@pytest.mark.parametrize("log", ["-wal", "-journal"])
def test_the_log_of_another_database_is_not_applied(
    tmp_path: Path, old: Path, log: str
) -> None:
    target = tmp_path / "memory.db"
    Path(f"{target}{log}").write_bytes(b"left behind")

    code, _, errors = _run("adopt", str(old), "--db", str(target))

    assert code == 1
    assert "belongs to another database" in errors
    assert not target.exists()


def test_a_copy_is_moved_under_the_lock_of_the_target(
    tmp_path: Path, old: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mnemocore.cli import adopt

    target, held = tmp_path / "memory.db", []
    replace = os.replace

    def checked(source: Any, goal: Any) -> None:
        held.append(Path(goal) == target.resolve())
        with pytest.raises(OSError):
            with open(f"{target}.lock", "r+b") as handle:
                _try_lock(handle)
        replace(source, goal)

    monkeypatch.setattr(adopt.os, "replace", checked)
    _adopt(old, target)
    assert held == [True]
    with database_operation_lock(target):
        pass


@pytest.mark.skipif(os.name != "nt", reason="an open file can be deleted elsewhere")
def test_a_copy_that_cannot_be_removed_is_named(
    tmp_path: Path, old: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It holds the whole text of the old file, so nobody may be left unaware of it."""
    from mnemocore.cli import adopt

    target, merge, held = tmp_path / "memory.db", adopt._merge, []
    _save(target, "The office is in Lund.")

    def hold(copy: Path, *words: Any, **options: Any) -> int:
        held.append(copy.open("rb"))
        return merge(copy, *words, **options)

    monkeypatch.setattr(adopt, "_merge", hold)
    code, _, errors = _run("adopt", str(old), "--merge", "--db", str(target))
    held[0].close()

    assert code == 1
    assert ".adopt-" in errors


def _try_lock(handle: Any) -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)  # type: ignore[attr-defined]


def test_erase_names_the_copy_that_a_killed_adopt_left(
    tmp_path: Path, old: Path
) -> None:
    target = tmp_path / "home" / "memory.db"
    killed = (
        "import os, sys; from mnemocore.cli import adopt, v3_cli; "
        "adopt._put_in_place = lambda *_: os._exit(9); v3_cli.main(sys.argv[1:])"
    )
    command = [sys.executable, "-c", killed, "--db", str(target), "adopt", str(old)]
    assert subprocess.run(command, timeout=60).returncode == 9
    (copy,) = target.parent.glob(".adopt-*/memory.db")

    (memory_id,) = _save(target, "The kiln code is 4417.")
    code, output, _ = _run("--db", str(target), "erase", memory_id, "--yes")
    assert code == 0
    assert "still hold all text" in output and str(copy) in output


def test_an_older_schema_is_upgraded_in_the_copy_only(tmp_path: Path) -> None:
    old, target = tmp_path / "old.db", tmp_path / "memory.db"
    source = Path(__file__).parents[1] / "agent_memory" / "test_schema_v2.py"
    spec = importlib.util.spec_from_file_location("old_schemas", source)
    assert spec is not None and spec.loader is not None
    schemas = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schemas)
    schemas._create_v2_database(old)
    digest = _digest(old)

    assert _adopt(old, target)["action"] == "copied"

    scope = MemoryScope(user_id="user-v2", agent_id="agent-v2", project_id="proj-v2")
    assert "Migrated fact alpha" in _active(target, scope)
    assert _digest(old) == digest


def test_hidden_memories_are_not_counted_as_old_values(
    tmp_path: Path, old: Path
) -> None:
    with SyncAgentMemory.open(old, scope=SCOPE) as memory:
        memory.forget(memory.remember("The old door code.").id)
        memory.forget(memory.remember("The old gate code.").id)
        memory.quarantine(memory.remember("A planted rule.").id, reason="x")
    target = tmp_path / "memory.db"
    code, output, _ = _run("adopt", str(old), "--db", str(target))
    assert code == 0
    assert "2 active memories, 1 old values, 2 forgotten, 1 quarantined and" in output

    other = tmp_path / "other.db"
    _save(other, "Something here.")
    report = _adopt(old, other, "--merge")
    counts = report["source_counts"]
    assert (report["merged"], counts["forgotten"], counts["quarantined"]) == (2, 2, 1)


def test_the_mark_of_a_merge_is_announced_and_a_signed_bundle_has_none(
    tmp_path: Path, old: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "memory.db"
    _save(target, "Something here.")
    code, _, errors = _run("adopt", str(old), "--db", str(target))
    assert code == 1
    assert "Each carries the mark 'imported-untrusted'" in errors
    assert "--signing-key-env" in errors

    monkeypatch.setenv("KILN_KEY", "k" * 32)
    bundle, signed = str(tmp_path / "b.json"), tmp_path / "signed.db"
    key = ("--signing-key-env", "KILN_KEY")
    assert _run("--db", str(old), "export", "--output", bundle, *key)[0] == 0
    assert _run("--db", str(signed), "import", bundle, *key)[0] == 0
    code, output, _ = _run("adopt", str(old), "--db", str(target), "--merge")
    assert code == 0 and "Each carries the mark 'imported-untrusted'" in output
    assert "skips those that are here already" in output
    assert "skipped_existing=2" in _run("--db", str(target), "import", bundle, *key)[1]
    for db, marked in ((target, 2), (signed, 0)):
        with SyncAgentMemory.open(db, scope=SCOPE) as memory:
            notes = [json.dumps(dict(r.metadata), default=str) for r in memory.list()]
        assert sum("imported-untrusted" in note for note in notes) == marked


def test_an_old_file_that_breaks_while_it_is_copied_is_named(
    tmp_path: Path, old: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_: sqlite3.Connection) -> None:
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr("mnemocore.cli.adopt._find_damage", broken)
    target = tmp_path / "memory.db"
    code, _, errors = _run("adopt", str(old), "--db", str(target))
    assert code == 1 and f"{old} could not be copied" in errors
    assert not target.exists()

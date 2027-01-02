"""``mnemocore repair``: a damaged full-text index is built again from the memories."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import MemoryScope, SyncAgentMemory
from mnemocore.agent_memory.erasure import database_operation_lock
from mnemocore.cli import doctor, repair
from mnemocore.cli.v3_cli import main

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
OTHER = MemoryScope(
    tenant_id="local", user_id="default", agent_id="default", project_id="shop"
)


def _run(db: Path, *words: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(["--db", str(db), *words], stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def _json(db: Path, *words: str) -> dict[str, Any]:
    return json.loads(_run(db, "--json", *words)[1])


def _sql(db: Path, *statements: str) -> None:
    with closing(sqlite3.connect(db)) as connection:
        # Whatever old text is left in the file later was not left by the test.
        connection.execute("PRAGMA secure_delete=ON")
        for statement in statements:
            connection.execute(statement)
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _some(table: str) -> str:
    name = f"memory_fts_{table}"
    return f"DELETE FROM {name} WHERE id IN (SELECT id FROM {name} LIMIT 5)"


def _rows(db: Path, query: str) -> list[Any]:
    with closing(sqlite3.connect(db)) as connection:
        return connection.execute(query).fetchall()


def _kept(db: Path) -> list[Any]:
    """Return everything that a repair must leave as it is."""
    return [
        _rows(db, f"SELECT * FROM {table}")
        for table in (
            "memories",
            "audit_journal",
            "memory_commitments",
            "sqlite_master",
        )
    ]


def _found(db: Path) -> list[str]:
    return [hit["id"] for hit in _json(db, "recall", "Kiln 7 degrees")["results"]]


def _files(folder: Path) -> set[str]:
    return {entry.name for entry in folder.iterdir()} - {
        f"memory.db{suffix}" for suffix in ("-wal", "-shm", ".lock")
    }


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """Two scopes, with a replaced, a forgotten and a quarantined memory."""
    path = tmp_path / "memory.db"
    with SyncAgentMemory.open(path, scope=SCOPE) as memory:
        for number in range(30):
            memory.remember(f"Kiln {number} fires at {900 + number} degrees.")
        old = memory.remember("The glaze is celadon.", kind="fact")
        memory.supersede(
            old.id, "The glaze is tenmoku.", effective_at="2099-01-01T00:00:00Z"
        )
        memory.forget(memory.remember("A forgotten cobalt recipe.").id)
        memory.quarantine(memory.remember("A hidden arsenic recipe.").id, reason="x")
    with SyncAgentMemory.open(path, scope=OTHER) as memory:
        memory.remember("The shop sells kilns.")
    _sql(path)
    return path


@pytest.mark.parametrize(
    "damage",
    [
        "DELETE FROM memory_fts_data",
        "DELETE FROM memory_fts_data WHERE id > 10",
        "DELETE FROM memory_fts_idx",
        _some("docsize"),
        _some("content"),
    ],
)
def test_a_damaged_index_is_built_again(db: Path, damage: str) -> None:
    before, hits = _kept(db), _found(db)
    _sql(db, damage)

    code, output, _ = _run(db, "doctor")
    assert code == 1
    assert "'mnemocore repair' with the same --db builds the index again" in output
    assert "backup" not in output
    assert _json(db, "doctor")["index_repairable"] is True

    digest = hashlib.sha256(db.read_bytes()).hexdigest()
    trial = _json(db, "repair", "--dry-run")
    assert (trial["action"], trial["indexed"], trial["copy"]) == (
        "would_rebuild",
        33,
        None,
    )
    assert "Nothing was written" in _run(db, "repair", "--dry-run")[1]
    assert hashlib.sha256(db.read_bytes()).hexdigest() == digest

    code, output, errors = _run(db, "repair")
    assert (code, errors) == (0, "")
    assert "from 33 memories" in output and "removed again" in output
    assert _files(db.parent) == {"memory.db"}
    assert _kept(db) == before
    assert _run(db, "doctor")[0] == 0
    assert _found(db) == hits
    assert _json(db, "repair")["action"] == "nothing_to_do"


def test_a_healthy_index_is_left_alone(db: Path) -> None:
    digest = hashlib.sha256(db.read_bytes()).hexdigest()
    for words in (["repair"], ["repair", "--dry-run"]):
        code, output, _ = _run(db, *words)
        assert code == 0 and output.startswith("Nothing to repair")
    assert hashlib.sha256(db.read_bytes()).hexdigest() == digest
    assert _files(db.parent) == {"memory.db"}


def test_hidden_and_erased_text_does_not_become_searchable(db: Path) -> None:
    _sql(
        db,
        "INSERT INTO memory_fts(memory_id, content) VALUES('gone', 'erased vanadium')",
        "INSERT INTO memory_fts(memory_id, content) "
        "SELECT id, content FROM memories WHERE status = 'forgotten'",
    )
    _sql(db, "DELETE FROM memory_fts_data")
    assert _json(db, "repair")["indexed"] == 33
    indexed = " ".join(row[0] for row in _rows(db, "SELECT content FROM memory_fts"))
    for word in ("vanadium", "cobalt", "arsenic"):
        assert word not in indexed
    assert "celadon" in indexed, "a replaced value keeps its row"
    _sql(db)
    assert b"vanadium" not in db.read_bytes()


def test_a_kept_copy_is_named_and_erase_points_at_it(db: Path) -> None:
    _sql(db, "DELETE FROM memory_fts_data")
    code, output, _ = _run(db, "repair", "--keep-copy")
    (copy,) = _files(db.parent) - {"memory.db"}
    assert code == 0
    assert str(db.parent / copy) in output
    assert "holds all text" in output and "delete it" in output
    if os.name != "nt":
        assert stat.S_IMODE((db.parent / copy).stat().st_mode) == 0o600
    with closing(sqlite3.connect(db.parent / copy)) as saved:
        assert saved.execute("SELECT count(*) FROM memories").fetchone() == (35,)

    hidden = _rows(db, "SELECT id FROM memories WHERE status = 'forgotten'")[0][0]
    code, output, _ = _run(db, "erase", hidden, "--yes")
    assert code == 0
    assert "still hold all text" in output and str(db.parent / copy) in output


def test_a_copy_that_cannot_be_removed_is_reported(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sql(db, "DELETE FROM memory_fts_data")

    def refuse(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError("another program reads it")

    monkeypatch.setattr(Path, "unlink", refuse)
    code, output, _ = _run(db, "repair")
    assert code == 0
    assert "holds all text" in output


@pytest.mark.parametrize(
    "broken",
    [
        "UPDATE memories SET content = 'changed' WHERE content LIKE 'Kiln 3 %'",
        "UPDATE memories SET content = 'changed' WHERE content LIKE 'The shop%'",
    ],
    ids=["this scope", "another scope"],
)
def test_a_store_that_does_not_match_its_journal_is_refused(
    db: Path, broken: str
) -> None:
    _sql(db, "DELETE FROM memory_fts_data", broken)
    for words in (["repair"], ["repair", "--dry-run"]):
        code, output, errors = _run(db, *words)
        assert (code, output) == (1, "")
        assert "do not match their audit journal" in errors
        assert "Restore a backup" in errors
    assert _rows(db, "SELECT count(*) FROM memory_fts_data") == [(0,)]
    assert _files(db.parent) == {"memory.db"}


def test_doctor_does_not_name_repair_when_the_memories_changed(db: Path) -> None:
    _sql(
        db,
        "DELETE FROM memory_fts_data",
        "UPDATE memories SET content = 'changed' WHERE content LIKE 'Kiln 3 %'",
    )
    code, output, _ = _run(db, "doctor")
    assert code == 1
    assert "mnemocore repair" not in output and "Restore a backup" in output


@pytest.mark.parametrize("table", ["memories", "memory_fts_data"])
def test_a_broken_page_is_refused(db: Path, table: str) -> None:
    (root,), (size,) = (
        _rows(db, f"SELECT rootpage FROM sqlite_master WHERE name = '{table}'")[0],
        _rows(db, "PRAGMA page_size")[0],
    )
    with open(db, "r+b") as handle:
        handle.seek((root - 1) * size)
        handle.write(b"\xff" * 40)
    code, output, errors = _run(db, "repair")
    assert (code, output) == (1, "")
    assert "Restore a backup" in errors and "Traceback" not in errors
    assert _files(db.parent) == {"memory.db"}
    code, output, _ = _run(db, "doctor")
    assert code == 1
    assert "mnemocore repair" not in output and "Restore a backup" in output


def test_a_store_in_use_is_left_alone(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sql(db, "DELETE FROM memory_fts_data")
    monkeypatch.setattr(repair, "_BUSY_SECONDS", 0.1)
    with closing(sqlite3.connect(db, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        code, output, errors = _run(db, "repair")
        other.execute("ROLLBACK")
    assert (code, output) == (1, "")
    assert "is in use by another program" in errors and "Try again" in errors
    assert _files(db.parent) == {"memory.db"}
    assert _run(db, "repair")[0] == 0


def test_a_dry_run_gives_up_on_a_locked_store(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backup of SQLite itself waits until the lock is gone, however long."""
    monkeypatch.setattr(repair, "_BUSY_SECONDS", 0.1)
    with closing(sqlite3.connect(db, isolation_level=None)) as other:
        other.execute("PRAGMA locking_mode=EXCLUSIVE")
        other.execute("BEGIN EXCLUSIVE")
        other.execute("UPDATE memories SET confidence = confidence")
        code, output, errors = _run(db, "repair", "--dry-run")
        other.execute("ROLLBACK")
    assert (code, output) == (1, "")
    assert "is in use by another program" in errors


@pytest.mark.skipif(os.name != "nt", reason="the lock waits without end on POSIX")
def test_a_held_operation_lock_is_reported(db: Path) -> None:
    with database_operation_lock(db):
        code, _, errors = _run(db, "repair")
    assert code == 1 and "is in use by another program" in errors


def test_a_missing_file_is_not_created(tmp_path: Path) -> None:
    code, _, errors = _run(tmp_path / "none.db", "repair")
    assert code == 1 and "does not exist" in errors
    assert not list(tmp_path.iterdir())


def test_a_failed_rebuild_changes_nothing(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sql(db, "DELETE FROM memory_fts_data", _some("content"))

    def fail(*_: object) -> None:
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(repair, "insert_fts_row", fail)
    code, _, errors = _run(db, "repair")
    assert code == 1
    assert "nothing was changed" in errors and "Restore a backup" in errors
    assert _rows(db, "SELECT count(*) FROM memory_fts_data") == [(0,)]
    assert _files(db.parent) == {"memory.db"}


@pytest.mark.parametrize(
    ("damage", "repairable"),
    [
        ("malformed inverted index for FTS5 table main.memory_fts", True),
        ('fts5: corruption found reading blob 1 from table "memory_fts"', True),
        ("vtable constructor failed: memory_fts", True),
        ("*** in database main ***\nTree 4 page 4: btreeInitPage() returns 11", False),
        ("row 7 missing from index idx_memories_scope", False),
        ("malformed inverted index for FTS5 table main.another", False),
        ("vtable constructor failed: another", False),
    ],
)
def test_the_words_of_each_sqlite_are_known(damage: str, repairable: bool) -> None:
    assert doctor.is_index_damage(damage) is repairable


def test_shadow_table_reset_rebuilds_when_xconnect_fails(db: Path) -> None:
    before, hits = _kept(db), _found(db)
    _sql(db, "DELETE FROM memory_fts_data")
    with closing(sqlite3.connect(db, isolation_level=None)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        repair._reset_corrupt_fts_shadow_tables(conn)
        rebuilt = repair._rebuild(conn, db)
        conn.execute("COMMIT")
    assert rebuilt == 33
    assert _kept(db) == before
    assert _run(db, "doctor")[0] == 0
    assert _found(db) == hits


def test_an_older_sqlite_finds_the_damage_too(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``integrity_check`` says "ok" to a broken index before SQLite 3.44."""
    with closing(sqlite3.connect(db)) as connection:
        assert doctor._read_index(connection) is None
    _sql(db, "DELETE FROM memory_fts_data WHERE id > 10")
    with closing(sqlite3.connect(db)) as connection:
        found = doctor._read_index(connection)
        assert found is not None and doctor.is_index_damage(found)


def test_adopt_names_the_repair_of_the_old_file(db: Path, tmp_path: Path) -> None:
    _sql(db, "DELETE FROM memory_fts_data")
    code, _, errors = _run(tmp_path / "new" / "memory.db", "adopt", str(db))
    assert code == 1
    assert f"mnemocore --db {db} repair" in errors


def test_adopt_quotes_a_path_with_a_space(db: Path, tmp_path: Path) -> None:
    _sql(db, "DELETE FROM memory_fts_data")
    old = db.rename(tmp_path / "old memory.db")
    errors = _run(tmp_path / "new" / "memory.db", "adopt", str(old))[2]
    command = errors.strip().rsplit("mnemocore --db ", 1)[1]
    quoted = f'"{old}"' if os.name == "nt" else f"'{old}'"
    assert command == f"{quoted} repair"


def test_a_failed_check_after_the_repair_names_the_copy(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The copy holds all text, so it must never stay without a word."""
    _sql(db, "DELETE FROM memory_fts_data")
    find, checks = repair._find_damage, 0

    def fail_at_last(connection: sqlite3.Connection) -> str | None:
        nonlocal checks
        checks += 1
        if checks == 3:  # Before the repair, in its transaction, and after it.
            raise sqlite3.DatabaseError("database disk image is malformed")
        return find(connection)

    monkeypatch.setattr(repair, "_find_damage", fail_at_last)
    code, output, errors = _run(db, "repair")
    (copy,) = _files(db.parent) - {"memory.db"}
    assert (code, output) == (1, "")
    assert str(db.parent / copy) in errors and "holds all text" in errors


def test_memories_missing_in_a_sound_index_are_found_and_repaired(db: Path) -> None:
    """SQLite sees no damage here, so only the deep check can tell."""
    (key,) = _rows(db, "SELECT id FROM memories WHERE content LIKE 'Kiln 7 %'")[0]
    _sql(db, f"DELETE FROM memory_fts WHERE memory_id = '{key}'")
    assert "mnemocore repair" not in _run(db, "doctor")[1]
    output = _run(db, "doctor", "--deep")[1]
    assert "'mnemocore repair' with the same --db builds the index again" in output
    assert _json(db, "doctor", "--deep")["index_repairable"] is True
    assert "1 memories are missing in it" in _run(db, "repair", "--dry-run")[1]
    assert _run(db, "repair")[0] == 0
    assert key in _found(db)
    assert "mnemocore repair" not in _run(db, "doctor", "--deep")[1]


def test_a_link_to_the_database_takes_the_same_lock(db: Path, tmp_path: Path) -> None:
    """Two locks would let an erasure replace the file in the middle of a repair."""
    _sql(db, "DELETE FROM memory_fts_data")
    link = tmp_path / "links" / "link.db"
    link.parent.mkdir()
    try:
        link.symlink_to(db)
    except OSError:
        pytest.skip("this user may not make links")
    assert _run(link, "repair", "--keep-copy")[0] == 0
    assert [entry.name for entry in link.parent.iterdir()] == ["link.db"]
    (copy,) = _files(db.parent) - {"memory.db", "links"}
    hidden = _rows(db, "SELECT id FROM memories WHERE status = 'forgotten'")[0][0]
    assert copy in _run(link, "erase", hidden, "--yes")[1]

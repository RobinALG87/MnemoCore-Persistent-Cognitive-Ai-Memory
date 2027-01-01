"""Physical erasure while other processes use the database, and after a crash."""

from __future__ import annotations

import errno
import os
import sqlite3
import subprocess
import sys
import types
from contextlib import closing
from pathlib import Path

import pytest

import mnemocore.agent_memory.erasure as erasure
from mnemocore.agent_memory import MemoryScope, StorageError, SyncAgentMemory
from mnemocore.agent_memory.proposal_queue import PersistentProposalQueue

SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a")
MARKER = "XYLOPHONEMARKER"

_IDLE_CLIENT = """
import sqlite3, sys
from mnemocore.agent_memory import MemoryScope, SyncAgentMemory
memory = SyncAgentMemory.open(
    sys.argv[1], scope=MemoryScope(tenant_id="t", user_id="u", agent_id="a")
)
memory.list()
sidecar = sqlite3.connect(sys.argv[1] + ".hybrid.db")
sidecar.execute("SELECT count(*) FROM sqlite_master").fetchall()
print("ready", flush=True)
sys.stdin.readline()
print(len(memory.list()), flush=True)
memory.remember("written after the erasure")
"""


def _create_sidecar(db: Path) -> None:
    with closing(sqlite3.connect(f"{db}.hybrid.db")) as sidecar, sidecar:
        sidecar.execute(
            "CREATE TABLE graph_nodes(scope_key TEXT, memory_id TEXT, note TEXT)"
        )
        sidecar.execute(
            "INSERT INTO graph_nodes SELECT ?, 'x', ?", (SCOPE.scope_key, "kept")
        )


def _bytes_on_disk(directory: Path) -> bytes:
    return b"".join(
        p.read_bytes() for p in directory.iterdir() if not p.name.endswith(".lock")
    )


def test_erase_succeeds_while_another_process_has_the_database_open(
    tmp_path: Path,
) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        target = memory.remember(f"{MARKER} about the merger").id
        memory.remember("an unrelated note")
        _create_sidecar(db)
        with subprocess.Popen(
            [sys.executable, "-c", _IDLE_CLIENT, str(db)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as client:
            assert client.stdout is not None
            assert client.stdout.readline().strip() == "ready"
            receipt = memory.erase([target])
            assert receipt.erased_count == 1
            assert MARKER.encode() not in _bytes_on_disk(tmp_path)
            out, _ = client.communicate("\n", timeout=60)
            assert out.strip() == "1"
            assert client.returncode == 0
        assert {m.content for m in memory.list()} == {
            "an unrelated note",
            "written after the erasure",
        }
        assert memory.verify_chain().valid and memory.verify_commitments().valid


def test_overwrite_replaces_content_and_old_bytes(tmp_path: Path) -> None:
    old, new = tmp_path / "old.db", tmp_path / "new.db"
    for path, text, rows in ((old, MARKER, 500), (new, "clean", 3)):
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL" if path == old else "SELECT 1")
            connection.execute("CREATE TABLE notes(content TEXT)")
            connection.executemany(
                "INSERT INTO notes VALUES (?)", [(f"{text} {i}",) for i in range(rows)]
            )
    with closing(sqlite3.connect(old)) as reader:
        assert reader.execute("SELECT count(*) FROM notes").fetchone() == (500,)
        erasure._overwrite_database(new, old)
        assert reader.execute("SELECT count(*) FROM notes").fetchone() == (3,)
        assert MARKER.encode() not in _bytes_on_disk(tmp_path)


def test_overwrite_gives_up_when_the_file_stays_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old, new = tmp_path / "old.db", tmp_path / "new.db"
    for path in (old, new):
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("CREATE TABLE notes(content TEXT)")
    monkeypatch.setattr(erasure, "_OVERWRITE_TIMEOUT_SECONDS", 0.2)
    with closing(sqlite3.connect(old, isolation_level=None)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        with pytest.raises(StorageError, match="in use by another program"):
            erasure._overwrite_database(new, old)


@pytest.mark.parametrize("trigger", ["open", "erase"])
def test_leftovers_of_a_killed_erasure_are_removed(
    tmp_path: Path, trigger: str
) -> None:
    db = tmp_path / "m.db"
    token = "0123456789abcdef" * 2
    leftovers = [
        tmp_path / f".m.db.erase-{token}.tmp",
        tmp_path / f".m.db.erase-{token}.tmp-journal",
        tmp_path / f".m.db.erase-proposals-{token}.tmp",
        tmp_path / f".m.db.hybrid.db.erase-{token}.tmp",
    ]
    unrelated = [
        tmp_path / f".other.db.erase-{token}.tmp",
        tmp_path / ".m.db.erase-notes.tmp",
        tmp_path / "m.db.backup",
    ]
    memory = SyncAgentMemory.open(db, scope=SCOPE)
    target = memory.remember("short-lived").id
    for path in (*leftovers, *unrelated):
        path.write_text(MARKER, encoding="utf-8")
    if trigger == "erase":
        memory.erase([target])
    else:
        SyncAgentMemory.open(db, scope=SCOPE).close()
    memory.close()
    assert not [p.name for p in leftovers if p.exists()]
    assert all(p.exists() for p in unrelated)


def _deep_database(root: Path, length: int) -> Path:
    """A database path of *length* characters, made long by its folders."""
    folder = os.fspath(root)
    while (missing := length - len(folder) - len("/m.db")) > 0:
        # A folder name needs a separator and a character, so leave room for both.
        part = missing - 1 if missing <= 51 else min(50, missing - 3)
        folder = os.path.join(folder, "d" * part)
    os.makedirs(folder, exist_ok=True)
    return Path(folder) / "m.db"


@pytest.mark.parametrize("length", [206, 210, 235])
def test_erase_works_wherever_the_database_opens(tmp_path: Path, length: int) -> None:
    """Windows allows 260 characters, and the temporary names are longer."""
    db = _deep_database(tmp_path.resolve(), length)
    assert len(str(db)) == length
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        target = memory.remember(f"{MARKER} about the merger").id
        memory.remember("an unrelated note")
        _create_sidecar(db)
        queue = PersistentProposalQueue.for_memory(memory)
        queue.submit(SCOPE, content=f"{MARKER} as a proposal")
        assert queue.erase_proposals(SCOPE) == 1
        assert memory.erase([target]).erased_count == 1
        assert [m.content for m in memory.list()] == ["an unrelated note"]
        assert memory.verify_chain().valid
    assert MARKER.encode() not in _bytes_on_disk(db.parent)

    # What a killed erasure leaves there is found again, too.
    leftover = erasure._temporary_copy_path(db)
    leftover.write_text(MARKER, encoding="utf-8")
    SyncAgentMemory.open(db, scope=SCOPE).close()
    assert not leftover.exists()


@pytest.mark.parametrize(
    "name", ["m" * 220 + ".db", "记忆" * 40 + ".db"], ids=["ascii", "chinese"]
)
def test_temporary_copies_of_a_long_file_name_can_be_made_and_found(
    tmp_path: Path, name: str
) -> None:
    """A file name holds 255 characters on Windows and 255 bytes on Linux."""
    db = tmp_path / name
    copies = [
        erasure._temporary_copy_path(path)
        for path in (db, tmp_path / f"{name}.hybrid.db")
    ]
    for copy in copies:
        assert len(os.fsencode(f"{copy.name}-journal")) <= 255
        copy.write_text(MARKER, encoding="utf-8")
    other = erasure._temporary_copy_path(tmp_path / f"n{name}")
    other.write_text("another database", encoding="utf-8")

    erasure.remove_stale_erasure_files(db)
    assert not any(copy.exists() for copy in copies)
    assert other.exists()


def test_erase_with_a_long_file_name_outside_ascii(tmp_path: Path) -> None:
    db = tmp_path / ("记" * 75 + ".db")
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        target = memory.remember(f"{MARKER} about the merger").id
        assert memory.erase([target]).erased_count == 1
    assert MARKER.encode() not in _bytes_on_disk(tmp_path)


def test_sidecar_failure_leaves_the_main_database_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "m.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        target = memory.remember("still here").id
        _create_sidecar(db)

        def _refuse(sidecar_path: Path, tmp_sidecar: Path) -> None:
            raise StorageError("sidecar is busy")

        monkeypatch.setattr(erasure, "_finalize_hybrid_sidecar_scrub", _refuse)
        with pytest.raises(StorageError, match="sidecar is busy"):
            memory.erase([target])
        assert memory.get(target).content == "still here"


def test_windows_lock_polls_often_and_reports_a_lock_that_stays_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []
    clock = {"now": 0.0}
    failures = {"left": 6}

    def _sleep(seconds: float) -> None:
        waits.append(seconds)
        clock["now"] += seconds

    def _locking(_fd: int, _mode: int, _count: int) -> None:
        if failures["left"]:
            failures["left"] -= 1
            raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setitem(
        sys.modules, "msvcrt", types.SimpleNamespace(LK_NBLCK=2, locking=_locking)
    )
    monkeypatch.setattr(
        erasure,
        "time",
        types.SimpleNamespace(sleep=_sleep, monotonic=lambda: clock["now"]),
    )
    erasure._msvcrt_lock_byte(3)
    assert len(waits) == 6 and max(waits) < 0.05

    failures["left"] = 10**9
    with pytest.raises(OSError) as caught:
        erasure._msvcrt_lock_byte(3)
    assert caught.value.errno == errno.EDEADLK
    assert os.strerror(errno.EDEADLK) in str(caught.value)


def test_windows_lock_retry_stops_at_wall_time_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 0.0}
    attempts = {"count": 0}

    def _poll(_fd: int) -> None:
        attempts["count"] += 1
        clock["now"] += erasure._LOCK_POLL_SECONDS
        raise OSError(errno.EDEADLK, os.strerror(errno.EDEADLK))

    class _Handle:
        def seek(self, _offset: int) -> None:
            pass

        def fileno(self) -> int:
            return 3

    monkeypatch.setattr(erasure, "_msvcrt_lock_byte", _poll)
    monkeypatch.setattr(
        erasure,
        "time",
        types.SimpleNamespace(sleep=lambda _s: None, monotonic=lambda: clock["now"]),
    )
    with pytest.raises(OSError) as caught:
        erasure._acquire_windows_lock(_Handle())  # type: ignore[arg-type]
    assert caught.value.errno == errno.EDEADLK
    assert attempts["count"] == 1


def test_overwrite_reports_truncating_checkpoint_on_busy_reader(tmp_path: Path) -> None:
    old, new = tmp_path / "old.db", tmp_path / "new.db"
    for path, rows in ((old, 10), (new, 1)):
        with closing(sqlite3.connect(path)) as connection, connection:
            if path == old:
                connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("CREATE TABLE notes(content TEXT)")
            connection.executemany(
                "INSERT INTO notes VALUES (?)", [(f"row {i}",) for i in range(rows)]
            )
    with closing(sqlite3.connect(old, isolation_level=None)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM notes").fetchone()
        with pytest.raises(StorageError, match="wal_checkpoint\\(TRUNCATE\\)"):
            erasure._overwrite_database(new, old)

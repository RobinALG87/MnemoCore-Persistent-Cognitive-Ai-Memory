"""The command line takes the short ids that search and the hook print."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from mnemocore.agent_memory import MemoryScope, SyncAgentMemory, sqlite_writes
from mnemocore.cli.memory_ids import tidy
from mnemocore.cli.v3_cli import main

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
OTHER = MemoryScope(
    tenant_id="local", user_id="default", agent_id="default", project_id="shop"
)


def _run(db: Path, *words: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(["--db", str(db), *words], stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def _json(db: Path, *words: str) -> Any:
    code, output, errors = _run(db, "--json", *words)
    assert code == 0, errors
    return json.loads(output)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


def _save(db: Path, text: str, scope: MemoryScope = SCOPE) -> str:
    with SyncAgentMemory.open(db, scope=scope) as memory:
        return memory.remember(text, kind="fact").id


def _save_as(db: Path, *keys: str) -> None:
    """Store one memory under each of *keys*, as an import can."""
    ids = iter([value for i, key in enumerate(keys) for value in (key, f"{i:032x}")])
    with (
        patch.object(
            sqlite_writes, "uuid4", side_effect=lambda: SimpleNamespace(hex=next(ids))
        ),
        SyncAgentMemory.open(db, scope=SCOPE) as memory,
    ):
        for number, key in enumerate(keys):
            assert memory.remember(f"Secret text {number}", kind="fact").id == key


@pytest.mark.parametrize(
    "typed", ["{0}", " {0} ", "'{0}'", '"{0}"', "[{0}]", "({0}),", "`{0}`", "<{0}>"]
)
def test_what_stands_around_an_id_is_ignored(db: Path, typed: str) -> None:
    key = _save(db, "The port of Kiln is 80.")
    for word in (key, key[:8], key[:8].upper(), key[:12]):
        assert _json(db, "get", typed.format(word))["id"] == key


def test_every_command_takes_a_short_id(db: Path) -> None:
    first = _save(db, "The port of Kiln is 80.")
    other = _save(db, "The oven is red.")
    a, b = first[:8], other[:8]
    derived = _json(db, "remember", "Kiln needs a port.", "--source", a)["id"]

    assert _run(db, "history", a)[0] == 0
    assert derived in _run(db, "trace-downstream", a)[1]
    assert f"{first}: available=True" in _run(db, "observe-inputs", a)[1]
    preview = _run(db, "suggest-update", "It is 90.", "--previous-id", a)
    assert preview[0] == 0 and first in preview[1]
    assert _run(db, "revalidate", derived[:8])[0] == 0
    assert _run(db, "relation", "add", a, b, "heats")[0] == 0
    assert other in _run(db, "relation", "timeline", "--memory-id", a)[1]
    assert _json(db, "quarantine", b, "--reason", "x")["status"] == "quarantined"
    assert _json(db, "restore", b)["status"] == "active"
    assert _json(db, "forget", b)["status"] == "forgotten"
    third = _save(db, "The port of Kiln is 90.")
    assert _run(db, "supersede", a, "--replacement-id", third[:8])[0] == 0
    assert _json(db, "get", a)["status"] == "superseded"


def test_a_short_id_of_another_scope_is_unknown(db: Path) -> None:
    _save(db, "Something here.")
    key = _save(db, "The shop sells kilns.", scope=OTHER)
    code, output, errors = _run(db, "get", key[:8])
    assert (code, output) == (1, "")
    assert "was not found in this scope" in errors
    assert key not in errors and "sells" not in errors


@pytest.mark.parametrize("count", [2, 7])
def test_an_ambiguous_short_id_lists_the_candidates(db: Path, count: int) -> None:
    keys = [f"abcdef12{number}{'0' * 23}" for number in range(count)]
    _save_as(db, *keys)
    code, output, errors = _run(db, "forget", "ABCDEF12")
    assert (code, output) == (1, "")
    assert "'abcdef12' is the start of several ids" in errors
    assert [key for key in keys if f"  {key} [fact 20" in errors] == keys[:5]
    assert ("  ..." in errors) == (count > 5)
    assert "Secret" not in errors
    assert _json(db, "forget", keys[1][:9])["id"] == keys[1]
    assert _json(db, "get", keys[0])["status"] == "active"


def test_an_imported_id_is_found_as_it_was_typed(db: Path) -> None:
    """Such an id can look like a short one with something around it."""
    _save_as(db, "Note.7.", "Abcdef12", "abcdef12" + "0" * 24, "abcdef12")
    for key in ("Note.7.", "Abcdef12", "abcdef12"):
        assert _json(db, "get", key)["id"] == key


def test_erase_keeps_asking_for_the_full_id(db: Path) -> None:
    key = _save(db, "The port of Kiln is 80.")
    for words in (["erase", key[:8]], ["erase", key[:8], "--yes"]):
        code, output, errors = _run(db, *words)
        assert (code, output) == (1, "")
        assert "needs each id in full" in errors and "'mnemocore list'" in errors
    assert _run(db, "erase", f" [{key.upper()}] ", "--yes")[0] == 0
    assert _run(db, "get", key)[0] == 1


def test_erase_takes_an_imported_id_as_it_was_typed(db: Path) -> None:
    """Ignoring case must not lead to the other one of two imported ids."""
    lower, upper = "abcdef12" * 4, "ABCDEF12" * 4
    _save_as(db, lower, upper, "Note-7")
    assert _run(db, "erase", upper, "Note-7", "--yes")[0] == 0
    assert _json(db, "get", lower)["status"] == "active"
    assert _run(db, "get", "Note-7")[0] == 1


@pytest.mark.parametrize("typed", ["abc", "nothing", "abcdef12", "\u00e5", "\ud800"])
def test_an_unknown_id_is_named_as_it_was_typed(db: Path, typed: str) -> None:
    _save(db, "Something here.")
    code, output, errors = _run(db, "get", typed)
    assert (code, output) == (1, "")
    if typed.isascii():
        assert f"'{typed}' was not found in this scope" in errors
        assert ("at least 8 characters" in errors) == (typed == "abc")


@pytest.mark.parametrize(
    ("typed", "meant"),
    [
        ("  'ABCDEF12' ", "abcdef12"),
        ("[abcdef12],", "abcdef12"),
        ("Note-7", "Note-7"),
        ("ABC", "ABC"),
        ("", ""),
    ],
)
def test_tidy(typed: str, meant: str) -> None:
    assert tidy(typed) == meant

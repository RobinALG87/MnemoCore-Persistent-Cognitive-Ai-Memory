"""The command names, the top-level help, and where the database lives by default."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

import mnemocore
from mnemocore import _paths
from mnemocore.cli import v3_cli
from mnemocore.mcp import v3_stdio

SRC = str(Path(mnemocore.__file__).resolve().parents[1])


def _commands() -> set[str]:
    action = next(a for a in v3_cli.build_parser()._actions if a.dest == "command")
    return set(action.choices or ())


def test_every_command_is_in_exactly_one_help_group() -> None:
    grouped = [name for _, names in v3_cli._COMMAND_GROUPS for name in names]
    assert sorted(grouped) == sorted(_commands())
    assert set(v3_cli._COMMAND_HINTS.values()) <= _commands()
    assert not set(v3_cli._COMMAND_HINTS) & _commands()


@pytest.mark.parametrize(
    ("typed", "meant"), [("search", "recall"), ("serve", "mcp"), ("recal", "recall")]
)
def test_an_unknown_command_names_the_right_one(
    typed: str, meant: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stop:
        v3_cli.build_parser().parse_args([typed, "x"])
    assert stop.value.code == 2
    assert f"Did you mean '{meant}'?" in capsys.readouterr().err


@pytest.mark.parametrize(
    "module", ["mnemocore", "mnemocore.cli.v3_cli", "mnemocore.mcp.v3_stdio"]
)
def test_modules_answer_version(module: str, tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-m", module, "--version"],
        env={**os.environ, "PYTHONPATH": SRC},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert mnemocore.__version__ in done.stdout
    assert not list(tmp_path.iterdir())


def test_default_database_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(_paths.DB_PATH_ENV, raising=False)
    home = str(Path(_paths.DEFAULT_DB_PATH).expanduser())
    assert _paths.resolve_db_path(None) == (home, None)

    (tmp_path / _paths.OLD_DEFAULT_DB_PATH).write_bytes(b"")
    path, note = _paths.resolve_db_path(None)
    assert path == _paths.OLD_DEFAULT_DB_PATH
    assert note is not None and "10.0" in note

    monkeypatch.setenv(_paths.DB_PATH_ENV, "~/other.db")
    assert _paths.resolve_db_path(None) == (os.path.expanduser("~/other.db"), None)
    assert _paths.resolve_db_path("named.db") == ("named.db", None)
    monkeypatch.setenv(_paths.DB_PATH_ENV, "")
    assert _paths.resolve_db_path(None)[0] == _paths.OLD_DEFAULT_DB_PATH


def test_a_read_leaves_no_file_in_the_working_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work, home = tmp_path / "work", tmp_path / "home"
    work.mkdir()
    home.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv(_paths.DB_PATH_ENV, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    out, err = io.StringIO(), io.StringIO()
    assert v3_cli.main(["list"], stdout=out, stderr=err) == 1
    assert not list(home.iterdir()), "list never creates a database"
    assert v3_cli.main(["recall", "port"], stdout=out, stderr=err) == 0
    assert not list(work.iterdir())
    assert (home / ".mnemocore" / "memory.db").is_file()
    assert v3_stdio.DEFAULT_DB_PATH == _paths.DEFAULT_DB_PATH


def test_a_shortened_option_never_opens_a_permission(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for parser, argv in (
        (v3_cli.build_parser(), ["export", "--all"]),
        (v3_cli.build_parser(), ["import", "bundle.json", "--allow-s"]),
        (v3_stdio.build_parser(), ["--allow-w"]),
    ):
        with pytest.raises(SystemExit) as stop:
            parser.parse_args(argv)
        assert stop.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err

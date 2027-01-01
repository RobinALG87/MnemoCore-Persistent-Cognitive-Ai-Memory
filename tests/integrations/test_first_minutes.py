"""What a new user sees: no arguments, no database yet, and how to connect a client."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace

import pytest

import mnemocore
from mnemocore import _paths
from mnemocore.cli import setup_client, v3_cli

SRC = str(Path(mnemocore.__file__).resolve().parents[1])


def _run(*words: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = v3_cli.main(list(words), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty home, and an empty working folder that is entered."""
    work, folder = tmp_path / "work", tmp_path / "home"
    work.mkdir()
    folder.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv(_paths.DB_PATH_ENV, raising=False)
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.setenv("USERPROFILE", str(folder))
    return folder


def test_no_arguments_show_where_to_start(home: Path) -> None:
    code, output, errors = _run()
    assert (code, errors) == (0, "")
    assert "made when the first memory is saved" in output
    assert str(home / ".mnemocore" / "memory.db") in output
    for command in ("remember", "recall", "setup", "doctor", "--help"):
        assert f"  mnemocore {command}" in output
    assert not list(home.iterdir())

    assert _run("remember", "The port of Kiln is 80.")[0] == 0
    assert "made when" not in _run()[1]
    Path(_paths.OLD_DEFAULT_DB_PATH).write_bytes(b"")
    assert "mnemocore adopt ./mnemocore_v3.db" in _run()[1]


def test_no_arguments_and_no_home(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_home(option: str | None) -> tuple[str, str | None]:
        raise ValueError("Could not determine home directory.")

    monkeypatch.setattr(v3_cli, "resolve_db_path", no_home)
    code, output, errors = _run()
    assert (code, output) == (1, "") and "home directory" in errors


def test_reading_before_the_first_save_names_the_next_step(home: Path) -> None:
    for words in (["list"], ["recall", "port"], ["stats"]):
        code, _, errors = _run(*words)
        assert code == 0
        assert "there are no memories" in errors and "mnemocore remember" in errors
    for words in (["get", "abcdef12"], ["verify"], ["repair"]):
        code, output, errors = _run(*words)
        assert (code, output) == (1, "")
        assert "there is no database at" in errors and "mnemocore remember" in errors
    code, output, _ = _run("doctor")
    assert code == 0
    assert "mnemocore remember" in output and "mnemocore setup" in output
    assert "None" not in output
    assert not list(home.iterdir())


def test_a_named_database_that_is_missing_is_a_wrong_path(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, _, errors = _run("--db", "wrong.db", "list")
    assert code == 1
    assert "that --db names does not exist: wrong.db" in errors
    assert "Check the path" in _run("--db", "wrong.db", "recall", "x")[2]
    monkeypatch.setenv(_paths.DB_PATH_ENV, "wrong.db")
    assert "that MNEMOCORE_DB names does not exist" in _run("list")[2]
    assert not list(Path().iterdir())


def test_a_created_database_is_named_once(home: Path) -> None:
    code, output, errors = _run("--json", "remember", "The port of Kiln is 80.")
    assert code == 0 and json.loads(output)["status"] == "active"
    assert (
        errors == f"Note: created the database {home / '.mnemocore' / 'memory.db'}.\n"
    )
    assert _run("remember", "The oven is red.")[2] == ""


def test_a_server_started_by_hand_says_what_it_waits_for(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(v3_cli.v3_stdio, "main", lambda *_, **__: 0)
    for terminal in (True, False):
        stdin = SimpleNamespace(isatty=lambda answer=terminal: answer)
        monkeypatch.setattr(sys, "stdin", stdin)
        code, output, errors = _run("mcp")
        assert (code, output) == (0, "")
        assert ("waits for a client" in errors) == terminal
    monkeypatch.setattr(sys, "stdin", None)
    assert _run("mcp")[0] == 0


def _entry(*words: str) -> dict[str, object]:
    code, output, errors = _run("--json", "setup", *words)
    assert (code, errors) == (0, "")
    return json.loads(output)


def test_setup_writes_nothing_and_names_every_client(home: Path) -> None:
    code, output, errors = _run("setup")
    assert (code, errors) == (0, "")
    assert output.startswith("Nothing was changed.")
    assert 'claude mcp add -s user mnemocore "--" ' in output
    assert 'codex mcp add mnemocore "--" ' in output
    assert "~/.cursor/mcp.json" in output and "~/.gemini/settings.json" in output
    assert "Without --allow-write the agent can only read" in output
    assert not list(home.iterdir()) and not list(Path().iterdir())
    for client, other in (("cursor", "claude mcp"), ("claude-code", "Cursor")):
        assert other not in _run("setup", client)[1]
    with pytest.raises(SystemExit):
        _run("setup", "emacs")


def test_setup_prints_json_that_a_client_can_read(home: Path) -> None:
    output = _run("setup", "gemini")[1]
    config = json.loads(output[output.index("{") : output.rindex("}") + 1])
    assert config == {"mcpServers": {"mnemocore": _entry()}}


def test_setup_keeps_the_memory_that_was_named(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = _entry()["args"]
    assert default[-3:] == ["mcp", "--allow-write", "--admission=strict"]
    named = _entry("--db", "my notes.db", "--workspace", "shop", "--agent", "b")
    path = (Path() / "my notes.db").resolve().as_posix()
    assert named["args"][-6:] == [
        "mcp",
        f"--db={path}",
        "--agent=b",
        "--workspace=shop",
        "--allow-write",
        "--admission=strict",
    ]
    assert f'"--db={path}"' in _run("--db", "my notes.db", "setup", "codex")[1] or (
        os.name != "nt"
    )
    monkeypatch.setenv(_paths.DB_PATH_ENV, "other.db")
    assert any("other.db" in str(word) for word in _entry()["args"])


def test_setup_prints_a_path_as_it_is(home: Path) -> None:
    """The filter for stored text drops and rewrites characters of such a name."""
    name = "m\u00b2\uff08new\uff09 \u2764\ufe0f.db"
    assert f"/{name}" in _run("--db", name, "setup", "codex")[1]


@pytest.mark.skipif(os.name != "nt", reason="shlex quotes the words elsewhere")
def test_the_printed_command_survives_both_shells_of_windows(home: Path) -> None:
    named = ("--db", "R&D;O'Neil(x)^y.db", "--workspace", "a b")
    entry = _entry(*named)
    output = _run(*named, "setup", "codex")[1]
    (line,) = (x for x in output.splitlines() if "codex mcp add" in x)
    printed = line.strip().removeprefix("codex ")
    echo = Path("echo.py")
    echo.write_text("import sys; print(sys.argv[1:])", encoding="utf-8")
    client = f'"{Path(sys.executable).as_posix()}" echo.py'
    # npm installs a client as a script like this one.
    Path("client.ps1").write_text(f"& {client} $args", encoding="utf-8")
    powershell = "powershell -NoProfile -ExecutionPolicy Bypass -Command".split()
    expected = ["mcp", "add", "mnemocore", "--", entry["command"], *entry["args"]]
    for shell in (
        f'cmd /d /s /c "{client} {printed}"',
        [*powershell, f"& {client} {printed}"],
        [*powershell, f"./client.ps1 {printed}"],
    ):
        done = subprocess.run(shell, capture_output=True, text=True, timeout=120)
        assert done.stdout.strip() == str(expected), done


def test_setup_names_this_installation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    python = Path(sys.executable).as_posix()
    assert setup_client._own_command() == [python, "-I", "-m", "mnemocore"]
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "archive-v0" / "x"))
    version = mnemocore.__version__
    # The same words as in the plugins and the README.
    assert " ".join(setup_client._own_command()) == (
        f"uvx --from mnemocore=={version} python -I -m mnemocore"
    )


def test_an_installation_for_one_user_is_started_by_its_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = sysconfig.get_preferred_scheme("user")
    there = Path(sysconfig.get_path("purelib", user)) / "mnemocore" / "cli" / "x.py"
    monkeypatch.setattr(setup_client, "__file__", str(there))
    (script,) = setup_client._own_command()
    assert Path(script).parent == Path(sysconfig.get_path("scripts", user))
    assert Path(script).stem == "mnemocore"


def test_the_printed_command_starts_a_server(tmp_path: Path) -> None:
    """Without -I here, because the source under test is found by PYTHONPATH."""
    entry = _entry("--db", str(tmp_path / "with space" / "m.db"))
    words = [str(entry["command"]), *(w for w in entry["args"] if w != "-I")]
    hello = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "t", "version": "1"},
        },
    }
    done = subprocess.run(
        words,
        input=json.dumps(hello) + "\n",
        env={**os.environ, "PYTHONPATH": SRC},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert json.loads(done.stdout.splitlines()[0])["id"] == 1, done.stderr

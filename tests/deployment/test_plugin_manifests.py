"""What the plugins and example configurations start, and that they agree.

Everything that is shipped must open the same database in the same scope, from any
folder, and a hook must never be able to reject a prompt.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import mnemocore
from mnemocore._paths import DB_PATH_ENV, resolve_db_path
from mnemocore.cli import v3_cli
from mnemocore.mcp import v3_stdio

ROOT = Path(__file__).resolve().parents[2]
CODEX = "plugins/codex/.codex-plugin/plugin.json"
PLUGINS = (
    "plugins/claude-code/.claude-plugin/plugin.json",
    CODEX,
    "plugins/cursor/.cursor-plugin/plugin.json",
    "gemini-extension.json",
)
HOOKS = {
    "plugins/claude-code/hooks/hooks.json": {"SessionStart", "UserPromptSubmit"},
    "plugins/codex/hooks/hooks.json": {"SessionStart", "UserPromptSubmit"},
    "hooks/hooks.json": {"BeforeAgent"},
    "integrations/claude_code/recall-hook.example.json": {"UserPromptSubmit"},
    "integrations/claude_code/session-brief-hook.example.json": {"SessionStart"},
    "integrations/codex/recall-hook.example.json": {"UserPromptSubmit"},
}
SERVERS = (
    "plugins/claude-code/.claude-plugin/plugin.json",
    CODEX,
    "plugins/cursor/mcp.json",
    "gemini-extension.json",
    "integrations/claude_code/mcp_config.json",
)
# Assisted review needs a named project, so its example names one.
REVIEW_EXAMPLE = "integrations/claude_code/mcp.review.example.json"
MARKETPLACES = (".claude-plugin/marketplace.json", ".agents/plugins/marketplace.json")
SHIPPED = {*PLUGINS, *HOOKS, *SERVERS, *MARKETPLACES, "server.json", "smithery.yaml"}
EVENT_COMMANDS = {
    "SessionStart": "session-brief",
    "UserPromptSubmit": "recall-hook",
    "BeforeAgent": "recall-hook",
}
RUN = re.compile(r"(?:uvx (?P<uv>.*?)python -I -m )?mnemocore (?P<words>.+); exit 0")


def _read(path: str) -> Any:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _hooks(path: str) -> Iterator[tuple[str, dict[str, Any]]]:
    for event, entries in _read(path)["hooks"].items():
        for entry in entries:
            for hook in entry["hooks"]:
                yield event, hook


def _server(path: str) -> tuple[str, list[str]]:
    (server,) = _read(path)["mcpServers"].values()
    return server["command"], server["args"]


def test_every_version_is_that_of_the_package() -> None:
    version = mnemocore.__version__
    found = {path: _read(path)["version"] for path in (*PLUGINS, "server.json")}
    found["server.json package"] = _read("server.json")["packages"][0]["version"]
    for path in SHIPPED:
        text = (ROOT / path).read_text(encoding="utf-8")
        for number, pinned in enumerate(re.findall(r"mnemocore==([\w.]+)", text)):
            found[f"{path} pin {number}"] = pinned
    assert {path: v for path, v in found.items() if v != version} == {}


@pytest.mark.parametrize("path", sorted(SHIPPED))
def test_no_manifest_names_a_database_or_a_scope(path: str) -> None:
    text = (ROOT / path).read_text(encoding="utf-8")
    assert not re.search(r"memory\.db|mnemocore_v3\.db|PROJECT_DIR|\$HOME|~/", text)
    if path not in ("server.json", "smithery.yaml"):
        assert not re.search(r"--(db|tenant|user|agent|workspace)\b", text)
        assert (DB_PATH_ENV in text) == (path == CODEX)


def test_codex_hands_the_named_database_to_the_server() -> None:
    # Codex gives its hooks the whole environment, but a server only what is listed.
    # Without this, MNEMOCORE_DB would move the hooks to a file the server never reads,
    # and MNEMOCORE_TIMEZONE would split the hook clock from the server clock.
    (server,) = _read(CODEX)["mcpServers"].values()
    assert server["env_vars"] == [DB_PATH_ENV, "MNEMOCORE_TIMEZONE"]
    assert "env" not in server


def test_the_registry_entries_offer_a_database_without_a_default() -> None:
    (package,) = _read("server.json")["packages"]
    for argument in package["packageArguments"]:
        assert argument["isRequired"] is False
        assert not {"default", "value"} & set(argument)
    smithery = (ROOT / "smithery.yaml").read_text(encoding="utf-8")
    assert re.findall(r"^\s*default: (.*)$", smithery, re.M) == ["false"]
    assert "||" not in smithery, "a fallback in the script is a default too"


@pytest.mark.parametrize("path", sorted({*SERVERS, REVIEW_EXAMPLE}))
def test_a_server_starts_read_only(path: str) -> None:
    command, arguments = _server(path)
    if command == "uvx":
        # -I keeps a mnemocore folder, or a json.py, of the open project from running.
        assert arguments[0] == "--from"
        assert arguments[2:7] == ["python", "-I", "-m", "mnemocore", "mcp"]
    else:
        assert command == "mnemocore-mcp"
    parsed = _server_options(path)
    assert parsed.allow_write is False and parsed.allow_export is False


def _server_options(path: str, *, allow_write: str = "false") -> Any:
    command, arguments = _server(path)
    options = arguments[7:] if command == "uvx" else arguments
    return v3_stdio.build_parser().parse_args(
        [o.replace("${user_config.allow_write}", allow_write) for o in options]
    )


def test_the_setting_of_the_claude_plugin_turns_saving_on() -> None:
    path = "plugins/claude-code/.claude-plugin/plugin.json"
    setting = _read(path)["userConfig"]["allow_write"]
    assert setting["type"] == "boolean" and setting["default"] is False
    assert _server_options(path, allow_write="true").allow_write is True
    for other in {*SERVERS} - {path}:
        assert "allow-write" not in (ROOT / other).read_text(encoding="utf-8")


@pytest.mark.parametrize("path", sorted(HOOKS))
def test_a_hook_cannot_reject_a_prompt(path: str) -> None:
    found = list(_hooks(path))
    assert {event for event, _ in found} == HOOKS[path]
    for event, hook in found:
        # With "args" there is no shell, and so nothing that runs "exit 0".
        assert set(hook) <= {"type", "command", "timeout", "name"}
        assert hook["type"] == "command"
        seconds = hook["timeout"] / (1000 if event == "BeforeAgent" else 1)
        # A search may have to wait for a large write; after this the prompt is sent.
        assert 0 < seconds <= (10 if event == "SessionStart" else 30)
        match = RUN.fullmatch(hook["command"])
        assert match is not None, hook["command"]
        assert match["words"] == EVENT_COMMANDS[event]
        if match["uv"] is not None:
            # A download would hold up the prompt; the server fetches the package.
            assert match["uv"].startswith("--offline --from mnemocore==")


def test_the_plugins_find_their_hooks() -> None:
    codex = _read(CODEX)
    assert (ROOT / "plugins/codex" / codex["hooks"]).is_file()
    # Claude Code and Gemini CLI read hooks/hooks.json without being told.
    assert "hooks" not in _read("plugins/claude-code/.claude-plugin/plugin.json")


@pytest.mark.parametrize("path", MARKETPLACES)
def test_a_marketplace_leads_to_a_plugin_of_that_name(path: str) -> None:
    (entry,) = _read(path)["plugins"]
    source = entry["source"]
    folder = ROOT / (source if isinstance(source, str) else source["path"])
    (manifest,) = folder.glob(".*-plugin/plugin.json")
    assert json.loads(manifest.read_text(encoding="utf-8"))["name"] == entry["name"]
    assert "version" not in entry, "the plugin's own version would be ignored"


def test_the_old_manifests_in_the_root_are_gone() -> None:
    for path in (".claude-plugin/plugin.json", ".codex-plugin/plugin.json"):
        assert not (ROOT / path).exists()


def test_the_source_archive_holds_every_manifest() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = text.split("[tool.hatch.build.targets.sdist]", 1)[1].split("]\n", 1)[0]
    included = re.findall(r'^\s*"(/[^"]+)"', section, re.M)
    assert included
    for path in {*SHIPPED, REVIEW_EXAMPLE}:
        assert any(
            f"/{path}" == pattern
            or (pattern.endswith("/") and f"/{path}".startswith(pattern))
            for pattern in included
        ), path


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project with old database files in it, in a home of its own."""
    folder = tmp_path / "project"
    (folder / "src").mkdir(parents=True)
    for place in (folder, folder / "src"):
        for name in ("mnemocore_v3.db", "memory.db"):
            (place / name).write_bytes(b"planted")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.delenv(DB_PATH_ENV, raising=False)
    return folder


def _opened(options: Any) -> tuple[str, tuple[str | None, ...]]:
    """Return the database file and the scope that parsed *options* lead to here."""
    scope = (
        options.tenant or "local",
        options.user or "default",
        options.agent or "default",
        options.workspace,
    )
    return os.path.abspath(resolve_db_path(options.db)[0]), scope


def _everything_shipped() -> dict[str, Any]:
    parse = v3_cli.build_parser().parse_args
    found = {path: _server_options(path) for path in SERVERS}
    found["command line"] = parse(["recall", "port"])
    found["mnemocore-mcp"] = v3_stdio.build_parser().parse_args([])
    for path in HOOKS:
        for event, hook in _hooks(path):
            match = RUN.fullmatch(hook["command"])
            assert match is not None
            found[f"{path} {event}"] = parse(match["words"].split())
    return found


def test_everything_opens_the_same_database_from_any_folder(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = {}
    for place in (project, project / "src"):
        monkeypatch.chdir(place)
        for name, options in _everything_shipped().items():
            opened[f"{place.name}: {name}"] = _opened(options)
    expected = (
        str(tmp_path / "home" / ".mnemocore" / "memory.db"),
        ("local", "default", "default", None),
    )
    assert {name: at for name, at in opened.items() if at != expected} == {}
    assert len(opened) == 2 * (len(SERVERS) + 2 + 8)


def test_the_review_example_differs_in_its_project_only(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project / "src")
    usual, review = (_opened(_server_options(p)) for p in (SERVERS[0], REVIEW_EXAMPLE))
    assert review[0] == usual[0]
    assert review[1] == (*usual[1][:3], "sample-project")


@pytest.mark.parametrize("shell", ["sh", "bash", "pwsh", "powershell"])
def test_a_program_that_fails_lets_the_prompt_through(shell: str) -> None:
    """Exit code 2 rejects a prompt, and uvx gives it when it cannot find a package."""
    program = shutil.which(shell)
    if program is None:
        pytest.skip(f"{shell} is not installed")
    (command,) = {
        hook["command"]
        for event, hook in _hooks("plugins/claude-code/hooks/hooks.json")
        if event == "UserPromptSubmit"
    }
    ending = command.removeprefix(command.split(";")[0])
    for failing in ("python -c 'raise SystemExit(2)'", "no-such-program-here"):
        done = subprocess.run(
            [program, "-c", failing + ending], capture_output=True, timeout=60
        )
        assert (done.returncode, done.stdout) == (0, b"")

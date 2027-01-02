"""Print how to connect a coding client to this memory. Nothing is written.

A client starts the server itself, and often sees neither the virtual environment nor
the ``PATH`` of the terminal that MnemoCore was installed in. So the lines name this
installation by its full path, which the documentation cannot do.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
import sysconfig
from pathlib import Path
from typing import Any

from mnemocore._version import __version__
from mnemocore.agent_memory.models import MemoryScope

_PLUGINS = (
    "https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/"
    "blob/main/docs/AGENT_MEMORY_INTEGRATIONS.md#2-plugins"
)
#: Clients that take a command, and clients that take a JSON file. In PowerShell, a
#: client that npm installed is a script, which does not get a ``--`` without quotes.
_COMMANDS = {
    "claude-code": ("Claude Code", 'claude mcp add -s user mnemocore "--"'),
    "codex": ("Codex", 'codex mcp add mnemocore "--"'),
}
_FILES = {
    "cursor": ("Cursor", "~/.cursor/mcp.json"),
    "gemini": ("Gemini CLI", "~/.gemini/settings.json"),
}
CLIENTS = (*_COMMANDS, *_FILES)


def _own_command() -> list[str]:
    """Return the words that start this installation from any folder.

    They start Python, not the ``mnemocore`` program: an installer makes that on this
    computer, without a signature, and Windows can refuse to run it.
    """
    # -I, because the client starts this in a project, whose files must not be imported.
    module = ["-I", "-m", "mnemocore"]
    if "archive-v0" in Path(sys.prefix).parts:
        # Started by uvx, which can clear this folder at any time.
        return ["uvx", "--from", f"mnemocore=={__version__}", "python", *module]
    user = sysconfig.get_preferred_scheme("user")
    packages = Path(sysconfig.get_path("purelib", user)).resolve()
    if Path(__file__).resolve().is_relative_to(packages):
        # -I does not see what is installed for one user only.
        name = "mnemocore.exe" if os.name == "nt" else "mnemocore"
        return [(Path(sysconfig.get_path("scripts", user)) / name).as_posix()]
    return [Path(sys.executable).as_posix(), *module]


def _server_words(
    args: argparse.Namespace, db_path: str, scope: MemoryScope, *, named: bool
) -> list[str]:
    """Return the command of the server, with the memory that *args* name."""
    words = [*_own_command(), "mcp"]
    if named:
        words.append(f"--db={Path(db_path).resolve().as_posix()}")
    words += [
        f"--{name}={value}"
        for name, value in (
            ("tenant", args.tenant),
            ("user", args.user),
            ("agent", args.agent),
            ("workspace", scope.project_id),
        )
        if value is not None
    ]
    return [*words, "--allow-write", "--admission=strict"]


def for_a_shell(words: list[str]) -> str:
    """Return *words* as a command line to paste, for cmd and PowerShell on Windows."""
    if os.name != "nt":
        return shlex.join(words)
    # list2cmdline minds spaces only. To a shell, & and ' and ( mean something too.
    return " ".join(
        word
        if re.fullmatch(r"[\w./\\:=~-]+", word)
        else '"' + word.replace('"', r"\"") + '"'
        for word in words
    )


def setup(
    args: argparse.Namespace, db_path: str, scope: MemoryScope, *, named: bool
) -> tuple[dict[str, Any], list[str]]:
    """Return the server entry, and the lines that explain where it goes.

    *named* says that the database is not the default one, which a client would use
    without being told.
    """
    words = _server_words(args, db_path, scope, named=named)
    entry = {"command": words[0], "args": words[1:]}
    lines = [f"Nothing was changed. To connect a client to {db_path}:", ""]
    for client in [args.client] if args.client else CLIENTS:
        if client in _COMMANDS:
            title, command = _COMMANDS[client]
            lines += [f"{title}: run", f"  {command} {for_a_shell(words)}", ""]
        else:
            title, file = _FILES[client]
            config = json.dumps({"mcpServers": {"mnemocore": entry}}, indent=2)
            lines += [f"{title}: add to {file}", config, ""]
    lines += [
        "Then start the client again and ask it to remember something.",
        "Without --allow-write the agent can only read, which is safer when text you "
        "do not trust could steer it.",
        f"To also get matching memories with each prompt, use a plugin: {_PLUGINS}",
    ]
    return entry, lines

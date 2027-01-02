"""What a hook command can settle before the search engine is imported.

A client runs ``recall-hook`` for every prompt, and importing the engine takes longer
than everything else it does. Most prompts name nothing to search for, and on a fresh
installation there is no database, so those two cases are answered here. This module
also knows the clients' events. It must stay cheap to import.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Sequence
from typing import NamedTuple

from mnemocore._paths import resolve_db_path

RECALL_HOOK = "recall-hook"
SESSION_BRIEF = "session-brief"
#: Claude Code and Codex take plain text for this event, Gemini CLI only JSON for its own.
EVENT = "UserPromptSubmit"
GEMINI_EVENT = "BeforeAgent"
_MAX_EVENT_BYTES = 16 * 1024 * 1024
#: Longer prompts are searched in parts, and a part can begin in the middle of a word.
_MAX_SETTLED_CHARS = 200
_ASCII_WORD = re.compile(r"[a-z0-9]+")


class Event(NamedTuple):
    """What a client sends: a name and a prompt, or "", and where the session is kept."""

    name: str
    prompt: str
    transcript: object = None


def read_event(event: bytes) -> Event:
    """Read the JSON that a client writes to the hook's stdin."""
    if len(event) > _MAX_EVENT_BYTES:
        raise ValueError(f"the event is larger than {_MAX_EVENT_BYTES} bytes")
    data = json.loads(event.decode("utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("expected the client's event as a JSON object on stdin")
    name, prompt = data.get("hook_event_name", EVENT), data.get("prompt")
    if name not in (EVENT, GEMINI_EVENT):
        return Event("", "")
    if not isinstance(prompt, str):
        return Event(name, "")
    text = prompt.encode("utf-8", "replace").decode("utf-8")
    return Event(name, text.replace("\0", " ").strip(), data.get("transcript_path"))


def as_reply(event: str, text: str) -> str:
    """Return *text* in the form that the client of *event* reads."""
    if event != GEMINI_EVENT:
        return text
    reply = {"hookEventName": event, "additionalContext": text}
    return json.dumps({"hookSpecificOutput": reply} if text else {}) + "\n"


def names_nothing(prompt: str) -> bool:
    """Whether no part of *prompt* has the two telling words that a search needs.

    "No" means only that the full rules have to decide: they know other languages,
    and letters outside ASCII that fold into two.
    """
    if len(prompt) > _MAX_SETTLED_CHARS or not prompt.isascii():
        return False
    from mnemocore.agent_memory.stopwords import DEFAULT_STOPWORDS

    words = set(_ASCII_WORD.findall(prompt.lower())) - DEFAULT_STOPWORDS
    return sum(len(word) > 1 for word in words) < 2


def _db_option(options: Sequence[str]) -> tuple[bool, str | None]:
    """Return whether *options* name at most a database, and which one."""
    if not options:
        return True, None
    if len(options) == 1 and options[0].startswith("--db="):
        return True, options[0].removeprefix("--db=")
    if len(options) == 2 and options[0] == "--db" and options[1][:1] != "-":
        return True, options[1]
    return False, None


def missing_note(db_path: str, purpose: str) -> str:
    return f"Note: no database at {db_path}; nothing to {purpose}.\n"


def settle(words: Sequence[str]) -> tuple[bool, bytes | None]:
    """Answer the hook command *words* if that takes no search.

    Returns whether it is answered, and the event if stdin had to be read for that.
    Wrong options and broken events are left to the command line and its messages.
    """
    understood, option = _db_option(words[1:])
    if not understood or words[0] not in (RECALL_HOOK, SESSION_BRIEF):
        return False, None
    try:
        db_path, _ = resolve_db_path(option)
    except ValueError:
        return False, None
    if db_path in ("", ":memory:") or os.path.isdir(db_path):
        return False, None
    missing = not os.path.isfile(db_path)
    if words[0] == SESSION_BRIEF:
        if missing:
            sys.stderr.write(missing_note(db_path, "brief"))
        return missing, None
    data = sys.stdin.buffer.read(_MAX_EVENT_BYTES + 1)
    try:
        event, prompt, _ = read_event(data)
    except (ValueError, RecursionError):
        return False, data
    if missing:
        sys.stderr.write(missing_note(db_path, "recall"))
    elif not names_nothing(prompt):
        return False, data
    sys.stdout.buffer.write(as_reply(event, "").encode("utf-8"))
    return True, data

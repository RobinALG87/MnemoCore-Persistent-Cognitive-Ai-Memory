"""The rule that finds the stored value a new memory probably replaces."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mnemocore.agent_memory import MemoryKind, MemoryRecord, MemoryScope
from mnemocore.agent_memory.earlier import (
    MAX_STATEMENT_CHARS,
    find_earlier_value,
    says_otherwise,
)

SCOPE = MemoryScope(user_id="robin", agent_id="codex", project_id="earlier")
START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _stored(*contents: str) -> list[MemoryRecord]:
    """Return records, each a day later than the one before."""
    return [
        MemoryRecord(
            id=f"{day:032x}",
            scope=SCOPE,
            kind=MemoryKind.FACT,
            content=content,
            observed_at=START + timedelta(days=day),
            created_at=START + timedelta(days=day),
        )
        for day, content in enumerate(contents)
    ]


def _earlier(content: str, *stored: str) -> str | None:
    found = find_earlier_value(content, _stored(*stored))
    return None if found is None else found.content


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("The api port of Zephyr is 8080.", "Zephyr api port is now 9443."),
        ("Backups of Orion run at 02:00.", "Backups of Orion run at 04:30."),
        ("Zephyr runs version 1.4.2.", "Updated: Zephyr runs version 1.5.0."),
        ("The Zephyr cache size is 512 MB", "The Zephyr cache size is 1024 MB"),
        ("The session timeout is 5 minutes", "The session timeout is 300 seconds"),
        ("Default region: us-east-1", "Default region: eu-north-1"),
        ("The deploy branch of Orion is main.", "The deploy branch of Orion is trunk."),
        ("Deploy branch for Orion is main", "Deploy branch for Orion: main -> trunk"),
        ("Orion databas är postgres", "Orion databas är nu mysql"),
        ("Retry limit for Orion is 3", "Retry limit for Orion raised from 3 to 5"),
    ],
)
def test_another_value_for_the_same_thing_is_found(old, new):
    assert _earlier(new, old) == old


@pytest.mark.parametrize(
    ("stored", "content"),
    [
        # The same value again.
        ("The api port of Zephyr is 8080.", "Zephyr api port is 8080."),
        # Another thing: each names something that the other does not.
        ("The api port of Zephyr is 8080.", "The api port of Orion is 9443."),
        # Nothing that has a value.
        ("The api port of Zephyr is 8080.", "The api port of Zephyr moved."),
        # A list of two values says too much to be compared.
        ("Zephyr uses port 80 and 2 workers", "Zephyr uses port 81 and 3 workers"),
        # One shared word is not a thing.
        ("The port is 8080.", "The port is 9443."),
    ],
)
def test_no_hint_when_it_may_be_something_else(stored, content):
    assert _earlier(content, stored) is None


def test_the_newest_of_the_best_matches_decides():
    first, second = "Zephyr api port is 1.", "Zephyr api port is 2."
    assert _earlier("Zephyr api port is 3.", first, second) == second
    assert _earlier("Zephyr api port is 2.", first, second) is None
    assert _earlier("Zephyr api port is 1.", first, second) == second


def test_a_long_note_is_never_read_as_one_value():
    old, new = "Zephyr api port is 1.", "Zephyr api port is 2."
    padding = " word" * (MAX_STATEMENT_CHARS // 5)
    assert _earlier(new + padding, old) is None
    assert _earlier(new, old + padding) is None


@pytest.mark.parametrize("content", ["", "   ", "->", "= : =", "is is is", "5", "\0"])
def test_odd_text_gives_no_hint_and_no_error(content):
    assert _earlier(content, "Zephyr api port is 1.") is None


def test_a_hostile_text_is_read_in_bounded_time():
    import time

    old = _stored("Zephyr api port is 1.")
    started = time.perf_counter()
    for piece in ("from ", "is a", "a->", "a: ", "1.", "a-", "to ", "=", "9 a/"):
        find_earlier_value((piece * 600)[:MAX_STATEMENT_CHARS], old)
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize(
    ("stored", "answer"),
    [
        ("The api port of Zephyr is 9443.", True),
        ("Zephyr api port: 8080", False),
        ("The api port of Orion is 8080.", None),
        ("Zephyr is written in Go.", None),
        ("The api port of Zephyr is 8080 " + "and so on " * 60, None),
        # Most words are shared, and neither value is read as one.
        ("The api port of Zephyr follows the staging config.", True),
    ],
)
def test_whether_a_stored_text_says_something_else(stored, answer):
    assert says_otherwise("The api port of Zephyr is 8080.", stored) is answer


def test_a_number_that_both_share_does_not_hide_another_value():
    first = "From here on the 3d printer uses a pattern of honeycomb."
    second = "From here on the 3d printer uses a pattern of gyroid."
    assert says_otherwise(first, second) is True

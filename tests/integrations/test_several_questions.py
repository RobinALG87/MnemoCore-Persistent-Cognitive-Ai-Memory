"""Several questions at once: each of them gets its newest value.

An agent asks for everything it needs in one search, and a prompt often names more
than one thing. A limit shared by all questions leaves some of them with a value that
no longer holds and with nothing that says so.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryScope,
    MemoryWrite,
    SyncAgentMemory,
)
from mnemocore.cli.v3_cli import main
from mnemocore.mcp.v3_stdio import V3StdioMCPServer

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
START = datetime(2026, 5, 4, 8, 0, tzinfo=timezone.utc)
#: thing, setting, the value it had and the value that holds now
SETTINGS = (
    ("kiln", "firing temperature", "1010 C", "1040 C"),
    ("print queue", "retry limit", "12", "7"),
    ("cache server", "idle limit", "30 s", "85 s"),
    ("telescope", "exposure length", "45 s", "20 s"),
)
NEWEST = {
    f"Done, {thing} {setting}: {old} -> {new}." for thing, setting, old, new in SETTINGS
}
QUESTIONS = [
    f"What is the {setting} of the {thing}?" for thing, setting, _, _ in SETTINGS
]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """Every setting is written down three times, and then changed."""
    path = tmp_path / "memory.db"
    texts = [
        text.format(thing=thing, setting=setting, old=old)
        for text in (
            "The {setting} of the {thing} is {old}.",
            "Checked the {thing}: a {setting} of {old} is right for the {thing}.",
            "The {thing} runs well. Its {setting} stays at {old}, said the {thing} log.",
        )
        for thing, setting, old, _ in SETTINGS
    ]
    _write(path, [*texts, *sorted(NEWEST)])
    return path


def _write(db: Path, texts: Sequence[str]) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember_many(
            [
                MemoryWrite(
                    content=text,
                    kind=MemoryKind.FACT,
                    confidence=1.0,
                    observed_at=(START + timedelta(minutes=i)).isoformat(),
                )
                for i, text in enumerate(texts)
            ]
        )


def _search(db: Path, **arguments: Any) -> dict[str, Any]:
    async def run() -> dict[str, Any]:
        server = await V3StdioMCPServer.open(db, scope=SCOPE)
        try:
            return await server.call_tool("memory_search", arguments)
        finally:
            await server.close()

    return asyncio.run(run())


def _seen(response: dict[str, Any]) -> set[str]:
    found = [*response["results"], *response.get("later_related", ())]
    return {entry["content"] for entry in found}


@pytest.mark.parametrize(
    ("query", "old", "change"),
    [
        (
            "Does the spooler retry failed uploads and when?",
            "Spooler retries failed uploads twice, except for invalid signatures.",
            "Removed retries for failed uploads. Spooler still calls the error callback.",
        ),
        (
            "Which billing webhooks and manual invoices are supported?",
            "Billing uses v1 webhooks and manual invoices for EU enterprise customers only.",
            "Billing webhooks switched to v2. Manual invoices are unchanged.",
        ),
        (
            "Är exportens kö aktiv i produktion?",
            "Exportens kö är aktiv i produktion och test.",
            "Exportens kö togs bort i test. I produktion är kön fortfarande aktiv.",
        ),
    ],
)
def test_partial_replacements_preserve_evidence(
    tmp_path: Path, query: str, old: str, change: str
) -> None:
    db = tmp_path / "changes.db"
    _write(db, [old, change])
    response = _search(db, query=query)
    evidence = {hit["content"]: hit["observed_at"] for hit in response["results"]}
    assert evidence[old] < evidence[change]


def _hook(db: Path, prompt: str, *options: str) -> str:
    out, err = io.StringIO(), io.StringIO()
    event = {"hook_event_name": "UserPromptSubmit", "prompt": prompt}
    code = main(
        ["--db", str(db), "recall-hook", *options],
        stdout=out,
        stderr=err,
        stdin=io.BytesIO(json.dumps(event).encode("utf-8")),
    )
    assert (code, err.getvalue()) == (0, "")
    return out.getvalue()


def test_every_question_of_a_search_gets_its_newest_value(db: Path) -> None:
    response = _search(db, query=QUESTIONS[0], queries=QUESTIONS[1:], limit=4)

    assert _seen(response) >= NEWEST


def test_questions_in_one_text_are_told_apart(db: Path) -> None:
    response = _search(db, query=" ".join(QUESTIONS), limit=4)

    seen = _seen(response)
    old = [s for s in SETTINGS if any(f"{s[1]} of the {s[0]}" in text for text in seen)]
    assert len(old) >= 3
    for thing, setting, before, now in old:
        assert f"Done, {thing} {setting}: {before} -> {now}." in seen


def test_the_hints_of_a_search_stay_few(db: Path) -> None:
    more = [f"{question} And why?" for question in QUESTIONS]

    response = _search(db, query=" ".join([*QUESTIONS, *more]), limit=4)

    assert len(response["later_related"]) <= 8


@pytest.mark.parametrize(
    "prompt",
    [
        " ".join(QUESTIONS),
        "\n".join(f"- {thing} {setting}" for thing, setting, _, _ in SETTINGS),
        " ".join(f"Tell me the {s} of the {t}." for t, s, _, _ in SETTINGS),
    ],
    ids=["questions", "list", "requests"],
)
def test_every_part_of_a_prompt_gets_its_newest_value(db: Path, prompt: str) -> None:
    output = _hook(db, prompt)

    assert {text for text in NEWEST if text in output} == NEWEST


def test_a_limit_below_the_number_of_parts_counts_for_the_whole_prompt(
    db: Path,
) -> None:
    output = _hook(db, " ".join(QUESTIONS), "--limit", "3")

    rows = [line for line in output.splitlines() if line.startswith("[")]
    assert sum(not row.startswith("[L") for row in rows) == 3


def test_unrelated_sentences_stay_silent(db: Path) -> None:
    prompt = "Write a poem about the autumn rain. Translate it into French afterwards."

    assert _hook(db, prompt) == ""


def test_one_question_keeps_the_room_among_other_sentences(tmp_path: Path) -> None:
    """Sentences that only mention something must not take the place of the question."""
    path = tmp_path / "memory.db"
    answer = "The kiln was at 1010 C for the blue glaze."
    mentions = (
        "The hallway by room {} was painted. ",
        "Cartridge order {} was sent to the shop. ",
        "The printer on floor {} is loud. ",
        "The meeting about plan {} ran late. ",
        "The budget for shelf {} is spent. ",
    )
    _write(
        path,
        [
            *(text.format(i) * 8 for text in mentions for i in range(4)),
            *(
                f"Fired the blue glaze in the kiln, load {i}: how hot was it? "
                + "Dust fell on the floor. " * 12
                for i in range(3)
            ),
            answer,
        ],
    )
    prompt = (
        "The hallway printer needs a new cartridge before the meeting. "
        "The budget meeting was moved to the hallway by the printer shop. "
        "How hot was the kiln when we fired the blue glaze? "
        "The shop wants a short plan about the printer budget. "
        "The cartridge order for the printer is late."
    )

    output = _hook(path, prompt, "--max-chars", "2500")

    assert answer in output


def test_multi_question_search_blocks_wrong_field_collisions_and_links_right_anchors(
    tmp_path: Path,
) -> None:
    path = tmp_path / "collision.db"
    pairs = (
        ("Falken", "starttryck", 1277, 2962),
        ("Uttern", "stopptryck", 1767, 2831),
        ("Hägern", "drifttid", 1539, 2263),
        ("Rådjuret", "vilotid", 1761, 2316),
    )
    rows: list[str] = []
    for subj, field, old, _ in pairs:
        for j in range(4):
            rows.append(
                f"Genomgång {j}. {subj} har {field} {old}. Kontrollera {field} för {subj}."
            )
        rows.append(f"{subj} reservgräns är {old}.")
    for subj, field, old, new in pairs[:2]:
        rows.append(f"{subj} {field} {old} → {new}.")
    for subj, _, old, new in pairs[2:]:
        rows.append(f"{subj} {old} → {new}.")
    for subj, _, old, new in pairs:
        rows.append(f"{subj} reservgräns {old} → {new + 5000}.")
    _write(path, rows)

    qs = [f"Vilket värde gäller för {subj} {field}?" for subj, field, _, _ in pairs]
    for args in (
        {"query": " ".join(qs), "limit": 10},
        {"query": qs[0], "queries": qs[1:], "limit": 10},
    ):
        response = _search(path, **args)
        later = response.get("later_related", ())
        assert len(later) == 4
        assert not any("reservgräns" in item["content"] for item in later)

    # Now add explicit and fieldless updates on a fresh DB with enough anchor rows
    # that the top-10 shown results hold old values, and verify every L->n points
    # to a shown anchor matching that sub-question's subject and field.
    path_ok = tmp_path / "positive.db"
    pos_rows: list[str] = []
    for subj, field, old, _ in pairs:
        for j in range(4):
            pos_rows.append(
                f"Genomgång {j}. {subj} har {field} {old}. Kontrollera {field} för {subj}."
            )
    for subj, field, old, new in pairs[:2]:
        pos_rows.append(f"{subj} {field} {old} → {new}.")
    for subj, _, old, new in pairs[2:]:
        pos_rows.append(f"{subj} {old} → {new}.")
    _write(path_ok, pos_rows)

    response = _search(path_ok, query=qs[0], queries=qs[1:], limit=10)
    shown_by_id = {hit["id"]: hit["content"] for hit in response["results"]}
    later = response.get("later_related", ())
    assert len(later) == 4
    for subj, field, _, new in pairs:
        match = [item for item in later if str(new) in item["content"]]
        assert len(match) == 1
        anchor_text = shown_by_id[match[0]["later_than"]]
        assert subj in anchor_text and field in anchor_text


@pytest.mark.parametrize(
    "prompt",
    [
        " ".join(
            f"Check e.g. the {setting} of the {thing} in app.config v2.4.1?"
            for thing, setting, _, _ in SETTINGS
        ),
        " ".join(
            f"Kontrollera t.ex. {thing} {setting} kl. 14? "
            if i % 2 == 0
            else f"Kontrollera bl.a. {thing} {setting} kl. 14.30?"
            for i, (thing, setting, _, _) in enumerate(SETTINGS)
        ),
        "\n".join(
            f"Check i.e. {thing} {setting} (v2.4.1, app.config)."
            for thing, setting, _, _ in SETTINGS
        ),
    ],
    ids=["english_eg_dotted_version", "swedish_tex_bla_kl", "newlines_with_ie_dotted"],
)
def test_abbreviations_and_dotted_tokens_preserve_multi_question_search_and_hook(
    db: Path, prompt: str
) -> None:
    response = _search(db, query=prompt, limit=12)
    assert _seen(response) >= NEWEST

    output = _hook(db, prompt, "--max-chars", "4000")
    assert {text for text in NEWEST if text in output} == NEWEST

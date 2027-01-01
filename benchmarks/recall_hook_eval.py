"""Does the recall hook show the value that holds now, and stay silent otherwise?

Offline, no model. Work logs in which settings change are stored in a real database,
and prompts go through ``recall_for_prompt``, which is what ``mnemocore recall-hook``
runs. In the logs older values are repeated and the newest one is written down once,
often in few words, as in real ones.

Reported for each kind of prompt: ``newest``, the share of asked settings for which a
memory with the value that holds now is in the output. The kinds are a bare question,
a question below code, below a pasted log or below the output of a build, code that
names the setting with a question that only points at it, a question among working
rules, four asked in a list with rules, a request without a question mark, and all of
these in Swedish.
``false`` is the share of prompts about something else that get any output, and
``chars`` the mean length of an output that is not empty.

Usage::

    PYTHONPATH=src python -m benchmarks.recall_hook_eval
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import tempfile
import zlib
from collections import defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from benchmarks.changed_values_eval import (
    WORLDS,
    World,
    _numbers,
    _say,
    _subject,
    _values,
)
from benchmarks.earlier_value_eval import CHANGED, UNRELATED
from mnemocore.agent_memory import AgentMemory, MemoryKind, MemoryScope, MemoryWrite
from mnemocore.cli.hook_transcript import entries_of
from mnemocore.cli.recall_hook import recall_for_prompt

LOGS = 12
KINDS = (
    "question",
    "code",
    "log",
    "output",
    "pointed",
    "rules",
    "list",
    "request",
    "swedish",
)
#: Ways to note a change. "bare" names no subject, so nothing could find it.
STYLES = ("arrow", "short", "named", "request", "patch")
ASKED = 4
OTHER_NOTES = 60
_START = datetime(2026, 5, 4, 8, 0, tzinfo=timezone.utc)
_SCOPE = MemoryScope(tenant_id="bench", user_id="bench", agent_id="bench")

SWEDISH = World(
    subjects=tuple(
        _subject(name, path, *settings)
        for name, path, *settings in (
            (
                "bakugnen",
                "bageri/ugn.toml",
                ("jästemperatur", _numbers(24, 40, 1, " grader")),
                ("gräddningstid", _numbers(8, 60, 4, " min")),
                ("ångläge", ("av", "lågt", "mellan", "högt")),
            ),
            (
                "bevattningen",
                "park/vatten.toml",
                ("starttid", _numbers(4, 22, 1, ":00")),
                ("vattenmängd", _numbers(100, 900, 50, " liter")),
                ("zonval", ("norr", "söder", "öst", "väst")),
            ),
            (
                "fakturajobbet",
                "ekonomi/faktura.toml",
                ("påminnelsefrist", _numbers(5, 45, 5, " dagar")),
                ("avrundning", ("öre", "krona", "tiotal", "ingen")),
                ("köstorlek", _numbers(50, 800, 50)),
            ),
            (
                "kassasystemet",
                "butik/kassa.toml",
                ("utloggningstid", _numbers(2, 40, 2, " minuter")),
                ("rabattgräns", _numbers(5, 60, 5, " procent")),
                ("kvittospråk", ("svenska", "finska", "engelska", "tyska")),
            ),
            (
                "löpbandet",
                "gym/band.toml",
                ("maxfart", _numbers(8, 24, 1, " km/h")),
                ("lutning", _numbers(1, 15, 1, " procent")),
                ("program", ("intervall", "distans", "backe", "lugnt")),
            ),
        )
    ),
    styles={
        "arrow": ("Klart. {Subject} **{old} → {new}**.", "{subject}: {old} -> {new}"),
        "short": ("{Subject} {was} → {new}, klart.",),
        "named": (
            "Värdet på {setting} för {subject} är nu {new}.",
            "Uppdaterat: {subject} {setting} = {new}.",
        ),
        "request": (
            "Kan du sätta {subject} på {new}?",
            "Höj {subject} till {new} tack.",
        ),
        "patch": (
            '{{"path": "{path}", "old": "{key} = {old}", "new": "{key} = {new}"}}',
        ),
    },
    opening=("Vi börjar med {setting} {new} för {subject}.",),
    talk=(
        "Tittade på {subject} igen. Med {setting} {new} blir resultatet jämnt.",
        "Varför valde vi {new} som {setting} för {subject}? Förra testet drev iväg.",
        "Läget: {subject} kör med {setting} {new}.",
    ),
    aside=(
        "Någon borde städa runt {subject} före fredag.",
        "Inga klagomål på {subject} den här veckan.",
    ),
    filler=(
        "Alla {n} tester går igenom.",
        "Beställde {n} reservdelar och uppdaterade listan.",
        "Rapporten är {n} sidor lång nu.",
    ),
    questions=(
        "Vad är {setting} för {subject} satt till?",
        "Vilken {setting} har vi på {subject} nu?",
        "Hur är {setting} inställd för {subject}?",
    ),
)

CODE = """```python
def load_rows(path, *, delimiter=";"):
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            parts = [cell.strip() for cell in line.split(delimiter)]
            if len(parts) < 3:
                raise ValueError(f"line {number}: expected 3 cells")
            rows.append({"name": parts[0], "amount": float(parts[1])})
    return rows
```"""
TRACE = """Traceback (most recent call last):
  File "/srv/shop/manage.py", line 22, in <module>
    main()
  File "/srv/shop/manage.py", line 18, in main
    execute_from_command_line(sys.argv)
psycopg.errors.UndefinedColumn: column orders.discount_code does not exist"""
PASTED = "\n".join(
    f"2026-06-0{n % 9 + 1}T{n % 24:02}:{n * 7 % 60:02}:{n * 13 % 60:02}Z "
    + ("DEBUG poll returned {} events after {} ms", "GET /static/app.{}.js 200 {}ms")[
        n % 2
    ].format(n * 37 % 999, n * 91 % 999)
    for n in range(60)
)
#: What a terminal shows without times looks like sentences.
OUTPUT = """$ make release
ruff check src tests
All checks passed!
pytest tests --quiet
412 passed, 3 skipped, 2 warnings in 38.21s
Collecting build requirements from the lock file
Building wheel for shop-backend (pyproject.toml): finished with status done
Successfully built shop-backend and uploaded the coverage report
warning: no changes were found for the changelog of this version
make: *** [Makefile:31: release] Error 2"""
#: Only the code says what the question is about.
POINTED = """```python
def prepare(config, values):
    values = [value for value in values if value is not None]
    config["{subject}"]["{key}"] = values[-1]
    return config.save()
```

{question}"""
RULES = (
    "Keep the public functions as they are and only change what is behind them.",
    "Write the tests first and show me that they fail.",
    "Do not add any new packages.",
    "If something is unclear, make the simplest choice and write it down.",
    "Run the linter before you hand it over.",
    "Explain the change in a few sentences when you are done.",
    "Leave the old endpoint in place until next month.",
    "Names should follow the style of the surrounding code.",
)
REQUEST = "Raise the {setting} of the {subject} a little and write down what it was."
SWEDISH_REQUEST = "Höj {setting} för {subject} lite grann och skriv ner vad det var."
#: Prompts about none of the stored notes.
ELSEWHERE = (
    "Write a limerick about a lazy dog.",
    "What is the difference between let and const in JavaScript?",
    "Make the button text bold and center it.",
    "Explain big O notation to a ten year old.",
    "Rename the variable foo to total_price in this function.",
    "How do I undo the last git commit without losing my changes?",
    "Give me a regex that matches an email address.",
    "Which HTTP status code should I use for a missing page?",
    "Write a SQL query that counts customers per country.",
    "Please fix the indentation in this file.",
    "Create a new React component for the footer. It should have three columns.",
    "Run the tests. Fix what fails. Then push.",
    "What is a closure? When would I use one? Show an example.",
    "Skriv en funktion som vänder på en sträng i Python.",
    "Gör texten lite kortare och mer personlig.",
    "Skapa en ny mapp. Flytta alla bilder dit. Döp om dem efter datum.",
    f"{CODE}\n\nWhat does this function return for an empty file?",
    f"{CODE}\n\nMake it faster. Keep the signature. Add a docstring.",
    f"{TRACE}\nWhat is wrong here?",
    f"{OUTPUT}\nWhat is wrong here?",
    f"Here is the output:\n{PASTED}\nIs anything wrong in there?",
    PASTED,
    " ".join(RULES),
)


@dataclass(frozen=True)
class Note:
    text: str
    #: The setting whose value holds from here on, if this is its last change.
    settles: tuple[str, str] | None = None


@dataclass(frozen=True)
class Prompt:
    kind: str
    text: str
    asked: tuple[tuple[str, str], ...] = ()


def build_log(world: World, number: int) -> tuple[list[Note], list[Prompt]]:
    """Return the notes of one log, oldest first, and the prompts for it."""
    rng = random.Random(zlib.crc32(f"recall-hook/{number}".encode()))
    notes: list[tuple[float, Note]] = []
    changed = []
    for subject in world.subjects:
        for setting in subject.settings:
            values = _values(rng, setting, rng.choice(("still", "once", "back")))
            at = rng.random() * 0.1
            for step, value in enumerate(values):
                last = step == len(values) - 1
                old = values[step - 1] if step else ""
                styles = world.styles[rng.choice(STYLES)] if step else world.opening
                thing = (subject.name, setting.name)
                text = _say(rng.choice(styles), subject, setting, value, old)
                notes.append((at, Note(text, thing if last else None)))
                for _ in range(0 if last else 3):
                    at += rng.random() * 0.08
                    text = _say(rng.choice(world.talk), subject, setting, value)
                    notes.append((at, Note(text)))
                at += rng.random() * 0.1
            if len(values) > 1:
                changed.append((subject, setting))
    for _ in range(OTHER_NOTES):
        subject = rng.choice(world.subjects)
        texts = world.aside if rng.random() < 0.3 else world.filler
        text = rng.choice(texts).format(subject=subject.name, n=rng.randint(2, 900))
        notes.append((rng.random(), Note(text)))
    notes.sort(key=lambda item: item[0])
    asked = [
        (
            (subject.name, setting.name),
            _say(rng.choice(world.questions), subject, setting, ""),
            (SWEDISH_REQUEST if world is SWEDISH else REQUEST).format(
                setting=setting.name, subject=subject.name
            ),
            POINTED.format(
                subject=subject.name,
                key=setting.key,
                question="Stämmer det här fortfarande?"
                if world is SWEDISH
                else "Is this still right?",
            ),
        )
        for subject, setting in rng.sample(changed, ASKED)
    ]
    return [note for _, note in notes], list(_prompts(asked, rng))


def _prompts(
    asked: Sequence[tuple[tuple[str, str], str, str, str]], rng: random.Random
) -> Iterator[Prompt]:
    for thing, question, request, pointed in asked:
        first, second, third = rng.sample(RULES, 3)
        for kind, text in (
            ("question", question),
            ("code", f"{CODE}\n\n{question}"),
            ("log", f"{PASTED}\n{question}"),
            ("output", f"{OUTPUT}\n{question}"),
            ("pointed", pointed),
            ("rules", f"{first} {question} {second} {third}"),
            ("request", request),
        ):
            yield Prompt(kind, text, (thing,))
    items = [*rng.sample(RULES, 6), *(question for _, question, *_ in asked)]
    rng.shuffle(items)
    text = "\n".join(f"- {item}" for item in items)
    yield Prompt("list", text, tuple(thing for thing, *_ in asked))


async def _replay(notes: Sequence[Note], prompts: Sequence[Prompt]) -> list[Any]:
    """Store *notes*, run *prompts*, and return what each of them got."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "memory.db"
        async with await AgentMemory.open(path, scope=_SCOPE) as memory:
            records = await memory.remember_many(
                [
                    MemoryWrite(
                        content=note.text,
                        kind=MemoryKind.OBSERVATION,
                        confidence=1.0,
                        observed_at=(_START + timedelta(minutes=number)).isoformat(),
                    )
                    for number, note in enumerate(notes)
                ]
            )
        settled = {
            note.settles: record.id
            for note, record in zip(notes, records)
            if note.settles is not None
        }
        rows = []
        for prompt in prompts:
            output = await recall_for_prompt(path, _SCOPE, prompt.text)
            shown = [entry.id for entry in entries_of([output])]
            hits = [
                any(settled[thing].startswith(short_id) for short_id in shown)
                for thing in prompt.asked
            ]
            rows.append((prompt.kind, hits, len(output)))
    return rows


def _run(job: tuple[Sequence[Note], Sequence[Prompt]]) -> list[Any]:
    return asyncio.run(_replay(*job))


def _jobs(logs: int) -> Iterator[tuple[list[Note], list[Prompt]]]:
    elsewhere = [Prompt("false", text) for text in ELSEWHERE]
    worlds = (WORLDS["dev"], SWEDISH, WORLDS["held_out"])
    for number in range(logs):
        world = worlds[number % len(worlds)]
        notes, prompts = build_log(world, number)
        if world is SWEDISH:
            prompts = [Prompt("swedish", p.text, p.asked) for p in prompts]
        yield notes, [*prompts, *elsewhere]
    # Statements about software projects are the closest to prompts about code.
    project = [Note(text) for pair in (*CHANGED, *UNRELATED) for text in pair]
    yield project, elsewhere


def evaluate(*, logs: int = LOGS, workers: int = 1) -> dict[str, Any]:
    jobs = list(_jobs(logs))
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_run, jobs))
    else:
        results = [_run(job) for job in jobs]
    hits: dict[str, list[bool]] = defaultdict(list)
    false: list[bool] = []
    sizes: list[int] = []
    for kind, found, size in (row for rows in results for row in rows):
        hits[kind] += found
        if kind == "false":
            false.append(size > 0)
        elif size:
            sizes.append(size)
    return {
        "newest": {kind: round(_mean(hits[kind]), 3) for kind in KINDS},
        "asked": sum(map(len, hits.values())),
        "false": round(_mean(false), 3),
        "unrelated": len(false),
        "chars": round(_mean(sizes)),
    }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / max(1, len(values))


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--logs", type=int, default=LOGS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(evaluate(logs=args.logs, workers=args.workers), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

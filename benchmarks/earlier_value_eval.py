"""Does a new memory name the older value that it replaces? Offline, no model.

Every write goes through the lookup that ``memory_remember`` runs, over a real
database. Two sets, both written before the rule was final and not used to tune it:

* ``services``: streams of notes about services that share settings, so that the
  same setting of another service is always close by. Settings change zero to four
  times, and some notes repeat the current value.
* ``pairs``: 30 changed statements and 30 that only look alike, as an agent would
  write them. All the old ones are stored first.

Reported: ``right``, the share of hints that name an older memory of the same thing
with another value; ``found``, the share of changes that got such a hint; and
``per_100_other``, hints per 100 writes that change nothing. A hint there can still
be right, when an older value was never replaced.

Usage::

    PYTHONPATH=src python -m benchmarks.earlier_value_eval
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import tempfile
import zlib
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from benchmarks.changed_values_eval import World, _numbers, _say, _subject, _values
from mnemocore._surface import find_possible_earlier
from mnemocore.agent_memory import AgentMemory, MemoryKind, MemoryScope

STREAMS = 12
_START = datetime(2026, 5, 1, tzinfo=timezone.utc)
_SCOPE = MemoryScope(tenant_id="bench", user_id="bench", agent_id="bench")

_SETTINGS = {
    "timeout": ("connection timeout", _numbers(5, 60, 5, " seconds")),
    "workers": ("worker count", _numbers(2, 24, 2)),
    "log": ("log level", ("debug", "info", "warning", "error")),
    "window": ("deploy window", ("Monday", "Tuesday", "Wednesday", "Thursday")),
    "memory": ("memory limit", _numbers(128, 2048, 128, " MiB")),
}
SERVICES = World(
    subjects=tuple(
        _subject(name, "", *(_SETTINGS[key] for key in keys))
        for name, keys in (
            ("invoice service", ("timeout", "workers", "log")),
            ("search gateway", ("timeout", "workers", "window")),
            ("mail relay", ("timeout", "log", "memory")),
            ("ledger api", ("workers", "window", "memory")),
            ("thumbnail worker", ("workers", "log", "memory")),
            ("auth proxy", ("timeout", "log", "window")),
        )
    ),
    styles={
        "named": (
            "{Subject} now has a {setting} of {new}.",
            "We raised or lowered the {setting} for the {subject}; it is {new} since this morning.",
            "Decision: {setting} for the {subject} = {new}.",
            "The {subject} should run with {new} as {setting}.",
            "Changed the {setting} of the {subject} from {old} to {new}.",
        )
    },
    opening=(
        "{Subject}: {setting} {new}.",
        "The {setting} of the {subject} is {new}.",
        "For the {subject} we agreed on a {setting} of {new}.",
    ),
    talk=(
        "Checked the {subject} during the incident review, its {setting} is {new}.",
        "{setting} on the {subject} stays at {new} for the time being.",
    ),
    aside=(
        "The {subject} was restarted once during the night.",
        "Documentation for the {subject} is missing a diagram.",
    ),
    filler=(
        "Closed {n} stale branches.",
        "The standup took {n} minutes today.",
    ),
    questions=(),
)

#: The old statement and the one that replaces it.
CHANGED = (
    (
        "Customer exports are written to the bucket acme-exports-eu.",
        "Customer exports are written to the bucket acme-exports-us.",
    ),
    (
        "We release the desktop client every second Friday.",
        "We release the desktop client every fourth Friday.",
    ),
    ("The payment provider is Adyen.", "The payment provider is Stripe."),
    ("pytest runs with 4 workers in CI.", "pytest runs with 12 workers in CI."),
    (
        "The user's time zone is Europe/Stockholm.",
        "The user's time zone is now America/Denver.",
    ),
    ("Minimum Python version: 3.9", "Minimum Python version: 3.11"),
    (
        "Password reset links are valid for 24 hours.",
        "Password reset links are valid for 2 hours.",
    ),
    (
        "User wants answers in bullet points.",
        "User wants answers in full sentences, not bullet points.",
    ),
    ("The app id is com.acme.pilot.", "The app id is com.acme.pilotplus."),
    (
        "Coverage must be at least 80% before a merge.",
        "Coverage must be at least 90% before a merge.",
    ),
    (
        "The data science notebook server runs at http://nb.local:8888.",
        "The data science notebook server runs at http://nb.local:9999.",
    ),
    (
        "Nils is the product owner for the scheduling module.",
        "Greta is the product owner for the scheduling module.",
    ),
    ("Project deadline: 15 April.", "Project deadline moved to 30 May."),
    (
        "Feature branches are named feat/<ticket>.",
        "Feature branches are named <ticket>-<slug>.",
    ),
    ("The free plan includes 3 projects.", "The free plan includes 5 projects."),
    (
        "Error budget for the quarter is 43 minutes.",
        "The error budget for this quarter was cut to 20 minutes.",
    ),
    ("Images in the docs are PNG.", "Images in the docs are WebP."),
    (
        "The cron job sync-prices runs every 15 minutes.",
        "The cron job sync-prices runs every hour.",
    ),
    (
        "Tenant isolation is enforced with row-level security.",
        "Tenant isolation is enforced with one schema per tenant.",
    ),
    (
        "The iOS build uses Xcode 15.",
        "The iOS build needs Xcode 16 since the SDK bump.",
    ),
    ("Our largest customer is Nordfrakt.", "Our largest customer is Baltikon."),
    ("The team meets in the Ekhagen room.", "The team meets in the Solna room."),
    ("Kodgranskning kräver en godkännare.", "Kodgranskning kräver två godkännare."),
    ("Lösenordet måste ha minst 10 tecken.", "Lösenordet måste ha minst 14 tecken."),
    ("The user's laptop runs Ubuntu 22.04.", "The user's laptop runs Ubuntu 24.04."),
    (
        "max_connections is 100 on the reporting database.",
        "max_connections is 250 on the reporting database.",
    ),
    ("Translations are managed in Lokalise.", "Translations are managed in Crowdin."),
    (
        "The webhook retries 3 times before it gives up.",
        "The webhook retries 8 times before it gives up.",
    ),
    ("The API key rotates every 90 days.", "The API key rotates every 30 days."),
    ("Support hours are 08:00-17:00.", "Support hours are 07:00-19:00."),
)

#: A stored statement and a new one that is about something else.
UNRELATED = (
    ("The invoices table has 14 columns.", "The customers table has 22 columns."),
    ("Ticket AC-118 is about slow logins.", "Ticket AC-131 is about wrong totals."),
    ("The user's son is called Viggo.", "The user's daughter is called Alma."),
    ("Kafka topic orders has 12 partitions.", "Kafka topic payments has 6 partitions."),
    ("The Android build uses Gradle 8.", "The Android build targets API level 35."),
    (
        "Customer Nordfrakt pays 30 days after invoice.",
        "Customer Baltikon pays 60 days after invoice.",
    ),
    (
        "The header component lives in Header.tsx.",
        "The footer component lives in Footer.tsx.",
    ),
    ("Release 4.2 shipped on 3 June.", "Release 4.3 shipped on 9 July."),
    ("The warehouse in Lund opens at 06:00.", "The warehouse in Falun opens at 07:30."),
    ("Decision: no ORM in the import job.", "Decision: no caching in the import job."),
    ("The user plays padel on Mondays.", "The user plays chess on Thursdays."),
    (
        "The health check returns 200 when the database is up.",
        "The health check is called every 10 seconds.",
    ),
    ("Unit tests finish in 40 seconds.", "End-to-end tests finish in 9 minutes."),
    ("The user's first language is Swedish.", "The user's second language is Spanish."),
    ("Alert disk-full fires at 85%.", "Alert cpu-high fires at 90%."),
    ("The theme color is #1F6FEB.", "The theme font is Inter."),
    ("The Oslo cluster has 5 nodes.", "The Bergen cluster has 3 nodes."),
    ("Backups are encrypted with AES-256.", "Backups are copied to Glacier."),
    ("Use tabs in Makefiles.", "Use spaces in Python files."),
    (
        "The onboarding mail is sent after 1 day.",
        "The reminder mail is sent after 7 days.",
    ),
    (
        "Function parse_date accepts ISO strings.",
        "Function parse_date returns None for empty input.",
    ),
    (
        "The user has a dentist appointment on 4 May.",
        "The user has a board meeting on 11 May.",
    ),
    (
        "Rate limit for anonymous users is 20 requests per minute.",
        "Rate limit for logged-in users is 200 requests per minute.",
    ),
    ("The sales team uses HubSpot.", "The support team uses Zendesk."),
    ("Bug: totals were off by one cent.", "Bug: dates were off by one day."),
    ("The chart library is ECharts.", "The table library is TanStack Table."),
    ("Server eu-3 has 64 GB of RAM.", "Server us-1 has 128 GB of RAM."),
    ("The Friday demo is at 14:00.", "The Monday planning is at 09:30."),
    ("Port 5432 is for Postgres.", "Port 6379 is for Redis."),
    (
        "Lena approves budgets over 50 000 SEK.",
        "Lena approves travel to other countries.",
    ),
)


@dataclass(frozen=True)
class Write:
    text: str
    #: What it gives a value for; ``None`` for a note about something else.
    thing: tuple[Any, ...] | None = None
    value: str = ""


def service_stream(number: int) -> list[Write]:
    """Return one stream of notes, oldest first."""
    rng = random.Random(zlib.crc32(f"w1/fresh/{number}/named".encode()))
    notes: list[tuple[float, Write]] = []
    for subject in SERVICES.subjects:
        for setting in subject.settings:
            history = rng.choice(("still", "once", "back", "often"))
            values = _values(rng, setting, history)[:5]
            at = rng.random() * 0.3
            for step, value in enumerate(values):
                if step:
                    at += rng.random() * 0.3
                    texts = SERVICES.styles[rng.choice(tuple(SERVICES.styles))]
                else:
                    texts = SERVICES.opening
                old = values[step - 1] if step else ""
                note = _say(rng.choice(texts), subject, setting, value, old)
                thing = (subject.name, setting.name)
                notes.append((at, Write(note, thing, value)))
                if rng.random() < 0.35:
                    at += 0.01
                    note = _say(rng.choice(SERVICES.talk), subject, setting, value)
                    notes.append((at, Write(note, thing, value)))
    for _ in range(60):
        subject = rng.choice(SERVICES.subjects)
        at = rng.random()
        if rng.random() < 0.4:
            note = _say(rng.choice(SERVICES.aside), subject, subject.settings[0], "")
        else:
            note = rng.choice(SERVICES.filler).format(n=rng.randint(2, 900))
        notes.append((at, Write(note)))
    return [note for _at, note in sorted(notes, key=lambda item: item[0])]


def pair_writes() -> tuple[list[Write], list[Write]]:
    """Return the stored statements and the new ones."""
    stored = [Write(old, (number,), "old") for number, (old, _) in enumerate(CHANGED)]
    stored += [Write(old, ("other", old), "old") for old, _ in UNRELATED]
    new = [Write(text, (number,), "new") for number, (_, text) in enumerate(CHANGED)]
    return stored, new + [Write(text, ("new", text), "new") for _, text in UNRELATED]


def _judge(write: Write, named: Write | None, changes: bool) -> Counter[str]:
    right = (
        named is not None and named.thing == write.thing and named.value != write.value
    )
    return Counter(
        writes=1,
        changes=int(changes),
        hints=int(named is not None),
        right=int(right),
        found=int(right and changes),
        extra=int(named is not None and not changes),
    )


async def _replay(stored: Sequence[Write], new: Sequence[Write]) -> Counter[str]:
    """Store everything in order, and judge the hint that each of *new* gets.

    With *stored* given, every new one is judged alone against those.
    """
    counts: Counter[str] = Counter()
    written: dict[str, Write] = {}
    latest: dict[Any, str] = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "memory.db"
        async with await AgentMemory.open(path, scope=_SCOPE) as memory:
            for number, write in enumerate((*stored, *new)):
                record = await memory.remember(
                    write.text,
                    kind=MemoryKind.FACT if write.thing else MemoryKind.OBSERVATION,
                    observed_at=(_START + timedelta(minutes=number)).isoformat(),
                )
                written[record.id] = write
                before = latest.setdefault(write.thing, write.value)
                if number >= len(stored) and write.thing:
                    earlier = await find_possible_earlier(memory, record)
                    named = written[earlier.id] if earlier else None
                    counts += _judge(write, named, before != write.value)
                    if stored:
                        await memory.forget(record.id)
                        continue
                latest[write.thing] = write.value
    return counts


def _run(job: tuple[Sequence[Write], Sequence[Write]]) -> Counter[str]:
    return asyncio.run(_replay(*job))


def evaluate(*, streams: int = STREAMS, workers: int = 1) -> dict[str, Any]:
    jobs = [pair_writes(), *(([], service_stream(n)) for n in range(streams))]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            pairs, *services = pool.map(_run, jobs)
    else:
        pairs, *services = map(_run, jobs)
    return {"pairs": _rates(pairs), "services": _rates(sum(services, Counter()))}


def _rates(counts: Counter[str]) -> dict[str, Any]:
    unchanged = counts["writes"] - counts["changes"]
    return {
        "writes": counts["writes"],
        "changes": counts["changes"],
        "hints": counts["hints"],
        "right": round(counts["right"] / max(1, counts["hints"]), 3),
        "found": round(counts["found"] / max(1, counts["changes"]), 3),
        "per_100_other": round(100 * counts["extra"] / max(1, unchanged), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--streams", type=int, default=STREAMS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(evaluate(streams=args.streams, workers=args.workers), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

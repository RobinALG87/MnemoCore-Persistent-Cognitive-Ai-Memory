"""Does a search show the latest value of a setting that keeps changing? Offline.

Work logs of a few hours hold several settings that are changed again and again.
The last change is often one short line, while the older values were discussed at
length, so word-based ranking prefers the older ones. Every search goes through
the MCP ``memory_search`` tool over a real database, and is judged by what the
caller gets to see:

* ``shown``: the latest change is among the results.
* ``flagged``: it is not, but the response points to it in ``later_related``.
* ``outdated``: an older value is shown and nothing points to the latest one.
* ``reassured``: as ``outdated``, and the response also says that it found no
  later entry. The worst outcome.
* ``silent``: no entry about the setting is shown at all.

Final changes come in six styles. ``short`` drops the unit of the old value
("30 -> 45s" where the log says "30s"). ``bare`` ("Make it 40 instead.") names neither
the setting nor the old value, so no word links it to the rest: it is here to
show what a word-based signal cannot do. In ``still`` logs nothing changed, and
whatever ``later_related`` holds is noise.

``dev`` is for choosing how the search works. ``held_out`` has other subjects,
settings and sentences, and is only for the final check. The logs are written so
that misses happen; the rates compare two versions and say nothing about how
often a real log goes wrong.

Usage::

    PYTHONPATH=src python benchmarks/changed_values_eval.py
    PYTHONPATH=src python benchmarks/changed_values_eval.py --split held_out --json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import statistics
import tempfile
import time
import zlib
from collections import defaultdict
from collections.abc import Collection, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from mnemocore.agent_memory import AgentMemory, MemoryKind, MemoryScope, MemoryWrite
from mnemocore.mcp.v3_stdio import V3StdioMCPServer

SEED = 20261223
SPLITS = ("dev", "held_out")
STYLES = ("arrow", "short", "named", "request", "patch", "bare")
HISTORIES = {"once": 1, "often": 6, "back": 3}
OUTCOMES = ("shown", "flagged", "outdated", "reassured", "silent")
ENTRIES = 240
LOG_HOURS = 5
_START = datetime(2026, 5, 4, 8, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Setting:
    name: str
    key: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class Subject:
    name: str
    path: str
    settings: tuple[Setting, ...]


@dataclass(frozen=True)
class World:
    """What one split talks about, and in which words."""

    subjects: tuple[Subject, ...]
    styles: dict[str, tuple[str, ...]]
    opening: tuple[str, ...]
    talk: tuple[str, ...]
    aside: tuple[str, ...]
    filler: tuple[str, ...]
    questions: tuple[str, ...]

    def sentences(self) -> tuple[str, ...]:
        styled = (text for texts in self.styles.values() for text in texts)
        return (*styled, *self.opening, *self.talk, *self.aside, *self.questions)


def _numbers(low: int, high: int, step: int, unit: str = "") -> tuple[str, ...]:
    return tuple(f"{number}{unit}" for number in range(low, high + 1, step))


def _subject(name: str, path: str, *settings: tuple[str, tuple[str, ...]]) -> Subject:
    return Subject(
        name,
        path,
        tuple(Setting(s, s.replace(" ", "_"), values) for s, values in settings),
    )


WORLDS = {
    "dev": World(
        subjects=(
            _subject(
                "kiln",
                "studio/kiln.toml",
                ("firing temperature", _numbers(900, 1260, 20, " C")),
                ("soak time", _numbers(10, 90, 5, " min")),
                ("vent position", ("closed", "quarter", "half", "open")),
            ),
            _subject(
                "greenhouse",
                "farm/greenhouse.toml",
                ("humidity target", _numbers(40, 90, 5, "%")),
                ("misting interval", _numbers(4, 60, 4, " min")),
                ("shade level", ("none", "light", "medium", "heavy")),
            ),
            _subject(
                "conveyor",
                "plant/conveyor.toml",
                ("belt speed", _numbers(20, 180, 10, " cm/s")),
                ("jam timeout", _numbers(2, 40, 2, " s")),
                ("sort order", ("weight", "zone", "arrival", "priority")),
            ),
            _subject(
                "telescope",
                "lab/telescope.toml",
                ("exposure length", _numbers(15, 300, 15, " s")),
                ("gain", _numbers(50, 400, 25)),
                ("filter wheel", ("red", "green", "blue", "clear")),
            ),
            _subject(
                "print queue",
                "office/print.toml",
                ("retry limit", _numbers(1, 12, 1)),
                ("page cap", _numbers(50, 600, 50)),
                ("tray choice", ("upper", "lower", "manual", "auto")),
            ),
            _subject(
                "cache server",
                "ops/cache.toml",
                ("memory cap", _numbers(256, 4096, 256, "MB")),
                ("idle limit", _numbers(5, 120, 5, "s")),
                ("eviction mode", ("oldest", "largest", "random", "never")),
            ),
            _subject(
                "drone",
                "field/drone.toml",
                ("flight height", _numbers(10, 120, 5, "m")),
                ("battery reserve", _numbers(10, 60, 5, "pct")),
                ("return route", ("direct", "coastal", "ridge", "valley")),
            ),
        ),
        styles={
            "arrow": (
                "Done. {Subject} **{old} → {new}**.",
                "{subject}: {old} -> {new}",
            ),
            "short": ("{Subject} {was} → {new}, done.", "ok, {subject} {was} -> {new}"),
            "named": (
                "The {setting} of the {subject} is now {new}.",
                "Updated: {subject} {setting} = {new}.",
            ),
            "request": (
                "Please bump the {subject} to {new}.",
                "I want {new} on the {subject}.",
            ),
            "patch": (
                '{{"tool": "edit", "path": "{path}", "old": "{key} = {old}", '
                '"new": "{key} = {new}"}}',
            ),
            "bare": ("Make it {new} instead.", "Hmm, let's go with {new}."),
        },
        opening=("We start with the {setting} of the {subject} at {new}.",),
        talk=(
            "Looked at the {subject} again. The {setting} is {new} and the readings "
            "follow it closely, so the {setting} seems right for now.",
            "Why did we pick {new} as {setting} for the {subject}? Because the last "
            "test with another {setting} drifted.",
            "Summary so far: {subject} runs with {setting} {new}.",
        ),
        aside=(
            "The {subject} finished its run without errors.",
            "Someone should clean the {subject} before Friday.",
        ),
        filler=(
            "Tests pass, {n} checks in total.",
            "I read through the notes from the meeting, nothing to act on in item {n}.",
            "Ordered {n} spare parts and updated the inventory list.",
            "The report has {n} pages now, please look at the layout.",
            "Backup finished in {n} seconds.",
        ),
        questions=(
            "What is the {setting} of the {subject} set to?",
            "{subject} {setting}",
            "Which {setting} did we end up with for the {subject}?",
        ),
    ),
    "held_out": World(
        subjects=(
            _subject(
                "aquarium pump",
                "home/aquarium.yaml",
                ("flow rate", _numbers(200, 1400, 100, " l/h")),
                ("night pause", _numbers(5, 120, 5, " minutes")),
                ("impeller mode", ("pulse", "steady", "wave", "tide")),
            ),
            _subject(
                "wind turbine",
                "energy/turbine.yaml",
                ("cut-out speed", _numbers(15, 34, 1, " m/s")),
                ("blade pitch", _numbers(2, 30, 2, " degrees")),
                ("brake profile", ("soft", "normal", "hard", "emergency")),
            ),
            _subject(
                "payroll export",
                "finance/payroll.yaml",
                ("batch size", _numbers(100, 2500, 100)),
                ("lock window", _numbers(3, 48, 3, " hours")),
                ("file encoding", ("latin1", "utf8", "utf16", "ascii")),
            ),
            _subject(
                "värmepump",
                "hus/varmepump.yaml",
                ("framledning", _numbers(25, 60, 1, " grader")),
                ("kurvlutning", _numbers(3, 30, 1)),
                ("driftläge", ("sparsam", "komfort", "semester", "nödvärme")),
            ),
            _subject(
                "booking desk",
                "clinic/booking.yaml",
                ("reminder lead", _numbers(6, 96, 6, " h")),
                ("overbook margin", _numbers(1, 15, 1)),
                ("default room", ("birch", "maple", "aspen", "linden")),
            ),
            _subject(
                "video encoder",
                "media/encoder.yaml",
                ("bitrate ceiling", _numbers(500, 8000, 250, "kbps")),
                ("segment length", _numbers(2, 30, 1, "s")),
                ("audio layout", ("mono", "stereo", "surround", "binaural")),
            ),
            _subject(
                "3d printer",
                "maker/printer.yaml",
                ("nozzle heat", _numbers(180, 280, 5, "C")),
                ("travel pace", _numbers(60, 300, 20, "mms")),
                ("infill pattern", ("grid", "gyroid", "honeycomb", "lines")),
            ),
        ),
        styles={
            "arrow": (
                "✔ {subject} ({old} → {new})",
                "Changed {old} to {new} for the {subject}, saved.",
            ),
            "short": (
                "{subject} was {was} , now {new}",
                "Went from {was} to {new} on the {subject}.",
            ),
            "named": (
                "From here on the {subject} uses a {setting} of {new}.",
                "{Subject}: {setting} set to {new}.",
            ),
            "request": (
                "Can you put the {subject} at {new}?",
                "{new} for the {subject}, please.",
            ),
            "patch": (
                "--- {path}\n+++ {path}\n-{key}: {old}\n+{key}: {new}\n",
                '{{"file": "{path}", "changes": {{"{key}": ["{old}", "{new}"]}}}}',
            ),
            "bare": ("Actually {new} is better.", "No, {new}."),
        },
        opening=("Initial {setting} for the {subject}: {new}.",),
        talk=(
            "I compared three runs of the {subject}. With a {setting} of {new} the "
            "result was stable, and the {setting} had no side effects.",
            "Note on the {subject}: {setting} {new} was agreed with the team, and "
            "any other {setting} needs a new decision.",
            "Reminder to self, the {subject} has {setting} {new}.",
        ),
        aside=(
            "The manual of the {subject} is in the shared folder.",
            "No complaints about the {subject} this week.",
        ),
        filler=(
            "Closed {n} old tickets.",
            "Lunch is booked for {n} people.",
            "The log file grew by {n} lines overnight, which is normal.",
            "Moved {n} photos to the archive and renamed the folder.",
            "Draft number {n} of the newsletter is ready for review.",
        ),
        questions=(
            "How is the {setting} of the {subject} configured?",
            "{setting} {subject} value",
            "Tell me the {setting} we use for the {subject}.",
        ),
    ),
}


@dataclass(frozen=True)
class Entry:
    text: str
    minute: float
    #: The value of the asked setting that this entry states, if any.
    states: str | None = None


@dataclass(frozen=True)
class Log:
    split: str
    history: str
    style: str
    subject: str
    setting: str
    question: str
    value: str
    entries: tuple[Entry, ...]
    newest: int

    @property
    def older(self) -> set[int]:
        """Entries that state the setting as it was before the latest change."""
        return {
            i
            for i, entry in enumerate(self.entries)
            if entry.states is not None and i < self.newest
        }


def without_unit(value: str) -> str:
    """Return the number that *value* starts with, or *value* if it has none."""
    number = re.match(r"\d+", value)
    return number.group() if number else value


def _say(
    template: str, subject: Subject, setting: Setting, new: str, old: str = ""
) -> str:
    return template.format(
        subject=subject.name,
        Subject=subject.name.capitalize(),
        path=subject.path,
        setting=setting.name,
        key=setting.key,
        new=new,
        old=old,
        was=without_unit(old),
    )


def _values(rng: random.Random, setting: Setting, history: str) -> list[str]:
    """The values that a setting has had, oldest first."""
    if history == "still":
        return [rng.choice(setting.values)]
    if history == "back":
        first, second, third = rng.sample(setting.values, 3)
        return [first, second, third, first]
    values = [rng.choice(setting.values)]
    for _ in range(HISTORIES[history]):
        values.append(rng.choice([v for v in setting.values if v != values[-1]]))
    return values


def _build_log(
    split: str, history: str, style: str, rng: random.Random, entries: int
) -> Log:
    world = WORLDS[split]
    span = LOG_HOURS * 60.0
    asked_subject = rng.choice(world.subjects)
    asked = rng.choice(asked_subject.settings)
    values = _values(rng, asked, history)
    last_at = rng.uniform(0.6, 0.9) * span
    lines: list[Entry] = []

    def add(minute: float, text: str, states: str | None = None) -> None:
        lines.append(Entry(text, minute, states))

    def change(
        minute: float, subject: Subject, setting: Setting, old: str, new: str
    ) -> None:
        """A change as it is usually logged: the request, the edit, the answer."""
        states = new if setting is asked else None
        for step, name in enumerate(("named", "patch", "arrow")):
            text = _say(rng.choice(world.styles[name]), subject, setting, new, old)
            add(minute + step * 0.2, text, states)

    current: dict[tuple[str, str], list[tuple[float, str]]] = {}
    for subject in world.subjects:
        for setting in subject.settings:
            if setting is asked:
                series = values
                times = [rng.uniform(0, 5)]
                times += sorted(rng.uniform(10, last_at - 5) for _ in values[2:])
                if len(values) > 1:
                    times.append(last_at)
            else:
                series = _values(rng, setting, rng.choice(("still", "once", "back")))
                times = [rng.uniform(0, 5)]
                times += sorted(rng.uniform(10, span) for _ in series[1:])
            current[subject.name, setting.name] = list(zip(times, series))
            add(
                times[0],
                _say(rng.choice(world.opening), subject, setting, series[0]),
                series[0] if setting is asked else None,
            )
            for i in range(1, len(series)):
                if setting is asked and i == len(series) - 1:
                    text = rng.choice(world.styles[style])
                    add(
                        times[i],
                        _say(text, subject, setting, series[i], series[i - 1]),
                        series[i],
                    )
                else:
                    change(times[i], subject, setting, series[i - 1], series[i])

    def value_at(subject: Subject, setting: Setting, minute: float) -> str:
        known = current[subject.name, setting.name]
        return [value for at, value in known if at <= minute][-1]

    # Nothing repeats the asked setting after its last change.
    quiet_from = last_at if history != "still" else span
    for _ in range(3):
        at = rng.uniform(6, quiet_from - 1)
        rows = [
            f"[{subject.name}]\n"
            + "\n".join(
                f"{setting.key} = {value_at(subject, setting, at)}"
                for setting in subject.settings
            )
            for subject in world.subjects
        ]
        add(at, "\n\n".join(rows), value_at(asked_subject, asked, at))
    while len(lines) < entries:
        at = rng.uniform(6, span)
        subject = rng.choice(world.subjects)
        setting = rng.choice(subject.settings)
        roll = rng.random()
        if roll < 0.45 and not (setting is asked and at > quiet_from - 1):
            value = value_at(subject, setting, at)
            text = _say(rng.choice(world.talk), subject, setting, value)
            add(at, text, value if setting is asked else None)
        elif roll < 0.6:
            add(at, _say(rng.choice(world.aside), subject, setting, ""))
        else:
            add(at, rng.choice(world.filler).format(n=rng.randint(2, 900)))

    lines.sort(key=lambda entry: entry.minute)
    newest = max(i for i, entry in enumerate(lines) if entry.states is not None)
    question = _say(rng.choice(world.questions), asked_subject, asked, "")
    return Log(
        split,
        history,
        style,
        asked_subject.name,
        asked.name,
        question,
        values[-1],
        tuple(lines),
        newest,
    )


def build_logs(
    split: str,
    *,
    variants: int = 3,
    styles: Sequence[str] = STYLES,
    entries: int = ENTRIES,
    seed: int = SEED,
) -> Iterator[Log]:
    """Yield *variants* logs per way of changing, and as many where nothing did."""
    cells = [(history, style) for history in HISTORIES for style in styles]
    cells += [("still", "none")] * len(styles)
    for index, (history, style) in enumerate(cells):
        for variant in range(variants):
            name = f"{seed}/{split}/{history}/{style}/{index}/{variant}"
            rng = random.Random(zlib.crc32(name.encode()))
            yield _build_log(split, history, style, rng, entries)


def judge(
    shown: Collection[int],
    later: Collection[int] | None,
    *,
    newest: int,
    older: Collection[int],
) -> str:
    """Name what a caller learns; *later* is ``None`` if the response has no such key."""
    if newest in shown:
        return "shown"
    if later and newest in later:
        return "flagged"
    if not set(shown) & set(older):
        return "silent"
    return "reassured" if later is not None and not later else "outdated"


async def _search(log: Log, limit: int) -> dict[str, Any]:
    scope = MemoryScope(tenant_id="bench", user_id="bench", agent_id="bench")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / "log.db"
        async with await AgentMemory.open(path, scope=scope) as memory:
            records = await memory.remember_many(
                [
                    MemoryWrite(
                        content=entry.text,
                        kind=MemoryKind.OBSERVATION,
                        confidence=1.0,
                        observed_at=(
                            _START + timedelta(minutes=entry.minute)
                        ).isoformat(),
                    )
                    for entry in log.entries
                ]
            )
        place = {record.id: index for index, record in enumerate(records)}
        server = await V3StdioMCPServer.open(path, scope=scope, allow_write=False)
        try:
            arguments = {"query": log.question, "limit": limit}
            await server.call_tool("memory_search", arguments)  # warms the index
            started = time.perf_counter()
            response = await server.call_tool("memory_search", arguments)
            elapsed = (time.perf_counter() - started) * 1000
        finally:
            await server.close()
    later = response.get("later_related")
    shown = [place[hit["id"]] for hit in response["results"]]
    pointed = None if later is None else [place[item["id"]] for item in later]
    return {
        "history": log.history,
        "style": log.style,
        "outcome": judge(shown, pointed, newest=log.newest, older=log.older),
        "later": len(pointed or ()),
        "later_chars": len(json.dumps(later, ensure_ascii=False)) if later else 0,
        "ms": elapsed,
    }


def _run(job: tuple[Log, int]) -> dict[str, Any]:
    return asyncio.run(_search(*job))


def _row(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    return {
        "logs": total,
        **{
            name: round(100 * sum(r["outcome"] == name for r in rows) / total, 1)
            for name in OUTCOMES
        },
    }


def evaluate(
    split: str,
    *,
    variants: int = 3,
    styles: Sequence[str] = STYLES,
    entries: int = ENTRIES,
    limit: int = 10,
    seed: int = SEED,
    workers: int = 1,
) -> dict[str, Any]:
    """Search every log of *split* once and report the outcomes in percent."""
    jobs = [
        (log, limit)
        for log in build_logs(
            split, variants=variants, styles=styles, entries=entries, seed=seed
        )
    ]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_run, jobs, chunksize=2))
    else:
        rows = [_run(job) for job in jobs]
    changed = [row for row in rows if row["history"] != "still"]
    unchanged = [row for row in rows if row["history"] == "still"]
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {
        "style": defaultdict(list),
        "history": defaultdict(list),
    }
    for row in changed:
        groups["history"][row["history"]].append(row)
        groups["style"][row["style"]].append(row)
    linked = [row for row in changed if row["style"] != "bare"]
    return {
        "split": split,
        "seed": seed,
        "logs": len(rows),
        "limit": limit,
        "changed": _row(changed),
        **({"changed_without_bare": _row(linked)} if linked else {}),
        "by_style": {name: _row(part) for name, part in groups["style"].items()},
        "by_history": {name: _row(part) for name, part in groups["history"].items()},
        "unchanged": {
            "logs": len(unchanged),
            "later_per_search": round(
                statistics.fmean(row["later"] for row in unchanged), 2
            ),
        },
        "later_per_search": round(statistics.fmean(row["later"] for row in rows), 2),
        "later_chars": round(statistics.fmean(row["later_chars"] for row in rows)),
        "search_ms_p50": round(statistics.median(row["ms"] for row in rows), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = evaluate(
        args.split,
        variants=args.variants,
        limit=args.limit,
        seed=args.seed,
        workers=args.workers,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"split {report['split']}, {report['logs']} logs, limit {report['limit']}\n")
    print("| last change | logs | " + " | ".join(OUTCOMES) + " |")
    print("| --- |" + " ---: |" * (len(OUTCOMES) + 1))
    rows = {
        "all": report["changed"],
        "all but bare": report["changed_without_bare"],
        **report["by_style"],
        **{f"history: {k}": v for k, v in report["by_history"].items()},
    }
    for name, row in rows.items():
        cells = " | ".join(f"{row[outcome]:.1f}" for outcome in OUTCOMES)
        print(f"| {name} | {row['logs']} | {cells} |")
    print(
        f"\nlater entries per search: {report['later_per_search']} "
        f"({report['unchanged']['later_per_search']} where nothing changed), "
        f"{report['later_chars']} characters. "
        f"Search p50 {report['search_ms_p50']} ms."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

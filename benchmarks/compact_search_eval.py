"""Does a shortened search result still hold the fact? Offline, no LLM, no network.

Long synthetic records (prose, log, minified JSON, code, Swedish prose) hide one
value at 10 %, 50 % or 90 % of their length, among lines that use the same words
for other values. Each way of shortening is scored on what is left:

* ``kept``: the exact value is there, whole.
* ``cut``: the value is there only as a fragment (``5432`` as ``54``), which
  reads like a different, wrong value.
* ``decoy``: the value is gone and a value of another subject is shown instead.

``correction`` records state a value early and a newer one late. ``kept`` then
means the newer value is there, ``stale`` that only the older one is.

This measures what the text retains, not whether a model answers correctly.

Usage::

    PYTHONPATH=src python benchmarks/compact_search_eval.py
    PYTHONPATH=src python benchmarks/compact_search_eval.py --json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from mnemocore.hybrid.snippets import ELLIPSIS, excerpt

SEED = 20261222
LENGTHS = (4_000, 16_000, 55_000)
POSITIONS = (0.1, 0.5, 0.9)
CAPS = (250, 500, 800, 1200)
VARIANTS = 4

_WORDS = (
    "the build finished and the report was stored for later review by the team "
    "while another worker cleaned temporary files from the shared directory and "
    "the scheduler waited until every pending task had reached a final state"
).split()
_ORD = (
    "bygget blev klart och rapporten sparades för senare granskning av gruppen "
    "medan en annan process rensade tillfälliga filer från den delade katalogen "
    "och schemaläggaren väntade tills varje uppgift hade nått sitt slutläge"
).split()
_SUBJECTS = ("billing", "search", "ingest", "gateway", "mailer", "reports", "export")

Shorten = Callable[[str, str, int], str]


@dataclass(frozen=True)
class Case:
    shape: str
    query: str
    text: str
    value: str
    decoys: tuple[str, ...]
    position: float
    length: int
    older: str | None = None


def _value(rng: random.Random, kind: str) -> str:
    number = str(rng.randint(10_000, 65_000))
    return {
        "port": number,
        "flag": f"--drain-window={number}",
        "constant": f"0x{rng.getrandbits(32):08x}",
        "error": f"E{number}: handshake refused",
        "path": f"conf/{number}/limits.toml",
    }[kind]


def _line(shape: str, subject: str, kind: str, value: str, index: int) -> str:
    if shape == "json":
        return f'{{"service":"{subject}","{kind}":"{value}","seq":{index}}},'
    if shape == "code":
        return f'    settings["{subject}"].{kind} = "{value}"\n'
    if shape == "log":
        stamp = f"12:{index // 60 % 60:02d}:{index % 60:02d}"
        return f"{stamp} INFO {subject} service reports {kind} {value}\n"
    if shape == "nordic":
        return f"För tjänsten {subject} gäller värdet {value} ({kind}). "
    return f"For the {subject} service the {kind} is {value}. "


def _filler(shape: str, rng: random.Random, index: int) -> str:
    words = " ".join(rng.choices(_ORD if shape == "nordic" else _WORDS, k=9))
    if shape == "json":
        return f'{{"seq":{index},"note":"{words}"}},'
    if shape == "code":
        return f"    # {words}\n    step_{index} = run({index})\n"
    if shape == "log":
        return f"12:{index // 60 % 60:02d}:{index % 60:02d} DEBUG {words}\n"
    return words.capitalize() + ". "


def _record(
    shape: str,
    rng: random.Random,
    length: int,
    placed: list[tuple[float, str]],
    decoys: list[str],
) -> str:
    """Build a record of about *length* characters with lines at given places."""
    parts: list[str] = []
    size = 0
    index = 0
    queue = sorted(placed)
    spots = sorted(rng.uniform(0.02, 0.98) for _ in decoys)
    extra = list(zip(spots, decoys))
    while size < length:
        done = size / length
        if queue and done >= queue[0][0]:
            part = queue.pop(0)[1]
        elif extra and done >= extra[0][0]:
            part = extra.pop(0)[1]
        else:
            part = _filler(shape, rng, index)
        parts.append(part)
        size += len(part)
        index += 1
    return "".join(parts + [line for _, line in queue])


def cases(seed: int = SEED) -> Iterator[Case]:
    """Yield the same cases for the same *seed*."""
    rng = random.Random(seed)
    kinds = ("port", "flag", "constant", "error", "path")
    for shape in ("prose", "log", "json", "code", "nordic", "correction"):
        style = "prose" if shape == "correction" else shape
        for length in LENGTHS:
            for position in POSITIONS:
                for _ in range(VARIANTS):
                    kind = rng.choice(kinds)
                    subject, *others = rng.sample(_SUBJECTS, 5)
                    value = _value(rng, kind)
                    older = _value(rng, kind) if shape == "correction" else None
                    # Other subjects, same words; and the subject with other words.
                    wrong = [_value(rng, kind) for _ in others]
                    decoys = [
                        _line(style, other, kind, item, 100 + n)
                        for n, (other, item) in enumerate(zip(others, wrong))
                    ]
                    chatter = _WORDS if style != "nordic" else _ORD
                    decoys += [
                        f"{subject} {' '.join(rng.choices(chatter, k=5))}. "
                        for _ in range(6)
                    ]
                    rng.shuffle(decoys)
                    placed = [(position, _line(style, subject, kind, value, 7))]
                    if older is not None:
                        placed = [
                            (0.05, _line(style, subject, kind, older, 7)),
                            (max(position, 0.3), _line(style, subject, kind, value, 8)),
                        ]
                    ask = (
                        "vilket värde har tjänsternas" if style == "nordic" else "what"
                    )
                    yield Case(
                        shape,
                        f"{ask} {subject} {kind}",
                        _record(style, rng, length, placed, decoys),
                        value,
                        tuple(wrong),
                        position,
                        length,
                        older,
                    )


def _prefix(text: str, _query: str, cap: int) -> str:
    return text if len(text) <= cap else text[: cap - 1] + ELLIPSIS


def _passages(count: int | None) -> Shorten:
    def shorten(text: str, query: str, cap: int) -> str:
        return excerpt(text, [query], cap, passages=count)

    return shorten


MODES: dict[str, Shorten] = {
    "full": lambda text, _query, _cap: text,
    "prefix": _prefix,
    "match-1": _passages(1),
    "match-2": _passages(2),
    "match-3": _passages(3),
    "match-auto": _passages(None),
}


def holds(text: str, value: str) -> bool:
    """Whether *value* stands in *text* as a whole."""
    return bool(re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text))


def cut_values(shortened: str, full: str) -> int:
    """Count number-like words at a cut that are only part of the stored word."""
    split = 0
    for piece in re.findall(
        rf"\w*\d\w*(?={ELLIPSIS})|(?<={ELLIPSIS})\w*\d\w*", shortened
    ):
        split += not re.search(rf"(?<!\w){re.escape(piece)}(?!\w)", full)
    return split


def judge(case: Case, shortened: str) -> str:
    if holds(shortened, case.value):
        return "kept"
    if cut_values(shortened, case.text):
        return "cut"
    if case.older is not None and holds(shortened, case.older):
        return "stale"
    if any(holds(shortened, decoy) for decoy in case.decoys):
        return "decoy"
    return "absent"


def evaluate(seed: int = SEED) -> dict[str, Any]:
    pool = list(cases(seed))
    rows: list[dict[str, Any]] = []
    for mode, shorten in MODES.items():
        for cap in CAPS if mode != "full" else (0,):
            outcomes: dict[str, int] = defaultdict(int)
            by_position: dict[float, list[bool]] = defaultdict(list)
            by_shape: dict[str, list[bool]] = defaultdict(list)
            spent: list[float] = []
            sizes: list[int] = []
            for case in pool:
                started = time.perf_counter()
                shortened = shorten(case.text, case.query, cap)
                spent.append((time.perf_counter() - started) * 1e3)
                sizes.append(len(shortened))
                outcome = judge(case, shortened)
                outcomes[outcome] += 1
                by_position[case.position].append(outcome == "kept")
                by_shape[case.shape].append(outcome == "kept")
            rows.append(
                {
                    "mode": mode,
                    "cap": cap or None,
                    "mean_chars": round(statistics.mean(sizes)),
                    "outcomes": {k: outcomes[k] for k in sorted(outcomes)},
                    "kept": round(outcomes["kept"] / len(pool), 4),
                    "kept_at": {
                        str(k): round(statistics.mean(v), 3)
                        for k, v in sorted(by_position.items())
                    },
                    "kept_in": {
                        k: round(statistics.mean(v), 3) for k, v in by_shape.items()
                    },
                    "ms_per_text_p50": round(statistics.median(spent), 3),
                    "ms_per_text_max": round(max(spent), 3),
                }
            )
    return {"benchmark": "compact_search", "seed": seed, "n": len(pool), "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    report = evaluate(args.seed)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"n={report['n']} records, seed={report['seed']}")
    print(f"{'mode':<11}{'cap':>5}{'chars':>7}{'kept':>7}  at 10/50/90 %          lost")
    for row in report["rows"]:
        at = "/".join(f"{share:.2f}" for share in row["kept_at"].values())
        lost = {k: v for k, v in row["outcomes"].items() if k != "kept"}
        print(
            f"{row['mode']:<11}{row['cap'] or '-':>5}{row['mean_chars']:>7}"
            f"{row['kept']:>7.1%}  {at:<20} {lost} "
            f"{row['ms_per_text_p50']} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

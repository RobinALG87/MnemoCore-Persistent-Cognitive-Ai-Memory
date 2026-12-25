"""Retrieval-only LongMemEval replay: no LLM, no API key, no network.

For every question the haystack is stored in its own SQLite database and searched
once. The score says whether the evidence is among the first hits. It does **not**
say whether a model would answer correctly; ``longmemeval_eval.py`` is for that.
``longmemeval_eval.py`` also documents the dataset file, which you obtain yourself.

Metrics, averaged over all questions, abstention questions included:

* ``any@k`` / ``all@k``: at least one / every evidence session is among the first
  *k* distinct sessions. At ``turn`` granularity the hits are first reduced to
  their sessions, in order.
* ``ndcg@10``: over the same list of sessions, with binary relevance.
* ``turn@k``: one of the first *k* hits holds a turn marked ``has_answer``. A
  question without any marked turn counts as a miss.

Usage::

    PYTHONPATH=src python benchmarks/longmemeval_retrieval.py --dry-run
    PYTHONPATH=src python benchmarks/longmemeval_retrieval.py \\
        --data PATH/longmemeval_s_cleaned.json --granularity turn --workers 8

To compare two versions, let ``PYTHONPATH`` name the ``src`` folder of the one to
measure. With a shared ``--db-dir`` both search the same databases, so only the
search can differ::

    PYTHONPATH=../old/src python benchmarks/longmemeval_retrieval.py --data PATH \\
        --db-dir DBS --out old
    PYTHONPATH=src python benchmarks/longmemeval_retrieval.py --data PATH \\
        --db-dir DBS --out new --compare old/longmemeval-retrieval-hybrid_fts5-session.json

``--as-shipped`` searches with the settings of the MCP server and the CLI, in
databases whose records are as old as their sessions. The other runs leave out
ranking by age, and write every record today, so they cannot show what it does.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import math
import multiprocessing
import os
import platform
import sqlite3
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:  # before the harness import, which would put this checkout's src first
    import mnemocore
except ImportError:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
    import mnemocore

from benchmarks._public_eval import (  # noqa: E402
    EXIT_OK,
    EXIT_USAGE,
    GRANULARITIES,
    MNEMOCORE_VERSION,
    Candidate,
    DatasetFormatError,
    EvalMemory,
    Instance,
    git_info,
    iso_utc,
    latency_stats,
    make_chunks,
    select_questions,
    sha256_file,
    sha256_json,
    write_report,
)
from benchmarks.longmemeval_eval import fixture, load_longmemeval  # noqa: E402
from mnemocore.agent_memory import (  # noqa: E402
    MemoryKind,
    MemoryWrite,
    sqlite_writes,
)
from mnemocore.hybrid import (  # noqa: E402
    DecayConfig,
    SyncHybridMemoryRuntime,
    fts5_available,
)

_PACKAGE = str(Path(mnemocore.__file__).resolve().parent)
# Worker processes start from a copy of sys.path. The harness import may have put
# this checkout's src first there, and they would then measure that instead.
sys.path.insert(0, str(Path(_PACKAGE).parent))

BENCHMARK = "longmemeval_retrieval"
SCHEMA_VERSION = 1
MODES = ("lexical", "hybrid_fts5")
METRICS = (
    "any@1",
    "any@5",
    "any@10",
    "all@5",
    "all@10",
    "ndcg@10",
    "turn@5",
    "turn@10",
)
_CUTOFF = 10
#: Hits read to find the first ten distinct sessions at turn granularity.
_DEPTH = 50
_BATCH = 200


class UsageError(ValueError):
    """The options cannot be used together."""


@dataclasses.dataclass(frozen=True, slots=True)
class Setup:
    """What every question is run with."""

    mode: str
    granularity: str
    planning: bool
    candidate_budget: int
    db_dir: str | None
    timed: bool
    package: str
    as_shipped: bool = False


# ---------------------------------------------------------------------------
# One question
# ---------------------------------------------------------------------------


def score_question(
    evidence: Sequence[str], sessions: Sequence[str], marked: Sequence[bool]
) -> dict[str, float]:
    """Score one ranking: *sessions* are distinct, *marked* says which hits hold an answer turn."""
    wanted = set(evidence)
    metrics = {f"any@{k}": float(bool(wanted & set(sessions[:k]))) for k in (1, 5, 10)}
    metrics |= {f"all@{k}": float(wanted <= set(sessions[:k])) for k in (5, 10)}
    gain = sum(
        1 / math.log2(rank + 2)
        for rank, session in enumerate(sessions[:_CUTOFF])
        if session in wanted
    )
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(wanted), _CUTOFF)))
    metrics["ndcg@10"] = gain / ideal
    metrics |= {f"turn@{k}": float(any(marked[:k])) for k in (5, 10)}
    return metrics


def _open(setup: Setup, instance: Instance, path: Path, mode: str) -> EvalMemory:
    shipped = setup.as_shipped and mode != "lexical"
    memory = EvalMemory(
        mode="lexical" if shipped else mode,
        instance_id=instance.instance_id,
        db_path=path,
        planning=setup.planning,
        candidate_budget=setup.candidate_budget,
        embedder=None,
        semantic_weight=0.0,
    )
    if shipped:
        # As V3StdioMCPServer.open() and the CLI do; everything else is a default.
        memory.runtime = SyncHybridMemoryRuntime(
            memory.memory,
            scope=memory.scope,
            candidate_budget=setup.candidate_budget,
            decay=DecayConfig.kind_aware(),
        )
        search = memory.runtime.recall_with_plan
        # Versions up to 8.0.0 have no such option.
        if "drop_empty_time_window" in inspect.signature(search).parameters:
            memory.runtime.recall_with_plan = partial(  # type: ignore[method-assign]
                search, drop_empty_time_window=True
            )
    return memory


def _remove(path: Path) -> None:
    for suffix in ("", "-wal", "-shm", ".lock"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def _store(setup: Setup, instance: Instance, path: Path) -> None:
    """Write the haystack to *path*; a database is only ever there when complete."""
    part = path.with_suffix(".part")
    _remove(part)
    writes: list[MemoryWrite] = []
    session_starts = []
    for session_index, session in enumerate(instance.sessions):
        session_starts.append((len(writes), session.started_at))
        for index, chunk in enumerate(make_chunks(session, setup.granularity)):
            stamp = iso_utc(session.started_at + timedelta(seconds=index))
            writes.append(
                MemoryWrite(
                    content=chunk.text,
                    kind=MemoryKind.OBSERVATION,
                    confidence=1.0,
                    metadata={
                        "session_id": session.session_id,
                        "ord": [session_index, index],
                        "has_answer": chunk.has_answer,
                    },
                    observed_at=stamp,
                    valid_from=stamp,
                )
            )
    memory = _open(setup, instance, part, "lexical")
    try:
        if setup.as_shipped:
            ends = [start for start, _ in session_starts[1:]] + [len(writes)]
            for (start, moment), end in zip(session_starts, ends, strict=True):
                with patch.object(sqlite_writes, "utc_now", return_value=moment):
                    for at in range(start, end, _BATCH):
                        memory.memory.remember_many(writes[at : min(at + _BATCH, end)])
        else:
            for start in range(0, len(writes), _BATCH):
                memory.memory.remember_many(writes[start : start + _BATCH])
    finally:
        memory.close()
    os.replace(part, path)
    _remove(part)


def _distinct_sessions(hits: Sequence[Candidate]) -> list[str]:
    return list(dict.fromkeys(str(hit.metadata["session_id"]) for hit in hits))


def run_question(task: tuple[Setup, Instance]) -> dict[str, Any]:
    """Store one haystack (unless it is there already), search it and score the hits."""
    setup, instance = task
    if setup.package != _PACKAGE:
        raise RuntimeError(f"measured {_PACKAGE} instead of {setup.package}")
    question = instance.questions[0]
    with tempfile.TemporaryDirectory(prefix="mnemocore_lme_") as temporary:
        name = hashlib.sha256(instance.instance_id.encode("utf-8")).hexdigest()[:20]
        path = Path(setup.db_dir or temporary) / f"{name}.db"
        if not path.exists():
            _store(setup, instance, path)
        memory = _open(setup, instance, path, setup.mode)
        try:
            top = memory.retrieve(question, _CUTOFF)
            latency_ms = None
            if setup.timed:
                start = time.perf_counter()
                memory.retrieve(question, _CUTOFF)
                latency_ms = round((time.perf_counter() - start) * 1000, 3)
            sessions = _distinct_sessions(memory.retrieve(question, _DEPTH))[:_CUTOFF]
        finally:
            memory.close()
    evidence = list(question.evidence_session_ids)
    marked = [bool(hit.metadata["has_answer"]) for hit in top]
    return {
        "question_id": question.question_id,
        "type": question.qtype,
        "evidence_sessions": evidence,
        "sessions": sessions,
        # [session number, chunk number, score]: the same in every database
        "hits": [[*hit.metadata["ord"], round(hit.score, 6)] for hit in top],
        "latency_ms": latency_ms,
        "metrics": score_question(evidence, sessions, marked),
    }


def run_all(
    setup: Setup, instances: Sequence[Instance], workers: int
) -> Iterator[dict[str, Any]]:
    tasks = ((setup, instance) for instance in instances)
    if workers == 1:
        yield from map(run_question, tasks)
        return
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        yield from pool.imap(run_question, tasks)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _means(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    return {
        name: round(sum(r["metrics"][name] for r in records) / len(records), 6)
        for name in METRICS
    }


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_type[record["type"]].append(record)
    timings = [r["latency_ms"] for r in records if r["latency_ms"] is not None]
    return {
        "n": len(records),
        "overall": _means(records),
        "by_type": {
            name: {"n": len(rows), **_means(rows)}
            for name, rows in sorted(by_type.items())
        },
        "warm_latency_ms": latency_stats(timings) if timings else None,
    }


def sign_test(better: int, worse: int) -> float:
    """Two-sided exact p-value for a split of the changed questions this uneven."""
    changed = better + worse
    tail = sum(math.comb(changed, i) for i in range(min(better, worse) + 1))
    return min(1.0, 2 * tail / 2**changed)


def require_comparable(
    old: Mapping[str, Any],
    granularity: str,
    dataset: Mapping[str, Any],
    question_ids: Sequence[str],
    *,
    as_shipped: bool,
) -> None:
    """Refuse a report that measured other questions or other databases."""
    if old["config"]["granularity"] != granularity:
        raise UsageError("the compared run used another granularity")
    if old["config"].get("as_shipped", False) != as_shipped:
        raise UsageError("only one of the two runs used --as-shipped")
    if old["dataset"]["sha256"] != dataset["sha256"]:
        raise UsageError("the compared run used another dataset file")
    if [record["question_id"] for record in old["records"]] != list(question_ids):
        raise UsageError("the compared run used other questions")


def compare(
    old: Sequence[Mapping[str, Any]], new: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Compare the records of two runs over the same questions."""
    pairs = list(zip(old, new, strict=True))
    changes = {}
    for name in METRICS:
        deltas = [b["metrics"][name] - a["metrics"][name] for a, b in pairs]
        better = sum(delta > 1e-9 for delta in deltas)
        worse = sum(delta < -1e-9 for delta in deltas)
        changes[name] = {
            "better": better,
            "worse": worse,
            "mean_change": round(sum(deltas) / len(deltas), 6),
            "p_value": round(sign_test(better, worse), 4),
        }
    return {
        "n": len(pairs),
        "identical_hits": sum(a["hits"] == b["hits"] for a, b in pairs),
        "metrics": changes,
    }


def _row(label: str, n: int, means: Mapping[str, float]) -> str:
    cells = " | ".join(f"{100 * means[name]:.1f}%" for name in METRICS)
    return f"| {label} | {n} | {cells} |"


def render_markdown(report: Mapping[str, Any]) -> str:
    config, summary = report["config"], report["summary"]
    planning = "on" if config["planning_enabled"] else "off"
    if config["as_shipped"]:
        planning += ", as shipped"
    lines = [
        f"## LongMemEval, retrieval only ({config['mode']}, {config['granularity']}, "
        f"planning {planning}, MnemoCore {report['environment']['mnemocore_version']})",
        "",
        "Not QA accuracy: it shows whether the evidence was found, not whether an "
        "answer would be right.",
        "",
        "| Questions | n | " + " | ".join(METRICS) + " |",
        "| --- |" + " ---: |" * (len(METRICS) + 1),
        _row("all", summary["n"], summary["overall"]),
    ]
    lines += [_row(name, row["n"], row) for name, row in summary["by_type"].items()]
    if summary["warm_latency_ms"]:
        warm = summary["warm_latency_ms"]
        lines += ["", f"Repeated search: p50 {warm['p50']} ms, p95 {warm['p95']} ms."]
    comparison = report["comparison"]
    if comparison:
        lines += [
            "",
            f"Same hits and scores as the compared run: "
            f"{comparison['identical_hits']} of {comparison['n']} questions.",
            "",
            "| Metric | better | worse | mean change | sign test p |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        lines += [
            f"| {name} | {row['better']} | {row['worse']} | "
            f"{100 * row['mean_change']:+.2f} | {row['p_value']:.3f} |"
            for name, row in comparison["metrics"].items()
        ]
    if config["dry_run"]:
        lines += ["", "Synthetic fixture: a pipeline check, not a result."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay LongMemEval retrieval offline (bring your own dataset file).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="path to the local official dataset file")
    source.add_argument(
        "--dry-run", action="store_true", help="use the built-in synthetic fixture"
    )
    parser.add_argument("--mode", choices=MODES, default="hybrid_fts5")
    parser.add_argument("--granularity", choices=GRANULARITIES, default="session")
    parser.add_argument(
        "--enable-planning",
        action="store_true",
        help="read time phrases in the question, relative to the question date",
    )
    parser.add_argument(
        "--as-shipped",
        action="store_true",
        help="search as the MCP server and the CLI do, with records of their real "
        "age; includes --enable-planning",
    )
    parser.add_argument("--candidate-budget", type=int, default=10_000)
    parser.add_argument("--types", nargs="+", help="only these question types")
    parser.add_argument(
        "--limit", type=int, help="a seeded random sample of N questions"
    )
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes; response times are only reported with 1",
    )
    parser.add_argument(
        "--db-dir",
        help="keep the databases here and reuse them (about 2 GB at turn granularity)",
    )
    parser.add_argument(
        "--compare", help="result JSON of an earlier run to compare with"
    )
    parser.add_argument("--out", default="benchmark_results/public")
    return parser


def _prepare(
    args: argparse.Namespace,
) -> tuple[list[Instance], dict[str, Any], dict[str, Any] | None]:
    for name in ("candidate_budget", "workers", "limit"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise UsageError(f"--{name.replace('_', '-')} must be >= 1")
    if (args.enable_planning or args.as_shipped) and args.mode == "lexical":
        raise UsageError("--enable-planning and --as-shipped need --mode hybrid_fts5")
    if args.mode != "lexical" and not fts5_available():
        raise UsageError("this SQLite build has no FTS5, which hybrid_fts5 measures")
    # Read first: the new report may replace this file.
    earlier = None
    if args.compare:
        earlier = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        if not isinstance(earlier, dict) or earlier.get("benchmark") != BENCHMARK:
            raise UsageError(f"{args.compare} is not a result of this benchmark")
    if args.dry_run:
        instances = fixture()
        digest = sha256_json([dataclasses.asdict(item) for item in instances])
    else:
        instances = load_longmemeval(Path(args.data))
        digest = sha256_file(Path(args.data))
    instances = select_questions(
        instances, types=args.types, limit=args.limit, seed=args.seed
    )
    # Nothing can be found for a question that names no evidence.
    scored = [item for item in instances if item.questions[0].evidence_session_ids]
    if not scored:
        raise UsageError("no questions selected (check --types / --limit)")
    dataset = {
        "source": "builtin-synthetic-fixture" if args.dry_run else "local-file",
        "sha256": digest,
        "questions_evaluated": len(scored),
        "questions_without_evidence": len(instances) - len(scored),
    }
    if earlier is not None:
        require_comparable(
            earlier,
            args.granularity,
            dataset,
            [item.questions[0].question_id for item in scored],
            as_shipped=args.as_shipped,
        )
    return scored, dataset, earlier


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.enable_planning = args.enable_planning or args.as_shipped
    try:
        instances, dataset, earlier = _prepare(args)
        db_dir = None
        if args.db_dir:
            # Named after the content, so another dataset or chunking never mixes in.
            dated = "-dated" if args.as_shipped else ""
            db_dir = (
                Path(args.db_dir)
                / f"{dataset['sha256'][:12]}-{args.granularity}{dated}"
            )
            db_dir.mkdir(parents=True, exist_ok=True)
    except (UsageError, DatasetFormatError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    setup = Setup(
        mode=args.mode,
        granularity=args.granularity,
        planning=args.enable_planning,
        candidate_budget=args.candidate_budget,
        db_dir=str(db_dir) if db_dir else None,
        timed=args.workers == 1,
        package=_PACKAGE,
        as_shipped=args.as_shipped,
    )
    records = []
    for record in run_all(setup, instances, args.workers):
        records.append(record)
        if len(records) % 50 == 0:
            print(f"{len(records)}/{len(instances)} questions", file=sys.stderr)

    own_source = Path(_PACKAGE).is_relative_to(_REPO_ROOT / "src")
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": BENCHMARK,
        "config": {
            "mode": args.mode,
            "granularity": args.granularity,
            "planning_enabled": args.enable_planning,
            "as_shipped": args.as_shipped,
            "candidate_budget": args.candidate_budget,
            "types": args.types,
            "limit": args.limit,
            "seed": args.seed,
            "workers": args.workers,
            "dry_run": args.dry_run,
        },
        # The commit of this checkout says nothing about a version run from elsewhere.
        "git": git_info() if own_source else None,
        "environment": {
            "mnemocore_version": MNEMOCORE_VERSION,
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "platform": platform.platform(),
        },
        "dataset": dataset,
        "summary": summarize(records),
        "comparison": compare(earlier["records"], records) if earlier else None,
        "records": records,
    }
    planning = "-planning" if args.enable_planning else ""
    if args.as_shipped:
        planning = "-as-shipped"
    dry = "-dry" if args.dry_run else ""
    name = f"longmemeval-retrieval-{args.mode}{planning}-{args.granularity}{dry}.json"
    path = write_report(Path(args.out), report, name)
    print(render_markdown(report))
    print(f"\nresults: {path}", file=sys.stderr)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())

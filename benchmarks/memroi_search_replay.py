"""Replay published MemROI search calls on per-probe MnemoCore snapshots.

No agent, judge, network, or official score. Each snapshot directory must be
named for the probe, e.g. E1-P1, and contain a single pre-probe *.db built
from that probe's allowed history. Never use a post-probe database. Values
from the recorded probes are used only for scoring after retrieval.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from mnemocore import MemoryScope, __version__
from mnemocore.mcp.v3_stdio import V3StdioMCPServer, render_search_text


def rebuild(root: Path) -> None:
    """Recreate pre-probe states with the public v9 planner and ingestion adapter.

    Requires a trusted checkout of sl4m3/memroi on PYTHONPATH. This deliberately
    uses the adapter's local store seam to measure the checkout under test.
    """
    from harness.mnemocore_backend import MnemoCoreBackend, validate_mnemocore_config
    from tools import run_session_baselines as runner

    from mnemocore import SyncAgentMemory

    repo = Path(runner.__file__).resolve().parents[1]
    data = repo / "data/memory-lifecycle-2026-11-22"
    jobs, _, _ = runner.build_jobs(
        {name: data / f"{name}.json" for name in ("corpus", "sessions", "rubric")}
    )
    raw = json.loads((repo / "configs/mnemocore.json").read_text(encoding="utf-8"))
    config = validate_mnemocore_config({**raw, "work_dir": str(root / "ingest")})
    databases = {}

    def open_store(path, config, scenario):
        databases[scenario] = path
        scope = MemoryScope(
            tenant_id=config.tenant_id,
            user_id=config.user_id,
            agent_id=config.agent_id,
            project_id=scenario,
        )
        return SyncAgentMemory.open(path, scope=scope)

    for family in runner._scenario_families(jobs, part2_full_round=False):
        scenario = family["scenario_id"]
        backend = MnemoCoreBackend(
            config, scenario_id=scenario, store_factory=open_store
        )
        try:
            backend.prepare()
            for entry in family["entries"]:
                backend.ingest_rounds(entry["segments"])
                probe = entry["job"]["probe_id"]
                if not re.fullmatch(r"[a-zA-Z0-9_-]+", probe):
                    raise ValueError("Invalid probe id")
                target = root / probe / "snapshot.db"
                target.parent.mkdir()
                with (
                    closing(sqlite3.connect(databases[scenario])) as src,
                    closing(sqlite3.connect(target)) as dest,
                ):
                    src.backup(dest)
        finally:
            backend.close()


def rows(path: Path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def searches(messages):
    for message in messages:
        for call in message.get("tool_calls") or ():
            spec = call.get("function") or call
            if spec["name"] != "memory_search":
                continue
            args = spec["arguments"]
            args = json.loads(args) if isinstance(args, str) else dict(args)
            for k in ("limit", "max_chars", "max_total_chars", "max_depth"):
                if isinstance(args.get(k), str):
                    args[k] = int(args[k])
            if isinstance(args.get("queries"), str):
                try:
                    args["queries"] = json.loads(args["queries"])
                except ValueError:
                    args["queries"] = [args["queries"]]
            yield args


def normalize(text):
    return " ".join(str(text).casefold().split())


def contains(value, text):
    return bool(value and re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text))


async def replay(
    runs: Path, snapshots: Path, *, cap: int | None = None, tokens: bool = False
):
    encoder = None
    if tokens:
        import tiktoken

        encoder = tiktoken.get_encoding("o200k_base")
    requests = defaultdict(list)
    paths = sorted(runs.glob("session-actions-all-mnemocore-8.1.0-r*/*/*/calls.jsonl"))
    if not paths:
        raise ValueError(
            "Expected published MnemoCore 8.1.0 calls under runs/protocol-v9"
        )
    for path in paths:
        last = {c["task_id"]: c["messages"] for c in rows(path)}
        for probe, messages in last.items():
            requests[probe].append(list(searches(messages)))
    answers = defaultdict(set)
    for path in paths:
        for row in rows(path.with_name("probes.jsonl")):
            ev = row["evaluation"]
            for field, status in ev["field_statuses"].items():
                if status == "correct":
                    answers[row["probe_id"], field].add(
                        normalize(ev["recorded_values"].get(field, ""))
                    )
    stats: Counter[str] = Counter()
    for probe, jobs in sorted(requests.items()):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", probe):
            raise ValueError("Invalid probe id")
        (original,) = (snapshots / probe).rglob("*.db")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db = Path(tmp) / "snapshot.db"
            shutil.copyfile(original, db)
            if Path(str(original) + "-wal").exists():
                shutil.copyfile(str(original) + "-wal", str(db) + "-wal")
            scope = MemoryScope(
                tenant_id="local",
                user_id="default",
                agent_id="default",
                project_id=probe.split("-")[0],
            )
            server = await V3StdioMCPServer.open(db, scope=scope)
            try:
                with closing(
                    sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
                ) as conn:
                    corpus = normalize(
                        " ".join(
                            row[0]
                            for row in conn.execute(
                                "select content from memories where scope_key=? and status='active'",
                                (scope.scope_key,),
                            )
                        )
                    )
                if not corpus:
                    raise ValueError("No matching records for " + probe)
                refs = [
                    {v for v in vs if contains(v, corpus)}
                    for (task, _), vs in answers.items()
                    if task == probe
                ]
                for calls in jobs:
                    shown = []
                    for args in calls:
                        if cap is not None:
                            args = {
                                **args,
                                "max_total_chars": min(
                                    args.get("max_total_chars") or cap, cap
                                ),
                            }
                        result = await server.call_tool("memory_search", args)
                        if not result.get("results"):
                            stats["empty"] += 1
                        stats["calls"] += 1
                        wire = json.dumps(result, ensure_ascii=False, sort_keys=True)
                        stats["json_chars"] += len(wire)
                        render = getattr(server, "render_compact_search", None)
                        rendered = (
                            await render(result)
                            if render
                            else render_search_text(result)
                        )
                        stats["framed_chars"] += len(rendered)
                        if encoder:
                            stats["json_tokens"] += len(encoder.encode_ordinary(wire))
                            stats["framed_tokens"] += len(
                                encoder.encode_ordinary(rendered)
                            )
                        shown.append(
                            normalize(
                                " ".join(
                                    hit["content"]
                                    for key in ("results", "later_related")
                                    for hit in result.get(key, [])
                                )
                            )
                        )
                    for ref in filter(bool, refs):
                        stats["literal_fields"] += 1
                        stats["first_search"] += (
                            any(contains(v, shown[0]) for v in ref) if shown else 0
                        )
                        stats["all_searches"] += any(
                            contains(v, t) for v in ref for t in shown
                        )
            finally:
                await server.close()
    return dict(
        version=__version__, repeats=len(paths), probes=len(requests), cap=cap, **stats
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshots", type=Path, help="Quiescent pre-probe databases")
    source.add_argument(
        "--rebuild",
        action="store_true",
        help="Build temporary snapshots using MemROI on PYTHONPATH",
    )
    parser.add_argument("--cap", type=int)
    parser.add_argument(
        "--tokens",
        action="store_true",
        help="Count o200k_base tokens (requires tiktoken and its vocabulary)",
    )
    options = vars(parser.parse_args())
    if options["cap"] is not None and options["cap"] <= 0:
        parser.error("--cap must be a positive number of characters")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        if options.pop("rebuild"):
            options["snapshots"] = Path(scratch)
            rebuild(options["snapshots"])
        print(json.dumps(asyncio.run(replay(**options)), indent=2))

"""Replay the 48 paraphrase fixtures from PERFORMANCE.md, without write keywords.

Run python -m benchmarks.zero_overlap_replay PATH_TO_LONGMEMEVAL_S from repo root.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from benchmarks.longmemeval_eval import load_longmemeval
from mnemocore import MemoryKind, MemoryScope, MemoryWrite, SyncAgentMemory
from mnemocore.hybrid import SyncHybridMemoryRuntime


def replay(dataset: Path, *, semantic: bool = False):
    cases = [
        json.loads(line)
        for line in Path(__file__)
        .with_name("zero_overlap.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    distractors = [
        MemoryWrite(turn.text.strip()[:4000], MemoryKind.OBSERVATION, 1.0)
        for session in load_longmemeval(dataset)[7].sessions
        for turn in session.turns
        if turn.speaker.lower() == "user" and turn.text.strip()
    ]
    embedder = None
    if semantic:
        from mnemocore.hybrid.semantic import FastEmbedAdapter

        embedder = FastEmbedAdapter()
    scope = MemoryScope(tenant_id="zo", user_id="u", agent_id="a")
    scores = {mode: {k: 0 for k in (1, 5, 10)} for mode in ("plain", "multi_query")}
    with (
        tempfile.TemporaryDirectory() as tmp,
        SyncAgentMemory.open(Path(tmp) / "zo.db", scope=scope) as memory,
    ):
        memory.remember_many(distractors)
        ids = [
            memory.remember(p["fact"], kind=MemoryKind.OBSERVATION).id for p in cases
        ]
        with SyncHybridMemoryRuntime(
            memory,
            scope=scope,
            candidate_budget=10000,
            embedder=embedder,
            semantic_weight=0.5 if semantic else 0.0,
        ) as runtime:
            for case, target in zip(cases, ids, strict=True):
                for mode, response in (
                    ("plain", runtime.recall_with_plan(scope, case["query"], limit=10)),
                    (
                        "multi_query",
                        runtime.recall_multi_query(
                            scope, case["query"], queries=case["queries"], limit=10
                        ),
                    ),
                ):
                    ranked = [hit.memory.id for hit in response.results]
                    for k in scores[mode]:
                        scores[mode][k] += target in ranked[:k]
    return {
        "pairs": len(cases),
        "distractors": len(distractors),
        "semantic": semantic,
        "hits": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--semantic", action="store_true", help="Use FastEmbed (may download a model)"
    )
    print(json.dumps(replay(**vars(parser.parse_args()))))

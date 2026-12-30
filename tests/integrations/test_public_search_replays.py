"""Offline regression fixtures for the public search replays."""

import json

import pytest

from benchmarks.memroi_search_replay import replay
from benchmarks.swedish_search_eval import evaluate
from mnemocore import AgentMemory, MemoryScope


async def test_swedish_evidence_and_limits(tmp_path):
    result = await evaluate(tmp_path)
    assert result["false_empty"] == result["unsupported_hit"] == 0
    assert result["correct_first"] >= 4
    assert result["outdated_unflagged"] <= 1
    assert result["cases"]["time"] == "correct_first"
    for case in ("negation", "correction", "unit"):
        assert result["cases"][case] in ("hint", "correct_first")


async def test_published_replay_uses_only_last_transcript_and_visible_values(tmp_path):
    run = tmp_path / "session-actions-all-mnemocore-8.1.0-r1/1/repeat"
    run.mkdir(parents=True)
    snapshots = tmp_path / "snapshots"
    db = snapshots / "E1-P1" / "pre.db"
    db.parent.mkdir(parents=True)
    scope = MemoryScope(
        tenant_id="local", user_id="default", agent_id="default", project_id="E1"
    )
    async with await AgentMemory.open(db, scope=scope) as memory:
        await memory.remember("Iris uses port 4567.")
    before = db.read_bytes()
    call = {
        "name": "memory_search",
        "arguments": json.dumps({"query": "Iris port", "limit": "1"}),
    }
    messages = [{"tool_calls": [{"function": call}]}]
    row = {"task_id": "E1-P1", "messages": messages}
    (run / "calls.jsonl").write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
    (run / "probes.jsonl").write_text(
        json.dumps(
            {
                "probe_id": "E1-P1",
                "evaluation": {
                    "field_statuses": {
                        "port": "correct",
                        "outside": "correct",
                        "substring": "correct",
                        "name": "wrong",
                    },
                    "recorded_values": {
                        "port": "4567",
                        "outside": "missing",
                        "substring": "456",
                        "name": "Iris",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    result = await replay(tmp_path, snapshots)
    assert result["probes"] == result["calls"] == result["literal_fields"] == 1
    assert result["first_search"] == result["all_searches"] == 1
    assert db.read_bytes() == before
    with pytest.raises(ValueError, match="Invalid probe id"):
        row["task_id"] = "../E1-P1"
        (run / "calls.jsonl").write_text(json.dumps(row), encoding="utf-8")
        await replay(tmp_path, snapshots)

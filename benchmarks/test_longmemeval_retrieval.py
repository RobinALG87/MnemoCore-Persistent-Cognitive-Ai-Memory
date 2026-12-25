"""Offline tests for the retrieval-only LongMemEval replay."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks import longmemeval_retrieval as replay
from benchmarks.longmemeval_eval import synthetic_raw_fixture

_REPO_ROOT = Path(__file__).resolve().parent.parent


def run(tmp_path: Path, *options: str, out: str = "out") -> dict:
    assert replay.main(["--dry-run", "--out", str(tmp_path / out), *options]) == 0
    (path,) = (tmp_path / out).glob("*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_ranking_is_scored_by_hand_counted_values() -> None:
    metrics = replay.score_question(
        ["s1", "s2"],
        ["other", "s2", "x", "y", "z", "s1"],
        [False] * 5 + [True],
    )
    ideal = 1 + 1 / math.log2(3)
    assert metrics == {
        "any@1": 0.0,
        "any@5": 1.0,
        "any@10": 1.0,
        "all@5": 0.0,
        "all@10": 1.0,
        "ndcg@10": pytest.approx((1 / math.log2(3) + 1 / math.log2(7)) / ideal),
        "turn@5": 0.0,
        "turn@10": 1.0,
    }
    assert set(metrics) == set(replay.METRICS)
    assert set(replay.score_question(["s1"], ["s1"], [True]).values()) == {1.0}
    assert set(replay.score_question(["s1"], [], []).values()) == {0.0}


def test_the_sign_test_matches_known_values() -> None:
    assert replay.sign_test(0, 0) == 1.0
    assert replay.sign_test(3, 3) == 1.0
    assert replay.sign_test(9, 1) == replay.sign_test(1, 9) == 22 / 1024


@pytest.mark.parametrize("granularity", ["session", "turn"])
@pytest.mark.parametrize("mode", ["lexical", "hybrid_fts5"])
def test_the_fixture_runs_offline(
    tmp_path, capsys, mode: str, granularity: str
) -> None:
    report = run(tmp_path, "--mode", mode, "--granularity", granularity)
    assert report["dataset"]["questions_evaluated"] == len(report["records"]) > 0
    assert report["summary"]["overall"]["any@5"] == 1.0
    assert report["summary"]["warm_latency_ms"]["p50"] > 0
    assert sum(row["n"] for row in report["summary"]["by_type"].values()) == len(
        report["records"]
    )
    printed = capsys.readouterr().out
    assert "Not QA accuracy" in printed
    assert "not a result" in printed


def test_kept_databases_give_an_identical_second_run(tmp_path, monkeypatch) -> None:
    kept = ("--granularity", "turn", "--db-dir", str(tmp_path / "dbs"))
    run(tmp_path, *kept, out="first")
    (earlier,) = (tmp_path / "first").glob("*.json")

    def fail(*_args: object) -> None:
        raise AssertionError("a finished database was written again")

    monkeypatch.setattr(replay, "_store", fail)
    second = run(tmp_path, *kept, "--compare", str(earlier), out="second")
    comparison = second["comparison"]
    assert comparison["identical_hits"] == comparison["n"] == len(second["records"])
    assert all(
        row["better"] == row["worse"] == 0 for row in comparison["metrics"].values()
    )
    assert not list((tmp_path / "dbs").rglob("*.part*"))


def test_as_shipped_searches_like_the_server_among_records_of_their_real_age(
    tmp_path, monkeypatch
) -> None:
    seen = []
    retrieve = replay.EvalMemory.retrieve

    def spy(memory, question, top_k):
        runtime = memory.runtime._runtime
        ages = {
            record.updated_at.date() == record.observed_at.date()
            for record in memory.memory.list(limit=100)
        }
        seen.append((runtime._decay, runtime._enable_planning, ages))
        return retrieve(memory, question, top_k)

    monkeypatch.setattr(replay.EvalMemory, "retrieve", spy)
    report = run(tmp_path, "--as-shipped", "--granularity", "turn")

    assert report["config"]["as_shipped"] is True
    assert report["config"]["planning_enabled"] is True
    assert seen
    for decay, planning, ages in seen:
        assert decay == replay.DecayConfig.kind_aware()
        assert planning is True and ages == {True}


def test_as_shipped_searches_all_dates_when_the_period_is_empty(tmp_path) -> None:
    (raw,) = [item for item in synthetic_raw_fixture() if item["question_type"]][:1]
    raw = {**raw, "question": f"{raw['question']} yesterday"}
    data = tmp_path / "one.json"
    data.write_text(json.dumps([raw]), encoding="utf-8")

    found = {}
    for option in ("--enable-planning", "--as-shipped"):
        out = tmp_path / option.strip("-")
        arguments = ["--data", str(data), "--granularity", "turn", "--out", str(out)]
        assert replay.main([*arguments, option]) == 0
        (path,) = out.glob("*.json")
        (record,) = json.loads(path.read_text(encoding="utf-8"))["records"]
        found[option] = bool(record["hits"])

    assert found == {"--enable-planning": False, "--as-shipped": True}


def test_a_comparison_counts_the_questions_that_changed(tmp_path) -> None:
    new = run(tmp_path)["records"]
    old = json.loads(json.dumps(new))
    old[0]["metrics"]["any@1"] = 0.0
    old[0]["hits"] = []
    result = replay.compare(old, new)
    assert result["identical_hits"] == result["n"] - 1
    assert result["metrics"]["any@1"]["better"] == 1
    assert result["metrics"]["any@1"]["worse"] == 0


def test_a_run_that_cannot_be_compared_stops_before_measuring(
    tmp_path, capsys, monkeypatch
) -> None:
    run(tmp_path, out="first")
    (earlier,) = (tmp_path / "first").glob("*.json")
    monkeypatch.setattr(replay, "run_all", lambda *_: pytest.fail("measured anyway"))
    options = ["--dry-run", "--out", str(tmp_path / "second"), "--compare"]
    assert replay.main([*options, str(earlier), "--granularity", "turn"]) == 2
    assert "granularity" in capsys.readouterr().err
    assert replay.main([*options, str(earlier), "--as-shipped"]) == 2
    assert "--as-shipped" in capsys.readouterr().err
    assert replay.main([*options, str(earlier), "--limit", "2"]) == 2
    assert "other questions" in capsys.readouterr().err
    data = tmp_path / "data.json"
    data.write_text(json.dumps(synthetic_raw_fixture()), encoding="utf-8")
    assert replay.main(["--data", str(data), *options[1:], str(earlier)]) == 2
    assert "dataset" in capsys.readouterr().err
    data.write_text("[]", encoding="utf-8")
    assert replay.main([*options, str(data)]) == 2
    assert not (tmp_path / "second").exists()


@pytest.mark.parametrize(
    "options",
    [
        ["--workers", "0"],
        ["--limit", "0"],
        ["--types", "no-such-type"],
        ["--mode", "lexical", "--enable-planning"],
        ["--compare", "missing.json"],
    ],
)
def test_wrong_options_exit_with_2(tmp_path, options: list[str]) -> None:
    assert replay.main(["--dry-run", "--out", str(tmp_path / "out"), *options]) == 2
    assert not (tmp_path / "out").exists()


def test_the_script_reads_a_file_in_parallel_and_keeps_paths_out(tmp_path) -> None:
    """Runs as a user would: a real process, a dataset file and worker processes."""
    data = tmp_path / "data.json"
    data.write_text(json.dumps(synthetic_raw_fixture()), encoding="utf-8")
    done = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "benchmarks" / "longmemeval_retrieval.py"),
            *("--data", str(data), "--out", str(tmp_path / "out")),
            *("--workers", "2", "--enable-planning"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    (path,) = (tmp_path / "out").glob("*.json")
    text = path.read_text(encoding="utf-8")
    report = json.loads(text)
    assert report["dataset"]["sha256"] == replay.sha256_file(data)
    assert report["summary"]["warm_latency_ms"] is None
    assert json.dumps(str(tmp_path))[1:-1] not in text


def test_worker_processes_measure_the_version_on_pythonpath(tmp_path) -> None:
    """Also when this checkout is not installed, so nothing else points at a src."""
    ignore = shutil.ignore_patterns("__pycache__")
    for name in ("checkout", "other"):
        shutil.copytree(_REPO_ROOT / "src", tmp_path / name / "src", ignore=ignore)
    (tmp_path / "checkout" / "benchmarks").mkdir()
    for source in (_REPO_ROOT / "benchmarks").glob("*.py"):
        shutil.copy(source, tmp_path / "checkout" / "benchmarks")
    done = subprocess.run(
        [
            sys.executable,
            str(tmp_path / "checkout" / "benchmarks" / "longmemeval_retrieval.py"),
            *("--dry-run", "--workers", "2", "--out", str(tmp_path / "out")),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path / "other" / "src")},
    )
    assert done.returncode == 0, done.stderr
    (path,) = (tmp_path / "out").glob("*.json")
    # Only the checkout's own code is labelled with its commit.
    assert json.loads(path.read_text(encoding="utf-8"))["git"] is None


def test_a_worker_with_another_version_stops_the_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(replay, "_PACKAGE", str(tmp_path / "other"))
    setup = replay.Setup("lexical", "session", False, 100, None, False, "expected")
    with pytest.raises(RuntimeError, match="expected"):
        replay.run_question((setup, replay.fixture()[0]))

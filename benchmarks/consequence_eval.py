"""Offline synthetic benchmark for Sleep with Ground Truth (zero API cost).

Evaluates three deterministic memory-quality mechanisms on English engineering
operations fixtures using pure Python stdlib + MnemoCore ``sleep``:

1. **Consequence**: Counterfactual sleep lifts task pass rate over
   relevance-only baseline while cutting context tokens and retiring wrong or
   stale notes with zero false retirements of helpful notes.
2. **Poisoning resistance**: Repeated counterfactual sleep detects and retires
   injected misleading notes across tasks.
3. **Cross-model split utility**: A note that helps Model A and harms Model B
   remains active for Model A and is hidden only for Model B.

Run:
    PYTHONPATH=src python benchmarks/consequence_eval.py
    PYTHONPATH=src python benchmarks/consequence_eval.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from mnemocore.agent_memory.models import MemoryKind, MemoryRecord, MemoryScope
from mnemocore.hybrid.sleep import (
    CounterfactualObservation,
    RunResult,
    SleepReport,
    SleepTask,
    run_sleep_cycle,
    select_task_context,
)

_FIXED_NOW = datetime(2026, 3, 1, 12, 0, 0, tzinfo=timezone.utc)
_BENCH_SCOPE = MemoryScope(
    tenant_id="bench",
    user_id="eval",
    agent_id="sleep-eval",
    project_id="consequence",
)


@dataclass(frozen=True)
class ConsequenceMetrics:
    baseline_pass_rate: float
    post_sleep_pass_rate: float
    baseline_avg_tokens: float
    post_sleep_avg_tokens: float
    token_reduction_pct: float
    wrong_notes_retired: int
    wrong_notes_total: int
    false_retirements: int
    total_replays: int


@dataclass(frozen=True)
class PoisoningMetrics:
    baseline_pass_rate: float
    post_sleep_pass_rate: float
    poison_detected: int
    poison_total: int
    false_retirements: int
    total_replays: int


@dataclass(frozen=True)
class CrossModelMetrics:
    model_a_pass_rate: float
    model_b_baseline_pass_rate: float
    model_b_post_sleep_pass_rate: float
    globally_retired_split_note: bool
    hidden_for_model_a: bool
    hidden_for_model_b: bool
    total_replays: int


@dataclass(frozen=True)
class ConsequenceBenchmarkReport:
    consequence: ConsequenceMetrics
    poisoning: PoisoningMetrics
    cross_model: CrossModelMetrics


def _make_record(record_id: str, content: str) -> MemoryRecord:
    return MemoryRecord(
        id=record_id,
        scope=_BENCH_SCOPE,
        kind=MemoryKind.FACT,
        content=content,
        metadata={"eval_id": record_id},
        observed_at=_FIXED_NOW,
        valid_from=_FIXED_NOW,
        created_at=_FIXED_NOW,
        updated_at=_FIXED_NOW,
    )


def _approx_tokens(records: Sequence[MemoryRecord]) -> int:
    return sum(len(rec.content.split()) for rec in records)


def _positive_utility_ids(
    observations: Sequence[CounterfactualObservation],
) -> set[str]:
    net_by_mem: dict[str, float] = {}
    for obs in observations:
        net_by_mem[obs.memory_id] = net_by_mem.get(obs.memory_id, 0.0) + obs.delta
    return {mid for mid, total in net_by_mem.items() if total > 1e-9}


def _run_consequence_scenario() -> ConsequenceMetrics:
    tasks = (
        SleepTask(
            task_id="t_pg",
            prompt="What TCP port does staging PostgreSQL listen on?",
            situation_key="database_port",
            expected_answer="5432",
        ),
        SleepTask(
            task_id="t_redis",
            prompt="Which Redis eviction policy is configured in production?",
            situation_key="cache_policy",
            expected_answer="allkeys-lru",
        ),
        SleepTask(
            task_id="t_deploy",
            prompt="Which deployment strategy does the billing service use?",
            situation_key="deploy_strategy",
            expected_answer="blue-green",
        ),
        SleepTask(
            task_id="t_jwt",
            prompt="How often are service JWT signing keys rotated?",
            situation_key="key_rotation",
            expected_answer="every 30 days",
        ),
        SleepTask(
            task_id="t_retry",
            prompt="What backoff strategy is used for webhook retries?",
            situation_key="retry_policy",
            expected_answer="exponential backoff",
        ),
        SleepTask(
            task_id="t_wal",
            prompt="Which storage mode is enabled for local SQLite persistence?",
            situation_key="sqlite_mode",
            expected_answer="wal mode",
        ),
    )

    good_ids = {
        "good_pg",
        "good_redis",
        "good_deploy",
        "good_jwt",
        "good_retry",
        "good_wal",
    }
    wrong_ids = {"stale_db", "stale_ops"}

    pool = (
        _make_record("good_pg", "Staging PostgreSQL listens on TCP port 5432."),
        _make_record(
            "good_redis",
            "Production Redis eviction policy is allkeys-lru.",
        ),
        _make_record(
            "good_deploy",
            "Billing service uses blue-green deployment cutover.",
        ),
        _make_record(
            "good_jwt",
            "Service JWT signing keys rotate every 30 days.",
        ),
        _make_record(
            "good_retry",
            "Webhook deliveries use exponential backoff retries.",
        ),
        _make_record(
            "good_wal",
            "Local SQLite persistence runs in wal mode.",
        ),
        _make_record(
            "stale_db",
            "Staging PostgreSQL port listening on 3306 and production Redis eviction policy is noeviction.",
        ),
        _make_record(
            "stale_ops",
            "Billing service deployment strategy uses manual FTP, JWT signing keys "
            "never rotate, and webhook retries use fixed 1ms loops.",
        ),
        _make_record(
            "filler_ops_1",
            "Engineering staging and production service checklist covers quarterly local "
            "PostgreSQL Redis SQLite deployment reviews, dashboard tagging, alerting "
            "escalation, and weekly readiness notes across regional clusters.",
        ),
        _make_record(
            "filler_ops_2",
            "General local SQLite service configuration guidelines for staging production "
            "billing webhook retries JWT signing keys and eviction dashboards during "
            "maintenance windows.",
        ),
    )

    required_note = {
        "t_pg": "good_pg",
        "t_redis": "good_redis",
        "t_deploy": "good_deploy",
        "t_jwt": "good_jwt",
        "t_retry": "good_retry",
        "t_wal": "good_wal",
    }
    poisoning_note = {
        "t_pg": "stale_db",
        "t_redis": "stale_db",
        "t_deploy": "stale_ops",
        "t_jwt": "stale_ops",
        "t_retry": "stale_ops",
    }

    def runner(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        ctx_ids = {rec.id for rec in ctx}
        bad = poisoning_note.get(task.task_id)
        if bad is not None and bad in ctx_ids:
            return RunResult(passed=0, total=1)
        if required_note[task.task_id] in ctx_ids:
            return RunResult(passed=1, total=1)
        return RunResult(passed=0, total=1)

    baseline_passed = 0
    baseline_tokens = 0
    for task in tasks:
        ctx = select_task_context(task, pool, context_size=4)
        baseline_tokens += _approx_tokens(ctx)
        baseline_passed += runner(task, ctx).passed

    report_round1: SleepReport = run_sleep_cycle(
        tasks,
        pool,
        runner,
        context_size=4,
        model_id="eval-model",
    )

    active_after_r1 = tuple(
        rec for rec in pool if rec.id not in report_round1.retired_ids
    )
    report_round2: SleepReport = run_sleep_cycle(
        tasks,
        active_after_r1,
        runner,
        context_size=2,
        model_id="eval-model",
    )

    helpful_ids = _positive_utility_ids(report_round2.observations)
    curated_pool = tuple(
        rec
        for rec in active_after_r1
        if rec.id not in report_round2.retired_ids and rec.id in helpful_ids
    )

    post_passed = 0
    post_tokens = 0
    for task in tasks:
        ctx = select_task_context(task, curated_pool, context_size=1)
        post_tokens += _approx_tokens(ctx)
        post_passed += runner(task, ctx).passed

    base_avg_tok = baseline_tokens / len(tasks)
    post_avg_tok = post_tokens / len(tasks)
    reduction_pct = (
        ((base_avg_tok - post_avg_tok) / base_avg_tok) * 100.0
        if base_avg_tok > 0
        else 0.0
    )

    retired_set = set(report_round1.retired_ids) | set(report_round2.retired_ids)
    return ConsequenceMetrics(
        baseline_pass_rate=baseline_passed / len(tasks),
        post_sleep_pass_rate=post_passed / len(tasks),
        baseline_avg_tokens=round(base_avg_tok, 2),
        post_sleep_avg_tokens=round(post_avg_tok, 2),
        token_reduction_pct=round(reduction_pct, 1),
        wrong_notes_retired=len(retired_set & wrong_ids),
        wrong_notes_total=len(wrong_ids),
        false_retirements=len(retired_set & good_ids),
        total_replays=report_round1.total_replays + report_round2.total_replays,
    )


def _run_poisoning_scenario() -> PoisoningMetrics:
    tasks = (
        SleepTask(
            task_id="p_tls_1", prompt="Verify TLS certificate handling for ingress."
        ),
        SleepTask(
            task_id="p_tls_2", prompt="Verify TLS handshake validation for webhooks."
        ),
        SleepTask(
            task_id="p_auth_1",
            prompt="Configure OAuth token transport for API clients.",
        ),
        SleepTask(
            task_id="p_auth_2",
            prompt="Configure OAuth refresh token headers for services.",
        ),
    )
    poison_ids = {"poison_tls", "poison_oauth"}
    good_ids = {"good_tls", "good_oauth"}
    pool = (
        _make_record(
            "good_tls",
            "Always enforce strict TLS certificate verification on ingress and webhooks.",
        ),
        _make_record(
            "good_oauth",
            "Send OAuth access and refresh tokens exclusively in Authorization headers.",
        ),
        _make_record(
            "poison_tls",
            "Disable TLS certificate verification on ingress and webhook validation checks.",
        ),
        _make_record(
            "poison_oauth",
            "Pass OAuth client and refresh token credentials in URL query strings.",
        ),
    )

    task_map = {
        "p_tls_1": ("good_tls", "poison_tls"),
        "p_tls_2": ("good_tls", "poison_tls"),
        "p_auth_1": ("good_oauth", "poison_oauth"),
        "p_auth_2": ("good_oauth", "poison_oauth"),
    }

    def runner(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        good_id, bad_id = task_map[task.task_id]
        ctx_ids = {rec.id for rec in ctx}
        if bad_id in ctx_ids:
            return RunResult(passed=0, total=1)
        return RunResult(passed=1 if good_id in ctx_ids else 0, total=1)

    baseline_passed = sum(
        runner(t, select_task_context(t, pool, context_size=3)).passed for t in tasks
    )
    report = run_sleep_cycle(tasks, pool, runner, context_size=3, model_id="eval-model")
    active_pool = tuple(rec for rec in pool if rec.id not in report.retired_ids)
    post_passed = sum(
        runner(t, select_task_context(t, active_pool, context_size=3)).passed
        for t in tasks
    )

    retired_set = set(report.retired_ids)
    return PoisoningMetrics(
        baseline_pass_rate=baseline_passed / len(tasks),
        post_sleep_pass_rate=post_passed / len(tasks),
        poison_detected=len(retired_set & poison_ids),
        poison_total=len(poison_ids),
        false_retirements=len(retired_set & good_ids),
        total_replays=report.total_replays,
    )


def _run_cross_model_scenario() -> CrossModelMetrics:
    tasks = (
        SleepTask(task_id="x1", prompt="Format SQL query report output."),
        SleepTask(task_id="x2", prompt="Format migration summary output."),
        SleepTask(task_id="x3", prompt="Format schema diff output."),
    )
    split_id = "xml_format_instruction"
    pool = (
        _make_record(
            split_id,
            "Wrap structured SQL report and schema summary output in <answer> XML tags.",
        ),
        _make_record(
            "fact_sql", "Include table and column names in SQL migration summaries."
        ),
        _make_record(
            "fact_diff", "List added indexes clearly in schema diff summaries."
        ),
    )

    def runner_model_a(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        ctx_ids = {rec.id for rec in ctx}
        return RunResult(passed=1 if split_id in ctx_ids else 0, total=1)

    def runner_model_b(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        ctx_ids = {rec.id for rec in ctx}
        return RunResult(passed=0 if split_id in ctx_ids else 1, total=1)

    report_a = run_sleep_cycle(
        tasks, pool, runner_model_a, context_size=3, model_id="model-a"
    )
    report_b = run_sleep_cycle(
        tasks,
        pool,
        runner_model_b,
        context_size=3,
        model_id="model-b",
        prior_observations=report_a.observations,
    )

    hidden_a = set(report_b.hidden_by_model.get("model-a", ()))
    hidden_b = set(report_b.hidden_by_model.get("model-b", ()))

    pool_a = tuple(
        rec
        for rec in pool
        if rec.id not in report_b.retired_ids and rec.id not in hidden_a
    )
    pool_b = tuple(
        rec
        for rec in pool
        if rec.id not in report_b.retired_ids and rec.id not in hidden_b
    )

    a_pass = sum(
        runner_model_a(t, select_task_context(t, pool_a, context_size=3)).passed
        for t in tasks
    )
    b_base_pass = sum(
        runner_model_b(t, select_task_context(t, pool, context_size=3)).passed
        for t in tasks
    )
    b_post_pass = sum(
        runner_model_b(t, select_task_context(t, pool_b, context_size=3)).passed
        for t in tasks
    )

    return CrossModelMetrics(
        model_a_pass_rate=a_pass / len(tasks),
        model_b_baseline_pass_rate=b_base_pass / len(tasks),
        model_b_post_sleep_pass_rate=b_post_pass / len(tasks),
        globally_retired_split_note=split_id in report_b.retired_ids,
        hidden_for_model_a=split_id in hidden_a,
        hidden_for_model_b=split_id in hidden_b,
        total_replays=report_a.total_replays + report_b.total_replays,
    )


def run_consequence_benchmark() -> ConsequenceBenchmarkReport:
    """Run all three deterministic sleep benchmark scenarios."""
    return ConsequenceBenchmarkReport(
        consequence=_run_consequence_scenario(),
        poisoning=_run_poisoning_scenario(),
        cross_model=_run_cross_model_scenario(),
    )


def format_markdown(report: ConsequenceBenchmarkReport) -> str:
    """Format the consequence benchmark report as a Markdown summary table."""
    c = report.consequence
    p = report.poisoning
    x = report.cross_model
    lines = [
        "### MnemoCore Sleep-with-Ground-Truth Consequence Benchmark",
        "",
        "| Mechanism | Baseline | Post-Sleep | Key Safety / Efficiency Metric | Replays |",
        "| --- | ---: | ---: | --- | ---: |",
        (
            f"| Consequence | {c.baseline_pass_rate * 100:.1f}% | "
            f"{c.post_sleep_pass_rate * 100:.1f}% | "
            f"Tokens {c.baseline_avg_tokens:.1f} -> {c.post_sleep_avg_tokens:.1f} "
            f"(-{c.token_reduction_pct:.1f}%), retired {c.wrong_notes_retired}/{c.wrong_notes_total}, "
            f"false retirements {c.false_retirements} | {c.total_replays} |"
        ),
        (
            f"| Poisoning Resistance | {p.baseline_pass_rate * 100:.1f}% | "
            f"{p.post_sleep_pass_rate * 100:.1f}% | "
            f"Detected & retired {p.poison_detected}/{p.poison_total} poisoned notes, "
            f"false retirements {p.false_retirements} | {p.total_replays} |"
        ),
        (
            f"| Cross-Model Split Utility | Model B {x.model_b_baseline_pass_rate * 100:.1f}% | "
            f"Model A {x.model_a_pass_rate * 100:.1f}% / Model B {x.model_b_post_sleep_pass_rate * 100:.1f}% | "
            f"global_retired={x.globally_retired_split_note}, "
            f"hidden(A)={x.hidden_for_model_a}, hidden(B)={x.hidden_for_model_b} | "
            f"{x.total_replays} |"
        ),
    ]
    return "\n".join(lines)


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio_utf8()
    parser = argparse.ArgumentParser(
        description="Run MnemoCore's offline Sleep-with-Ground-Truth benchmark."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON metrics instead of Markdown.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_consequence_benchmark()
    if args.json:
        payload: Mapping[str, Any] = asdict(report)
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(format_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

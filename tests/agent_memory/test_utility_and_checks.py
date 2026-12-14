"""Tests for deterministic check receipts and the counterfactual utility ledger."""

from __future__ import annotations

import math
import sqlite3

import pytest

from mnemocore.agent_memory.checks import (
    CheckVerdict,
    ReceiptError,
    verdict_from_checks,
    verdict_from_tests,
)
from mnemocore.agent_memory.errors import MemoryNotFoundError, ValidationError
from mnemocore.agent_memory.models import MemoryScope
from mnemocore.agent_memory.utility import (
    ONLINE_RANK_WEIGHT,
    POOL_K,
    OutcomeSource,
    PrunePolicy,
    UtilityLedger,
    UtilityStats,
)


def _scope(
    user: str = "u1", agent: str = "a1", project: str | None = "p1"
) -> MemoryScope:
    return MemoryScope(user_id=user, agent_id=agent, project_id=project)


def _memory_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# ---------------------------------------------------------------------------
# Check receipt aggregation
# ---------------------------------------------------------------------------


def test_verdict_from_checks_happy_path_and_non_required_extra() -> None:
    checks = [
        {"check_id": "unit", "status": "passed", "test_count": 12, "exit_code": 0},
        {"check_id": "lint", "status": "passed", "exit_code": 0},
        {"check_id": "optional", "status": "failed", "exit_code": 1},
    ]
    assert verdict_from_checks(checks, required=["unit", "lint"]) is CheckVerdict.ALLOW


def test_verdict_from_checks_failed_blocks_and_missing_reviews() -> None:
    checks = [
        {"check_id": "unit", "status": "passed", "test_count": 5, "exit_code": 0},
        {"check_id": "typecheck", "status": "failed", "exit_code": 1},
    ]
    assert (
        verdict_from_checks(checks, required=["unit", "typecheck", "missing"])
        is CheckVerdict.BLOCK
    )
    assert (
        verdict_from_checks([checks[0]], required=["unit", "missing"])
        is CheckVerdict.REVIEW
    )


def test_verdict_from_checks_zero_tests_never_passes() -> None:
    checks = [
        {"check_id": "unit", "status": "passed", "test_count": 0, "exit_code": 0},
    ]
    assert verdict_from_checks(checks, required=["unit"]) is CheckVerdict.REVIEW


@pytest.mark.parametrize(
    "bad_checks,required",
    [
        ([{"check_id": "unit", "status": "passed", "test_count": -1}], ["unit"]),
        ([{"check_id": "unit", "status": "passed", "test_count": False}], ["unit"]),
        ([{"check_id": "unit", "status": "passed", "test_count": True}], ["unit"]),
        ([{"check_id": "unit", "status": "passed", "exit_code": False}], ["unit"]),
        ([{"check_id": "unit", "status": "passed", "exit_code": True}], ["unit"]),
        ([{"check_id": "unit", "status": "passed", "exit_code": 1}], ["unit"]),
        (
            [
                {"check_id": "unit", "status": "passed"},
                {"check_id": "unit", "status": "passed"},
            ],
            ["unit"],
        ),
        ([{"check_id": "", "status": "passed"}], ["unit"]),
        ([{"check_id": "unit", "status": "unknown"}], ["unit"]),
        ([{"check_id": "unit", "status": "passed"}], []),
        ([{"check_id": "unit", "status": "passed"}], ["   "]),
    ],
)
def test_verdict_from_checks_rejects_malformed_receipts(
    bad_checks: list[dict[str, object]],
    required: list[str],
) -> None:
    with pytest.raises(ReceiptError):
        verdict_from_checks(bad_checks, required=required)


def test_verdict_from_tests_honest_aggregation() -> None:
    assert verdict_from_tests(3, 0) is CheckVerdict.ALLOW
    assert verdict_from_tests(0, 0) is CheckVerdict.REVIEW
    assert verdict_from_tests(5, 1) is CheckVerdict.BLOCK
    assert verdict_from_tests(5, 0, errors=1) is CheckVerdict.BLOCK
    with pytest.raises(ReceiptError):
        verdict_from_tests(-1, 0)
    with pytest.raises(ReceiptError):
        verdict_from_tests(True, 0)


# ---------------------------------------------------------------------------
# Counterfactual utility ledger
# ---------------------------------------------------------------------------


def test_beta_posterior_and_online_zero_ranking_weight() -> None:
    assert ONLINE_RANK_WEIGHT == 0.0
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    # Uncredited memory starts at Beta(1, 1) prior = 0.5.
    assert ledger.stats(scope, "m1").score == pytest.approx(0.5)
    assert ledger.contextual_utility(scope, "m1").level == "prior"

    # 50 online outcomes across distinct tasks must NEVER alter score, hiding, or retirement.
    for i in range(50):
        credited = ledger.record_online(
            scope,
            f"online-task-{i}",
            ["m1"],
            CheckVerdict.BLOCK,
            model_id="model-a",
            agent_id="agent-a",
            situation_key="deploy",
        )
        assert credited == 1

    st = ledger.stats(scope, "m1")
    assert st.online_hurts == pytest.approx(50.0)
    assert st.score == pytest.approx(0.5)
    assert ledger.contextual_utility(
        scope, "m1", situation_key="deploy", model_id="model-a", agent_id="agent-a"
    ).score == pytest.approx(0.5)
    assert ledger.hidden_for(scope, "model-a", ["m1"]) == set()
    assert ledger.prune(scope) == {"retire": [], "dormant": []}

    # Verified counterfactual credit moves Beta posterior cleanly.
    ledger.record_outcome(scope, "m1", "cf-1", 3.0, source=OutcomeSource.COUNTERFACTUAL)
    assert ledger.stats(scope, "m1").score == pytest.approx((3.0 + 1.0) / (3.0 + 2.0))


def test_online_idempotency_per_scope_task_and_review_leaves_open() -> None:
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope_a = _scope(user="alice")
    scope_b = _scope(user="bob")

    # REVIEW settles nothing and leaves task open.
    assert ledger.record_online(scope_a, "t1", ["m1", "m2"], CheckVerdict.REVIEW) == 0
    assert ledger.stats(scope_a, "m1").online_helps == 0.0

    # First ALLOW settles the task once with 1/k weight.
    assert ledger.record_online(scope_a, "t1", ["m1", "m2"], CheckVerdict.ALLOW) == 2
    assert ledger.stats(scope_a, "m1").online_helps == pytest.approx(0.5)
    assert ledger.stats(scope_a, "m2").online_helps == pytest.approx(0.5)

    # Repeated calls (even with different verdict/memories) return original count and credit nothing.
    assert ledger.record_online(scope_a, "t1", ["m1"], CheckVerdict.BLOCK) == 2
    assert ledger.stats(scope_a, "m1").online_helps == pytest.approx(0.5)
    assert ledger.stats(scope_a, "m1").online_hurts == pytest.approx(0.0)

    # Same task_id in another scope settles independently.
    assert ledger.record_online(scope_b, "t1", ["m9"], CheckVerdict.BLOCK) == 1
    assert ledger.stats(scope_b, "m9").online_hurts == pytest.approx(1.0)
    assert ledger.stats(scope_a, "m9").online_hurts == pytest.approx(0.0)


def test_retirement_requires_two_distinct_harmful_tasks() -> None:
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    # Five harmful probes on the SAME task_id count as only 1 distinct harmful task.
    for _ in range(5):
        ledger.record_outcome(
            scope, "bad1", "same-task", -1.0, source=OutcomeSource.COUNTERFACTUAL
        )
    assert ledger.prune(scope) == {"retire": [], "dormant": []}
    assert ledger.stats(scope, "bad1").retired is False

    # A second distinct harmful task triggers global retirement.
    ledger.record_outcome(
        scope, "bad1", "second-task", -1.0, source=OutcomeSource.COUNTERFACTUAL
    )
    pruned = ledger.prune(scope)
    assert pruned["retire"] == ["bad1"]
    assert ledger.stats(scope, "bad1").retired is True
    assert ledger.retired_ids(scope) == {"bad1"}


def test_per_model_hiding_blocks_global_retirement_when_another_model_benefits() -> (
    None
):
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    # Helps model-a on 2 tasks, harms model-b on 3 tasks.
    ledger.record_outcome(scope, "split", "t1", 1.0, model_id="model-a")
    ledger.record_outcome(scope, "split", "t2", 1.0, model_id="model-a")
    ledger.record_outcome(scope, "split", "t3", -1.0, model_id="model-b")
    ledger.record_outcome(scope, "split", "t4", -1.0, model_id="model-b")
    ledger.record_outcome(scope, "split", "t5", -1.0, model_id="model-b")

    assert ledger.models_helped(scope, "split") == ["model-a"]
    assert ledger.hidden_for(scope, "model-b", ["split"]) == {"split"}
    assert ledger.hidden_for(scope, "model-a", ["split"]) == set()

    # Global prune MUST NOT retire `split` because model-a benefits from it.
    pruned = ledger.prune(scope)
    assert pruned["retire"] == []
    assert ledger.stats(scope, "split").retired is False


def test_global_task_aggregation_sums_opposing_model_deltas() -> None:
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    # On task t1 and t2, model-a has -1 but model-b has +5 -> net delta per task is +4.
    for tid in ("t1", "t2"):
        ledger.record_outcome(scope, "mixed", tid, -1.0, model_id="model-a")
        ledger.record_outcome(scope, "mixed", tid, 5.0, model_id="model-b")

    assert ledger.hidden_for(scope, "model-a", ["mixed"]) == {"mixed"}
    assert ledger.hidden_for(scope, "model-b", ["mixed"]) == set()
    # Globally, net delta on both tasks is positive, so distinct_harmful_tasks == 0.
    assert ledger.stats(scope, "mixed").distinct_harmful_tasks == 0
    assert ledger.prune(scope)["retire"] == []


def test_unretire_global_and_model_scoped_require_two_new_harmful_tasks() -> None:
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    # Globally retire m1 after 2 harmful tasks.
    ledger.record_outcome(scope, "m1", "t1", -1.0)
    ledger.record_outcome(scope, "m1", "t2", -1.0)
    assert ledger.prune(scope)["retire"] == ["m1"]
    assert ledger.stats(scope, "m1").retired is True

    # Unretire preserves historical counters and requires 2 NEW harmful tasks to re-retire.
    ledger.unretire(scope, "m1")
    st = ledger.stats(scope, "m1")
    assert st.retired is False
    assert st.cf_hurts == pytest.approx(2.0)

    # Re-observing old tasks or 1 new harmful task must NOT re-retire.
    ledger.record_outcome(scope, "m1", "t1", -1.0)
    ledger.record_outcome(scope, "m1", "t3", -1.0)
    assert ledger.prune(scope)["retire"] == []

    # Second NEW harmful task re-retires.
    ledger.record_outcome(scope, "m1", "t4", -1.0)
    assert ledger.prune(scope)["retire"] == ["m1"]

    # Model-scoped unretire affects ONLY that model and leaves other models hidden.
    for tid in ("k1", "k2"):
        ledger.record_outcome(scope, "m2", tid, -1.0, model_id="model-b")
        ledger.record_outcome(scope, "m2", tid, -1.0, model_id="model-c")
    assert ledger.hidden_for(scope, "model-b", ["m2"]) == {"m2"}
    assert ledger.hidden_for(scope, "model-c", ["m2"]) == {"m2"}

    ledger.unretire(scope, "m2", model_id="model-b")
    assert ledger.hidden_for(scope, "model-b", ["m2"]) == set()
    assert ledger.hidden_for(scope, "model-c", ["m2"]) == {"m2"}

    # One new harmful task for model-b is not enough; two new tasks re-hide it.
    ledger.record_outcome(scope, "m2", "k3", -1.0, model_id="model-b")
    assert ledger.hidden_for(scope, "model-b", ["m2"]) == set()
    ledger.record_outcome(scope, "m2", "k4", -1.0, model_id="model-b")
    assert ledger.hidden_for(scope, "model-b", ["m2"]) == {"m2"}


def test_hierarchical_bayesian_shrinkage_preserves_strong_parent_evidence() -> None:
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    # Strong negative model-level evidence (20 tasks with -1.0).
    for i in range(20):
        ledger.record_outcome(
            scope,
            "m1",
            f"neg-{i}",
            -1.0,
            model_id="model-x",
            agent_id="agent-1",
            situation_key="general",
        )
    # Single noisy positive observation at specific (model, agent, situation).
    ledger.record_outcome(
        scope,
        "m1",
        "pos-1",
        1.0,
        model_id="model-x",
        agent_id="agent-1",
        situation_key="edge",
    )

    # With POOL_K = 2.0 shrinkage, 1 noisy leaf observation must NOT flip score above 0.5
    # because strong negative parent evidence anchors the hierarchy.
    ctx = ledger.contextual_utility(
        scope,
        "m1",
        situation_key="edge",
        model_id="model-x",
        agent_id="agent-1",
        pool_k=POOL_K,
    )
    assert ctx.level == "model+agent+situation"
    assert ctx.score < 0.5

    # Once specific situation accumulates strong positive evidence, it smoothly rises > 0.5.
    for i in range(15):
        ledger.record_outcome(
            scope,
            "m1",
            f"edge-pos-{i}",
            1.0,
            model_id="model-x",
            agent_id="agent-1",
            situation_key="edge",
        )
    ctx_after = ledger.contextual_utility(
        scope,
        "m1",
        situation_key="edge",
        model_id="model-x",
        agent_id="agent-1",
        pool_k=POOL_K,
    )
    assert ctx_after.score > 0.5


def test_dormancy_scope_isolation_and_validation() -> None:
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope_a = _scope(user="alice", project="alpha")
    scope_b = _scope(user="alice", project="beta")

    # Dormancy triggers only at >= 30 neutral trials with zero helps/hurts.
    for i in range(30):
        ledger.record_outcome(scope_a, "inert", f"n-{i}", 0.0)
    assert ledger.prune(scope_a) == {"retire": [], "dormant": ["inert"]}
    assert ledger.prune(scope_b) == {"retire": [], "dormant": []}

    # Cross-scope reuse of an already-owned memory_id fails closed.
    with pytest.raises(ValidationError):
        ledger.record_outcome(scope_b, "inert", "t1", 1.0)

    # Non-finite deltas and invalid unretire calls fail closed.
    with pytest.raises(ValidationError):
        ledger.record_outcome(scope_a, "m-nan", "t1", math.nan)
    with pytest.raises(ValidationError):
        ledger.record_outcome(scope_a, "m-inf", "t1", math.inf)
    with pytest.raises(MemoryNotFoundError):
        ledger.unretire(scope_a, "does-not-exist")
    with pytest.raises(ValidationError):
        ledger.unretire(scope_a, "inert")

    # Counter-only UtilityStats & PrunePolicy checks.
    policy = PrunePolicy()
    assert policy.decide(UtilityStats("x", cf_helps=0.0, cf_hurts=2.0)) == "retire"
    assert policy.decide(UtilityStats("y", cf_neutral=30)) == "dormant"
    assert policy.decide(UtilityStats("z", cf_helps=2.0, cf_hurts=0.0)) is None

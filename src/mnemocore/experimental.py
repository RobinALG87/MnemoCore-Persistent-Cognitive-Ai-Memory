"""Experimental MnemoCore APIs.

Stability contract
------------------
Everything re-exported here is **experimental**. These features are implemented
and tested, but no shipped surface calls them at runtime (the ``mnemocore-v3``
CLI, the stdio MCP server ``mnemocore-mcp``, the FastAPI app from
``create_v3_app``, :mod:`mnemocore.integrations` and :mod:`mnemocore.onboarding`).
They may change or be removed in any minor release and are **not covered by
semantic versioning**. Their continued existence is decided by benchmark
evidence, not by backward-compatibility promises.

The real implementations stay in their original modules
(:mod:`mnemocore.hybrid` and :mod:`mnemocore.agent_memory`); this module is the
one supported place to import them from so that stable top-level code
(``from mnemocore import ...``) never depends on an experimental name.

Groups
------
- Dreamer model execution: ``build_dreamer``, ``run_dream``, ``DreamLedger``,
  ``render_cluster_prompt``, ``validate_proposals``, ``Dreamer``, ``NullDreamer``,
  ``OllamaDreamer``, ``OpenAICompatibleDreamer``, ``DreamProposal``,
  ``DreamReport``. (Dream *planning*, ``plan_dream``, ``DreamSettings``,
  ``DreamBudget``, ``resolve_model`` and ``ModelProfile``, stays stable because
  the ``mnemocore-v3 dream`` command uses it.)
- Ground-truth sleep: ``run_sleep_cycle``, ``SleepTask``, ``RunResult``,
  ``CounterfactualObservation``, ``SleepPrunePolicy``, ``SleepReport``.
- Counterfactual utility readers and verifier receipts: ``ContextualUtilityScore``,
  ``verdict_from_checks``, ``verdict_from_tests``, ``ReceiptError``.
- Conformal risk control: ``calibrate_conformal_threshold``, ``apply_conformal_gate``,
  ``ConformalCalibrationSample``, ``ConformalThresholdResult``,
  ``DEFAULT_THRESHOLD_GRID``.
- Contradiction detection: ``detect_contradictions``, ``find_contradictions``,
  ``ContradictionConfig``, ``ContradictionCandidate``.
- Alternative retriever and tier/graph projections: ``DeterministicHybridRetriever``,
  ``MemoryTier``, ``TierProjection``, ``GraphProjection``,
  ``rebuild_tier_projection``, ``rebuild_graph_projection``.

The 17 names that were previously exported from the top-level ``mnemocore``
package still import from there for one release but emit a
:class:`DeprecationWarning`. The others were never top-level.
"""

from __future__ import annotations

from dataclasses import dataclass

from .agent_memory.checks import ReceiptError, verdict_from_checks, verdict_from_tests
from .agent_memory.conflicts import (
    ContradictionCandidate,
    ContradictionConfig,
    detect_contradictions,
    find_contradictions,
)
from .agent_memory.utility import ContextualUtilityScore
from .hybrid.conformal import (
    DEFAULT_THRESHOLD_GRID,
    ConformalCalibrationSample,
    ConformalThresholdResult,
    apply_conformal_gate,
    calibrate_conformal_threshold,
)
from .hybrid.dream import (
    Dreamer,
    DreamLedger,
    DreamProposal,
    DreamReport,
    NullDreamer,
    render_cluster_prompt,
    run_dream,
    validate_proposals,
)
from .hybrid.dream_providers import (
    OllamaDreamer,
    OpenAICompatibleDreamer,
    build_dreamer,
)
from .hybrid.projections import (
    GraphProjection,
    MemoryTier,
    TierProjection,
    rebuild_graph_projection,
    rebuild_tier_projection,
)
from .hybrid.retrieval import DeterministicHybridRetriever
from .hybrid.sleep import (
    CounterfactualObservation,
    RunResult,
    SleepPrunePolicy,
    SleepReport,
    SleepTask,
    run_sleep_cycle,
)

__all__ = [
    "ConformalCalibrationSample",
    "ConformalThresholdResult",
    "ContextualUtilityScore",
    "ContradictionCandidate",
    "ContradictionConfig",
    "CounterfactualObservation",
    "DEFAULT_THRESHOLD_GRID",
    "DeterministicHybridRetriever",
    "DreamLedger",
    "DreamProposal",
    "DreamReport",
    "Dreamer",
    "GraphProjection",
    "MemoryTier",
    "NullDreamer",
    "OllamaDreamer",
    "OpenAICompatibleDreamer",
    "ReceiptError",
    "RunResult",
    "SleepPrunePolicy",
    "SleepReport",
    "SleepTask",
    "TierProjection",
    "apply_conformal_gate",
    "build_dreamer",
    "calibrate_conformal_threshold",
    "detect_contradictions",
    "find_contradictions",
    "rebuild_graph_projection",
    "rebuild_tier_projection",
    "render_cluster_prompt",
    "run_dream",
    "run_sleep_cycle",
    "validate_proposals",
    "verdict_from_checks",
    "verdict_from_tests",
]


@dataclass(frozen=True)
class ExperimentalGroupDecision:
    """Explicit wire-or-remove governance record for an experimental group."""

    group: str
    names: tuple[str, ...]
    owner: str
    decision: str  # "wire" | "park" | "remove"
    status: str
    test_evidence: tuple[str, ...]
    exit_criteria: str


# Governance metadata (intentionally excluded from __all__ so the 36-name
# experimental export surface stays pinned). Every name in __all__ must appear
# in exactly one group below; enforced by test_experimental_governance.py.
EXPERIMENTAL_GROUP_DECISIONS: tuple[ExperimentalGroupDecision, ...] = (
    ExperimentalGroupDecision(
        group="Dreamer model execution",
        names=(
            "DreamLedger",
            "DreamProposal",
            "DreamReport",
            "Dreamer",
            "NullDreamer",
            "OllamaDreamer",
            "OpenAICompatibleDreamer",
            "build_dreamer",
            "render_cluster_prompt",
            "run_dream",
            "validate_proposals",
        ),
        owner="hybrid/dream",
        decision="park",
        status="Opt-in off by default (MNEMOCORE_DREAM=1); no shipped CLI/MCP caller; zero auto-writes.",
        test_evidence=(
            "tests/hybrid/test_dream.py",
            "tests/hybrid/test_dream_security_audit.py",
        ),
        exit_criteria=(
            "Requires persistent reviewed-proposal queue (P1-9), deterministic gate, "
            "and benchmark evidence before any shipped caller; never silent LLM writes."
        ),
    ),
    ExperimentalGroupDecision(
        group="Ground-truth sleep",
        names=(
            "CounterfactualObservation",
            "RunResult",
            "SleepPrunePolicy",
            "SleepReport",
            "SleepTask",
            "run_sleep_cycle",
        ),
        owner="hybrid/sleep",
        decision="park",
        status="Deterministic offline counterfactual replay; synthetic eval passes 100%, no shipped runtime caller.",
        test_evidence=(
            "tests/hybrid/test_sleep_ground_truth.py",
            "benchmarks/consequence_eval.py",
        ),
        exit_criteria=(
            "Wire only behind an explicit host-verifier CLI/API command once real-world "
            "task-replay evidence exists; otherwise keep parked."
        ),
    ),
    ExperimentalGroupDecision(
        group="Utility readers and verifier receipts",
        names=(
            "ContextualUtilityScore",
            "ReceiptError",
            "verdict_from_checks",
            "verdict_from_tests",
        ),
        owner="agent_memory/utility",
        decision="park",
        status="Bayesian shrinkage score and deterministic check/test verdict helpers; zero online ranking weight.",
        test_evidence=(
            "tests/agent_memory/test_utility_and_checks.py",
            "tests/hybrid/test_utility_ranking.py",
        ),
        exit_criteria=(
            "Promote alongside ground-truth sleep if a verified host-harness caller ships; "
            "never allow unverified online outcomes to affect ranking."
        ),
    ),
    ExperimentalGroupDecision(
        group="Conformal risk control",
        names=(
            "ConformalCalibrationSample",
            "ConformalThresholdResult",
            "DEFAULT_THRESHOLD_GRID",
            "apply_conformal_gate",
            "calibrate_conformal_threshold",
        ),
        owner="hybrid/conformal",
        decision="park",
        status="Distribution-free threshold calibration with finite-sample bound; not wired to HybridRetriever.",
        test_evidence=("tests/hybrid/test_conformal.py",),
        exit_criteria=(
            "Wire only after measuring abstention precision/recall trade-offs against the "
            "pinned v7.1.0 baseline without regressing calibrated top-score abstention."
        ),
    ),
    ExperimentalGroupDecision(
        group="Contradiction detection",
        names=(
            "ContradictionCandidate",
            "ContradictionConfig",
            "detect_contradictions",
            "find_contradictions",
        ),
        owner="agent_memory/conflicts",
        decision="park",
        status="Zero-LLM write-time heuristic behind opt-in AdmissionConfig.detect_contradictions (default off).",
        test_evidence=("tests/agent_memory/test_conflicts_and_admission.py",),
        exit_criteria=(
            "Benchmark false-positive and false-negative supersession rates on real corpora "
            "before enabling on any shipped surface."
        ),
    ),
    ExperimentalGroupDecision(
        group="Alternative retriever and projections",
        names=(
            "DeterministicHybridRetriever",
            "GraphProjection",
            "MemoryTier",
            "TierProjection",
            "rebuild_graph_projection",
            "rebuild_tier_projection",
        ),
        owner="hybrid/retrieval",
        decision="remove",
        status="Superseded by HybridRetriever, ScopedGraphIndex, and ScopedProjectionStore; retained only for v7 experimental compatibility.",
        test_evidence=(
            "tests/hybrid/test_projections.py",
            "tests/hybrid/test_latest_revision_everywhere.py",
        ),
        exit_criteria=(
            "Scheduled for removal in a future release unless an explicit benchmark demonstrates a unique "
            "capability not covered by HybridRetriever and ScopedProjectionStore."
        ),
    ),
)

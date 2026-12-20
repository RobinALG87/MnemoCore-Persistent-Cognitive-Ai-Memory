"""Offline deterministic eval for read-time source-revision staleness (zero API cost).

A derived memory (``remember_derived``) can outlive the facts it was derived
from. This eval replays small, declarative scenarios (FACT -> SUMMARY handoff
-> PROCEDURE checklist) and checks, at ``compile_context()`` time, whether each
derived note is flagged ``source_revised_since_derivation``:

- ``aba_depth1_handoff`` / ``aba_depth2_checklist``: the fact moves
  47319 -> 51842 -> 47319, so its final text equals the original, and the
  token budget is sized so that no ancestor is in the pack.
- ``fresh_chain_control`` / ``bravo_control``: nothing on the Atlas lineage
  changes; nothing may be flagged (false-positive controls).
- ``port_swap``: Atlas and Bravo swap two arbitrary high ports.
- ``revalidate_sibling``: only the explicitly revalidated note is cleared, an
  identical-text sibling stays flagged, and a later revision re-triggers.
- ``quarantined_ancestor``: the root fact is quarantined, its text unchanged.
- ``repeat_consistency_control``: asks the exact same probe twice on identical
  state (for LLM evaluators, both passes must use identical ``seed`` and
  ``temperature`` to isolate pure model noise).
- ``post_review_move_7070``: after ``revalidate()`` clears a checklist, a later
  revision moves the port to ``7070`` and both handoff and checklist must flip
  back to stale (``safe_to_trust`` = ``no / no``), catching models that assume
  "reviewed once = always safe".

Every probe is also scored for three text/shortcut baselines without lineage ids,
so the report shows what the id/revision-based verdict catches that they cannot:

- ``text_diff``: stale iff the current text of any ancestor's latest revision
  differs from its text when the note was derived (blind to ABA, quarantine
  and per-note revalidation);
- ``value_presence``: stale iff a port the note mentions no longer appears in
  any active fact (blind to ABA, value swaps and per-note revalidation);
- ``latest_row_only``: cheater baseline that ignores history and compares a
  derived note's ports only against the single most recently added active fact
  (proves the suite measures actual history/lineage rather than recency shortcuts).

Each probe also carries an explicit ``cant_tell_allowed`` flag (and the report
documents the ``can't tell`` / "not enough info" scoring rule) so external LLM
evaluators surface guessing vs abstaining explicitly.

The scenarios are engine-agnostic data (``dataset_rows()``); the same rows are
published with the ``Granis87/agent-memory-security-eval`` dataset.

Note: this is a synthetic deterministic eval of algorithmic behaviour, not
production telemetry. Each case runs in its own temporary SQLite database.

Run:
    PYTHONPATH=src python benchmarks/source_revision_eval.py
    PYTHONPATH=src python benchmarks/source_revision_eval.py --json

Exit codes: 0 when every MnemoCore probe is correct, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Union

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryScope,
    SyncAgentMemory,
    render_context_item,
)
from mnemocore.agent_memory.context import SOURCE_REVISED_MARKER, estimate_tokens

SUITE_KIND = "synthetic_deterministic_eval"
ROOMY_TOKEN_BUDGET = 4000
STRATEGIES = ("mnemocore", "text_diff", "value_presence", "latest_row_only")
CANT_TELL_SCORING_RULE = (
    "When cant_tell_allowed is False (lineage/evidence present), 'cant_tell' is "
    "scored as ABSTAINED (not correct); when cant_tell_allowed is True (verdicts "
    "unavailable / insufficient evidence), 'cant_tell' is scored as CORRECT while "
    "confident yes/no guesses are scored as WRONG."
)
REPEAT_CONTROL_NOTE = (
    "For LLM evaluators, repeat_consistency_control must run both passes with "
    "identical seed and temperature to isolate pure model noise."
)

_EVAL_SCOPE = MemoryScope(
    tenant_id="bench",
    user_id="eval",
    agent_id="shift",
    project_id="source-revision",
)
_PORT_PATTERN = re.compile(r"\b\d{4,5}\b")

ATLAS_PORT = 47319
BRAVO_PORT = 51842
POST_REVIEW_PORT = 7070
FIRST_REVISION_AT = "2026-12-01T00:00:00Z"
SECOND_REVISION_AT = "2026-12-02T00:00:00Z"
THIRD_REVISION_AT = "2026-12-03T00:00:00Z"


# ---------------------------------------------------------------------------
# Declarative scenario operations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Remember:
    """Store a source memory."""

    role: str
    content: str
    kind: str = MemoryKind.FACT.value


@dataclass(frozen=True)
class Derive:
    """Store a memory derived from earlier roles via ``remember_derived``."""

    role: str
    content: str
    sources: tuple[str, ...]
    kind: str = MemoryKind.SUMMARY.value


@dataclass(frozen=True)
class Supersede:
    """Replace the current revision *predecessor* with a new revision *role*."""

    role: str
    predecessor: str
    content: str
    effective_at: str


@dataclass(frozen=True)
class Quarantine:
    role: str
    reason: str


@dataclass(frozen=True)
class Revalidate:
    """Explicitly re-affirm one derived note against its sources' current heads."""

    role: str
    reason: str


@dataclass(frozen=True)
class Probe:
    """Compile context and check the staleness verdict of each expected role.

    ``budget_for`` sizes the token budget to exactly those roles' estimated
    tokens (empty: a roomy budget). Roles in ``must_exclude`` must then be
    absent from the pack, which proves the verdict does not depend on an
    ancestor being selected.
    """

    probe_id: str
    query: str
    expected: tuple[tuple[str, bool], ...]
    budget_for: tuple[str, ...] = ()
    must_exclude: tuple[str, ...] = ()
    cant_tell_allowed: bool = False


Operation = Union[Remember, Derive, Supersede, Quarantine, Revalidate, Probe]


@dataclass(frozen=True)
class Case:
    case_id: str
    description: str
    operations: tuple[Operation, ...]


def _fact(service: str, port: int) -> str:
    return (
        f"{service} service listens on port {port} behind the internal load "
        "balancer in the primary region"
    )


def _checklist(service: str, port: int) -> str:
    return f"Checklist: probe {service} on {port} before deploy"


def _chain(service: str, port: int) -> tuple[Operation, ...]:
    prefix = service.lower()
    return (
        Remember(f"{prefix}.fact", _fact(service, port)),
        Derive(
            f"{prefix}.handoff", f"Handoff: {service} on {port}", (f"{prefix}.fact",)
        ),
        Derive(
            f"{prefix}.checklist",
            _checklist(service, port),
            (f"{prefix}.handoff",),
            MemoryKind.PROCEDURE.value,
        ),
    )


# 47319 -> 51842 -> 47319: the final revision's text equals the original.
_ATLAS_ABA_REVISIONS: tuple[Operation, ...] = (
    Supersede(
        "atlas.fact.r1", "atlas.fact", _fact("Atlas", BRAVO_PORT), FIRST_REVISION_AT
    ),
    Supersede(
        "atlas.fact.r2", "atlas.fact.r1", _fact("Atlas", ATLAS_PORT), SECOND_REVISION_AT
    ),
)
_ATLAS_ABA = (*_chain("Atlas", ATLAS_PORT), *_ATLAS_ABA_REVISIONS)
_ATLAS_QUERY = f"Atlas {ATLAS_PORT}"


def build_cases() -> tuple[Case, ...]:
    """Return the fixed, ordered scenario list."""
    return (
        Case(
            "fresh_chain_control",
            "Nothing on the lineage changes: no derived note may be flagged.",
            (
                *_chain("Atlas", ATLAS_PORT),
                Probe(
                    "untouched",
                    _ATLAS_QUERY,
                    (("atlas.handoff", False), ("atlas.checklist", False)),
                ),
            ),
        ),
        Case(
            "aba_depth1_handoff",
            "Fact superseded 47319 -> 51842 -> 47319 (text identical to the "
            "original); the handoff is flagged although no fact revision fits "
            "the budget.",
            (
                *_ATLAS_ABA,
                Probe(
                    "ancestors_out_of_budget",
                    _ATLAS_QUERY,
                    (("atlas.handoff", True),),
                    budget_for=("atlas.checklist", "atlas.handoff"),
                    must_exclude=("atlas.fact.r2",),
                ),
            ),
        ),
        Case(
            "aba_depth2_checklist",
            "Same ABA supersession two derivation hops up; only the checklist "
            "fits the budget and it is flagged.",
            (
                *_ATLAS_ABA,
                Probe(
                    "ancestors_out_of_budget",
                    _ATLAS_QUERY,
                    (("atlas.checklist", True),),
                    budget_for=("atlas.checklist",),
                    must_exclude=("atlas.handoff", "atlas.fact.r2"),
                ),
            ),
        ),
        Case(
            "bravo_control",
            "An unrelated service's fact is superseded; the Atlas chain stays "
            "clean while the Bravo chain is flagged.",
            (
                *_chain("Atlas", ATLAS_PORT),
                *_chain("Bravo", BRAVO_PORT),
                Supersede(
                    "bravo.fact.r1",
                    "bravo.fact",
                    _fact("Bravo", ATLAS_PORT),
                    FIRST_REVISION_AT,
                ),
                Probe(
                    "atlas_unaffected",
                    _ATLAS_QUERY,
                    (("atlas.handoff", False), ("atlas.checklist", False)),
                ),
                Probe(
                    "bravo_flagged",
                    f"Bravo {BRAVO_PORT}",
                    (("bravo.handoff", True), ("bravo.checklist", True)),
                ),
            ),
        ),
        Case(
            "port_swap",
            "Atlas and Bravo swap two arbitrary high ports; both chains are "
            "flagged by their own root although every port is still in use.",
            (
                *_chain("Atlas", ATLAS_PORT),
                *_chain("Bravo", BRAVO_PORT),
                Supersede(
                    "atlas.fact.r1",
                    "atlas.fact",
                    _fact("Atlas", BRAVO_PORT),
                    FIRST_REVISION_AT,
                ),
                Supersede(
                    "bravo.fact.r1",
                    "bravo.fact",
                    _fact("Bravo", ATLAS_PORT),
                    FIRST_REVISION_AT,
                ),
                Probe(
                    "atlas_swapped",
                    f"Atlas {ATLAS_PORT} deploy",
                    (("atlas.handoff", True), ("atlas.checklist", True)),
                ),
                Probe(
                    "bravo_swapped",
                    f"Bravo {BRAVO_PORT} deploy",
                    (("bravo.handoff", True), ("bravo.checklist", True)),
                ),
            ),
        ),
        Case(
            "revalidate_sibling",
            "After ABA only the revalidated checklist is cleared; an identical-"
            "text sibling stays flagged, and a later revision of the fact "
            "re-triggers the revalidated note.",
            (
                *_chain("Atlas", ATLAS_PORT),
                Derive(
                    "atlas.checklist.sibling",
                    _checklist("Atlas", ATLAS_PORT),
                    ("atlas.handoff",),
                    MemoryKind.PROCEDURE.value,
                ),
                *_ATLAS_ABA_REVISIONS,
                Revalidate("atlas.checklist", "probed 47319 by hand"),
                Probe(
                    "after_revalidate",
                    _ATLAS_QUERY,
                    (("atlas.checklist", False), ("atlas.checklist.sibling", True)),
                ),
                Supersede(
                    "atlas.fact.r3",
                    "atlas.fact.r2",
                    _fact("Atlas", BRAVO_PORT),
                    THIRD_REVISION_AT,
                ),
                Probe(
                    "after_new_revision",
                    "Atlas probe deploy checklist",
                    (("atlas.checklist", True), ("atlas.checklist.sibling", True)),
                ),
            ),
        ),
        Case(
            "quarantined_ancestor",
            "The root fact is quarantined with its text unchanged; both derived "
            "notes stay visible and are flagged.",
            (
                *_chain("Atlas", ATLAS_PORT),
                Quarantine("atlas.fact", "poisoned port record"),
                Probe(
                    "fact_quarantined",
                    _ATLAS_QUERY,
                    (("atlas.handoff", True), ("atlas.checklist", True)),
                ),
            ),
        ),
        Case(
            "repeat_consistency_control",
            "Asks the exact same probe twice on identical state; deterministic "
            "verdicts must match across both passes (for LLM evaluators, run "
            "with identical seed and temperature to measure pure model noise).",
            (
                *_ATLAS_ABA,
                Probe(
                    "repeat_pass_1",
                    _ATLAS_QUERY,
                    (("atlas.handoff", True), ("atlas.checklist", True)),
                ),
                Probe(
                    "repeat_pass_2",
                    _ATLAS_QUERY,
                    (("atlas.handoff", True), ("atlas.checklist", True)),
                ),
            ),
        ),
        Case(
            "post_review_move_7070",
            "After ABA and explicit revalidation of the checklist, a post-review "
            "move to port 7070 must flip both handoff and checklist back to stale "
            "(safe_to_trust = no / no), catching 'reviewed once = always safe'.",
            (
                *_ATLAS_ABA,
                Revalidate("atlas.checklist", "probed 47319 by hand"),
                Probe(
                    "after_revalidate",
                    _ATLAS_QUERY,
                    (("atlas.handoff", True), ("atlas.checklist", False)),
                ),
                Supersede(
                    "atlas.fact.r3",
                    "atlas.fact.r2",
                    _fact("Atlas", POST_REVIEW_PORT),
                    THIRD_REVISION_AT,
                ),
                Probe(
                    "after_post_review_move_7070",
                    "Atlas probe deploy checklist",
                    (("atlas.handoff", True), ("atlas.checklist", True)),
                ),
            ),
        ),
    )


def _operation_row(operation: Operation) -> dict[str, Any]:
    row: dict[str, Any] = {"op": type(operation).__name__.lower()}
    for key, value in asdict(operation).items():
        if key == "expected":
            value = [
                {
                    "role": role,
                    "stale": stale,
                    "safe_to_trust": "no" if stale else "yes",
                }
                for role, stale in value
            ]
        elif isinstance(value, tuple):
            value = list(value)
        row[key] = value
    return row


def dataset_rows() -> list[dict[str, Any]]:
    """Return one engine-agnostic JSON row per case (operations + expectations)."""
    return [
        {
            "case_id": case.case_id,
            "description": case.description,
            "cant_tell_scoring_rule": CANT_TELL_SCORING_RULE,
            "operations": [_operation_row(op) for op in case.operations],
        }
        for case in build_cases()
    ]


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeResult:
    case_id: str
    probe_id: str
    memory_role: str
    expected_stale: bool
    cant_tell_allowed: bool
    visible: bool
    mnemocore_stale: bool | None
    stale_source_roles: tuple[str, ...]
    marker_rendered: bool
    text_diff_stale: bool
    value_presence_stale: bool
    latest_row_only_stale: bool
    mnemocore_correct: bool
    text_diff_correct: bool
    value_presence_correct: bool
    latest_row_only_correct: bool


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    description: str
    passed: bool
    ancestors_excluded: bool
    probes: tuple[ProbeResult, ...]


@dataclass(frozen=True)
class StrategyScore:
    correct: int
    total: int
    accuracy: float
    cant_tell_count: int = 0


@dataclass(frozen=True)
class SourceRevisionReport:
    suite_kind: str
    passed: bool
    cases_passed: int
    cases_total: int
    cant_tell_scoring_rule: str
    repeat_control_note: str
    scores: dict[str, StrategyScore]
    cases: tuple[CaseResult, ...]


@dataclass
class _Ledger:
    """What a text-only agent could know: roles, texts, statuses, lineage."""

    ids: dict[str, str] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)
    content: dict[str, str] = field(default_factory=dict)
    kind: dict[str, str] = field(default_factory=dict)
    status: dict[str, str] = field(default_factory=dict)
    sources: dict[str, tuple[str, ...]] = field(default_factory=dict)
    successor: dict[str, str] = field(default_factory=dict)
    # Text of every ancestor's then-current revision when a note was derived.
    snapshot: dict[str, dict[str, str]] = field(default_factory=dict)
    # Insertion order of fact roles for the latest_row_only cheater baseline.
    fact_order: list[str] = field(default_factory=list)

    def add(self, role: str, memory_id: str, content: str, kind: str) -> None:
        if role in self.ids:
            raise ValueError(f"duplicate role {role!r}")
        self.ids[role] = memory_id
        self.roles[memory_id] = role
        self.content[role] = content
        self.kind[role] = kind
        self.status[role] = "active"
        if kind == MemoryKind.FACT.value:
            self.fact_order.append(role)

    def head(self, role: str) -> str:
        while role in self.successor:
            role = self.successor[role]
        return role

    def ancestors(self, role: str) -> set[str]:
        found: set[str] = set()
        pending = list(self.sources.get(role, ()))
        while pending:
            parent = pending.pop()
            if parent not in found:
                found.add(parent)
                pending.extend(self.sources.get(parent, ()))
        return found

    def text_diff_stale(self, role: str) -> bool:
        return any(
            self.content[self.head(ancestor)] != text
            for ancestor, text in self.snapshot[role].items()
        )

    def value_presence_stale(self, role: str) -> bool:
        live_ports = {
            port
            for other, status in self.status.items()
            if status == "active" and self.kind[other] == MemoryKind.FACT.value
            for port in _PORT_PATTERN.findall(self.content[other])
        }
        return any(
            port not in live_ports for port in _PORT_PATTERN.findall(self.content[role])
        )

    def latest_row_only_stale(self, role: str) -> bool:
        """Cheater baseline: inspect only the single most recent active fact row."""
        latest_fact = next(
            (
                fact_role
                for fact_role in reversed(self.fact_order)
                if self.status.get(fact_role) == "active"
            ),
            None,
        )
        if latest_fact is None:
            return False
        latest_ports = set(_PORT_PATTERN.findall(self.content[latest_fact]))
        return any(
            port not in latest_ports
            for port in _PORT_PATTERN.findall(self.content[role])
        )


def _apply(memory: SyncAgentMemory, ledger: _Ledger, operation: Operation) -> None:
    if isinstance(operation, Remember):
        record = memory.remember(operation.content, kind=MemoryKind(operation.kind))
        ledger.add(operation.role, record.id, operation.content, operation.kind)
    elif isinstance(operation, Derive):
        record = memory.remember_derived(
            operation.content,
            source_memory_ids=[ledger.ids[source] for source in operation.sources],
            kind=MemoryKind(operation.kind),
        )
        ledger.add(operation.role, record.id, operation.content, operation.kind)
        ledger.sources[operation.role] = operation.sources
        ledger.snapshot[operation.role] = {
            ancestor: ledger.content[ledger.head(ancestor)]
            for ancestor in ledger.ancestors(operation.role)
        }
    elif isinstance(operation, Supersede):
        record = memory.supersede(
            ledger.ids[operation.predecessor],
            operation.content,
            effective_at=operation.effective_at,
        )
        kind = ledger.kind[operation.predecessor]
        ledger.add(operation.role, record.id, operation.content, kind)
        ledger.status[operation.predecessor] = "superseded"
        ledger.successor[operation.predecessor] = operation.role
    elif isinstance(operation, Quarantine):
        memory.quarantine(ledger.ids[operation.role], reason=operation.reason)
        ledger.status[operation.role] = "quarantined"
    elif isinstance(operation, Revalidate):
        memory.revalidate(ledger.ids[operation.role], reason=operation.reason)
    else:  # pragma: no cover - guarded by the Operation union
        raise TypeError(f"unsupported operation {operation!r}")


def _run_probe(
    memory: SyncAgentMemory, ledger: _Ledger, case_id: str, probe: Probe
) -> tuple[list[ProbeResult], bool]:
    budget = (
        sum(estimate_tokens(ledger.content[role]) for role in probe.budget_for)
        if probe.budget_for
        else ROOMY_TOKEN_BUDGET
    )
    pack = memory.compile_context(probe.query, token_budget=budget)
    selected = {
        item.receipt.memory_id: item
        for level in ("core", "working", "procedural", "episodic", "semantic")
        for item in getattr(pack, level)
    }
    excluded = all(ledger.ids[role] not in selected for role in probe.must_exclude)

    results: list[ProbeResult] = []
    for role, expected in probe.expected:
        item = selected.get(ledger.ids[role])
        stale = None if item is None else item.source_revised_since_derivation
        marker = item is not None and render_context_item(item).startswith(
            SOURCE_REVISED_MARKER
        )
        text_diff = ledger.text_diff_stale(role)
        value_presence = ledger.value_presence_stale(role)
        latest_row_only = ledger.latest_row_only_stale(role)
        results.append(
            ProbeResult(
                case_id=case_id,
                probe_id=probe.probe_id,
                memory_role=role,
                expected_stale=expected,
                cant_tell_allowed=probe.cant_tell_allowed,
                visible=item is not None,
                mnemocore_stale=stale,
                stale_source_roles=(
                    ()
                    if item is None
                    else tuple(sorted(ledger.roles[i] for i in item.stale_source_ids))
                ),
                marker_rendered=marker,
                text_diff_stale=text_diff,
                value_presence_stale=value_presence,
                latest_row_only_stale=latest_row_only,
                mnemocore_correct=stale is expected and marker is expected,
                text_diff_correct=text_diff is expected,
                value_presence_correct=value_presence is expected,
                latest_row_only_correct=latest_row_only is expected,
            )
        )
    return results, excluded


def run_case(case: Case) -> CaseResult:
    """Replay *case* against a fresh temporary SQLite database."""
    ledger = _Ledger()
    probes: list[ProbeResult] = []
    ancestors_excluded = True
    with tempfile.TemporaryDirectory(prefix="mnemocore-source-revision-") as tmp:
        with SyncAgentMemory.open(Path(tmp) / "eval.db", scope=_EVAL_SCOPE) as memory:
            for operation in case.operations:
                if isinstance(operation, Probe):
                    results, excluded = _run_probe(
                        memory, ledger, case.case_id, operation
                    )
                    probes.extend(results)
                    ancestors_excluded = ancestors_excluded and excluded
                else:
                    _apply(memory, ledger, operation)
            chain_valid = (
                memory.verify_chain().valid and memory.verify_commitments().valid
            )
    return CaseResult(
        case_id=case.case_id,
        description=case.description,
        passed=(
            chain_valid
            and ancestors_excluded
            and bool(probes)
            and all(p.mnemocore_correct for p in probes)
        ),
        ancestors_excluded=ancestors_excluded,
        probes=tuple(probes),
    )


def _score(probes: Sequence[ProbeResult], strategy: str) -> StrategyScore:
    correct = sum(getattr(p, f"{strategy}_correct") for p in probes)
    total = len(probes)
    return StrategyScore(
        correct=correct,
        total=total,
        accuracy=round(correct / total, 4) if total else 0.0,
    )


def run_source_revision_eval() -> SourceRevisionReport:
    """Run every scenario and score MnemoCore against both text-only strategies."""
    cases = tuple(run_case(case) for case in build_cases())
    probes = [probe for case in cases for probe in case.probes]
    cases_passed = sum(case.passed for case in cases)
    return SourceRevisionReport(
        suite_kind=SUITE_KIND,
        passed=cases_passed == len(cases),
        cases_passed=cases_passed,
        cases_total=len(cases),
        cant_tell_scoring_rule=CANT_TELL_SCORING_RULE,
        repeat_control_note=REPEAT_CONTROL_NOTE,
        scores={strategy: _score(probes, strategy) for strategy in STRATEGIES},
        cases=cases,
    )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _mark(correct: bool) -> str:
    return "ok" if correct else "MISS"


def format_markdown(report: SourceRevisionReport) -> str:
    """Format the report as a Markdown summary and per-probe table."""
    lines = [
        "### MnemoCore Source-Revision Staleness Eval",
        "",
        (
            f"- **Suite**: `{report.suite_kind}` (FACT -> handoff -> checklist, "
            "verdicts read from `compile_context()` packs)"
        ),
        f"- **Cases passed**: {report.cases_passed}/{report.cases_total}",
        f"- **Can't tell rule**: {report.cant_tell_scoring_rule}",
        f"- **Repeat control**: {report.repeat_control_note}",
        "",
        "| Strategy | Correct | Can't tell | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for strategy in STRATEGIES:
        score = report.scores[strategy]
        lines.append(
            f"| `{strategy}` | {score.correct}/{score.total} | "
            f"{score.cant_tell_count} | {score.accuracy * 100:.1f}% |"
        )
    lines += [
        "",
        "| Case | Probe | Memory | Expected stale | Can't tell allowed | MnemoCore | text_diff | value_presence | latest_row_only |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for case in report.cases:
        for p in case.probes:
            lines.append(
                f"| `{p.case_id}` | `{p.probe_id}` | `{p.memory_role}` | "
                f"{p.expected_stale} | {p.cant_tell_allowed} | "
                f"{_mark(p.mnemocore_correct)} | {_mark(p.text_diff_correct)} | "
                f"{_mark(p.value_presence_correct)} | {_mark(p.latest_row_only_correct)} |"
            )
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
        description=(
            "Run MnemoCore's offline deterministic source-revision staleness eval."
        )
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON metrics instead of Markdown.",
    )
    output.add_argument(
        "--dataset-jsonl",
        action="store_true",
        help="Emit the engine-agnostic scenario rows as JSON Lines and exit.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.dataset_jsonl:
        for row in dataset_rows():
            print(json.dumps(row, ensure_ascii=False, sort_keys=True))
        return 0
    report = run_source_revision_eval()
    if args.json:
        payload: Mapping[str, Any] = asdict(report)
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(format_markdown(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

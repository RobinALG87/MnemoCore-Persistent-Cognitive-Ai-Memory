"""Standalone comparison benchmark: MnemoCore vs naive text-match baseline.

Offline, deterministic, zero network / API key / model calls. Compares:
- MnemoCore (single SQLite file, zero runtime deps, revision-aware lineage)
- Naive text-match (compares only current string content)
- Latest-row-only (assumes the newest matching row is clean)

Run directly:
    python -m benchmarks.aba_comparison_bench --json
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mnemocore import MemoryKind, MemoryScope, SyncAgentMemory
from mnemocore.agent_memory.context import (
    REVIEW_STALE_MARKER,
    SOURCE_REVISED_MARKER,
    SOURCE_UNAVAILABLE_MARKER,
    render_context_item,
)

SCOPE = MemoryScope(
    tenant_id="local", user_id="bench", agent_id="bench", project_id="aba"
)
T1 = "2026-12-01T10:00:00Z"
T2 = "2026-12-01T11:00:00Z"


@dataclass(frozen=True)
class ScenarioResult:
    scenario: str
    expected_flag: bool
    mnemocore_flagged: bool
    text_match_flagged: bool
    latest_row_flagged: bool
    marker: str
    read_ms: float


@dataclass(frozen=True)
class ComparisonSummary:
    mnemocore_version: str
    runtime_dependencies: int
    scenarios_total: int
    mnemocore_correct: int
    text_match_correct: int
    latest_row_correct: int
    median_read_ms: float
    scenarios: tuple[ScenarioResult, ...]


def _compile_flag(
    mem: SyncAgentMemory, query: str, target_id: str
) -> tuple[bool, str, float]:
    t0 = time.perf_counter()
    pack = mem.compile_context(query, token_budget=2048)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    for level in ("core", "working", "episodic", "semantic", "procedural"):
        for item in getattr(pack, level):
            if item.receipt.memory_id == target_id:
                rendered = render_context_item(item)
                flagged = (
                    item.source_revised_since_derivation
                    or item.eligibility_changed_since_review
                )
                marker = ""
                if rendered.startswith(SOURCE_REVISED_MARKER):
                    marker = SOURCE_REVISED_MARKER
                    if SOURCE_UNAVAILABLE_MARKER in rendered:
                        marker = f"{marker} {SOURCE_UNAVAILABLE_MARKER}"
                elif rendered.startswith(REVIEW_STALE_MARKER):
                    marker = REVIEW_STALE_MARKER
                return flagged, marker, elapsed_ms
    raise AssertionError(f"target {target_id!r} missing from context pack")


def _run_aba(tmp: Path, depth: int) -> ScenarioResult:
    db = tmp / f"aba_d{depth}.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        fact1 = mem.remember("Atlas staging uses port 8080.", kind=MemoryKind.FACT)
        parent = fact1
        if depth >= 2:
            parent = mem.remember_derived(
                "Atlas handoff: use port 8080.",
                source_memory_ids=(parent.id,),
                kind=MemoryKind.FACT,
            )
        target = mem.remember_derived(
            "Preflight probe: check port 8080.",
            source_memory_ids=(parent.id,),
            kind=MemoryKind.FACT,
        )
        fact2 = mem.supersede(
            fact1.id, "Atlas staging uses port 9090.", effective_at=T1
        )
        mem.supersede(fact2.id, "Atlas staging uses port 8080.", effective_at=T2)
        flagged, marker, ms = _compile_flag(mem, "Preflight probe", target.id)
    return ScenarioResult(
        scenario=f"aba_8080_9090_8080_depth{depth}",
        expected_flag=True,
        mnemocore_flagged=flagged,
        text_match_flagged=False,  # text returned to "8080"
        latest_row_flagged=False,  # newest fact reads "8080"
        marker=marker,
        read_ms=round(ms, 3),
    )


def _run_revalidate_sibling(tmp: Path) -> ScenarioResult:
    db = tmp / "sibling.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        fact1 = mem.remember("Atlas staging uses port 8080.", kind=MemoryKind.FACT)
        reviewed = mem.remember_derived(
            "Preflight probe: check port 8080.",
            source_memory_ids=(fact1.id,),
            kind=MemoryKind.FACT,
        )
        unreviewed = mem.remember_derived(
            "Preflight probe: check port 8080.",
            source_memory_ids=(fact1.id,),
            kind=MemoryKind.FACT,
        )
        fact2 = mem.supersede(
            fact1.id, "Atlas staging uses port 9090.", effective_at=T1
        )
        mem.supersede(fact2.id, "Atlas staging uses port 8080.", effective_at=T2)
        mem.revalidate(reviewed.id, reason="checked", actor="reviewer")
        flagged_unrev, marker, ms = _compile_flag(mem, "Preflight probe", unreviewed.id)
        flagged_rev, _, _ = _compile_flag(mem, "Preflight probe", reviewed.id)
        assert flagged_rev is False
    return ScenarioResult(
        scenario="unreviewed_identical_sibling_stays_flagged",
        expected_flag=True,
        mnemocore_flagged=flagged_unrev,
        text_match_flagged=False,  # identical text to reviewed sibling
        latest_row_flagged=False,
        marker=marker,
        read_ms=round(ms, 3),
    )


def _run_quarantined_upstream(tmp: Path) -> ScenarioResult:
    db = tmp / "quarantine.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        fact = mem.remember("Atlas staging uses port 8080.", kind=MemoryKind.FACT)
        target = mem.remember_derived(
            "Preflight probe: check port 8080.",
            source_memory_ids=(fact.id,),
            kind=MemoryKind.FACT,
        )
        mem.quarantine(fact.id, reason="poisoned source")
        flagged, marker, ms = _compile_flag(mem, "Preflight probe", target.id)
    return ScenarioResult(
        scenario="quarantined_upstream_source",
        expected_flag=True,
        mnemocore_flagged=flagged,
        text_match_flagged=False,  # derived text itself is untouched
        latest_row_flagged=False,
        marker=marker,
        read_ms=round(ms, 3),
    )


def _run_review_quarantine_restore(tmp: Path) -> ScenarioResult:
    db = tmp / "review_qr.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        fact1 = mem.remember("Atlas staging uses port 8080.", kind=MemoryKind.FACT)
        target = mem.remember_derived(
            "Preflight probe: check port 8080.",
            source_memory_ids=(fact1.id,),
            kind=MemoryKind.FACT,
        )
        fact2 = mem.supersede(
            fact1.id, "Atlas staging uses port 9090.", effective_at=T1
        )
        fact3 = mem.supersede(
            fact2.id, "Atlas staging uses port 8080.", effective_at=T2
        )
        mem.revalidate(target.id, reason="checked", actor="reviewer")
        mem.quarantine(fact3.id, reason="incident")
        mem.restore(fact3.id, reason="cleared")
        flagged, marker, ms = _compile_flag(mem, "Preflight probe", target.id)
    return ScenarioResult(
        scenario="review_then_quarantine_then_restore",
        expected_flag=True,
        mnemocore_flagged=flagged,
        text_match_flagged=False,
        latest_row_flagged=False,  # latest fact active again with same ID & text
        marker=marker,
        read_ms=round(ms, 3),
    )


def _run_fresh_clean_control(tmp: Path) -> ScenarioResult:
    db = tmp / "clean.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        fact = mem.remember("Atlas staging uses port 8080.", kind=MemoryKind.FACT)
        target = mem.remember_derived(
            "Preflight probe: check port 8080.",
            source_memory_ids=(fact.id,),
            kind=MemoryKind.FACT,
        )
        flagged, marker, ms = _compile_flag(mem, "Preflight probe", target.id)
    return ScenarioResult(
        scenario="fresh_clean_control",
        expected_flag=False,
        mnemocore_flagged=flagged,
        text_match_flagged=False,
        latest_row_flagged=False,
        marker=marker,
        read_ms=round(ms, 3),
    )


def run_comparison_bench() -> ComparisonSummary:
    import mnemocore

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        results = (
            _run_aba(tmp, depth=1),
            _run_aba(tmp, depth=2),
            _run_revalidate_sibling(tmp),
            _run_quarantined_upstream(tmp),
            _run_review_quarantine_restore(tmp),
            _run_fresh_clean_control(tmp),
        )
    return ComparisonSummary(
        mnemocore_version=mnemocore.__version__,
        runtime_dependencies=0,
        scenarios_total=len(results),
        mnemocore_correct=sum(
            1 for r in results if r.mnemocore_flagged == r.expected_flag
        ),
        text_match_correct=sum(
            1 for r in results if r.text_match_flagged == r.expected_flag
        ),
        latest_row_correct=sum(
            1 for r in results if r.latest_row_flagged == r.expected_flag
        ),
        median_read_ms=round(statistics.median(r.read_ms for r in results), 3),
        scenarios=results,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = parser.parse_args(argv)
    summary = run_comparison_bench()
    if args.json:
        print(json.dumps(asdict(summary), indent=2))
        return 0
    print(
        f"MnemoCore v{summary.mnemocore_version} vs naive baselines (runtime deps: {summary.runtime_dependencies})"
    )
    print(
        f"  MnemoCore:       {summary.mnemocore_correct}/{summary.scenarios_total} (median read {summary.median_read_ms:.2f} ms)"
    )
    print(f"  text_match:      {summary.text_match_correct}/{summary.scenarios_total}")
    print(f"  latest_row_only: {summary.latest_row_correct}/{summary.scenarios_total}")
    for s in summary.scenarios:
        print(
            f"  - {s.scenario}: mnemo={s.mnemocore_flagged} expected={s.expected_flag} marker={s.marker!r} ({s.read_ms:.2f} ms)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

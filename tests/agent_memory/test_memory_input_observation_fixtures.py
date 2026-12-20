"""Replay the synthetic ``derived-state/1`` fixture against real MnemoCore.

``tests/fixtures/work_inputs/derived-state-v1.json`` is a vendored copy of
the 16 synthetic cases (29 checks) from the agent-work architecture packet;
nothing here reads the packet at run time. Each case runs in a fresh
temporary database through the public client and is projected onto the
fixture's v1 fields from one ``observe_memory_inputs()`` result.

Mapping notes (see docs/MEMORY_INPUT_OBSERVATION.md):

- ``put`` of an existing key is ``supersede``; ``derive`` always writes a new
  derived memory (re-deriving a key does not inherit the old note's sources).
- v1 ``revalidated`` is the strict ``review_current``; v1
  ``origin_matches_current`` recombines revision identity with "restored since
  derivation", as the fixture README prescribes for restore cases.
- ``check`` with an explicit subset simulates a consumer that obtained a
  conclusive answer for only some sources. MnemoCore itself always observes
  every source it can enumerate; the projection only proves that the
  per-source entries carry enough to compute partial coverage downstream.
- ``policy`` (a workflow review-policy generation) is not a MnemoCore concept
  and is reported as an explicit skip, never as a pass.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryInputObservation,
    MemoryKind,
    MemoryScope,
)

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "work_inputs"
    / "derived-state-v1.json"
)
SCOPE = MemoryScope(tenant_id="local", user_id="u", agent_id="a", project_id="ops")
UNSUPPORTED = {"policy": "workflow review-policy generations belong to the consumer"}


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


SUITE = json.loads(FIXTURE.read_text(encoding="utf-8"), object_pairs_hook=_unique)


def _v1_origin(observation: MemoryInputObservation, sources: list[Any]) -> bool | None:
    known_change = any(entry.revision_matches is False for entry in sources)
    restored = any(
        entry.eligibility_changed_since_derivation is True
        and entry.current_revision_status == "active"
        for entry in sources
    )
    if known_change or restored:
        return False
    if any(entry.eligibility_changed_since_derivation is None for entry in sources):
        return None
    if len(sources) != len(observation.sources):
        return None  # partial: no known difference, but not everything checked
    return observation.origin_matches_current


def _project(
    observation: MemoryInputObservation,
    key_of: dict[str, str],
    subset: list[str] | None,
) -> dict[str, Any]:
    """Project one observation onto the fixture's v1 fields."""
    assert observation.available and observation.lineage_complete
    every = list(observation.sources)
    checked = (
        every if subset is None else [e for e in every if key_of[e.source_id] in subset]
    )
    full = len(checked) == len(every)
    pulled = sorted(
        (e for e in checked if e.current_revision_status == "quarantined"),
        key=lambda e: key_of[e.source_id],
    )
    if subset is None:
        status = observation.status
    elif pulled:
        status = "quarantined"
    elif not full:
        status = "unknown"
    else:  # pragma: no cover - fixture subsets are always partial or empty
        status = observation.status
    assert status in {"current", "revalidated", "stale", "quarantined", "unknown"}
    revalidated = observation.review_current and full and not pulled
    return {
        "status": status,
        "checked_count": len(checked),
        "required_count": observation.required_count,
        "revalidated": revalidated,
        "source_revised_since_derivation": (
            None if status == "unknown" else status in {"stale", "quarantined"}
        ),
        "origin_matches_current": _v1_origin(observation, checked),
        "quarantine_reason": pulled[0].quarantine_reason if pulled else None,
        "changed_ids": sorted(
            key_of[e.source_id] for e in checked if e.revision_matches is False
        ),
        "unchecked_ids": sorted(key_of[e.source_id] for e in every if e not in checked),
        "quarantined_ids": [key_of[e.source_id] for e in pulled],
    }


async def _replay(case: dict[str, Any], db: Path) -> list[dict[str, Any]]:
    heads: dict[str, str] = {}
    key_of: dict[str, str] = {}
    results: list[dict[str, Any]] = []
    day = 0
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        for operation, *args in case["steps"]:
            if operation == "put":
                key, text = args
                if key in heads:
                    day += 1
                    record = await memory.supersede(
                        heads[key], text, effective_at=f"2026-10-{day:02d}T00:00:00Z"
                    )
                else:
                    record = await memory.remember(text, kind=MemoryKind.FACT)
            elif operation == "derive":
                key, parents, text = args
                record = await memory.remember_derived(
                    text, source_memory_ids=[heads[parent] for parent in parents]
                )
            elif operation == "quarantine":
                key, code = args
                await memory.quarantine(heads[key], reason=code)
                continue
            elif operation == "restore":
                (key,) = args
                await memory.restore(heads[key])
                continue
            elif operation == "review":
                (key,) = args
                assert (await memory.revalidate(heads[key])).revalidated
                continue
            elif operation == "check":
                key, *subset = args
                batch = await memory.observe_memory_inputs([heads[key]])
                results.append(
                    _project(batch[heads[key]], key_of, subset[0] if subset else None)
                )
                continue
            else:
                raise AssertionError(f"unexpected operation {operation!r}")
            heads[key] = record.id
            key_of[record.id] = key
    return results


def test_fixture_is_the_pinned_version() -> None:
    assert SUITE["format"] == "derived-state/1"
    assert len(SUITE["cases"]) == 16
    assert sum(len(case["expect"]) for case in SUITE["cases"]) == 29


@pytest.mark.parametrize("case", SUITE["cases"], ids=lambda case: case["id"])
async def test_derived_state_v1_case(case: dict[str, Any], tmp_path: Path) -> None:
    unsupported = {step[0] for step in case["steps"]} & UNSUPPORTED.keys()
    if unsupported:
        pytest.skip(
            "unsupported in MnemoCore: "
            + "; ".join(UNSUPPORTED[name] for name in sorted(unsupported))
        )
    actual = await _replay(case, tmp_path / "case.db")
    assert len(actual) == len(case["expect"])
    for index, (got, want) in enumerate(zip(actual, case["expect"]), 1):
        for field, expected in want.items():
            assert field in got, f"#{index} missing {field}"
            assert type(got[field]) is type(expected) and got[field] == expected, (
                f"{case['id']} #{index} {field}: wanted {expected!r}, "
                f"got {got[field]!r}"
            )

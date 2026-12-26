"""Failing-first regression tests for v8.1.1 storage and admission hardening fixes.

Covers:
- M3: Admission temporal dedup bypass via descending open-ended ``valid_from``
- M9b: Dream cross-sentence compound value-token synthesis & DE/FR negation
- Low #4: ``scope_key`` predicate in ``_drop_reasons_of_erased_relations`` UPDATE
- Low #5: ``derive_provenance`` when ``len(own_caveats) == MAX_CAVEAT_COUNT``
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mnemocore import MemoryKind, MemoryScope
from mnemocore.agent_memory import AgentMemory, MemoryRecord, MemoryStatus
from mnemocore.agent_memory.admission import (
    AdmissionConfig,
    AdmissionFilter,
    admit_or_skip,
)
from mnemocore.agent_memory.erasure import _drop_reasons_of_erased_relations
from mnemocore.agent_memory.provenance import (
    MAX_CAVEAT_COUNT,
    Provenance,
    SourceTrust,
    derive_provenance,
)
from mnemocore.hybrid.dream import DreamProposal, _verify_proposal_slots

SCOPE = MemoryScope(tenant_id="local", user_id="u", agent_id="a")


def _make_record(
    record_id: str,
    *,
    caveats: tuple[str, ...] = (),
    trust: SourceTrust = SourceTrust.USER_DIRECT,
) -> MemoryRecord:
    now = datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)
    return MemoryRecord(
        id=record_id,
        scope=SCOPE,
        kind=MemoryKind.FACT,
        content=f"record {record_id}",
        metadata={
            "provenance": Provenance(
                source_trust=trust,
                origin="test",
                caveats=caveats,
            ).to_dict()
        },
        status=MemoryStatus.ACTIVE,
        observed_at=now,
        valid_from=now,
        created_at=now,
        updated_at=now,
    )


# ---------------------------------------------------------------------------
# M3: Admission temporal dedup bypass (interval overlap)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_descending_open_ended_valid_from_dedups(tmp_path: Path) -> None:
    """Descending open-ended valid_from windows infinitely overlap and must dedup."""
    base = datetime.now(timezone.utc).replace(microsecond=0)
    flt = AdmissionFilter(AdmissionConfig(dedup_enabled=True))
    statement = "Database moves to US region for primary writes"

    async with await AgentMemory.open(tmp_path / "m3_desc.db", scope=SCOPE) as memory:
        admitted_count = 0
        for days in (50, 40, 30, 20, 10):
            res = await admit_or_skip(
                memory,
                SCOPE,
                statement,
                kind=MemoryKind.FACT,
                valid_from=(base + timedelta(days=days)).isoformat(),
                admission_filter=flt,
            )
            if res.decision.admitted:
                admitted_count += 1
            else:
                assert res.decision.reason == "near_duplicate"

        active = await memory.list(status=MemoryStatus.ACTIVE)
        assert admitted_count == 1
        assert len(active) == 1


@pytest.mark.asyncio
async def test_m3_bounded_candidate_overlapping_future_open_ended_dedups(
    tmp_path: Path,
) -> None:
    """A bounded candidate [40d, 60d) overlaps existing [50d, None) and must dedup."""
    base = datetime.now(timezone.utc).replace(microsecond=0)
    flt = AdmissionFilter(AdmissionConfig(dedup_enabled=True))
    statement = "Database moves to US region for primary writes"

    async with await AgentMemory.open(
        tmp_path / "m3_partial.db", scope=SCOPE
    ) as memory:
        first = await admit_or_skip(
            memory,
            SCOPE,
            statement,
            kind=MemoryKind.FACT,
            valid_from=(base + timedelta(days=50)).isoformat(),
            admission_filter=flt,
        )
        assert first.decision.admitted is True

        overlapping = await admit_or_skip(
            memory,
            SCOPE,
            statement,
            kind=MemoryKind.FACT,
            valid_from=(base + timedelta(days=40)).isoformat(),
            valid_to=(base + timedelta(days=60)).isoformat(),
            admission_filter=flt,
        )
        assert overlapping.decision.admitted is False
        assert overlapping.decision.reason == "near_duplicate"

        # Strictly earlier half-open window [40d, 50d) does not overlap [50d, None).
        non_overlapping = await admit_or_skip(
            memory,
            SCOPE,
            statement,
            kind=MemoryKind.FACT,
            valid_from=(base + timedelta(days=40)).isoformat(),
            valid_to=(base + timedelta(days=50)).isoformat(),
            admission_filter=flt,
        )
        assert non_overlapping.decision.admitted is True


@pytest.mark.asyncio
async def test_m3_non_overlapping_past_windows_still_admit(tmp_path: Path) -> None:
    """Disjoint historical intervals [-100d, -95d) and [-110d, -105d) both admit."""
    base = datetime.now(timezone.utc).replace(microsecond=0)
    flt = AdmissionFilter(AdmissionConfig(dedup_enabled=True))
    statement = "Primary cluster ran in maintenance mode"

    async with await AgentMemory.open(tmp_path / "m3_past.db", scope=SCOPE) as memory:
        first = await admit_or_skip(
            memory,
            SCOPE,
            statement,
            kind=MemoryKind.FACT,
            valid_from=(base - timedelta(days=100)).isoformat(),
            valid_to=(base - timedelta(days=95)).isoformat(),
            admission_filter=flt,
        )
        second = await admit_or_skip(
            memory,
            SCOPE,
            statement,
            kind=MemoryKind.FACT,
            valid_from=(base - timedelta(days=110)).isoformat(),
            valid_to=(base - timedelta(days=105)).isoformat(),
            admission_filter=flt,
        )
        assert first.decision.admitted is True
        assert second.decision.admitted is True
        assert len(await memory.list(status=MemoryStatus.ACTIVE)) == 2


# ---------------------------------------------------------------------------
# M9b: Dream cross-sentence compound synthesis & DE/FR negation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("proposal_text", "sources"),
    [
        (
            "Use read-only mode for logs",
            ["Use read mode and write only to logs"],
        ),
        (
            "Mode is read_only",
            ["Mode is read and write only"],
        ),
        (
            "API is read-only for guests",
            ["Guests can read the API.", "Only admins can write."],
        ),
        (
            "Use read-only mode",
            ["Use read, only for logs"],
        ),
        (
            "Meet at 15:00 sharp",
            ["Meet at 15 00 sharp"],
        ),
    ],
)
def test_m9b_rejects_non_contiguous_compound_value_synthesis(
    proposal_text: str, sources: list[str]
) -> None:
    proposal = DreamProposal(
        op="merge",
        target_ids=("m-1",),
        text=proposal_text,
        confidence=0.9,
    )
    err = _verify_proposal_slots(proposal, sources)
    assert err == "proposal introduces ungrounded value tokens"


def test_m9b_allows_contiguous_hyphen_and_underscore_in_same_source() -> None:
    hyphen_prop = DreamProposal(
        op="merge",
        target_ids=("m-1",),
        text="The public API is read-only for guests",
        confidence=0.9,
    )
    assert (
        _verify_proposal_slots(hyphen_prop, ["The public API is read only for guests"])
        is None
    )

    underscore_prop = DreamProposal(
        op="merge",
        target_ids=("m-1",),
        text="Mode is read_only for guests",
        confidence=0.9,
    )
    assert (
        _verify_proposal_slots(underscore_prop, ["Mode is read only for guests"])
        is None
    )


@pytest.mark.parametrize(
    "negation_word",
    [
        "nicht",
        "kein",
        "keine",
        "nie",
        "niemals",
        "ohne",
        "pas",
        "jamais",
        "aucun",
        "aucune",
        "sans",
    ],
)
def test_m9b_detects_german_and_french_negation_flip(negation_word: str) -> None:
    proposal = DreamProposal(
        op="merge",
        target_ids=("m-1",),
        text="Cache stores tokens locally",
        confidence=0.9,
    )
    source = f"Cache {negation_word} stores tokens locally"
    err = _verify_proposal_slots(proposal, [source])
    assert err == "proposal flips negation polarity relative to target members"


# ---------------------------------------------------------------------------
# Low #4: erasure.py scope_key predicate on UPDATE memory_events
# ---------------------------------------------------------------------------


def test_low4_drop_reasons_update_is_scoped_by_scope_key() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE memory_relations (id TEXT PRIMARY KEY, scope_key TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE memory_events ("
        "id TEXT PRIMARY KEY, scope_key TEXT NOT NULL, "
        "event_type TEXT NOT NULL, payload_json TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO memory_events (id, scope_key, event_type, payload_json) "
        "VALUES (?, ?, ?, ?)",
        (
            "ev-1",
            "scope-a",
            "relation_invalidated",
            json.dumps({"relation_id": "rel-gone", "reason": "secret-a"}),
        ),
    )
    conn.execute(
        "INSERT INTO memory_events (id, scope_key, event_type, payload_json) "
        "VALUES (?, ?, ?, ?)",
        (
            "ev-2",
            "scope-b",
            "relation_invalidated",
            json.dumps({"relation_id": "rel-gone", "reason": "secret-b"}),
        ),
    )

    executed: list[tuple[str, list[tuple[object, ...]]]] = []

    class _TracingConnection:
        def execute(self, sql: str, params: tuple[object, ...] = ()) -> sqlite3.Cursor:
            return conn.execute(sql, params)

        def executemany(
            self, sql: str, seq: list[tuple[object, ...]]
        ) -> sqlite3.Cursor:
            executed.append((sql, list(seq)))
            return conn.executemany(sql, seq)

    _drop_reasons_of_erased_relations(_TracingConnection(), "scope-a")  # type: ignore[arg-type]

    assert len(executed) == 1
    update_sql, update_params = executed[0]
    assert "scope_key = ?" in update_sql
    assert len(update_params) == 1
    assert update_params[0][1:] == ("ev-1", "scope-a")

    ev1 = json.loads(
        conn.execute(
            "SELECT payload_json FROM memory_events WHERE id = 'ev-1'"
        ).fetchone()[0]
    )
    ev2 = json.loads(
        conn.execute(
            "SELECT payload_json FROM memory_events WHERE id = 'ev-2'"
        ).fetchone()[0]
    )
    assert "reason" not in ev1
    assert ev2["reason"] == "secret-b"
    conn.close()


# ---------------------------------------------------------------------------
# Low #5: provenance.py derive_provenance when own_caveats fills MAX_CAVEAT_COUNT
# ---------------------------------------------------------------------------


def test_low5_derive_provenance_at_max_own_caveats_with_source_caveat() -> None:
    source = _make_record("src-1", caveats=("from source",))
    own = tuple(f"own-{i}" for i in range(MAX_CAVEAT_COUNT))

    derived = derive_provenance([source], extra_caveats=own)

    assert len(derived.caveats) == MAX_CAVEAT_COUNT
    assert any("more caveats left out" in c for c in derived.caveats)
    assert all(c in derived.caveats for c in own[:-1])


def test_low5_derive_provenance_at_max_own_caveats_with_no_source_caveat() -> None:
    source = _make_record("src-1", caveats=())
    own = tuple(f"own-{i}" for i in range(MAX_CAVEAT_COUNT))

    derived = derive_provenance([source], extra_caveats=own)

    assert derived.caveats == own
    assert len(derived.caveats) == MAX_CAVEAT_COUNT

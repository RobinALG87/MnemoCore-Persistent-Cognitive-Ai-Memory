"""Stored memories that could not be read, moved, repeated or fully erased.

Each test states what a user did and what the store has to do about it.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    AdmissionConfig,
    AdmissionFilter,
    AgentMemory,
    MemoryKind,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
    admit_or_skip,
)
from mnemocore.agent_memory.cache_context import (
    CacheStableContextConfig,
    compile_cache_stable_context,
)
from mnemocore.agent_memory.utility import OutcomeSource

SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a")
NOW = datetime.now(timezone.utc)


def _in_days(days: float) -> str:
    return (NOW + timedelta(days=days)).isoformat()


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


# -- Reading ------------------------------------------------------------------


def test_a_value_can_change_more_often_than_python_can_recurse(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        record = memory.remember("counter 0", kind=MemoryKind.FACT)
        for number in range(1, 1101):
            record = memory.supersede(
                record.id,
                f"counter {number}",
                effective_at=(NOW + timedelta(microseconds=number)).isoformat(),
            )

        assert memory.explain(record.id).memory.id == record.id
        assert [hit.memory.content for hit in memory.recall("counter")] == [
            "counter 1100"
        ]


def test_a_correction_ahead_of_time_keeps_the_old_value_in_the_context(
    db: Path,
) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        old = memory.remember("The api port is 5432", kind=MemoryKind.FACT)
        memory.supersede(old.id, "The api port is 6432", effective_at=_in_days(7))

        pack = memory.compile_context("api port")

    levels = (pack.core, pack.working, pack.episodic, pack.semantic, pack.procedural)
    shown = [item.content for level in levels for item in level]
    assert len(shown) == 1
    assert "The api port is 5432" in shown[0]


@pytest.mark.parametrize("question", ["straße", "Straße", "STRASSE straße"])
def test_a_word_with_sharp_s_is_found(db: Path, question: str) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember("Das Büro liegt in der Straße am Park")

        assert len(memory.recall(question)) == 1


# -- Repeating and comparing --------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "period",
    [
        {"valid_from": _in_days(-20), "valid_to": _in_days(-10)},
        {"valid_from": _in_days(10)},
    ],
    ids=["expired", "coming"],
)
async def test_a_fact_of_another_time_is_not_a_duplicate(
    db: Path, period: dict[str, str]
) -> None:
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        await memory.remember("Anna is on call", kind=MemoryKind.FACT, **period)

        result = await admit_or_skip(
            memory, SCOPE, "Anna is on call", kind=MemoryKind.FACT
        )

    assert result.decision.admitted


@pytest.mark.asyncio
async def test_a_copy_of_what_holds_now_is_still_a_duplicate(db: Path) -> None:
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        await memory.remember(
            "Anna is on call",
            kind=MemoryKind.FACT,
            valid_from=_in_days(-1),
            valid_to=_in_days(1),
        )

        result = await admit_or_skip(
            memory, SCOPE, "Anna is on call", kind=MemoryKind.FACT
        )

    assert not result.decision.admitted


@pytest.mark.asyncio
async def test_a_fact_about_the_past_is_stored_once(db: Path) -> None:
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        admitted = [
            (
                await admit_or_skip(
                    memory,
                    SCOPE,
                    "The office was on Main Street 12",
                    kind=MemoryKind.FACT,
                    valid_to=_in_days(-100),
                )
            ).decision.admitted
            for _ in range(3)
        ]

    assert admitted == [True, False, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("auto_supersede", [False, True])
async def test_a_repeated_request_gets_its_memory_back(
    db: Path, auto_supersede: bool
) -> None:
    screen = AdmissionFilter(AdmissionConfig(auto_supersede=auto_supersede))
    async with await AgentMemory.open(db, scope=SCOPE) as memory:
        await memory.remember("The api port is 5432", kind=MemoryKind.FACT)
        results = [
            await admit_or_skip(
                memory,
                SCOPE,
                "The queue is called jobs-eu",
                kind=MemoryKind.FACT,
                idempotency_key="request-1",
                admission_filter=screen,
            )
            for _ in range(2)
        ]
        stored = await memory.list()

    first, second = (result.record for result in results)
    assert first is not None and second is not None
    assert first.id == second.id
    assert len(stored) == 2


# -- Moving -------------------------------------------------------------------


def test_a_relation_from_a_replaced_value_can_be_moved(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "from.db", scope=SCOPE) as memory:
        old = memory.remember("The api port is 5432", kind=MemoryKind.FACT)
        new = memory.supersede(old.id, "The api port is 6432", effective_at=_in_days(0))
        other = memory.remember("The proxy reads the api port")
        memory.add_relation(new.id, other.id, "used_by")
        bundle = memory.export_bundle()

    with SyncAgentMemory.open(tmp_path / "to.db", scope=SCOPE) as memory:
        memory.import_bundle(bundle)

        assert [
            (relation.source_id, relation.target_id)
            for relation in memory.relation_timeline(relation_type="used_by")
        ] == [(new.id, other.id)]
        # The relation is tied to the event of its source, which explain() reads.
        assert memory.explain(new.id).memory.id == new.id
        assert memory.recall("proxy")


def test_a_block_that_was_cleared_can_be_moved(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "from.db", scope=SCOPE) as memory:
        memory.upsert_block("notes", "\n", description=" ")
        bundle = memory.export_bundle()

    with SyncAgentMemory.open(tmp_path / "to.db", scope=SCOPE) as memory:
        memory.import_bundle(bundle)

        assert [block.value for block in memory.list_blocks()] == ["\n"]


# -- Erasing ------------------------------------------------------------------


def test_erasing_a_memory_erases_why_its_relation_ended(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        kept = memory.remember("The clinic has a front desk")
        gone = memory.remember("A patient called")
        third = memory.remember("The clinic opens at eight")
        first = memory.add_relation(kept.id, gone.id, "related_to")
        second = memory.add_relation(kept.id, third.id, "related_to")
        memory.invalidate_relation(
            first.id, effective_at=_in_days(1), reason="Patient Zebrafinch moved"
        )
        memory.invalidate_relation(
            second.id, effective_at=_in_days(1), reason="Opening hours changed"
        )

        memory.erase([gone.id])

        assert memory.verify_chain().valid
        assert memory.verify_commitments().valid

    assert not any(
        b"Zebrafinch" in path.read_bytes() for path in db.parent.glob("memory.db*")
    )
    with closing(sqlite3.connect(db)) as connection:
        payloads = [
            json.loads(row[0])
            for row in connection.execute(
                "SELECT payload_json FROM memory_events "
                "WHERE event_type = 'relation_invalidated'"
            )
        ]
    assert sorted(payload.get("reason", "") for payload in payloads) == [
        "",
        "Opening hours changed",
    ]


# -- Limits -------------------------------------------------------------------


def test_one_very_long_note_does_not_empty_the_log(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember("word " * 3000)
        memory.remember("The api port is 5432")
        records = memory.list()

    context = compile_cache_stable_context(
        records=records, config=CacheStableContextConfig(observation_token_budget=500)
    )

    assert "The api port is 5432" in context.stable_prefix


def test_a_summary_of_sources_with_many_caveats_can_be_stored(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        sources = [
            memory.remember_derived(
                f"part {part}",
                source_memory_ids=[memory.remember(f"report {part}").id],
                caveats=[f"caveat {part}-{number}" for number in range(40)],
            )
            for part in range(2)
        ]
        summary = memory.remember_derived(
            "both",
            source_memory_ids=[source.id for source in sources],
            caveats=["not reviewed"],
        )

    caveats = summary.metadata["provenance"]["caveats"]
    assert len(caveats) == 64
    # Only the summary itself holds its writer's caveat.
    assert tuple(caveats[-2:]) == (
        "18 more caveats left out; see the sources",
        "not reviewed",
    )


def test_hidden_memories_are_the_same_with_fewer_questions(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        records = [memory.remember(f"note {number}") for number in range(30)]
        for number in range(12):
            memory.record_outcome(
                records[0].id,
                task_id=f"task-{number}",
                delta=-1.0,
                source=OutcomeSource.VERIFIED_CHECK,
                model_id="m",
            )

        everything = [record.id for record in records]
        assert memory.hidden_for("m", everything) == {records[0].id}
        assert memory.hidden_for("another", everything) == set()


def test_a_memory_counts_once_under_its_status_and_kind(db: Path) -> None:
    from mnemocore._surface import collect_stats_sync

    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        fact = memory.remember("The api port is 5432", kind=MemoryKind.FACT)
        memory.supersede(fact.id, "The api port is 6432", effective_at=_in_days(0))
        memory.forget(memory.remember("a").id)
        memory.quarantine(memory.remember("b").id, reason="r")
        memory.remember("c")
        read = collect_stats_sync(memory, SCOPE)

        assert read["total"] == 5
        assert read["by_status"] == {
            MemoryStatus.ACTIVE.value: 2,
            MemoryStatus.CONTRADICTED.value: 0,
            MemoryStatus.SUPERSEDED.value: 1,
            MemoryStatus.FORGOTTEN.value: 1,
            MemoryStatus.QUARANTINED.value: 1,
        }
        assert read["active_by_kind"] == {"fact": 1, "observation": 1}

"""``supersede_with``: replace a memory with one that is already stored."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryConflictError,
    MemoryKind,
    MemoryNotFoundError,
    MemoryScope,
    MemoryStatus,
    ValidationError,
)
from mnemocore.agent_memory.provenance import SourceTrust, extract_provenance

SCOPE = MemoryScope(user_id="robin", agent_id="codex", project_id="merge")
OLD = "The api port of Zephyr is 8080."
NEW = "The api port of Zephyr is 9443."
TABLES = (
    "memories",
    "memory_lifecycle",
    "memory_history",
    "memory_evidence",
    "memory_relations",
)


def _open(tmp_path, scope=SCOPE):
    return AgentMemory.open(tmp_path / "memory.db", scope=scope)


async def _merge(memory, old, new, **options):
    return await memory._store.supersede_with(SCOPE, old.id, new.id, **options)


async def _pair(memory, **options):
    old = await memory.remember(OLD, kind=MemoryKind.FACT)
    new = await memory.remember(NEW, kind=MemoryKind.FACT, **options)
    return old, new


def _projection(tmp_path):
    with closing(sqlite3.connect(tmp_path / "memory.db")) as connection:
        return {
            table: sorted(map(repr, connection.execute(f"SELECT * FROM {table}")))
            for table in TABLES
        }


def _texts_in_file(tmp_path):
    raw = (tmp_path / "memory.db").read_bytes()
    return [text for text in (OLD, NEW) if text.encode() in raw]


@pytest.mark.asyncio
async def test_one_active_copy_with_the_text_keywords_and_confidence_of_the_new(
    tmp_path,
):
    async with await _open(tmp_path) as memory:
        old, new = await _pair(
            memory,
            metadata={"recall_keywords": ["listener"], "ticket": "OPS-1"},
            confidence=0.5,
        )
        merged = await _merge(memory, old, new, reason="moved")

        assert [item.id for item in await memory.list()] == [merged.id]
        assert merged.id not in (old.id, new.id)
        assert (merged.content, merged.confidence) == (NEW, 0.5)
        assert merged.metadata["ticket"] == "OPS-1"
        assert list(merged.metadata["recall_keywords"]) == ["listener"]
        assert [hit.memory.id for hit in await memory.recall("api port Zephyr")] == [
            merged.id
        ]
        assert (await memory.get(old.id)).status is MemoryStatus.SUPERSEDED
        gone = await memory.get(new.id, include_forgotten=True)
        assert gone.status is MemoryStatus.FORGOTTEN
        assert (await memory.history(new.id))[-1].details["reason"] == (
            f"merged into {merged.id}"
        )


@pytest.mark.asyncio
async def test_rebuild_and_both_verifications_agree_with_a_merge(tmp_path):
    async with await _open(tmp_path) as memory:
        old, new = await _pair(memory)
        await _merge(memory, old, new)
        before = _projection(tmp_path)
        assert (await memory.verify_chain()).valid
        assert (await memory.verify_commitments()).valid

        await memory.rebuild()

        assert _projection(tmp_path) == before
        assert (await memory.verify_chain()).valid
        assert (await memory.verify_commitments()).valid


@pytest.mark.asyncio
async def test_a_retry_with_the_same_key_answers_the_first_result(tmp_path):
    async with await _open(tmp_path) as memory:
        old, new = await _pair(memory)
        first = await _merge(memory, old, new, idempotency_key="merge-1")
        again = await _merge(memory, old, new, idempotency_key="merge-1")
        assert again.id == first.id
        assert len(await memory.list()) == 1
        with pytest.raises(MemoryConflictError, match="no longer active"):
            await _merge(memory, old, new)


@pytest.mark.asyncio
@pytest.mark.parametrize("which", ["old", "new", "merged"])
async def test_erasing_any_of_the_three_erases_both_texts(tmp_path, which):
    async with await _open(tmp_path) as memory:
        old, new = await _pair(memory)
        merged = await _merge(memory, old, new)
        target = {"old": old, "new": new, "merged": merged}[which]
        with pytest.raises(MemoryConflictError, match="cascade"):
            await memory.erase([target.id])

        receipt = await memory.erase([target.id], cascade=True)

        assert set(receipt.memory_ids) == {old.id, new.id, merged.id}
        assert _texts_in_file(tmp_path) == []
        assert (await memory.verify_chain()).valid


@pytest.mark.asyncio
async def test_a_plain_forget_adds_no_link(tmp_path):
    async with await _open(tmp_path) as memory:
        old, new = await _pair(memory)
        await memory.forget(new.id, reason=f"merged into {old.id}")
        await memory.erase([new.id])
        assert (await memory.get(old.id)).status is MemoryStatus.ACTIVE


@pytest.mark.asyncio
async def test_what_cannot_be_merged_is_refused_and_changes_nothing(tmp_path):
    elsewhere = MemoryScope(user_id="robin", agent_id="codex", project_id="other")
    async with await _open(tmp_path, elsewhere) as other:
        foreign = await other.remember(NEW, kind=MemoryKind.FACT)
    async with await _open(tmp_path) as memory:
        old, new = await _pair(memory)
        episode = await memory.remember("Session done", kind=MemoryKind.EPISODE)
        forgotten = await memory.remember("The api port is 1", kind=MemoryKind.FACT)
        await memory.forget(forgotten.id)
        held = await memory.remember("The api port is 2", kind=MemoryKind.FACT)
        await memory.quarantine(held.id, reason="check")
        before = _projection(tmp_path)

        for pair, error, match in (
            ((old, old), ValidationError, "cannot replace itself"),
            ((old, episode), MemoryConflictError, "Episode"),
            ((episode, new), MemoryConflictError, "Episode"),
            ((old, forgotten), MemoryConflictError, "no longer active"),
            ((old, held), MemoryConflictError, "no longer active"),
            ((old, foreign), MemoryNotFoundError, "not found in this scope"),
            ((foreign, new), MemoryNotFoundError, "not found in this scope"),
        ):
            with pytest.raises(error, match=match):
                await _merge(memory, *pair)
        assert _projection(tmp_path) == before
        assert len(await memory.list()) == 3


@pytest.mark.asyncio
async def test_a_failure_while_forgetting_undoes_the_whole_merge(tmp_path, monkeypatch):
    from mnemocore.agent_memory import sqlite_writes

    def fail(*_args, **_options):
        raise sqlite3.OperationalError("disk full")

    async with await _open(tmp_path) as memory:
        old, new = await _pair(memory)
        before = _projection(tmp_path)
        monkeypatch.setattr(sqlite_writes, "_forget_in_tx", fail)
        with pytest.raises(Exception, match="disk full"):
            await _merge(memory, old, new)
        assert _projection(tmp_path) == before


@pytest.mark.asyncio
async def test_the_start_and_end_of_the_new_value_are_kept(tmp_path):
    async with await _open(tmp_path) as memory:
        old, new = await _pair(
            memory,
            valid_from="2090-01-01T00:00:00+00:00",
            valid_to="2091-01-01T00:00:00+00:00",
        )
        merged = await _merge(memory, old, new)
        assert (merged.valid_from, merged.valid_to) == (new.valid_from, new.valid_to)
        assert [hit.memory.id for hit in await memory.recall("api port Zephyr")] == [
            old.id
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("start", [None, "2026-01-01T00:00:00+00:00"])
async def test_a_value_that_has_ended_cannot_replace_one_that_holds(tmp_path, start):
    async with await _open(tmp_path) as memory:
        old = await memory.remember(OLD, kind=MemoryKind.FACT, valid_from=start)
        ended = await memory.remember(
            NEW,
            kind=MemoryKind.FACT,
            valid_from="2020-01-01T00:00:00+00:00",
            valid_to="2021-01-01T00:00:00+00:00",
        )
        holds = await memory.remember(
            NEW, kind=MemoryKind.FACT, valid_to="2090-01-01T00:00:00+00:00"
        )
        before = _projection(tmp_path)
        with pytest.raises(MemoryConflictError, match="has ended"):
            await _merge(memory, old, ended)
        with pytest.raises(MemoryConflictError, match="has ended"):
            await _merge(memory, old, holds, effective_at="2090-01-01T00:00:00+00:00")
        assert _projection(tmp_path) == before


@pytest.mark.asyncio
async def test_an_older_memory_can_become_current_again(tmp_path):
    async with await _open(tmp_path) as memory:
        older = await memory.remember(OLD, valid_from="2020-01-01T00:00:00+00:00")
        newer = await memory.remember(NEW, valid_from="2021-01-01T00:00:00+00:00")
        merged = await _merge(memory, newer, older)
        assert merged.content == OLD
        assert merged.valid_from > newer.valid_from


@pytest.mark.asyncio
async def test_a_merge_right_after_a_replacement_works(tmp_path):
    async with await _open(tmp_path) as memory:
        first = await memory.remember(OLD)
        second = await memory.supersede(
            first.id, NEW, effective_at="2026-12-31T00:00:00+00:00"
        )
        for value in range(5):
            new = await memory.remember(f"The api port of Zephyr is {value}.")
            second = await _merge(memory, second, new)
        assert [item.content for item in await memory.list()] == [
            "The api port of Zephyr is 4."
        ]


@pytest.mark.asyncio
async def test_sources_and_caveats_follow_and_trust_does_not(tmp_path):
    async with await _open(tmp_path) as memory:
        source = await memory.remember("Ticket OPS-7: port 9443", kind=MemoryKind.FACT)
        old = await memory.remember(OLD, kind=MemoryKind.FACT)
        new = await memory.remember_derived(
            NEW,
            source_memory_ids=[source.id],
            kind=MemoryKind.FACT,
            caveats=["Not checked"],
        )

        merged = await _merge(memory, old, new)

        found = extract_provenance(merged)
        assert found.derived_from == (old.id, source.id)
        assert found.source_trust is SourceTrust.EXTERNAL_UNTRUSTED
        assert (found.attested, found.caveats) == (False, ("Not checked",))
        verdicts = await memory.source_revisions([merged.id])
        assert not verdicts[merged.id].source_revised_since_derivation
        await memory.supersede(
            source.id,
            "Ticket OPS-7: port 7",
            effective_at="2026-12-31T00:00:00+00:00",
        )
        verdicts = await memory.source_revisions([merged.id])
        assert verdicts[merged.id].source_revised_since_derivation


@pytest.mark.asyncio
async def test_a_merge_writes_only_known_events(tmp_path):
    async with await _open(tmp_path) as memory:
        old, new = await _pair(memory)
        merged = await _merge(memory, old, new)
    with closing(sqlite3.connect(tmp_path / "memory.db")) as connection:
        events = connection.execute(
            "SELECT event_type, memory_id, payload_json FROM memory_events "
            "ORDER BY rowid"
        ).fetchall()
    assert [row[:2] for row in events] == [
        ("remembered", old.id),
        ("remembered", new.id),
        ("superseded", old.id),
        ("forgotten", new.id),
    ]
    assert json.loads(events[-1][2]) == {
        "memory_id": new.id,
        "merged_into": merged.id,
        "reason": f"merged into {merged.id}",
    }

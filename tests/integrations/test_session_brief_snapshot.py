"""Timing, isolation and SQL selection for the two session brief entry points."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from mnemocore import _surface
from mnemocore.agent_memory import MemoryKind, MemoryScope, MemoryWrite, SyncAgentMemory
from mnemocore.cli import session_brief

SCOPE = MemoryScope(tenant_id="local", user_id="dev", agent_id="demo")


@pytest.mark.parametrize("direct", [False, True])
def test_brief_uses_one_snapshot_for_blocks_records_and_verdicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direct: bool
) -> None:
    db = tmp_path / "snapshot.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        mem.upsert_block("env", "staging")
        source = mem.remember("Staging host")
        rule = mem.remember_derived(
            "Use staging", source_memory_ids=[source.id], kind=MemoryKind.PROCEDURE
        )
        prod = mem.remember("Use prod", kind=MemoryKind.DECISION)
        mem.quarantine(prod.id, reason="pending")
        read_blocks = session_brief._read_blocks_readonly

        def publish_after_blocks(conn: sqlite3.Connection, key: str) -> Any:
            blocks = read_blocks(conn, key)
            # A separate WAL writer commits while the brief is in progress.
            with closing(sqlite3.connect(db, timeout=1)) as writer:
                writer.execute("UPDATE memory_blocks SET value = 'prod'")
                writer.execute(
                    "UPDATE memories SET status = 'active' WHERE id = ?", (prod.id,)
                )
                writer.execute(
                    "UPDATE memories SET status = 'quarantined' WHERE id = ?",
                    (source.id,),
                )
                writer.commit()
            return blocks

        monkeypatch.setattr(
            session_brief, "_read_blocks_readonly", publish_after_blocks
        )
        if direct:
            brief = _surface.build_session_brief_sync(mem, SCOPE)
        else:
            brief = session_brief.generate_session_brief_readonly(db, SCOPE)
        assert "staging" in brief["text"]
        assert brief["included_record_ids"] == [rule.id]
        assert brief["source_revised_ids"] == []
        monkeypatch.setattr(session_brief, "_read_blocks_readonly", read_blocks)
        after = session_brief.generate_session_brief_readonly(db, SCOPE)
        assert "Use prod" in after["text"]
        assert after["source_revised_ids"] == [rule.id]


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("include_all", [False, True])
def test_brief_counts_only_effective_records_at_one_instant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direct: bool, include_all: bool
) -> None:
    db = tmp_path / "times.db"
    boundary = datetime(2040, 1, 1, tzinfo=timezone.utc)
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        old = mem.remember("Old rule", kind=MemoryKind.DECISION)
        new = mem.supersede(old.id, "New rule", effective_at=boundary.isoformat())
        future = mem.remember(
            "Planned rule", kind=MemoryKind.PREFERENCE, valid_from=boundary.isoformat()
        )
        other = mem.remember("Other memory", valid_to=boundary.isoformat())
        mem.remember(
            "Expired", kind=MemoryKind.PROCEDURE, valid_to="2020-01-01T00:00:00Z"
        )
        for moment, rules, others in (
            (boundary - timedelta(microseconds=1), [old.id], [other.id]),
            (boundary, [new.id, future.id], []),
        ):
            # All revision passes must reuse this single clock reading.
            ticks = iter([moment])
            monkeypatch.setattr(session_brief, "utc_now", lambda: next(ticks))
            monkeypatch.setattr(_surface, "utc_now", lambda: next(ticks))
            if direct:
                brief = _surface.build_session_brief_sync(
                    mem, SCOPE, include_all=include_all
                )
            else:
                brief = session_brief.generate_session_brief_readonly(
                    db, SCOPE, include_all=include_all
                )
            expected = rules + (others if include_all else [])
            assert set(brief["included_record_ids"]) == set(expected)
            assert brief["total_active"] == len(rules) + len(others)
            assert brief["records_omitted"] == brief["total_active"] - len(expected)
            assert brief["complete"] is include_all


def test_brief_does_not_bypass_a_store_with_filtered_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with SyncAgentMemory.open(tmp_path / "filtered.db", scope=SCOPE) as mem:
        mem.remember("Secret", kind=MemoryKind.DECISION)
        visible = mem.remember("Visible", kind=MemoryKind.PREFERENCE)
        expired = mem.remember(
            "Expired", kind=MemoryKind.PROCEDURE, valid_to="2020-01-01T00:00:00Z"
        )

        async def filtered(*args: Any, **kwargs: Any) -> Any:
            return [visible, expired]

        monkeypatch.setattr(mem._client._store, "list", filtered)
        result = _surface.build_session_brief_sync(mem, SCOPE)
        assert result["included_record_ids"] == [visible.id]
        assert result["total_active"] == 1
        assert "Secret" not in result["text"]


def test_rules_only_skips_decoding_non_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "rules.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        rule = mem.remember("Current rule", kind=MemoryKind.PREFERENCE)
        before = _surface.build_session_brief_sync(mem, SCOPE)
        mem.remember_many(
            [
                MemoryWrite(f"Noise {i}", MemoryKind.OBSERVATION, 1.0)
                for i in range(1000)
            ]
        )
        decode = session_brief._row_to_record
        decoded = []

        def track(path: Path, row: sqlite3.Row, **kwargs: Any) -> Any:
            decoded.append(row["id"])
            return decode(path, row, **kwargs)

        monkeypatch.setattr(session_brief, "_row_to_record", track)
        direct = _surface.build_session_brief_sync(mem, SCOPE)
        cli = session_brief.generate_session_brief_readonly(db, SCOPE)
        assert decoded == [rule.id, rule.id]
        assert direct == cli
        assert cli["text"] == before["text"]
        assert cli["records_omitted"] == 1000
        assert cli["total_active"] == 1001


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("include_all", [False, True])
def test_legacy_20_char_timestamps_match_python_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direct: bool, include_all: bool
) -> None:
    db = tmp_path / "legacy_ts.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        rule = mem.remember("Legacy rule", kind=MemoryKind.DECISION)
        expired = mem.remember("Legacy expired note", kind=MemoryKind.OBSERVATION)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "UPDATE memories SET valid_from = '2026-06-01T12:00:00Z' WHERE id = ?",
            (rule.id,),
        )
        conn.execute(
            "UPDATE memories SET valid_to = '2026-06-01T12:00:00Z' WHERE id = ?",
            (expired.id,),
        )
        conn.commit()
    moment = datetime(2026, 6, 1, 12, 0, 0, 500000, tzinfo=timezone.utc)
    monkeypatch.setattr(session_brief, "utc_now", lambda: moment)
    monkeypatch.setattr(_surface, "utc_now", lambda: moment)
    if direct:
        with SyncAgentMemory.open(db, scope=SCOPE) as mem:
            brief = _surface.build_session_brief_sync(
                mem, SCOPE, include_all=include_all
            )
    else:
        brief = session_brief.generate_session_brief_readonly(
            db, SCOPE, include_all=include_all
        )
    assert brief["included_record_ids"] == [rule.id]
    assert brief["total_active"] == 1
    assert brief["records_omitted"] == 0


def test_session_brief_fails_closed_on_scope_mismatch(tmp_path: Path) -> None:
    from mnemocore.agent_memory.errors import ScopeError

    db = tmp_path / "scope_mismatch.db"
    foreign = MemoryScope(tenant_id="local", user_id="other", agent_id="demo")
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        rule = mem.remember("Scoped rule", kind=MemoryKind.DECISION)
        with pytest.raises(ScopeError):
            _surface.build_session_brief_sync(mem, foreign)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "UPDATE memories SET user_id = 'other' WHERE id = ?",
            (rule.id,),
        )
        conn.commit()
    with pytest.raises(ScopeError):
        session_brief.generate_session_brief_readonly(db, SCOPE)

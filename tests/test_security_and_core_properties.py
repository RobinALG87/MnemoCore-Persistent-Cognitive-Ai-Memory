"""Hypothesis property-based tests for core MnemoCore security & retrieval invariants.

Extends property testing beyond ``BinaryHDV`` to cover:
- OWASP ASI06 untrusted-content, block-tag, HTML-comment, and staleness-marker escaping
- Exact ``MemoryScope`` key injectivity and cross-scope isolation
- Fail-closed ``audit_journal`` hash-chain tamper detection (keyed and unkeyed)
- Order-invariant, budget-bounded ``pack_context``
- Permutation-invariant, fail-closed ``dedupe_latest_revisions``
"""

from __future__ import annotations

import asyncio
import random
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from hypothesis import given, settings
from hypothesis import strategies as st

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
)
from mnemocore.agent_memory.context import (
    SOURCE_REVISED_MARKER,
    neutralize_source_revised_marker,
)
from mnemocore.agent_memory.hashchain import append_journal_entry, verify_chain
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.agent_memory.untrusted import (
    escape_untrusted_line,
    sanitize_block_text,
    strip_invisible,
)
from mnemocore.hybrid.context_packer import PackableItem, pack_context
from mnemocore.hybrid.eligibility import dedupe_latest_revisions, is_retrievable

_SAFE_ID = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-",
    min_size=1,
    max_size=16,
)
_OPTIONAL_ID = st.none() | _SAFE_ID
_ADVERSARIAL_FRAGMENTS = st.sampled_from(
    [
        "<!--",
        "-->",
        "--!>",
        "<!-- mnemocore:cache_breakpoint -->",
        "<<<UNTRUSTED_STORED_CONTENT>>>",
        "<<<END_UNTRUSTED_STORED_CONTENT>>>",
        "</memory_block>",
        "<memory_block name='x'>",
        SOURCE_REVISED_MARKER,
        "[source revised since derivation]",
        "\x1b[31mred\x1b[0m",
        "\u200b\u202e\ufeff",
        "\u2028\u2029",
        "\r\n",
        "\x00",
    ]
)
_ADVERSARIAL_TEXT = st.lists(
    st.one_of(st.text(max_size=24), _ADVERSARIAL_FRAGMENTS),
    min_size=0,
    max_size=8,
).map("".join)


@settings(max_examples=120, deadline=None)
@given(raw=_ADVERSARIAL_TEXT)
def test_property_asi06_escaping_blocks_framing_and_marker_breakout(raw: str) -> None:
    escaped_line = escape_untrusted_line(raw)
    assert "<!--" not in escaped_line
    assert "-->" not in escaped_line
    assert "--!>" not in escaped_line
    assert "<<<untrusted_stored_content>>>" not in escaped_line.lower()
    assert "<<<end_untrusted_stored_content>>>" not in escaped_line.lower()
    assert "</memory_block>" not in escaped_line.lower()
    assert "\x1b" not in escaped_line
    assert "\n" not in escaped_line
    assert "\r" not in escaped_line
    assert "\u2028" not in escaped_line
    assert "\u2029" not in escaped_line

    sanitized_block = sanitize_block_text(raw)
    assert "<!--" not in sanitized_block
    assert "-->" not in sanitized_block
    assert "--!>" not in sanitized_block
    assert "</memory_block>" not in sanitized_block.lower()
    assert "<<<end_untrusted_stored_content>>>" not in sanitized_block.lower()

    neutralized = neutralize_source_revised_marker(raw)
    assert SOURCE_REVISED_MARKER.lower() not in neutralized.lower()


@settings(max_examples=80, deadline=None)
@given(
    t1=_SAFE_ID,
    u1=_SAFE_ID,
    a1=_SAFE_ID,
    p1=_OPTIONAL_ID,
    s1=_OPTIONAL_ID,
    t2=_SAFE_ID,
    u2=_SAFE_ID,
    a2=_SAFE_ID,
    p2=_OPTIONAL_ID,
    s2=_OPTIONAL_ID,
)
def test_property_memory_scope_key_is_injective(
    t1: str,
    u1: str,
    a1: str,
    p1: str | None,
    s1: str | None,
    t2: str,
    u2: str,
    a2: str,
    p2: str | None,
    s2: str | None,
) -> None:
    left = MemoryScope(
        tenant_id=t1, user_id=u1, agent_id=a1, project_id=p1, session_id=s1
    )
    right = MemoryScope(
        tenant_id=t2, user_id=u2, agent_id=a2, project_id=p2, session_id=s2
    )
    assert (left == right) == (left.scope_key == right.scope_key)


@settings(max_examples=30, deadline=None)
@given(
    n_entries=st.integers(min_value=2, max_value=6),
    tamper_idx=st.integers(min_value=0, max_value=5),
    keyed=st.booleans(),
)
def test_property_hashchain_verifies_valid_and_fails_closed_on_any_tamper(
    n_entries: int,
    tamper_idx: int,
    keyed: bool,
) -> None:
    target = tamper_idx % n_entries
    hmac_key = b"property-test-hmac-key-32-bytes!" if keyed else None
    scope = MemoryScope(tenant_id="prop", user_id="u", agent_id="a")

    async def _seed(db_path: Path) -> None:
        store = await SQLiteMemoryStore.open(db_path, hmac_key=hmac_key)
        try:
            mem = AgentMemory(store, scope)
            for idx in range(n_entries):
                await mem.remember(f"fact number {idx} alpha beta")
        finally:
            await store.close()

    with TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "hc.db"
        asyncio.run(_seed(db_path))

        conn = sqlite3.connect(db_path)
        try:
            ok = verify_chain(conn, scope.scope_key, hmac_key=hmac_key)
            assert ok.valid is True
            assert ok.entry_count == n_entries
            assert ok.keyed is keyed

            seq_rows = conn.execute(
                "SELECT seq FROM audit_journal WHERE scope_key = ? ORDER BY seq ASC",
                (scope.scope_key,),
            ).fetchall()
            victim_seq = int(seq_rows[target][0])
            conn.execute("DROP TRIGGER IF EXISTS trg_audit_journal_immutable_update")
            conn.execute(
                "UPDATE audit_journal SET event_type = 'tampered' WHERE scope_key = ? AND seq = ?",
                (scope.scope_key, victim_seq),
            )
            conn.commit()

            tampered = verify_chain(
                conn,
                scope.scope_key,
                hmac_key=hmac_key,
                verify_triggers=False,
            )
            assert tampered.valid is False

            trigger_check = verify_chain(
                conn,
                scope.scope_key,
                hmac_key=hmac_key,
                verify_triggers=True,
            )
            assert trigger_check.valid is False

            append_journal_entry(
                conn,
                scope_key=scope.scope_key,
                event_type="remembered",
                memory_id="m_extra",
                payload={"extra": True},
                hmac_key=hmac_key,
            )
            conn.commit()
            still_bad = verify_chain(
                conn,
                scope.scope_key,
                hmac_key=hmac_key,
                verify_triggers=False,
            )
            assert still_bad.valid is False
        finally:
            conn.close()


@settings(max_examples=60, deadline=None)
@given(
    n_items=st.integers(min_value=1, max_value=12),
    budget=st.integers(min_value=20, max_value=240),
    perm_seed=st.integers(min_value=0, max_value=10_000),
)
def test_property_pack_context_respects_budget_and_order_invariance(
    n_items: int,
    budget: int,
    perm_seed: int,
) -> None:
    items = [
        PackableItem(
            item_id=f"mem_{i:03d}",
            content=(
                f"Service alpha_{i} runs module_{i % 4} on port {5000 + i} "
                f"with distinct token tok_{i * 7}."
            ),
            score=round(0.95 - 0.05 * i, 4),
        )
        for i in range(n_items)
    ]

    base = pack_context(items, token_budget=budget)
    shuffled = list(items)
    random.Random(perm_seed).shuffle(shuffled)
    alt = pack_context(shuffled, token_budget=budget)

    assert base.total_tokens <= budget
    assert alt.total_tokens <= budget
    base_ids = [item.item_id for item in base.items]
    alt_ids = [item.item_id for item in alt.items]
    assert len(base_ids) == len(set(base_ids))
    assert len(alt_ids) == len(set(alt_ids))
    assert set(base_ids) == set(alt_ids)


@settings(max_examples=80, deadline=None)
@given(
    statuses=st.lists(
        st.sampled_from(
            [
                MemoryStatus.ACTIVE,
                MemoryStatus.SUPERSEDED,
                MemoryStatus.FORGOTTEN,
                MemoryStatus.QUARANTINED,
            ]
        ),
        min_size=2,
        max_size=6,
    ),
    perm_seed=st.integers(min_value=0, max_value=10_000),
)
def test_property_dedupe_latest_revisions_is_permutation_invariant_and_fail_closed(
    statuses: list[MemoryStatus],
    perm_seed: int,
) -> None:
    scope = MemoryScope(tenant_id="p", user_id="u", agent_id="a")
    same_ts = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    revs = [
        MemoryRecord(
            id="shared_id",
            scope=scope,
            kind=MemoryKind.FACT,
            content="same content",
            status=st_val,
            confidence=1.0,
            created_at=same_ts,
            updated_at=same_ts,
            observed_at=same_ts,
        )
        for st_val in statuses
    ]
    shuffled = list(revs)
    random.Random(perm_seed).shuffle(shuffled)

    out_a = dedupe_latest_revisions(revs)
    out_b = dedupe_latest_revisions(shuffled)
    assert list(out_a.keys()) == ["shared_id"]
    assert list(out_b.keys()) == ["shared_id"]
    assert out_a["shared_id"].status == out_b["shared_id"].status

    if any(s != MemoryStatus.ACTIVE for s in statuses):
        assert out_a["shared_id"].status != MemoryStatus.ACTIVE


def test_mutation_hardening_defaults_and_total_tiebreak_order() -> None:
    # Kills untrusted.py default preserve_newlines=True mutant.
    assert strip_invisible("line1\n\u200bline2") == "line1\nline2"

    scope = MemoryScope(tenant_id="m", user_id="u", agent_id="a")
    ts = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    active = MemoryRecord(
        id="r1",
        scope=scope,
        kind=MemoryKind.FACT,
        content="alpha",
        status=MemoryStatus.ACTIVE,
        confidence=1.0,
        created_at=ts,
        updated_at=ts,
        observed_at=ts,
        metadata={"b": 2, "a": 1},
    )
    superseded = MemoryRecord(
        id="r2",
        scope=scope,
        kind=MemoryKind.FACT,
        content="alpha",
        status=MemoryStatus.SUPERSEDED,
        confidence=1.0,
        created_at=ts,
        updated_at=ts,
        observed_at=ts,
    )
    # Kills eligibility.py default historical=False mutant.
    assert is_retrievable(active) is True
    assert is_retrievable(superseded) is False
    assert is_retrievable(superseded, historical=True) is True

    # Kills eligibility.py _tie_key comparison direction & sort_keys=True mutants.
    same_id_a = MemoryRecord(
        id="tie",
        scope=scope,
        kind=MemoryKind.FACT,
        content="same",
        status=MemoryStatus.ACTIVE,
        confidence=1.0,
        created_at=ts,
        updated_at=ts,
        observed_at=ts,
        metadata={"z": 1, "a": 2},
    )
    same_id_b = MemoryRecord(
        id="tie",
        scope=scope,
        kind=MemoryKind.FACT,
        content="same",
        status=MemoryStatus.ACTIVE,
        confidence=1.0,
        created_at=ts,
        updated_at=ts,
        observed_at=ts,
        metadata={"a": 2, "z": 1},
    )
    higher_content = MemoryRecord(
        id="tie",
        scope=scope,
        kind=MemoryKind.FACT,
        content="zzz",
        status=MemoryStatus.ACTIVE,
        confidence=1.0,
        created_at=ts,
        updated_at=ts,
        observed_at=ts,
    )
    assert dedupe_latest_revisions([same_id_a, higher_content])["tie"].content == "zzz"
    assert dedupe_latest_revisions([higher_content, same_id_a])["tie"].content == "zzz"
    # Equivalent metadata with different insertion order must produce identical tie key.
    from mnemocore.hybrid.eligibility import _tie_key

    assert _tie_key(same_id_a) == _tie_key(same_id_b)

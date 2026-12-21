"""Source-revision verdicts on receipts, verdict coverage and removed sources.

Hugging Face forum thread #194015 follow-ups:

- #24/#25: after ``revalidate()`` a note reads ``(False, ())`` exactly like a
  note freshly derived from the current head, so ``revalidated`` must travel
  on ``MemoryReceipt`` / ``ContextItem`` to tell the four rows apart.
- #23: ``source_revisions_checked`` is True for any mapping, even a partial
  one, so coverage (checked of expected, plus the unchecked ids) is reported.
- #27: a quarantined or removed source must read differently from a routine
  supersession, and stored text must not be able to spoof that marker either.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from mnemocore import _surface
from mnemocore.agent_memory import (
    AgentMemory,
    ContextItem,
    ContextPack,
    MemoryConflictError,
    MemoryKind,
    MemoryReceipt,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    RecallResult,
    SourceRevision,
    ValidationError,
    compile_cache_stable_context,
    render_context_item,
)
from mnemocore.agent_memory.cache_context import CacheStableContextConfig
from mnemocore.agent_memory.context import (
    REVIEW_STALE_MARKER,
    REVIEW_STALE_PLACEHOLDER,
    SOURCE_REVISED_MARKER,
    SOURCE_REVISED_PLACEHOLDER,
    SOURCE_UNAVAILABLE_MARKER,
    SOURCE_UNAVAILABLE_PLACEHOLDER,
    compile_context_pack,
    neutralize_source_revised_marker,
    source_revision_marker,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.cli import v3_cli

SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a", project_id="p")
FIRST_REVISION_AT = "2026-12-01T00:00:00Z"
_BASE_TIME = datetime(2026, 12, 18, 9, 0, 0, tzinfo=timezone.utc)
BOTH_MARKERS = f"{SOURCE_REVISED_MARKER} {SOURCE_UNAVAILABLE_MARKER}"


@pytest.fixture
async def memory(tmp_path: Path) -> Any:
    client = await AgentMemory.open(tmp_path / "coverage.db", scope=SCOPE)
    try:
        yield client
    finally:
        await client.close()


def _items(pack: ContextPack) -> dict[str, ContextItem]:
    return {
        str(item.receipt.memory_id): item
        for item in (
            *pack.core,
            *pack.working,
            *pack.episodic,
            *pack.semantic,
            *pack.procedural,
        )
    }


def _record(rec_id: str, content: str, *, minute: int = 0) -> MemoryRecord:
    ts = _BASE_TIME + timedelta(minutes=minute)
    return MemoryRecord(
        id=rec_id,
        scope=SCOPE,
        kind=MemoryKind.FACT,
        content=content,
        metadata={},
        status=MemoryStatus.ACTIVE,
        confidence=0.9,
        observed_at=ts,
        created_at=ts,
        updated_at=ts,
    )


FIVE = [_record(f"m-{n}", f"Atlas note number {n}.", minute=n) for n in range(5)]
FIVE_IDS = tuple(record.id for record in FIVE)


def _pack(source_revisions: dict[str, SourceRevision] | None) -> ContextPack:
    return compile_context_pack(
        "Atlas",
        token_budget=4000,
        results_by_level={
            "semantic": [
                RecallResult(memory=record, score=1.0, reason="match")
                for record in FIVE
            ]
        },
        source_revisions=source_revisions,
    )


# ---------------------------------------------------------------------------
# Task 1 - ``revalidated`` on MemoryReceipt / ContextItem (HF #24, #25)
# ---------------------------------------------------------------------------


async def test_four_row_matrix_is_distinguishable_on_context_items(
    memory: AgentMemory,
) -> None:
    v1 = await memory.remember("Atlas listens on port 8080.", kind=MemoryKind.FACT)
    old_unreviewed = await memory.remember_derived(
        "Atlas checklist A: open port 8080.", source_memory_ids=[v1.id]
    )
    old_reviewed = await memory.remember_derived(
        "Atlas checklist B: open port 8080.", source_memory_ids=[v1.id]
    )
    v2 = await memory.supersede(
        v1.id, "Atlas listens on port 9090.", effective_at=FIRST_REVISION_AT
    )
    await memory.revalidate(old_reviewed.id, reason="still accurate")
    new_unreviewed = await memory.remember_derived(
        "Atlas checklist C: open port 9090.", source_memory_ids=[v2.id]
    )
    new_reviewed = await memory.remember_derived(
        "Atlas checklist D: open port 9090.", source_memory_ids=[v2.id]
    )
    await memory.revalidate(new_reviewed.id)

    expected = {
        # (written from current head / reviewed) -> (revised, stale, revalidated)
        old_unreviewed.id: (True, (v1.id,), False),  # no / no
        old_reviewed.id: (False, (), True),  # no / yes
        new_unreviewed.id: (False, (), False),  # yes / no
        new_reviewed.id: (False, (), True),  # yes / yes
    }
    pack = await memory.compile_context("Atlas checklist", token_budget=4000)
    items = _items(pack)
    for memory_id, verdict in expected.items():
        item = items[memory_id]
        assert (
            item.source_revised_since_derivation,
            item.stale_source_ids,
            item.revalidated,
        ) == verdict
        assert item.receipt.revalidated is verdict[2]
        assert item.source_revision_checked is True
        assert item.unavailable_source_ids == ()

        receipt = await memory.explain(memory_id)
        assert (
            receipt.source_revised_since_derivation,
            receipt.stale_source_ids,
            receipt.revalidated,
        ) == verdict
        assert receipt.source_revision_checked is True


def test_compile_context_pack_stamps_every_verdict_field() -> None:
    first, second, third = FIVE_IDS[:3]
    pack = _pack(
        {
            first: SourceRevision(memory_id=first, revalidated=True),
            second: SourceRevision(
                memory_id=second,
                source_revised_since_derivation=True,
                stale_source_ids=("src-1", "src-2"),
                unavailable_source_ids=("src-2",),
            ),
            third: SourceRevision(memory_id=third),
        }
    )
    items = _items(pack)
    assert items[first].revalidated is True
    assert items[first].source_revision_checked is True
    assert items[second].revalidated is False
    assert items[second].unavailable_source_ids == ("src-2",)
    assert items[third].source_revision_checked is True
    assert items[FIVE_IDS[3]].source_revision_checked is False
    assert items[FIVE_IDS[3]].revalidated is False


def test_receipt_validates_new_verdict_fields() -> None:
    base: dict[str, Any] = {
        "memory_id": "m-1",
        "scope": SCOPE,
        "score": 1.0,
        "reason": "match",
    }
    with pytest.raises(ValidationError, match="revalidated must be a boolean"):
        MemoryReceipt(**base, revalidated=1)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="cannot also be source-revised"):
        MemoryReceipt(
            **base,
            source_revised_since_derivation=True,
            stale_source_ids=("s",),
            revalidated=True,
        )
    with pytest.raises(ValidationError, match="among stale_source_ids"):
        MemoryReceipt(
            **base,
            source_revised_since_derivation=True,
            stale_source_ids=("s",),
            unavailable_source_ids=("other",),
        )
    with pytest.raises(ValidationError, match="source_revision_checked"):
        MemoryReceipt(**base, source_revision_checked="yes")  # type: ignore[arg-type]
    # Any positive verdict implies that a verdict was read.
    assert MemoryReceipt(**base, revalidated=True).source_revision_checked is True
    assert (
        MemoryReceipt(
            **base, source_revised_since_derivation=True, stale_source_ids=("s",)
        ).source_revision_checked
        is True
    )
    assert MemoryReceipt(**base).source_revision_checked is False


def test_source_revision_validates_unavailable_ids() -> None:
    with pytest.raises(ValidationError, match="among stale_source_ids"):
        SourceRevision(memory_id="m", unavailable_source_ids=("s",))
    with pytest.raises(ValidationError):
        SourceRevision(
            memory_id="m",
            source_revised_since_derivation=True,
            stale_source_ids=("s",),
            unavailable_source_ids="s",  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Task 2 - partial verdict coverage (HF #23)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("covered", "checked_flag"),
    [(None, False), (0, True), (3, True), (5, True)],
    ids=["none", "empty", "partial", "full"],
)
def test_context_pack_reports_verdict_coverage(
    covered: int | None, checked_flag: bool
) -> None:
    verdicts = (
        None
        if covered is None
        else {mid: SourceRevision(memory_id=mid) for mid in FIVE_IDS[:covered]}
    )
    pack = _pack(verdicts)
    count = covered or 0
    assert pack.source_revisions_checked is checked_flag
    assert pack.source_revisions_expected_count == 5
    assert pack.source_revisions_checked_count == count
    assert pack.source_revisions_unchecked_ids == FIVE_IDS[count:]


@pytest.mark.parametrize(
    ("covered", "checked_flag"),
    [(None, False), (0, True), (3, True), (5, True)],
    ids=["none", "empty", "partial", "full"],
)
def test_cache_stable_context_reports_verdict_coverage(
    covered: int | None, checked_flag: bool
) -> None:
    verdicts = (
        None
        if covered is None
        else {mid: SourceRevision(memory_id=mid) for mid in FIVE_IDS[:covered]}
    )
    result = compile_cache_stable_context(FIVE, source_revisions=verdicts)
    count = covered or 0
    as_dict = result.to_dict()
    assert result.source_revisions_checked is checked_flag
    assert as_dict["source_revisions_expected_count"] == 5
    assert as_dict["source_revisions_checked_count"] == count
    assert as_dict["source_revisions_unchecked_ids"] == list(FIVE_IDS[count:])
    # Coverage is metadata only: the rendered prompt never changes.
    assert result.full_prompt == compile_cache_stable_context(FIVE).full_prompt


def test_cache_stable_coverage_counts_only_rendered_ids_once() -> None:
    from mnemocore.hybrid.contracts import HybridRecallResult

    tail_hit = HybridRecallResult(
        memory=_record("tail-1", "Atlas tail note.", minute=9),
        lexical_score=0.5,
        hdv_score=0.5,
        score=0.5,
    )
    # A tail hit duplicating an observation is deduplicated by default.
    dup_hit = dataclasses.replace(tail_hit, memory=FIVE[0])
    result = compile_cache_stable_context(
        FIVE,
        dynamic_hits=[tail_hit, dup_hit],
        source_revisions={"tail-1": SourceRevision(memory_id="tail-1")},
    )
    assert result.source_revisions_expected_count == 6
    assert result.source_revisions_checked_count == 1
    assert result.source_revisions_unchecked_ids == FIVE_IDS


def test_cache_stable_result_rejects_inconsistent_coverage() -> None:
    baseline = compile_cache_stable_context(FIVE, source_revisions={})
    for bad in (
        {"source_revisions_expected_count": -1},
        {"source_revisions_checked_count": True},
        {"source_revisions_checked_count": 6},
        {"source_revisions_unchecked_ids": ["m-0"]},
        {"source_revisions_unchecked_ids": FIVE_IDS[:4]},
        {"source_revisions_unchecked_ids": "m-0"},
    ):
        with pytest.raises(ValidationError):
            dataclasses.replace(baseline, **bad)
    not_checked = compile_cache_stable_context(FIVE)
    with pytest.raises(ValidationError, match="requires source_revisions_checked"):
        dataclasses.replace(
            not_checked,
            source_revisions_checked_count=1,
            source_revisions_unchecked_ids=FIVE_IDS[1:],
        )


async def test_store_backed_packs_cover_every_selected_item(
    memory: AgentMemory,
) -> None:
    fact = await memory.remember("Atlas listens on 47319.", kind=MemoryKind.FACT)
    await memory.remember_derived(
        "Atlas handoff: use 47319.", source_memory_ids=[fact.id]
    )
    pack = await memory.compile_context("Atlas", token_budget=4000)
    assert pack.source_revisions_expected_count == 2
    assert pack.source_revisions_checked_count == 2
    assert pack.source_revisions_unchecked_ids == ()

    surface = await _surface.compile_context(
        memory, SCOPE, config=CacheStableContextConfig()
    )
    assert surface.source_revisions_expected_count == 2
    assert surface.source_revisions_checked_count == 2
    assert surface.source_revisions_unchecked_ids == ()


async def test_legacy_store_reports_every_item_unchecked(tmp_path: Path) -> None:
    class _HideSourceRevisions:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            if name == "source_revisions":
                raise AttributeError(name)
            return getattr(self._inner, name)

    store = await SQLiteMemoryStore.open(tmp_path / "legacy.db")
    memory = AgentMemory(store, SCOPE)
    try:
        fact = await memory.remember("Atlas listens on 47319.", kind=MemoryKind.FACT)
        legacy = AgentMemory(_HideSourceRevisions(store), SCOPE)  # type: ignore[arg-type]
        pack = await legacy.compile_context("Atlas", token_budget=4000)
    finally:
        await memory.close()
    assert pack.source_revisions_checked is False
    assert pack.source_revisions_checked_count == 0
    assert pack.source_revisions_unchecked_ids == (fact.id,)


# ---------------------------------------------------------------------------
# Task 3 - quarantined / removed sources read differently (HF #27)
# ---------------------------------------------------------------------------


async def _chain(memory: AgentMemory) -> tuple[MemoryRecord, MemoryRecord]:
    fact = await memory.remember("Atlas listens on 47319.", kind=MemoryKind.FACT)
    handoff = await memory.remember_derived(
        "Atlas handoff: use 47319.", source_memory_ids=[fact.id]
    )
    return fact, handoff


async def _item(memory: AgentMemory, memory_id: str) -> ContextItem:
    pack = await memory.compile_context("Atlas handoff", token_budget=4000)
    return _items(pack)[memory_id]


async def test_routine_supersession_uses_only_the_revised_marker(
    memory: AgentMemory,
) -> None:
    fact, handoff = await _chain(memory)
    await memory.supersede(
        fact.id, "Atlas listens on 51842.", effective_at=FIRST_REVISION_AT
    )

    verdict = (await memory.source_revisions([handoff.id]))[handoff.id]
    assert verdict.stale_source_ids == (fact.id,)
    assert verdict.unavailable_source_ids == ()
    rendered = render_context_item(await _item(memory, handoff.id))
    assert rendered == f"{SOURCE_REVISED_MARKER} {handoff.content}"
    assert SOURCE_UNAVAILABLE_MARKER not in rendered


@pytest.mark.parametrize("action", ["quarantine", "forget"])
async def test_quarantined_or_forgotten_source_adds_the_companion_marker(
    memory: AgentMemory, action: str
) -> None:
    fact, handoff = await _chain(memory)
    await getattr(memory, action)(fact.id, reason="poisoned source")

    verdict = (await memory.source_revisions([handoff.id]))[handoff.id]
    assert verdict.source_revised_since_derivation is True
    assert verdict.unavailable_source_ids == (fact.id,)
    item = await _item(memory, handoff.id)
    assert item.unavailable_source_ids == (fact.id,)
    assert render_context_item(item) == f"{BOTH_MARKERS} {handoff.content}"
    assert _surface.serialize_source_revision(verdict)["unavailable_source_ids"] == [
        fact.id
    ]
    explained = await memory.explain(handoff.id)
    assert explained.unavailable_source_ids == (fact.id,)

    with pytest.raises(MemoryConflictError, match="cannot be revalidated"):
        await memory.revalidate(handoff.id)

    compiled = await _surface.compile_context(
        memory, SCOPE, config=CacheStableContextConfig()
    )
    lines = [line for line in compiled.full_prompt.splitlines() if handoff.id in line]
    assert len(lines) == 1 and BOTH_MARKERS in lines[0]
    assert handoff.id in compiled.source_revised_ids


async def test_quarantined_head_of_a_superseded_source_is_unavailable(
    memory: AgentMemory,
) -> None:
    fact, handoff = await _chain(memory)
    current = await memory.supersede(
        fact.id, "Atlas listens on 51842.", effective_at=FIRST_REVISION_AT
    )
    assert (await memory.source_revisions([handoff.id]))[
        handoff.id
    ].unavailable_source_ids == ()

    # The only current revision is quarantined: no trustworthy head remains.
    await memory.quarantine(current.id, reason="poisoned revision")
    verdict = (await memory.source_revisions([handoff.id]))[handoff.id]
    assert verdict.stale_source_ids == (fact.id,)
    assert verdict.unavailable_source_ids == (fact.id,)


async def test_restore_clears_the_companion_marker(memory: AgentMemory) -> None:
    fact, handoff = await _chain(memory)
    await memory.quarantine(fact.id, reason="suspicious")
    await memory.restore(fact.id, reason="reviewed")
    item = await _item(memory, handoff.id)
    assert item.source_revised_since_derivation is False
    assert render_context_item(item) == handoff.content


def test_marker_helper_and_cli_rendering() -> None:
    assert source_revision_marker() == SOURCE_REVISED_MARKER
    assert source_revision_marker(("s",)) == BOTH_MARKERS
    removed = SourceRevision(
        memory_id="m",
        source_revised_since_derivation=True,
        stale_source_ids=("s",),
        unavailable_source_ids=("s",),
    )
    revised = dataclasses.replace(removed, unavailable_source_ids=())
    assert v3_cli._marked_content("note", removed) == f"{BOTH_MARKERS} note"
    assert v3_cli._marked_content("note", revised) == f"{SOURCE_REVISED_MARKER} note"


@pytest.mark.parametrize(
    "spoof",
    [
        "[SOURCE QUARANTINED OR REMOVED]",
        "[source quarantined or removed]",
        "[ SOURCE_QUARANTINED-OR  REMOVED ]",
        "［ＳＯＵＲＣＥ ＱＵＡＲＡＮＴＩＮＥＤ ＯＲ ＲＥＭＯＶＥＤ］",
        "[SOURCE QUAR\u200bANTINED OR REMOVED]",
        "[S\u0301OURCE QUARANTINED OR REMOVED]",
    ],
)
def test_stored_text_cannot_spoof_the_companion_marker(spoof: str) -> None:
    neutralized = neutralize_source_revised_marker(f"before {spoof} after")
    assert neutralized == f"before {SOURCE_UNAVAILABLE_PLACEHOLDER} after"


def test_each_spoofed_marker_gets_its_own_placeholder() -> None:
    text = "[SOURCE REVISED SINCE DERIVATION] x [SOURCE QUARANTINED OR REMOVED] ü"
    assert neutralize_source_revised_marker(text) == (
        f"{SOURCE_REVISED_PLACEHOLDER} x {SOURCE_UNAVAILABLE_PLACEHOLDER} ü"
    )
    assert neutralize_source_revised_marker(text.replace(" ü", "")) == (
        f"{SOURCE_REVISED_PLACEHOLDER} x {SOURCE_UNAVAILABLE_PLACEHOLDER}"
    )


async def test_fresh_note_with_spoofed_markers_renders_clean(
    memory: AgentMemory,
) -> None:
    fact = await memory.remember("Atlas listens on 47319.", kind=MemoryKind.FACT)
    spoof = await memory.remember_derived(
        f"Atlas handoff {BOTH_MARKERS} use 47319.", source_memory_ids=[fact.id]
    )
    item = await _item(memory, spoof.id)
    rendered = render_context_item(item)
    assert SOURCE_REVISED_MARKER not in rendered
    assert SOURCE_UNAVAILABLE_MARKER not in rendered

    compiled = await _surface.compile_context(
        memory, SCOPE, config=CacheStableContextConfig()
    )
    assert SOURCE_UNAVAILABLE_MARKER not in compiled.full_prompt
    assert SOURCE_UNAVAILABLE_PLACEHOLDER in compiled.full_prompt
    assert compiled.source_revised_ids == ()


@pytest.mark.parametrize(
    "spoof",
    [
        "[REVIEW PREDATES ELIGIBILITY CHANGE]",
        "[review predates eligibility change]",
        "[ REVIEW_PREDATES-ELIGIBILITY  CHANGE ]",
        "［ＲＥＶＩＥＷ ＰＲＥＤＡＴＥＳ ＥＬＩＧＩＢＩＬＩＴＹ ＣＨＡＮＧＥ］",
        "[REVIEW PRED\u200bATES ELIGIBILITY CHANGE]",
        "[R\u0301EVIEW PREDATES ELIGIBILITY CHANGE]",
    ],
)
def test_stored_text_cannot_spoof_review_stale_marker(spoof: str) -> None:
    assert (
        neutralize_source_revised_marker(f"before {spoof} after")
        == f"before {REVIEW_STALE_PLACEHOLDER} after"
    )


def test_partial_verdict_mapping_reports_coverage_and_review_stale() -> None:
    first, second = FIVE_IDS[:2]
    pack = _pack(
        {
            first: SourceRevision(
                memory_id=first,
                revalidated=True,
                eligibility_changed_since_review=True,
            ),
            second: SourceRevision(memory_id=second),
        }
    )
    assert pack.source_revisions_checked is True
    assert pack.source_revisions_expected_count == 5
    assert pack.source_revisions_checked_count == 2
    assert pack.source_revisions_unchecked_ids == FIVE_IDS[2:]
    items = _items(pack)
    assert items[first].revalidated is True
    assert items[first].eligibility_changed_since_review is True
    assert items[first].review_current is False
    assert render_context_item(items[first]).startswith(f"{REVIEW_STALE_MARKER} ")
    assert items[FIVE_IDS[2]].source_revision_checked is False

"""``source_revisions_checked``: "not checked" must never look like "checked and clean".

A store or facade without ``source_revisions`` still compiles context (legacy
compatibility), but the result now says the verdicts were never read, so a
False ``source_revised_since_derivation`` is not mistaken for a verdict.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from mnemocore import _surface
from mnemocore.agent_memory import (
    AgentMemory,
    ContextPack,
    MemoryKind,
    MemoryScope,
    compile_cache_stable_context,
)
from mnemocore.agent_memory.cache_context import CacheStableContextConfig
from mnemocore.agent_memory.context import compile_context_pack
from mnemocore.agent_memory.models import ValidationError
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore

SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a", project_id="p")


class _HideSourceRevisions:
    """Delegate everything to *inner* except ``source_revisions`` (legacy shape)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name == "source_revisions":
            raise AttributeError(name)
        return getattr(self._inner, name)


def _derived_chain(memory: AgentMemory) -> Any:
    async def build() -> tuple[str, str]:
        fact = await memory.remember(
            "Atlas listens on port 47319.", kind=MemoryKind.FACT
        )
        handoff = await memory.remember_derived(
            "Handoff: Atlas is reachable on port 47319.",
            source_memory_ids=[fact.id],
        )
        moved = await memory.supersede(
            fact.id, "Atlas listens on port 51842.", effective_at="2026-12-18T10:00:00Z"
        )
        return moved.id, handoff.id

    return build()


def _items(pack: ContextPack) -> list[Any]:
    return [
        *pack.core,
        *pack.working,
        *pack.episodic,
        *pack.semantic,
        *pack.procedural,
    ]


# ---------------------------------------------------------------------------
# Pure compilers
# ---------------------------------------------------------------------------


def test_context_pack_defaults_to_not_checked_and_rejects_non_bool() -> None:
    pack = ContextPack(query="q", token_budget=10, estimated_tokens=0)
    assert pack.source_revisions_checked is False
    with pytest.raises(ValidationError):
        ContextPack(
            query="q",
            token_budget=10,
            estimated_tokens=0,
            source_revisions_checked=1,  # type: ignore[arg-type]
        )


def test_compile_context_pack_distinguishes_none_from_empty_mapping() -> None:
    not_checked = compile_context_pack("q", token_budget=10, results_by_level={})
    checked = compile_context_pack(
        "q", token_budget=10, results_by_level={}, source_revisions={}
    )
    assert not_checked.source_revisions_checked is False
    assert checked.source_revisions_checked is True


def test_cache_stable_context_distinguishes_none_from_empty_mapping() -> None:
    not_checked = compile_cache_stable_context([])
    checked = compile_cache_stable_context([], source_revisions={})
    assert not_checked.source_revisions_checked is False
    assert not_checked.to_dict()["source_revisions_checked"] is False
    assert checked.source_revisions_checked is True
    assert checked.to_dict()["source_revisions_checked"] is True
    # The flag is metadata only: the rendered prompt is byte-identical.
    assert not_checked.full_prompt == checked.full_prompt


# ---------------------------------------------------------------------------
# AgentMemory.compile_context
# ---------------------------------------------------------------------------


def test_sqlite_store_context_pack_is_checked(tmp_path: Path) -> None:
    async def scenario() -> None:
        memory = await AgentMemory.open(tmp_path / "m.db", scope=SCOPE)
        try:
            _, handoff_id = await _derived_chain(memory)
            pack = await memory.compile_context("Atlas port", token_budget=4000)
        finally:
            await memory.close()
        assert pack.source_revisions_checked is True
        by_id = {item.receipt.memory_id: item for item in _items(pack)}
        assert by_id[handoff_id].source_revised_since_derivation is True

    asyncio.run(scenario())


def test_legacy_store_without_source_revisions_reports_not_checked(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        store = await SQLiteMemoryStore.open(tmp_path / "m.db")
        memory = AgentMemory(store, SCOPE)
        try:
            _, handoff_id = await _derived_chain(memory)
            legacy = AgentMemory(_HideSourceRevisions(store), SCOPE)  # type: ignore[arg-type]
            pack = await legacy.compile_context("Atlas port", token_budget=4000)
        finally:
            await memory.close()
        # Still compiles (fail-open for legacy stores) ...
        assert handoff_id in {item.receipt.memory_id for item in _items(pack)}
        # ... but the clean receipt is explicitly unverified, not "clean".
        assert pack.source_revisions_checked is False
        for item in _items(pack):
            assert item.source_revised_since_derivation is False

    asyncio.run(scenario())


def test_sqlite_subclass_overrides_are_not_bypassed_by_snapshot_path(
    tmp_path: Path,
) -> None:
    """The single-snapshot compile path must not skip an overriding store.

    A subclass that filters ``recall()`` or withholds ``source_revisions()``
    is read through those methods, exactly as before the snapshot path.
    """
    calls: list[str] = []

    class _OverridingStore(SQLiteMemoryStore):
        async def recall(self, *args: Any, **kwargs: Any) -> Any:
            calls.append("recall")
            return await super().recall(*args, **kwargs)

        async def source_revisions(self, *args: Any, **kwargs: Any) -> Any:
            calls.append("source_revisions")
            return {}

    async def scenario() -> None:
        store = await _OverridingStore.open(tmp_path / "m.db")
        memory = AgentMemory(store, SCOPE)
        try:
            _, handoff_id = await _derived_chain(memory)
            calls.clear()
            pack = await memory.compile_context("Atlas port", token_budget=4000)
        finally:
            await memory.close()
        assert calls.count("recall") == 5
        assert calls.count("source_revisions") == 1
        assert handoff_id in {item.receipt.memory_id for item in _items(pack)}
        # The override withheld every verdict, so nothing is reported stale.
        assert pack.source_revisions_checked is True
        for item in _items(pack):
            assert item.source_revised_since_derivation is False

    asyncio.run(scenario())


def test_snapshot_path_only_for_native_reads(tmp_path: Path) -> None:
    """A native store takes the snapshot path; an instance-level override does not."""

    async def scenario() -> None:
        store = await SQLiteMemoryStore.open(tmp_path / "m.db")
        memory = AgentMemory(store, SCOPE)
        snapshot_calls: list[str] = []
        recall_calls: list[str] = []
        native_snapshot = store.compile_context_snapshot
        native_recall = store.recall

        async def counting_snapshot(*args: Any, **kwargs: Any) -> Any:
            snapshot_calls.append("snapshot")
            return await native_snapshot(*args, **kwargs)

        async def counting_recall(*args: Any, **kwargs: Any) -> Any:
            recall_calls.append("recall")
            return await native_recall(*args, **kwargs)

        try:
            _, handoff_id = await _derived_chain(memory)
            store.compile_context_snapshot = counting_snapshot  # type: ignore[method-assign]
            native = await memory.compile_context("Atlas port", token_budget=4000)
            assert (snapshot_calls, recall_calls) == (["snapshot"], [])

            store.recall = counting_recall  # type: ignore[method-assign]
            overridden = await memory.compile_context("Atlas port", token_budget=4000)
            assert (snapshot_calls, recall_calls) == (["snapshot"], ["recall"] * 5)
        finally:
            await memory.close()
        for pack in (native, overridden):
            assert pack.source_revisions_checked is True
            by_id = {item.receipt.memory_id: item for item in _items(pack)}
            assert by_id[handoff_id].source_revised_since_derivation is True

    asyncio.run(scenario())


def test_cross_instance_and_spoofed_proxy_skip_snapshot_path(tmp_path: Path) -> None:
    """``__self__`` check rejects foreign bound methods and class-spoofing proxies."""
    from mnemocore.agent_memory.client import _uses_native_snapshot_reads

    class _SpoofingProxy:
        def __init__(self, inner: SQLiteMemoryStore) -> None:
            self._inner = inner

        @property
        def __class__(self) -> Any:  # type: ignore[override]
            return SQLiteMemoryStore

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    async def scenario() -> None:
        store_a = await SQLiteMemoryStore.open(tmp_path / "a.db")
        store_b = await SQLiteMemoryStore.open(tmp_path / "b.db")
        try:
            assert _uses_native_snapshot_reads(store_a) is True
            proxy = _SpoofingProxy(store_a)
            assert _uses_native_snapshot_reads(proxy) is False  # type: ignore[arg-type]
            store_a.recall = store_b.recall  # type: ignore[method-assign]
            assert _uses_native_snapshot_reads(store_a) is False
        finally:
            await store_a.close()
            await store_b.close()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Shared surface (CLI ``compile-context`` and MCP ``memory_compile_cache_context``)
# ---------------------------------------------------------------------------


def test_surface_compile_context_reports_checked_state(tmp_path: Path) -> None:
    async def scenario() -> None:
        memory = await AgentMemory.open(tmp_path / "m.db", scope=SCOPE)
        try:
            _, handoff_id = await _derived_chain(memory)
            cfg = CacheStableContextConfig()
            modern = await _surface.compile_context(memory, SCOPE, config=cfg)
            legacy = await _surface.compile_context(
                _HideSourceRevisions(memory),
                SCOPE,
                config=cfg,  # type: ignore[arg-type]
            )
        finally:
            await memory.close()
        assert modern.source_revisions_checked is True
        assert handoff_id in modern.source_revised_ids
        assert legacy.source_revisions_checked is False
        assert legacy.source_revised_ids == ()

    asyncio.run(scenario())


def test_surface_compile_context_over_legacy_store_reports_not_checked(
    tmp_path: Path,
) -> None:
    """A real client over a store without ``source_revisions`` must not crash
    (non-empty scope) or claim checked (empty scope)."""

    async def scenario() -> None:
        cfg = CacheStableContextConfig()
        store = await SQLiteMemoryStore.open(tmp_path / "m.db")
        memory = AgentMemory(store, SCOPE)
        try:
            legacy = AgentMemory(_HideSourceRevisions(store), SCOPE)  # type: ignore[arg-type]
            empty = await _surface.compile_context(legacy, SCOPE, config=cfg)
            _, handoff_id = await _derived_chain(memory)
            filled = await _surface.compile_context(legacy, SCOPE, config=cfg)
        finally:
            await memory.close()
        assert empty.source_revisions_checked is False
        assert filled.source_revisions_checked is False
        assert handoff_id in filled.observation_ids
        assert filled.source_revised_ids == ()

    asyncio.run(scenario())


def test_cache_stable_result_rejects_non_bool_and_non_callable_sentinel(
    tmp_path: Path,
) -> None:
    import dataclasses

    baseline = compile_cache_stable_context([])
    with pytest.raises(ValidationError):
        dataclasses.replace(baseline, source_revisions_checked=1)  # type: ignore[arg-type]

    class _NonCallableSourceRevisions:
        source_revisions = False

        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    async def scenario() -> None:
        cfg = CacheStableContextConfig()
        store = await SQLiteMemoryStore.open(tmp_path / "m.db")
        memory = AgentMemory(store, SCOPE)
        try:
            sentinel = AgentMemory(_NonCallableSourceRevisions(store), SCOPE)  # type: ignore[arg-type]
            pack = await sentinel.compile_context("Atlas", token_budget=4000)
            empty_surface = await _surface.compile_context(sentinel, SCOPE, config=cfg)
        finally:
            await memory.close()
        assert pack.source_revisions_checked is False
        assert empty_surface.source_revisions_checked is False

    asyncio.run(scenario())

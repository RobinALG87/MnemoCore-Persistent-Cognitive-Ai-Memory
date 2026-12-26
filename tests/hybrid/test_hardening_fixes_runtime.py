"""Regression tests for runtime concurrency, future corrections, and packing."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mnemocore._surface import compile_context
from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryScope,
    SyncAgentMemory,
)
from mnemocore.agent_memory.cache_context import (
    CacheStableContextConfig,
    compile_cache_stable_context,
)
from mnemocore.agent_memory.context import holds_now
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.hybrid import HybridMemoryRuntime, SyncHybridMemoryRuntime
from mnemocore.hybrid.context_packer import PackableItem, pack_context
from mnemocore.hybrid.contracts import HybridRecallResult

SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a")
NOW = datetime.now(timezone.utc)


def _in_days(days: float) -> datetime:
    return NOW + timedelta(days=days)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


# -- H1: replaced_after must not truncate soonest future corrections ----------


def test_h1_replaced_after_does_not_truncate_soonest_future_correction(
    db: Path,
) -> None:
    async def run() -> None:
        async with (
            await AgentMemory.open(db, scope=SCOPE) as memory,
            await HybridMemoryRuntime.open(db, scope=SCOPE) as runtime,
        ):
            soon_old = await memory.remember(
                "Billing gateway endpoint is alpha-v1.",
                kind=MemoryKind.FACT,
                valid_from=_in_days(-30).isoformat(),
            )
            soon_new = await memory.supersede(
                soon_old.id,
                "Billing gateway endpoint is alpha-v2.",
                effective_at=_in_days(2).isoformat(),
            )
            # Create >1,000 later (+30d) corrections that previously pushed out +2d.
            later_olds = [
                await memory.remember(
                    f"Setting key-{n} is old-{n}.",
                    kind=MemoryKind.FACT,
                    valid_from=_in_days(-30).isoformat(),
                )
                for n in range(1005)
            ]
            for n, rec in enumerate(later_olds):
                await memory.supersede(
                    rec.id,
                    f"Setting key-{n} is new-{n}.",
                    effective_at=_in_days(30).isoformat(),
                )

            now = datetime.now(timezone.utc)
            assert isinstance(memory._store, SQLiteMemoryStore)
            all_rows = await memory._store.replaced_after(SCOPE, now)
            all_ids = {rec.id for rec, _ in all_rows}
            assert len(all_rows) == 1006
            assert soon_old.id in all_ids

            # Explicit integer limit must keep soonest expiring corrections first.
            top_5 = await memory._store.replaced_after(SCOPE, now, limit=5)
            assert [rec.id for rec, _ in top_5][0] == soon_old.id

            ctx = await compile_context(
                memory,
                SCOPE,
                config=CacheStableContextConfig(observation_token_budget=100_000),
                query="billing gateway endpoint",
                runtime=runtime,
            )
            assert soon_old.id in ctx.observation_ids
            assert soon_new.id not in (*ctx.observation_ids, *ctx.tail_ids)

            planned = await runtime.recall_with_plan(
                SCOPE, "billing gateway endpoint", limit=5
            )
            hit_ids = [h.memory.id for h in planned.results]
            assert soon_old.id in hit_ids
            assert soon_new.id not in hit_ids

    asyncio.run(run())


# -- H2: _recall_planned fallthrough must never return a FORGOTTEN record -----


def test_h2_recall_planned_never_returns_forgotten_record_after_max_retries(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        async with (
            await AgentMemory.open(db, scope=SCOPE) as writer,
            await HybridMemoryRuntime.open(db, scope=SCOPE) as runtime,
        ):
            target = await writer.remember(
                "Aurora vault master key is cobalt-77.",
                kind=MemoryKind.FACT,
            )
            await writer.remember(
                "Harbor coffee schedule is daily.", kind=MemoryKind.FACT
            )
            await runtime.recall(SCOPE, "aurora vault master key", limit=3)
            # Advance store past runtime's cached watermark so replaced_after is called.
            await writer.remember("Trigger cache refresh anchor.")

            real_replaced_after = SQLiteMemoryStore.replaced_after
            calls = 0

            async def churning_read(
                self: SQLiteMemoryStore, *args: object, **options: object
            ) -> object:
                nonlocal calls
                rows = await real_replaced_after(self, *args, **options)  # type: ignore[arg-type]
                calls += 1
                if calls <= 5:
                    if calls == 5:
                        # Forget target right as the 5th optimistic attempt finishes
                        # and move runtime's cache/FTS to the newer watermark.
                        await writer.forget(target.id)
                    else:
                        await writer.remember(f"Noise entry {calls}.")
                    await runtime._refresh_cache_if_needed()
                return rows

            monkeypatch.setattr(SQLiteMemoryStore, "replaced_after", churning_read)
            response = await runtime.recall_with_plan(
                SCOPE, "aurora vault master key", limit=5
            )
            assert calls >= 5
            assert target.id not in [h.memory.id for h in response.results]

    asyncio.run(run())


def test_h2_recall_planned_churn_fallback_never_leaks_forgotten_superseded(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        async with (
            await AgentMemory.open(db, scope=SCOPE) as writer,
            await HybridMemoryRuntime.open(db, scope=SCOPE) as runtime,
        ):
            old = await writer.remember(
                "Quartz relay password is amber-99.",
                kind=MemoryKind.FACT,
                valid_from=_in_days(-30).isoformat(),
            )
            await writer.supersede(
                old.id,
                "Quartz relay password is jade-100.",
                effective_at=_in_days(5).isoformat(),
            )
            await runtime.recall(SCOPE, "quartz relay password", limit=3)
            await writer.remember("Churn anchor.")

            real_replaced_after = SQLiteMemoryStore.replaced_after
            calls = 0

            async def churning_read(
                self: SQLiteMemoryStore, *args: object, **options: object
            ) -> object:
                nonlocal calls
                rows = await real_replaced_after(self, *args, **options)  # type: ignore[arg-type]
                calls += 1
                if calls <= 5:
                    if calls == 5:
                        await writer.forget(old.id)
                    else:
                        await writer.remember(f"Churn noise {calls}.")
                    await runtime._refresh_cache_if_needed()
                return rows

            monkeypatch.setattr(SQLiteMemoryStore, "replaced_after", churning_read)
            response = await runtime.recall_with_plan(
                SCOPE, "quartz relay password", limit=5
            )
            assert calls >= 5
            assert old.id not in [h.memory.id for h in response.results]

    asyncio.run(run())


# -- H3: concurrent refresh must never roll back watermark or records ---------


def test_h3_concurrent_refresh_never_rolls_back_watermark_or_records(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        async with (
            await AgentMemory.open(db, scope=SCOPE) as writer,
            await HybridMemoryRuntime.open(db, scope=SCOPE) as runtime,
        ):
            await writer.remember("Initial anchor record alpha.")
            await runtime.active_records_snapshot()
            w1 = runtime._cached_watermark

            r2 = await writer.remember("Second record beta.")
            assert isinstance(writer._store, SQLiteMemoryStore)
            real_changes = SQLiteMemoryStore.active_changes
            entered_first = asyncio.Event()
            release_first = asyncio.Event()
            call_count = 0

            async def delayed_first_changes(
                self: SQLiteMemoryStore, *args: object, **options: object
            ) -> object:
                nonlocal call_count
                call_count += 1
                rows = await real_changes(self, *args, **options)  # type: ignore[arg-type]
                if call_count == 1:
                    entered_first.set()
                    await release_first.wait()
                return rows

            monkeypatch.setattr(
                SQLiteMemoryStore, "active_changes", delayed_first_changes
            )

            task1 = asyncio.create_task(runtime._refresh_cache_if_needed())
            await entered_first.wait()

            # While task1 is paused after reading W2 rows, write r3 (W3) and launch task2.
            r3 = await writer.remember("Third record gamma.")
            w3 = await writer._store.scope_watermark(SCOPE)
            assert w3 != w1

            task2 = asyncio.create_task(runtime._refresh_cache_if_needed())
            # Give task2 a chance to run if no lock serializes it.
            await asyncio.sleep(0.05)
            release_first.set()
            await asyncio.gather(task1, task2)

            assert runtime._cached_watermark == w3
            ids = {r.id for r in runtime._cached_active_records}
            assert r2.id in ids
            assert r3.id in ids
            fts_ids = {m.memory_id for m in runtime.fts_index.search(SCOPE, "gamma")}
            assert r3.id in fts_ids

    asyncio.run(run())


# -- M1: find_later excludes future-dated supersede() replacements ------------


def test_m1_find_later_excludes_future_supersede_replacements(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        old = memory.remember(
            "Office rent is 100 kSEK payable monthly.",
            kind=MemoryKind.FACT,
            valid_from=_in_days(-60).isoformat(),
        )
        rep1 = memory.supersede(
            old.id,
            "Office rent is 120 kSEK payable monthly.",
            effective_at=_in_days(30).isoformat(),
        )
        rep2 = memory.supersede(
            rep1.id,
            "Office rent is 140 kSEK payable monthly.",
            effective_at=_in_days(60).isoformat(),
        )
        standalone = memory.remember(
            "Office rent conference budget is 100 kSEK in Oslo.",
            kind=MemoryKind.FACT,
            valid_from=_in_days(40).isoformat(),
        )

    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        response = runtime.recall_with_plan(
            SCOPE, "office rent payable monthly", limit=1
        )
        assert [h.memory.id for h in response.results] == [old.id]
        hints = runtime.find_later(
            SCOPE, "office rent payable monthly", response, limit=5
        )
        hint_ids = [h.memory.id for h in hints]
        assert rep1.id not in hint_ids
        assert rep2.id not in hint_ids
        assert standalone.id in hint_ids


# -- M2: holds_now() rejects future-dated superseded chain replacements -------


def test_m2_holds_now_rejects_future_superseded_chain_and_keeps_standalone(
    db: Path,
) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        a = memory.remember(
            "API port is 8001.",
            kind=MemoryKind.FACT,
            valid_from=_in_days(-10).isoformat(),
        )
        b = memory.supersede(
            a.id,
            "API port is 8002.",
            effective_at=_in_days(7).isoformat(),
        )
        c = memory.supersede(
            b.id,
            "API port is 8003.",
            effective_at=_in_days(14).isoformat(),
        )
        standalone = memory.remember(
            "The developer conference is in Oslo.",
            kind=MemoryKind.FACT,
            valid_from=_in_days(40).isoformat(),
        )
        a_rec = memory.get(a.id)
        b_rec = memory.get(b.id)
        c_rec = memory.get(c.id)
        standalone_rec = memory.get(standalone.id)

    assert holds_now(a_rec) is True
    assert holds_now(b_rec) is False
    assert holds_now(c_rec) is False
    assert holds_now(standalone_rec) is True

    ctx = compile_cache_stable_context([a_rec, b_rec, c_rec, standalone_rec])
    assert a.id in ctx.observation_ids
    assert standalone.id in ctx.observation_ids
    assert b.id not in ctx.observation_ids
    assert c.id not in ctx.observation_ids

    hits = [
        HybridRecallResult(
            memory=r, lexical_score=0.9, hdv_score=0.8, score=0.9 - i * 0.01
        )
        for i, r in enumerate((a_rec, b_rec, c_rec, standalone_rec))
    ]
    packed = pack_context(hits, token_budget=500)
    packed_ids = {item.item_id for item in packed.items}
    assert a.id in packed_ids
    assert standalone.id in packed_ids
    assert b.id not in packed_ids
    assert c.id not in packed_ids


# -- M9a: _is_redundant_pair preserves operators, currency, markers, negations


@pytest.mark.parametrize(
    ("one", "other"),
    [
        (
            "The retry threshold for the billing worker service is == 5",
            "The retry threshold for the billing worker service is != 5",
        ),
        (
            "The retry threshold for the billing worker service is <= 5",
            "The retry threshold for the billing worker service is >= 5",
        ),
        (
            "The retry threshold for the billing worker service is < 5",
            "The retry threshold for the billing worker service is > 5",
        ),
        (
            "The monthly staging hosting invoice total is $100",
            "The monthly staging hosting invoice total is €100",
        ),
        (
            "The monthly staging hosting invoice total is £100",
            "The monthly staging hosting invoice total is ¥100",
        ),
        (
            "The weekly database backup verification status is ✅",
            "The weekly database backup verification status is ❌",
        ),
        (
            "The winter sensor calibration temperature offset is \u22125 degrees",
            "The winter sensor calibration temperature offset is 5 degrees",
        ),
        (
            "The staging cache warming flag for worker nodes is enabled true",
            "The staging cache warming flag for worker nodes is enabled false",
        ),
        (
            "The staging cache warming flag for worker nodes is enabled",
            "The staging cache warming flag for worker nodes is enabled false",
        ),
        (
            "Der automatische Export der Abrechnungsdaten startet jeden Freitag abend",
            "Der automatische Export der Abrechnungsdaten startet nicht jeden Freitag abend",
        ),
        (
            "Der Build startet lokalen Speicher ohne Netzwerkzugriff im Cluster",
            "Der Build startet lokalen Speicher Netzwerkzugriff im Cluster",
        ),
        (
            "Das System hat gültigen Zugangsschlüssel für Produktion gespeichert hier",
            "Das System hat kein gültigen Zugangsschlüssel für Produktion gespeichert hier",
        ),
        (
            "Das System zeigt keine Warnung beim Start des Dienstes",
            "Das System zeigt Warnung beim Start des Dienstes",
        ),
        (
            "Das Skript löscht nie alte Backups vor dem Monatsende",
            "Das Skript löscht alte Backups vor dem Monatsende",
        ),
        (
            "Das Skript löscht niemals alte Backups vor dem Monatsende",
            "Das Skript löscht alte Backups vor dem Monatsende",
        ),
        (
            "Le déploiement du service facturation fonctionne pendant la maintenance",
            "Le déploiement du service facturation fonctionne pas pendant la maintenance",
        ),
        (
            "Le script supprime jamais les sauvegardes avant la fin du mois",
            "Le script supprime les sauvegardes avant la fin du mois",
        ),
        (
            "Le serveur accepte aucun certificat expiré pour le trafic interne",
            "Le serveur accepte certificat expiré pour le trafic interne",
        ),
        (
            "Le serveur garde aucune donnée temporaire après la requête finale",
            "Le serveur garde donnée temporaire après la requête finale",
        ),
        (
            "Le job tourne sans validation stricte sur le cluster principal",
            "Le job tourne validation stricte sur le cluster principal",
        ),
        (
            "La validation automatique de la configuration est active non",
            "La validation automatique de la configuration est active",
        ),
    ],
)
def test_m9a_context_packer_preserves_disagreeing_pairs(one: str, other: str) -> None:
    items = [
        PackableItem(item_id="a", content=one, score=0.95),
        PackableItem(item_id="b", content=other, score=0.94),
    ]
    packed = pack_context(items, token_budget=500, redundancy_threshold=0.85)
    assert {item.content for item in packed.items} == {one, other}


def test_m9a_unicode_minus_equals_ascii_minus_is_redundant() -> None:
    one = "The winter sensor calibration temperature offset is \u22125 degrees"
    other = "The winter sensor calibration temperature offset is -5 degrees"
    items = [
        PackableItem(item_id="a", content=one, score=0.95),
        PackableItem(item_id="b", content=other, score=0.94),
    ]
    packed = pack_context(items, token_budget=500, redundancy_threshold=0.85)
    assert len(packed.items) == 1
    assert packed.skipped_redundant == 1

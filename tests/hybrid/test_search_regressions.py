"""Searches that gave a wrong, unstable or missing answer.

Each test states what a user asked and what the search has to do about it.
"""

from __future__ import annotations

import asyncio
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mnemocore._surface import compile_context
from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    MemoryWrite,
    SyncAgentMemory,
)
from mnemocore.agent_memory.cache_context import (
    CacheStableContextConfig,
    CacheStableContextResult,
    compile_cache_stable_context,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.hybrid import HybridMemoryRuntime, SyncHybridMemoryRuntime
from mnemocore.hybrid import runtime as runtime_module
from mnemocore.hybrid.context_packer import pack_context
from mnemocore.hybrid.fts_index import FTSMatch, ScopedFTSIndex
from mnemocore.hybrid.query_parser import parse_temporal_query

SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a")
NOW = datetime.now(timezone.utc)
REF = datetime(2026, 6, 15, 14, 30, tzinfo=timezone.utc)


def _in_days(days: float) -> datetime:
    return NOW + timedelta(days=days)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


# -- Periods in the question --------------------------------------------------


@pytest.mark.parametrize(
    ("swedish", "english"),
    [
        ("sedan i går", "since yesterday"),
        ("sen igår", "since yesterday"),
        ("före idag", "before today"),
        ("innan igår", "before yesterday"),
        ("efter igår", "after yesterday"),
        ("till idag", "until today"),
        ("fram till i dag", "until today"),
        ("fram till och med igår", "until yesterday"),
    ],
)
def test_a_swedish_word_before_a_period_chooses_its_side(
    swedish: str, english: str
) -> None:
    ours = parse_temporal_query(f"port {swedish}", reference_time=REF)
    theirs = parse_temporal_query(f"port {english}", reference_time=REF)

    assert (ours.window_start, ours.window_end) == (
        theirs.window_start,
        theirs.window_end,
    )
    assert ours.cleaned_query == "port"


@pytest.mark.parametrize(
    ("question", "start", "end"),
    [
        ("deploys yesterday and today", (2026, 6, 14), (2026, 6, 16)),
        ("deploys today and yesterday", (2026, 6, 14), (2026, 6, 16)),
        ("deploys i går och i dag", (2026, 6, 14), (2026, 6, 16)),
        ("deploys March 2026 and April 2026", (2026, 3, 1), (2026, 5, 1)),
        ("deploys March 2026, April 2026 and May 2026", (2026, 3, 1), (2026, 6, 1)),
        ("deploys 2 days ago, today and yesterday", (2026, 6, 13), (2026, 6, 16)),
        ("deploys från i går till idag", (2026, 6, 14), (2026, 6, 16)),
        ("deploys från förra veckan till i dag", (2026, 6, 8), (2026, 6, 16)),
        ("deploys from March 2026 to May 2026", (2026, 3, 1), (2026, 6, 1)),
        ("deploys between March 2026 and May 2026", (2026, 3, 1), (2026, 6, 1)),
    ],
)
def test_periods_that_follow_each_other_count_together(
    question: str, start: tuple[int, int, int], end: tuple[int, int, int]
) -> None:
    parsed = parse_temporal_query(question, reference_time=REF)

    assert parsed.window_start == datetime(*start, tzinfo=timezone.utc)
    assert parsed.window_end == datetime(*end, tzinfo=timezone.utc)
    assert parsed.valid_at is not None
    assert parsed.window_start <= parsed.valid_at < parsed.window_end
    assert "deploys" in parsed.cleaned_query and "2026" not in parsed.cleaned_query


@pytest.mark.parametrize("period", ["igår", "förra veckan", "före idag"])
def test_letters_with_separate_marks_name_the_same_period(period: str) -> None:
    question = unicodedata.normalize("NFD", f"port {period}")
    assert question != f"port {period}"

    apart = parse_temporal_query(question, reference_time=REF)
    whole = parse_temporal_query(f"port {period}", reference_time=REF)

    assert apart.window_start == whole.window_start
    assert apart.window_end == whole.window_end
    assert apart.cleaned_query == "port"
    assert apart.original_query == question


# -- A correction that takes effect later -------------------------------------


@pytest.fixture
def rent(db: Path) -> tuple[Path, str, str]:
    """The rent is 100 and has been decided to be 120 in thirty days."""
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        old = memory.remember(
            "Office rent is 100 kSEK.",
            kind=MemoryKind.FACT,
            valid_from=_in_days(-60).isoformat(),
        )
        new = memory.supersede(
            old.id, "Office rent is 120 kSEK.", effective_at=_in_days(30).isoformat()
        )
        memory.remember("The office has a new coffee machine.")
    return db, old.id, new.id


def test_the_old_value_answers_until_the_new_one_holds(
    rent: tuple[Path, str, str],
) -> None:
    db, old, new = rent
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:

        def ids(when: datetime | None = None, **options: object) -> list[str]:
            hits = runtime.recall(
                SCOPE,
                "office rent",
                reference_time=when,
                **options,  # type: ignore[arg-type]
            )
            return [hit.memory.id for hit in hits]

        assert ids()[0] == old and new not in ids()
        assert ids(_in_days(31))[0] == new and old not in ids(_in_days(31))
        # Asking about an earlier time again after a later one.
        assert ids()[0] == old and new not in ids()
        assert ids(kind=MemoryKind.FACT) == [old]
        assert old not in ids(hidden_memory_ids={old})
        fused = runtime.recall_multi_query(SCOPE, "office rent", queries=["rent kSEK"])
        assert fused.results[0].memory.id == old
        assert new not in [hit.memory.id for hit in fused.results]


def test_a_second_correction_ahead_of_time_does_not_answer_either(
    rent: tuple[Path, str, str],
) -> None:
    db, old, new = rent
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        third = memory.supersede(
            new, "Office rent is 140 kSEK.", effective_at=_in_days(60).isoformat()
        )
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        for when, expected in ((0, old), (45, new), (75, third.id)):
            hits = runtime.recall(SCOPE, "office rent", reference_time=_in_days(when))
            rents = [h.memory.id for h in hits if "kSEK" in h.memory.content]
            assert rents == [expected], when


@pytest.mark.parametrize("question", ["rent since yesterday", "rent sedan i går"])
def test_a_period_until_now_leaves_out_what_does_not_hold_yet(
    rent: tuple[Path, str, str], question: str
) -> None:
    db, old, _ = rent
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        assert [hit.memory.id for hit in runtime.recall(SCOPE, question)] == [old]


def test_built_contexts_show_the_value_that_holds(rent: tuple[Path, str, str]) -> None:
    db, _, _ = rent
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        hits = runtime.recall(SCOPE, "office rent")
    packed = pack_context(hits, token_budget=500)
    context = compile_cache_stable_context((), dynamic_hits=hits)

    assert "Office rent is 100 kSEK." in [item.content for item in packed.items]
    assert "Office rent is 100 kSEK." in context.dynamic_tail


@pytest.mark.parametrize("query", [None, "office rent"])
@pytest.mark.parametrize("borrowed", [False, True])
def test_the_log_of_a_context_shows_the_value_that_holds(
    rent: tuple[Path, str, str], query: str | None, borrowed: bool
) -> None:
    db, old, new = rent

    async def run() -> CacheStableContextResult:
        async with await HybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
            return await compile_context(
                runtime._memory,
                SCOPE,
                config=CacheStableContextConfig(),
                query=query,
                runtime=runtime if borrowed else None,
            )

    context = asyncio.run(run())
    assert old in context.observation_ids
    assert new not in (*context.observation_ids, *context.tail_ids)
    assert "coffee machine" in context.stable_prefix


@pytest.mark.parametrize("edge", [datetime.min, datetime.max])
def test_the_first_and_last_moment_there_is_can_be_asked_about(
    rent: tuple[Path, str, str], edge: datetime
) -> None:
    db, _, new = rent
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        hits = runtime.recall(
            SCOPE, "office rent", reference_time=edge.replace(tzinfo=timezone.utc)
        )
    assert (new in [hit.memory.id for hit in hits]) is (edge == datetime.max)


def test_a_correction_made_now_answers_at_once(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        old = memory.remember("Deploy window is 14:00.", kind=MemoryKind.FACT)
        new = memory.supersede(
            old.id,
            "Deploy window is 15:00.",
            effective_at=(old.observed_at + timedelta(microseconds=1)).isoformat(),
        )
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        hits = runtime.recall(SCOPE, "deploy window", reference_time=old.observed_at)
        assert [hit.memory.id for hit in hits] == [new.id]


def test_a_note_about_a_coming_event_is_still_found(db: Path) -> None:
    """Dates of its own do not hide a memory that replaces nothing."""
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        event = memory.remember(
            "The conference is in Oslo.", valid_from=_in_days(40).isoformat()
        )
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        hits = runtime.recall(SCOPE, "where is the conference")
        assert [hit.memory.id for hit in hits] == [event.id]


# -- Order and completeness ---------------------------------------------------


@pytest.mark.parametrize("use_fts5", [None, False])
def test_the_newest_of_many_equal_matches_is_kept(use_fts5: bool | None) -> None:
    def record(number: int) -> MemoryRecord:
        moment = NOW + timedelta(minutes=number)
        return MemoryRecord(
            id=f"{(number * 7919) % 10_007:05d}",
            scope=SCOPE,
            kind=MemoryKind.OBSERVATION,
            content="Nightly backup finished without errors",
            metadata={},
            status=MemoryStatus.ACTIVE,
            confidence=1.0,
            observed_at=moment,
            valid_from=None,
            valid_to=None,
            created_at=moment,
            updated_at=moment,
        )

    records = [record(number) for number in range(200)]
    with ScopedFTSIndex(SCOPE, use_fts5=use_fts5) as index:
        index.rebuild(records[:150])
        for late in records[150:]:
            index.upsert(late)
        found = [m.memory_id for m in index.search(SCOPE, "nightly backup", limit=5)]

    assert found == [r.id for r in reversed(records[-5:])]


def test_a_saved_index_without_arrival_times_is_built_again(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "index.db"
    with sqlite3.connect(path) as old:
        old.execute(
            "CREATE VIRTUAL TABLE fts_memories USING fts5("
            "memory_id UNINDEXED, content, keywords, tokenize='unicode61')"
        )
        old.execute(
            "CREATE TABLE fts_docs (memory_id TEXT PRIMARY KEY, "
            "content TEXT NOT NULL, fts_rowid INTEGER)"
        )
        rowid = old.execute(
            "INSERT INTO fts_memories (memory_id, content, keywords) "
            "VALUES ('m1', 'kiln temperature', '')"
        ).lastrowid
        old.execute(
            "INSERT INTO fts_docs VALUES ('m1', 'kiln temperature', ?)", (rowid,)
        )
    old.close()

    with ScopedFTSIndex(SCOPE, db_path=path) as index:
        assert [m.memory_id for m in index.search(SCOPE, "kiln")] == ["m1"]


def test_other_kinds_do_not_take_the_places_of_the_wanted_kind(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember_many(
            [
                MemoryWrite(
                    content=f"Checked staging port gateway {number}",
                    kind=MemoryKind.OBSERVATION,
                    confidence=1.0,
                )
                for number in range(60)
            ]
        )
        memory.remember(
            "The staging gateway answers on port 8443, set in the shared cluster file.",
            kind=MemoryKind.FACT,
        )
        memory.remember(
            "Port of Gothenburg. Staging area for containers is gate 4, next to the "
            "long pier. The harbour office opens at seven, closes at four, and sells "
            "tickets for the archipelago boats, maps, coffee and stamps to visitors "
            "who arrive by tram or bus.",
            kind=MemoryKind.FACT,
        )
    search = ScopedFTSIndex.search

    def search_all(
        self: ScopedFTSIndex, scope: MemoryScope, query: str, *, limit: int
    ) -> tuple[FTSMatch, ...]:
        return search(self, scope, query, limit=10_000)

    def scores(runtime: SyncHybridMemoryRuntime) -> list[tuple[str, float]]:
        hits = runtime.recall(SCOPE, "staging port gateway", kind=MemoryKind.FACT)
        return [(hit.memory.id, hit.score) for hit in hits]

    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        shipped = scores(runtime)
        monkeypatch.setattr(ScopedFTSIndex, "search", search_all)
        assert shipped == scores(runtime)


def test_letters_with_separate_marks_find_the_same_memory(db: Path) -> None:
    question = unicodedata.normalize("NFD", "Göteborg")
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        meeting = memory.remember("Mötet är på torsdag i Göteborg.")
        memory.remember("Lunch är klockan tolv i gränden.")
    for language in ("default", "nordic"):
        with SyncHybridMemoryRuntime.open(db, scope=SCOPE, language=language) as rt:
            hits = rt.recall(SCOPE, question)
            assert hits[0].memory.id == meeting.id
            assert hits[0].lexical_score > 0.5, language


def test_a_period_alone_is_no_word_to_search_for(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember("Projektet går bra", observed_at=_in_days(-30).isoformat())
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        for form in ("NFC", "NFD"):
            response = runtime.recall_with_plan(
                SCOPE, unicodedata.normalize(form, "i går"), drop_empty_time_window=True
            )
            assert response.results == (), form


def test_many_results_can_be_asked_for_with_other_wordings(db: Path) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember_many(
            [
                MemoryWrite(
                    content=f"kiln run {number}",
                    kind=MemoryKind.OBSERVATION,
                    confidence=1.0,
                )
                for number in range(130)
            ]
        )
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        alone = runtime.recall_with_plan(SCOPE, "kiln run", limit=120)
        fused = runtime.recall_multi_query(
            SCOPE, "kiln run", queries=["run of the kiln"], limit=120
        )
    assert len(alone.results) == len(fused.results) == 120


def test_wordings_about_one_period_build_one_index(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        for number in range(12):
            memory.remember(f"Kiln run {number} reached 1040 degrees.")
    built: list[int] = []
    rebuild = ScopedFTSIndex.rebuild

    def counting(self: ScopedFTSIndex, records: object, **options: bool) -> int:
        built.append(1)
        return rebuild(self, records, **options)  # type: ignore[arg-type]

    question, others = "kiln degrees today", ["kiln run", "how hot", "1040"]
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        runtime.recall(SCOPE, "kiln")
        monkeypatch.setattr(ScopedFTSIndex, "rebuild", counting)
        fused = runtime.recall_multi_query(
            SCOPE, question, queries=others, inherit_primary_period=True
        )
        assert len(built) == 1
        monkeypatch.setattr(
            runtime_module._PeriodIndex, "over", lambda self, records: None
        )
        apart = runtime.recall_multi_query(
            SCOPE, question, queries=others, inherit_primary_period=True
        )
    assert [(h.memory.id, h.score) for h in fused.results] == [
        (h.memory.id, h.score) for h in apart.results
    ]


def test_two_names_for_one_day_still_get_later_entries(db: Path) -> None:
    today = NOW.date().isoformat()
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember(
            "The firing temperature of the kiln is 1010 C.",
            observed_at=_in_days(-9).isoformat(),
        )
        later = memory.remember(
            "Kiln 1010 -> 1040.", observed_at=_in_days(-5).isoformat()
        )
    question = "firing temperature of the kiln today"
    others = [f"firing temperature on {today}"]
    with SyncHybridMemoryRuntime.open(db, scope=SCOPE) as runtime:
        response = runtime.recall_multi_query(
            SCOPE,
            question,
            queries=others,
            limit=1,
            reference_time=NOW,
            drop_empty_time_window=True,
        )
        assert response.time_window_dropped
        hints = runtime.find_later(SCOPE, question, response, queries=others)
    assert [hint.memory.id for hint in hints] == [later.id]


def test_a_search_next_to_a_correction_finds_one_of_the_two_values(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> list[str]:
        async with (
            await AgentMemory.open(db, scope=SCOPE) as other,
            await HybridMemoryRuntime.open(db, scope=SCOPE) as runtime,
        ):
            old = await other.remember(
                "Production database port is 5432.", kind=MemoryKind.FACT
            )
            await other.remember_many(
                [
                    MemoryWrite(
                        f"The canteen has soup {n}", MemoryKind.OBSERVATION, 1.0
                    )
                    for n in range(1700)
                ]
            )
            real = SQLiteMemoryStore.replaced_after
            corrected = False

            async def slow_read(
                self: SQLiteMemoryStore, *args: object, **options: object
            ) -> object:
                nonlocal corrected
                rows = await real(self, *args, **options)  # type: ignore[arg-type]
                if not corrected:
                    corrected = True
                    await other.supersede(
                        old.id,
                        "Production database port is 6432.",
                        effective_at=datetime.now(timezone.utc).isoformat(),
                    )
                    await runtime.recall(SCOPE, "canteen", limit=1)
                return rows

            monkeypatch.setattr(SQLiteMemoryStore, "replaced_after", slow_read)
            hits = await runtime.recall(SCOPE, "production database port", limit=3)
            assert corrected
            return [hit.memory.content for hit in hits]

    assert asyncio.run(run()) == ["Production database port is 6432."]


def test_a_search_next_to_a_correction_does_not_lose_the_old_value(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow read of replaced records must not be kept for a newer state."""
    question = "production database port before 2100-01-01"

    async def run() -> tuple[list[str], str]:
        async with (
            await AgentMemory.open(db, scope=SCOPE) as other,
            await HybridMemoryRuntime.open(db, scope=SCOPE) as runtime,
        ):
            old = await other.remember(
                "Production database port is 5432.",
                kind=MemoryKind.FACT,
                valid_from=_in_days(-60).isoformat(),
            )
            await runtime.recall(SCOPE, "database")
            real = SQLiteMemoryStore.list
            corrected = False

            async def slow_list(
                self: SQLiteMemoryStore, *args: object, **options: object
            ) -> list[MemoryRecord]:
                nonlocal corrected
                page = await real(self, *args, **options)  # type: ignore[arg-type]
                if options.get("status") is MemoryStatus.SUPERSEDED and not corrected:
                    corrected = True
                    await other.supersede(
                        old.id,
                        "Production database port is 6432.",
                        effective_at=_in_days(-10).isoformat(),
                    )
                    await runtime.recall(SCOPE, "database port")
                return page

            monkeypatch.setattr(SQLiteMemoryStore, "list", slow_list)
            await runtime.recall(SCOPE, question)
            assert corrected
            hits = await runtime.recall(SCOPE, question)
            return [hit.memory.id for hit in hits], old.id

    found, old_id = asyncio.run(run())
    assert old_id in found

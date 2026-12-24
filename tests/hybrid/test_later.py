"""A later entry that may hold a changed value is pointed out, and nothing else is."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryWrite,
    SyncAgentMemory,
)
from mnemocore.hybrid import (
    AbstentionConfig,
    LaterRelated,
    ScopedFTSIndex,
    SyncHybridMemoryRuntime,
    fts_index,
)
from mnemocore.hybrid.later import find_later_related

SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a")
START = datetime(2026, 5, 4, 8, 0, tzinfo=timezone.utc)
QUESTION = "What is the firing temperature of the kiln?"
#: Long enough talk about the first value to outrank any short change.
OLD = (
    "The firing temperature of the kiln is 1010 C.",
    "Checked the kiln: a firing temperature of 1010 C is right for the kiln.",
)


class Log:
    """A scope whose entries are a minute apart, and a search that shows two."""

    def __init__(self, memory: SyncAgentMemory, language: str = "default") -> None:
        self.memory = memory
        self.language = language

    def write(
        self, *texts: str, start: int = 0, kind: MemoryKind = MemoryKind.OBSERVATION
    ) -> list[MemoryRecord]:
        return list(
            self.memory.remember_many(
                [
                    MemoryWrite(
                        content=text,
                        kind=kind,
                        confidence=1.0,
                        observed_at=(START + timedelta(minutes=start + i)).isoformat(),
                    )
                    for i, text in enumerate(texts)
                ]
            )
        )

    def later(
        self,
        question: str = QUESTION,
        *,
        shown: int = 2,
        abstention: AbstentionConfig | None = None,
        queries: Sequence[str] | None = None,
        **options: Any,
    ) -> tuple[LaterRelated, ...]:
        with_runtime = SyncHybridMemoryRuntime(
            self.memory, scope=SCOPE, language=self.language
        )
        response = with_runtime.recall_multi_query(
            SCOPE, question, queries=queries, limit=shown, abstention=abstention
        )
        return with_runtime.find_later(
            SCOPE, question, response, queries=queries, **options
        )


@pytest.fixture
def log(tmp_path: Path) -> Iterator[Log]:
    with SyncAgentMemory.open(tmp_path / "memory.db", scope=SCOPE) as memory:
        yield Log(memory)


def _ids(found: Sequence[LaterRelated]) -> list[str]:
    return [item.memory.id for item in found]


@pytest.mark.parametrize("fts5", [True, False])
def test_a_short_change_that_ranking_leaves_out_is_found(
    log: Log, monkeypatch: pytest.MonkeyPatch, fts5: bool
) -> None:
    if not fts5:
        monkeypatch.setattr(fts_index, "_FTS5_AVAILABLE", False)
    old = log.write(*OLD)
    change, _ = log.write("Done. Kiln **1010 → 1040**.", "Lunch is ready.", start=10)

    (found,) = log.later()

    assert found.memory.id == change.id
    assert found.later_than == old[-1].id
    assert found.words == ("kiln", "1010")


def test_a_number_is_linked_without_the_unit_written_onto_it(log: Log) -> None:
    log.write(
        "The idle limit of the cache is 300s.",
        "Checked the cache: an idle limit of 300s is right for the cache.",
    )
    change = log.write("Cache 300 → 450s", "Cache v300x is out.", start=10)

    (found,) = log.later("What is the idle limit of the cache?")

    assert found.memory.id == change[0].id
    assert found.words == ("cache", "300")


def test_a_change_back_to_the_first_value_is_found(log: Log) -> None:
    log.write(*OLD, "The firing temperature of the kiln is now 1040 C, see the kiln.")
    log.write("The kiln firing temperature of 1040 C suits the kiln.", start=5)
    back = log.write("kiln: 1040 -> 1010", start=10)

    assert _ids(log.later(shown=4)) == [back[0].id]


@pytest.mark.parametrize(
    "text",
    [
        "The kiln finished its run without errors.",
        "Order number 1010 has arrived.",
        "Kiln cleaned. " + "Nothing else happened that day at all. " * 5 + "Paid 1010.",
    ],
    ids=["only the subject", "only the value", "far apart"],
)
def test_a_weak_link_is_not_reported(log: Log, text: str) -> None:
    log.write(*OLD)
    log.write(text, start=10)

    assert log.later() == ()


def test_only_entries_after_the_newest_shown_one_count(log: Log) -> None:
    log.write("Kiln 990 -> 1010.", start=0)
    log.write(*OLD, start=5)

    assert log.later() == ()


def test_what_was_observed_later_counts_and_then_what_was_written_later(
    log: Log,
) -> None:
    old = log.write(*OLD, start=0)
    (change,) = log.write("Kiln 1010 -> 1040.", start=1)
    (before,) = log.write("Kiln 990 -> 1010, noted afterwards.", start=-5)
    # Two writes can get the same time from a coarse clock.
    written = old[-1].created_at + timedelta(seconds=1)
    change = replace(change, created_at=written)
    before = replace(before, created_at=written)

    assert _find(old, [*old, change, before]) == [change.id]


def test_the_newest_come_first_and_the_number_is_bounded(log: Log) -> None:
    log.write(*OLD)
    changes = log.write(*(f"Kiln 1010 -> {n}." for n in (1020, 1030, 1040)), start=9)

    assert _ids(log.later()) == [changes[2].id, changes[1].id]
    assert _ids(log.later(limit=1)) == [changes[2].id]
    assert log.later(limit=0) == ()


def test_a_word_that_is_everywhere_links_nothing(log: Log) -> None:
    log.write(*(f"Batch {n} of glaze was mixed." for n in range(15)), start=-60)
    log.write(
        "The firing temperature of the kiln suits this glaze.",
        "Again: firing temperature of the kiln, glaze is fine.",
    )
    log.write("The kiln smells of glaze.", start=10)

    assert log.later() == ()


def _find(shown: Sequence[MemoryRecord], pool: Sequence[MemoryRecord]) -> list[str]:
    index = ScopedFTSIndex(SCOPE)
    try:
        index.rebuild(pool)
        found = find_later_related(
            index, [QUESTION], shown, pool, limit=2, eligible=lambda record: True
        )
    finally:
        index.close()
    return _ids(found)


def test_a_newer_result_beside_the_point_does_not_hide_the_change(log: Log) -> None:
    old = log.write(*OLD)
    change = log.write("Kiln 1010 -> 1040.", start=10)
    aside = log.write("The kiln was swept.", start=20)
    pool = [*old, *change, *aside]

    assert _find([*old, *aside], pool) == [change[0].id]


def test_an_entry_that_is_already_shown_is_not_repeated(log: Log) -> None:
    old = log.write(*OLD)
    change = log.write("Kiln 1010 -> 1040.", start=10)

    assert _find([*old, *change], [*old, *change]) == []


def test_entries_with_the_same_two_times_are_not_later(log: Log) -> None:
    old = log.write(*OLD)
    (change,) = log.write("Kiln 1010 -> 1040.", start=10)
    twin = replace(
        change, observed_at=old[-1].observed_at, created_at=old[-1].created_at
    )

    assert _find(old, [*old, change]) == [change.id]
    assert _find(old, [*old, twin]) == []


def test_only_the_place_that_answers_the_question_gives_links(log: Log) -> None:
    aside = "Then came a long day of glazing with many small jobs. " * 3
    log.write(f"{OLD[0]} {aside}The kiln door code is 7777.", OLD[1], start=-1)
    log.write(OLD[0] + f" {aside}The kiln door code is 7777.", start=5)
    log.write("Kiln door 7777 was repaired.", start=10)

    assert log.later(shown=3) == ()


def test_reformulations_count_as_the_question(log: Log) -> None:
    log.write(
        "The oven is at 1010 C and the oven stays there.",
        "Our oven likes 1010 C, says the oven.",
    )
    change = log.write("Oven 1010 -> 1040.", start=10)

    assert _ids(log.later(queries=["oven"], shown=2)) == [change[0].id]


def test_hidden_and_other_kinds_stay_out(log: Log) -> None:
    log.write(*OLD, kind=MemoryKind.FACT)
    change = log.write("Kiln 1010 -> 1040.", start=10)

    assert _ids(log.later()) == [change[0].id]
    assert log.later(hidden_memory_ids={change[0].id}) == ()
    assert log.later(kind=MemoryKind.FACT) == ()


def test_memories_that_a_search_would_not_return_are_not_pointed_out(
    log: Log,
) -> None:
    log.write(*OLD)
    gone = log.write(
        *(f"Kiln 1010 -> {n}." for n in (1020, 1030, 1040)),
        start=10,
        kind=MemoryKind.FACT,
    )
    assert len(log.later(limit=5)) == 3
    log.memory.quarantine(gone[0].id, reason="suspicious")
    log.memory.forget(gone[1].id)
    log.memory.supersede(
        gone[2].id, "Nothing to see.", effective_at="2026-05-04T09:00:00+00:00"
    )

    assert log.later() == ()


def test_an_expired_memory_is_not_pointed_out(log: Log) -> None:
    log.write(*OLD)
    log.memory.remember_many(
        [
            MemoryWrite(
                content="Kiln 1010 -> 1040, only for today.",
                kind=MemoryKind.OBSERVATION,
                confidence=1.0,
                observed_at=(START + timedelta(minutes=10)).isoformat(),
                valid_to=(START + timedelta(hours=4)).isoformat(),
            )
        ]
    )

    assert log.later() == ()


def test_another_scope_is_never_read(tmp_path: Path) -> None:
    other = MemoryScope(tenant_id="t", user_id="someone-else", agent_id="a")
    with SyncAgentMemory.open(tmp_path / "memory.db", scope=other) as memory:
        Log(memory).write("Kiln 1010 -> 1040.", start=10)
    with SyncAgentMemory.open(tmp_path / "memory.db", scope=SCOPE) as memory:
        log = Log(memory)
        log.write(*OLD)
        assert log.later() == ()


def test_a_question_about_the_past_gets_no_later_entries(log: Log) -> None:
    log.write(*OLD)
    log.write("Kiln 1010 -> 1040.", start=10)

    asked = "What was the firing temperature of the kiln on 2026-05-04?"
    assert log.later(asked) == ()


def test_a_date_in_another_wording_also_asks_about_the_past(log: Log) -> None:
    log.write(*OLD, kind=MemoryKind.FACT)
    change = log.write("Kiln 1010 -> 1040.", start=60 * 48, kind=MemoryKind.FACT)
    asked = "firing temperature of the kiln"

    assert _ids(log.later("oven heat", queries=[asked])) == [change[0].id]
    assert log.later("oven heat", queries=[f"{asked} as of 2026-05-05"]) == ()


def test_an_abstained_or_empty_search_has_nothing_later(log: Log) -> None:
    assert log.later() == ()
    log.write(*OLD)
    log.write("Kiln 1010 -> 1040.", start=10)

    strict = AbstentionConfig(enabled=True, min_top_score=1.0)
    assert log.later(abstention=strict) == ()


def test_swedish_word_forms_are_linked(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "memory.db", scope=SCOPE) as memory:
        log = Log(memory, language="nordic")
        log.write(
            "Temperaturen i värmepumpen är 1010 grader.",
            "Värmepumpens temperatur 1010 är rätt temperatur för värmepumpen.",
        )
        change = log.write("Värmepump: 1010 → 1040", start=10)

        found = log.later("Vilken temperatur har värmepumpen?")

    assert _ids(found) == [change[0].id]


def test_letters_with_marks_are_linked_in_the_default_profile(log: Log) -> None:
    log.write("Värmepump kurva 1010 idag.", "Kurva 1010 för värmepump, bra kurva.")
    change = log.write("värmepump 1010 → 1040", start=10)

    assert _ids(log.later("kurva värmepump")) == [change[0].id]


def test_search_syntax_in_a_question_or_memory_is_only_text(log: Log) -> None:
    log.write('kiln" OR "x NEAR(1010', 'kiln" AND "kiln 1010 * content:')
    change = log.write('"kiln" 1010 -> 1040', start=10)

    assert _ids(log.later('"kiln" OR NEAR( * content : ')) == [change[0].id]


@pytest.mark.parametrize("limit", [-1, True, 1.5])
def test_the_limit_is_validated(log: Log, limit: Any) -> None:
    log.write(*OLD)
    with pytest.raises(ValueError, match="limit"):
        log.later(limit=limit)


@pytest.mark.parametrize("use_fts5", [None, False])
def test_the_index_counts_and_finds_words(log: Log, use_fts5: bool | None) -> None:
    kiln, order, *_ = records = log.write(
        "Kiln at 1010", "Order 1010", "Lunch", "Order more kiln wash"
    )
    index = ScopedFTSIndex(SCOPE, use_fts5=use_fts5)
    try:
        index.rebuild(records)
        assert index.words("The Kiln, at 1010!") == ("", "kiln", "", "1010")
        assert index.document_counts(["1010", "kiln", "none"]) == {
            "1010": 2,
            "kiln": 2,
            "none": 0,
        }
        assert index.documents_with(["kiln", "order"], ["1010"]) == {kiln.id, order.id}
        assert index.documents_with(["kiln"], []) == set()
    finally:
        index.close()

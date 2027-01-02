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
from mnemocore.hybrid.later import find_later_related, split_sentences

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


@pytest.mark.parametrize(
    ("question", "old", "new"),
    [
        (
            "端口",
            "会议记录很长的一段话在这里说明情况, 端口 8080, 说明很多",
            "改了配置以后 端口 9090 生效",
        ),
        (
            "ホテル 予約番号",
            "カナダ出張のホテルの予約番号 4411 を確認",
            "カナダ出張のホテルの予約番号 5522",
        ),
    ],
)
def test_a_changed_value_is_found_in_text_without_spaces(
    log: Log, question: str, old: str, new: str
) -> None:
    """Such a text has more words than places where its runs of letters start."""
    records = log.write(old) + log.write(new, start=10)
    with ScopedFTSIndex(SCOPE) as index:
        index.rebuild(records)
        (found,) = find_later_related(
            index, [question], records[:1], records, limit=2, eligible=lambda _: True
        )

    assert found.memory.content == new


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


@pytest.mark.parametrize("fts5", [True, False])
@pytest.mark.parametrize(
    ("old_text", "question", "update_text", "noise_text"),
    [
        (
            "Initial melting temperature for the Prusa extruder: 205C.",
            "What is the melting temperature of the Prusa extruder?",
            "Can you put the Prusa extruder at 220C?",
            "Prusa extruder layer height is now 0.15mm.",
        ),
        (
            "Initial melting temperature for the Prusa extruder: 205 C.",
            "What is the melting temperature of the Prusa extruder?",
            "Can you put the Prusa extruder at 220C?",
            "Cleaned the Prusa extruder after the weekend print.",
        ),
        (
            "The listening port of staging Redis is 6379.",
            "What listening port does staging Redis use?",
            "Put staging Redis on 6380.",
            "Staging Redis processed 1200 keys during the load test.",
        ),
        (
            "The monthly price for the Pro plan is $1,250.50.",
            "What is the monthly price for the Pro plan?",
            "Move the Pro plan to $980.25.",
            "Pro plan seat allowance bumped to 15 seats.",
        ),
        (
            "The submission deadline for the Phoenix launch is 2026-07-15.",
            "What is the submission deadline for the Phoenix launch?",
            "Move the Phoenix launch to 2027-01-10.",
            "Phoenix launch kickoff slides are in Drive.",
        ),
        (
            "The start time of the frontend standup is 09:30.",
            "What is the start time of the frontend standup?",
            "Shift the frontend standup to 10:15.",
            "Frontend standup duration stays at 15 min.",
        ),
        (
            "The runtime release of the billing microservice is v1.4.3.",
            "Which runtime release does the billing microservice run?",
            "Upgrade the billing microservice to v2.6.0.",
            "Billing microservice replica count raised to 6 pods.",
        ),
        (
            "The engine edition of the analytics cluster is postgres-15.",
            "Which engine edition does the analytics cluster use?",
            "Move the analytics cluster to postgres-17.",
            "Analytics cluster storage quota expanded to 4TB.",
        ),
        (
            "The feed velocity of the laser cutter is 45 mm/s.",
            "What is the feed velocity of the laser cutter?",
            "Run the laser cutter at 60 mm/s.",
            "Laser cutter beam power lowered to 70%.",
        ),
        (
            "The traffic share of the canary rollout is 10%.",
            "What traffic share is assigned to the canary rollout?",
            "Take the canary rollout to 35%.",
            "Canary rollout bake window extended to 4 hours.",
        ),
    ],
    ids=[
        "glued_unit",
        "spaced_to_glued_unit",
        "bare_number",
        "comma_grouped_currency",
        "iso_date",
        "clock_time",
        "semver",
        "prefixed_id",
        "slash_unit",
        "percentage",
    ],
)
def test_implicit_value_update_type_a_is_discovered(
    log: Log,
    monkeypatch: pytest.MonkeyPatch,
    fts5: bool,
    old_text: str,
    question: str,
    update_text: str,
    noise_text: str,
) -> None:
    if not fts5:
        monkeypatch.setattr(fts_index, "_FTS5_AVAILABLE", False)
    old = log.write(old_text, f"Confirmed: {old_text}")
    change, _ = log.write(update_text, noise_text, start=10)

    found = log.later(question, shown=2)

    assert _ids(found) == [change.id]
    assert found[0].later_than == old[-1].id


@pytest.mark.parametrize("fts5", [True, False])
def test_implicit_value_update_type_b_omitting_subject_in_query(
    log: Log, monkeypatch: pytest.MonkeyPatch, fts5: bool
) -> None:
    if not fts5:
        monkeypatch.setattr(fts_index, "_FTS5_AVAILABLE", False)
    log.write(
        "Initial configuration: the Ultimaker extruder melting temperature is 205C.",
        "Confirmed during testing that Ultimaker extruder melting temperature is 205C.",
        "Team agreed to keep Ultimaker extruder melting temperature at 205C.",
    )
    change, _ = log.write(
        "Can you put the Ultimaker extruder at 220C?",
        "Ultimaker extruder layer height is now 0.15mm.",
        start=20,
    )

    found = log.later("What is the melting temperature?", shown=3)

    assert _ids(found) == [change.id]


def test_implicit_update_rejects_non_update_controls_and_other_attributes(
    log: Log,
) -> None:
    log.write(
        "The retry limit of the print queue is 12.",
        "Confirmed print queue retry limit stays at 12.",
    )
    log.write(
        "Updated: print queue page cap = 450.",
        "The print queue processed 450 jobs yesterday.",
        "Summary: print queue retry limit is 12.",
        "No issues reported on the print queue this week.",
        start=10,
    )

    assert log.later("What is the retry limit of the print queue?", shown=2) == ()


def test_transition_reversal_back_to_prior_value_is_found(log: Log) -> None:
    log.write(
        "Initial misting interval for the greenhouse: 28 min.",
        '{"tool": "edit", "old": "misting_interval = 28 min", "new": "misting_interval = 40 min"}',
    )
    back = log.write("ok, greenhouse 40 -> 28 min", start=10)

    assert _ids(
        log.later("What is the misting interval of the greenhouse?", shown=2)
    ) == [back[0].id]


def test_digit_in_subject_does_not_suppress_categorical_update(log: Log) -> None:
    log.write(
        "Initial infill pattern for the 3d printer: gyroid.",
        "Confirmed 3d printer infill pattern is gyroid.",
    )
    change = log.write("3d printer was gyroid, now honeycomb.", start=10)

    assert _ids(
        log.later("What is the infill pattern of the 3d printer?", shown=2)
    ) == [change[0].id]


def test_categorical_domain_carryover_ignores_numeric_other_settings(log: Log) -> None:
    log.write(
        "Initial impeller mode for the aquarium pump: wave.",
        "Aquarium pump impeller mode set to tide.",
    )
    change, _ = log.write(
        "wave for the aquarium pump, please.",
        "Note on the aquarium pump: night pause 85 minutes was agreed.",
        start=10,
    )

    assert _ids(
        log.later("Tell me the impeller mode for the aquarium pump.", shown=2)
    ) == [change.id]


def test_nfd_unicode_in_anchor_and_update_matches_cleanly(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "memory.db", scope=SCOPE) as memory:
        log = Log(memory, language="nordic")
        nfd_anchor = "Va\u0308rmepumpens framledning a\u0308r 45 grader."
        nfd_anchor_2 = "Kontrollerade va\u0308rmepumpen: framledning 45 grader."
        log.write(nfd_anchor, nfd_anchor_2)
        change, _ = log.write(
            "Sa\u0308tt va\u0308rmepumpen pa\u030a 52 grader.",
            "Va\u0308rmepumpen ko\u0308rde utan fel idag.",
            start=10,
        )

        found = log.later("Vilken framledning har värmepumpen?", shown=2)

    assert _ids(found) == [change.id]


def test_value_slot_scanner_is_linear_on_adversarial_inputs() -> None:
    import time

    from mnemocore.hybrid.later import _extract_value_slots

    adversarial = [
        "$" + " " * 20_000 + "abc",
        "a-" * 15_000 + "1.2.3.4.5.6",
        "1234567890" * 5_000,
        "v1." * 10_000 + "x",
        "99 " + "ab/cd " * 8_000,
    ]
    started = time.perf_counter()
    for text in adversarial:
        _extract_value_slots(text, frozenset())
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize("fts5", [True, False])
@pytest.mark.parametrize(
    ("anchor_lines", "question", "wrong_field", "fieldless_update", "explicit_update"),
    [
        (
            (
                "Uttern starttryck är 1767.",
                "Uttern starttryck kontrollerades vid service: 1767.",
            ),
            "Vilket värde gäller för Uttern starttryck?",
            "Uttern reservgräns 1767 → 2831.",
            "Uttern 1767 → 2831.",
            "Uttern starttryck 1767 → 2831.",
        ),
        (
            (
                "The listening port of staging Redis is 6379.",
                "Confirmed staging Redis listening port stays at 6379.",
            ),
            "What listening port does staging Redis use?",
            "Staging Redis max_connections 6379 -> 8000.",
            "Staging Redis 6379 -> 6380.",
            "Staging Redis listening port 6379 -> 6380.",
        ),
        (
            (
                "The monthly price for the Pro plan is $1,250.50.",
                "Confirmed Pro plan monthly price is $1,250.50.",
            ),
            "What is the monthly price for the Pro plan?",
            "Pro plan annual deposit $1,250.50 -> $2,000.00.",
            "Pro plan $1,250.50 -> $980.25.",
            "Pro plan monthly price $1,250.50 -> $980.25.",
        ),
        (
            (
                "Initial nozzle temperature for the Prusa extruder: 205C.",
                "Confirmed Prusa extruder nozzle temperature is 205C.",
            ),
            "What is the nozzle temperature of the Prusa extruder?",
            "Prusa extruder bed 205C -> 65C.",
            "Can you put the Prusa extruder at 220C?",
            "Prusa extruder nozzle temperature 205C -> 220C.",
        ),
        (
            (
                "The runtime version of the billing service is v1.4.0.",
                "Confirmed billing service runtime version is v1.4.0.",
            ),
            "Which runtime version does the billing service run?",
            "Billing service schema v1.4.0 -> v2.0.0.",
            "Upgrade the billing service to v2.6.0.",
            "Billing service runtime version v1.4.0 -> v2.6.0.",
        ),
        (
            (
                "The launch deadline for the Phoenix release is 2026-07-15.",
                "Confirmed Phoenix release launch deadline is 2026-07-15.",
            ),
            "What is the launch deadline for the Phoenix release?",
            "Phoenix release audit 2026-07-15 -> 2026-08-01.",
            "Move the Phoenix release to 2027-01-10.",
            "Phoenix release launch deadline 2026-07-15 -> 2027-01-10.",
        ),
        (
            (
                "The vent position of the kiln is closed.",
                "Confirmed kiln vent position stays closed.",
            ),
            "What is the vent position of the kiln?",
            "Kiln door closed -> open.",
            "Kiln was closed, now open.",
            "Kiln vent position closed -> open.",
        ),
    ],
    ids=[
        "swedish_shared_number",
        "port_vs_max_connections",
        "currency_price_vs_deposit",
        "temperature_nozzle_vs_bed",
        "semver_runtime_vs_schema",
        "date_deadline_vs_audit",
        "categorical_vent_vs_door",
    ],
)
def test_field_collision_blocks_competing_attribute_but_keeps_fieldless_and_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fts5: bool,
    anchor_lines: tuple[str, str],
    question: str,
    wrong_field: str,
    fieldless_update: str,
    explicit_update: str,
) -> None:
    if not fts5:
        monkeypatch.setattr(fts_index, "_FTS5_AVAILABLE", False)

    # 1. Short fieldless update on same entity is preserved and crowds out a
    #    newer competing-attribute change sharing the old value.
    with SyncAgentMemory.open(tmp_path / "fieldless.db", scope=SCOPE) as memory:
        log = Log(memory)
        old = log.write(*anchor_lines)
        (change,) = log.write(fieldless_update, start=10)
        log.write(wrong_field, start=12)
        pool = memory.list()
        index = ScopedFTSIndex(SCOPE, use_fts5=fts5)
        try:
            index.rebuild(pool)
            found = find_later_related(
                index,
                [question],
                old,
                pool,
                limit=2,
                eligible=lambda record: True,
            )
        finally:
            index.close()
        assert _ids(found) == [change.id]

    # 2. Explicit field update is preserved and crowds out competing-attribute changes.
    with SyncAgentMemory.open(tmp_path / "explicit.db", scope=SCOPE) as memory:
        log = Log(memory)
        old = log.write(*anchor_lines)
        log.write(wrong_field, start=8)
        (explicit_rec,) = log.write(explicit_update, start=10)
        pool = memory.list()
        index = ScopedFTSIndex(SCOPE, use_fts5=fts5)
        try:
            index.rebuild(pool)
            found = find_later_related(
                index,
                [question],
                old,
                pool,
                limit=2,
                eligible=lambda record: True,
            )
        finally:
            index.close()
        assert _ids(found) == [explicit_rec.id]


def test_explicit_field_match_is_prioritized_over_newer_fieldless_candidate(
    log: Log,
) -> None:
    old = log.write(
        "The firing temperature of the kiln is 1010 C.",
        "Checked the kiln: a firing temperature of 1010 C is right for the kiln.",
    )
    (explicit_rec,) = log.write("Kiln firing temperature is now 1040 C.", start=10)
    (fieldless_rec,) = log.write("Kiln 1010 -> 1080.", start=12)
    pool = [*old, explicit_rec, fieldless_rec]
    index = ScopedFTSIndex(SCOPE)
    try:
        index.rebuild(pool)
        found = find_later_related(
            index,
            ["What is the firing temperature of the kiln?"],
            old,
            pool,
            limit=1,
            eligible=lambda record: True,
        )
    finally:
        index.close()

    assert _ids(found) == [explicit_rec.id]


def test_field_collision_rejects_non_value_anchor_word_and_different_old_value(
    log: Log,
) -> None:
    log.write("Uttern starttryck är 1767.")
    log.write(
        "Uttern reservgräns är 5767.",
        "Uttern reservgräns 5767 → 2831.",
        start=10,
    )

    assert log.later("Vilket värde gäller för Uttern starttryck?", shown=1) == ()


def test_field_collision_ranks_clear_update_over_competing_typed_value(
    log: Log,
) -> None:
    old = log.write(
        "The nozzle heat of the Prusa printer is 205C.",
        "Confirmed Prusa printer nozzle heat is 205C.",
    )
    (real_change,) = log.write("Prusa printer nozzle heat is 220C.", start=10)
    log.write("Prusa printer bed 65C.", start=12)
    pool = log.memory.list()
    index = ScopedFTSIndex(SCOPE)
    try:
        index.rebuild(pool)
        found = find_later_related(
            index,
            ["What is the nozzle heat of the Prusa printer?"],
            old,
            pool,
            limit=2,
            eligible=lambda record: True,
        )
    finally:
        index.close()

    assert _ids(found) == [real_change.id]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Kontrollera t.ex. Uttern starttryck kl. 14? Kontrollera bl.a. Falken stopptryck kl. 14.30?",
            [
                "Kontrollera t.ex. Uttern starttryck kl. 14?",
                "Kontrollera bl.a. Falken stopptryck kl. 14.30?",
            ],
        ),
        (
            "Check e.g. Staging Redis v2.4.1 in app.config? Check i.e. Production Redis, etc. for timeouts?",
            [
                "Check e.g. Staging Redis v2.4.1 in app.config?",
                "Check i.e. Production Redis, etc. for timeouts?",
            ],
        ),
        (
            "Use v2.4.1. What is the port?",
            ["Use v2.4.1.", "What is the port?"],
        ),
        (
            "Check app.config. What is the port?",
            ["Check app.config.", "What is the port?"],
        ),
        (
            "Check foo.bar. What is the port?",
            ["Check foo.bar.", "What is the port?"],
        ),
        (
            "First line with t.ex. Uttern\nSecond line with kl. 14\r\nThird line",
            [
                "First line with t.ex. Uttern",
                "Second line with kl. 14",
                "Third line",
            ],
        ),
        (
            "We checked logs, etc. What is the retry limit?",
            ["We checked logs, etc.", "What is the retry limit?"],
        ),
        (
            "Dr. Smith checked Fig. 2 at nr. 5. What did he find?",
            ["Dr. Smith checked Fig. 2 at nr. 5.", "What did he find?"],
        ),
        (
            "check kiln temp. check pump limit.",
            ["check kiln temp.", "check pump limit."],
        ),
    ],
    ids=[
        "swedish_tex_bla_kl",
        "english_eg_ie_etc_version_dotted",
        "version_at_sentence_end",
        "dotted_config_at_sentence_end",
        "short_dotted_ident_at_sentence_end",
        "newlines_preserved",
        "etc_at_sentence_end",
        "titles_and_figure_numbers",
        "all_lowercase_sentences",
    ],
)
def test_split_sentences_preserves_abbreviations_and_dotted_tokens(
    text: str, expected: list[str]
) -> None:
    assert split_sentences(text) == expected


def test_abbreviations_in_multi_question_query_do_not_drop_arrow_updates(
    log: Log,
) -> None:
    log.write(
        "Genomgång 1. Uttern har starttryck 1767. Kontrollera starttryck för Uttern.",
        "Genomgång 2. Uttern har starttryck 1767. Kontrollera starttryck för Uttern.",
        "Genomgång 1. Falken har stopptryck 1277. Kontrollera stopptryck för Falken.",
        "Genomgång 2. Falken har stopptryck 1277. Kontrollera stopptryck för Falken.",
    )
    u_upd, f_upd = log.write("Uttern 1767 → 2831.", "Falken 1277 → 2962.", start=10)

    found = log.later(
        "Kontrollera t.ex. Uttern starttryck kl. 14? Kontrollera bl.a. Falken stopptryck kl. 14?",
        shown=4,
    )

    assert set(_ids(found)) == {u_upd.id, f_upd.id}


def test_find_later_related_caps_pathological_multi_sentence_queries(
    log: Log, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mnemocore.hybrid import later as later_mod

    records = log.write(*OLD)
    index = ScopedFTSIndex(SCOPE)
    try:
        index.rebuild(records)
        calls = 0
        original = later_mod._find_for_query

        def counted(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(later_mod, "_find_for_query", counted)
        huge = " ".join(f"Check metric alpha{i} kiln value?" for i in range(200))
        find_later_related(
            index,
            [huge],
            records,
            records,
            limit=2,
            eligible=lambda _r: True,
        )
        assert calls == later_mod._MAX_ACTIVE_QUERIES
    finally:
        index.close()


def test_multi_property_partial_update_and_rollback_are_detected(log: Log) -> None:
    def run(shown: list[MemoryRecord], pool: list[MemoryRecord]) -> list[str]:
        index = ScopedFTSIndex(SCOPE)
        try:
            index.rebuild(pool)
            return _ids(
                find_later_related(
                    index,
                    ["What is the primary timeout?"],
                    shown,
                    pool,
                    limit=2,
                    eligible=lambda _r: True,
                )
            )
        finally:
            index.close()

    (initial,) = log.write(
        "Primary timeout is 30s and fallback timeout is 60s.", start=1
    )
    (updated,) = log.write(
        "Primary timeout is 45s and fallback timeout is 60s.", start=2
    )
    assert run([initial], [initial, updated]) == [updated.id]

    (reverted,) = log.write(
        "Primary timeout is 30s and fallback timeout is 60s.", start=3
    )
    assert run([initial], [initial, updated, reverted]) == [reverted.id]


def test_unchanged_multi_property_and_post_transition_still_logs_stay_silent(
    log: Log,
) -> None:
    def run(
        question: str, shown: list[MemoryRecord], pool: list[MemoryRecord]
    ) -> list[str]:
        index = ScopedFTSIndex(SCOPE)
        try:
            index.rebuild(pool)
            return _ids(
                find_later_related(
                    index,
                    [question],
                    shown,
                    pool,
                    limit=2,
                    eligible=lambda _r: True,
                )
            )
        finally:
            index.close()

    (initial,) = log.write(
        "Primary timeout is 30s and fallback timeout is 60s.", start=1
    )
    (still,) = log.write(
        "Primary timeout is still 30s and fallback timeout is still 60s.", start=2
    )
    assert run("What is the primary timeout?", [initial], [initial, still]) == []

    (moved,) = log.write("Kiln soak changed: 28 min -> 40 min.", start=10)
    (same,) = log.write("Checked today: kiln soak is still 40 min.", start=11)
    assert run("What is the kiln soak?", [moved], [moved, same]) == []


def test_signed_number_flip_and_swedish_grouped_degree_value_slots(log: Log) -> None:
    from mnemocore.agent_memory.value_slots import _extract_value_slots

    (initial,) = log.write("The freezer limit is -40C.", start=1)
    (flipped,) = log.write("The freezer limit is 40C.", start=2)
    index = ScopedFTSIndex(SCOPE)
    try:
        index.rebuild([initial, flipped])
        found = find_later_related(
            index,
            ["What is the freezer limit?"],
            [initial],
            [initial, flipped],
            limit=2,
            eligible=lambda _r: True,
        )
    finally:
        index.close()
    assert _ids(found) == [flipped.id]

    slots_minus = _extract_value_slots("Limit: -40C and −12°F", frozenset())
    assert [(s.shape, s.value) for s in slots_minus] == [
        ("u:c", "-40"),
        ("u:°f", "-12"),
    ]
    slots_sv = _extract_value_slots("Pris: 1 200 kr, Temp: 215°C", frozenset())
    assert [(s.shape, s.value) for s in slots_sv] == [
        ("u:kr", "1200"),
        ("u:°c", "215"),
    ]
    slots_hyphens = _extract_value_slots("Ticket CORE-003 range 10-20", frozenset())
    assert [(s.shape, s.value) for s in slots_hyphens] == [
        ("id:core", "003"),
        ("num", "10"),
        ("num", "20"),
    ]


def test_cli_count_flags_are_not_signed_while_bounded_and_unit_negatives_stay_signed() -> (
    None
):
    from mnemocore.agent_memory.value_slots import _extract_value_slots

    for cli_cmd in (
        "curl -sS https://example.invalid | head -10",
        "tail -20 app.log",
        "git log -5 --oneline",
    ):
        slots = _extract_value_slots(cli_cmd, frozenset())
        assert slots and all(not s.value.startswith("-") for s in slots), (
            cli_cmd,
            slots,
        )

    assert [
        (s.shape, s.value)
        for s in _extract_value_slots(
            "range [-5, 5], offset: -5, limit=-40, temp is -10 °C, margin-bottom: -20px, delta −40",
            frozenset(),
        )
    ] == [
        ("num", "-5"),
        ("num", "5"),
        ("num", "-5"),
        ("num", "-40"),
        ("u:°c", "-10"),
        ("u:px", "-20"),
        ("num", "-40"),
    ]

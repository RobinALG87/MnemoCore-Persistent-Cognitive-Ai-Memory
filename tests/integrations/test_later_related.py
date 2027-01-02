"""``later_related`` in ``memory_search``: a bounded hint that hides no warning."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryScope,
    MemoryWrite,
    SyncAgentMemory,
    utc_now,
)
from mnemocore.hybrid.later import LaterRelated, _merge_per_query
from mnemocore.mcp.v3_stdio import V3StdioMCPServer, build_parser

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
START = datetime(2026, 5, 4, 8, 0, tzinfo=timezone.utc)
QUESTION = {"query": "What is the firing temperature of the kiln?", "limit": 2}
OLD = (
    "The firing temperature of the kiln is 1010 C.",
    "Checked the kiln: a firing temperature of 1010 C is right for the kiln.",
)
CHANGE = "Done. Kiln **1010 → 1040**."


def _write(db: Path, texts: Sequence[str]) -> list[str]:
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        records = memory.remember_many(
            [
                MemoryWrite(
                    content=text,
                    kind=MemoryKind.FACT,
                    confidence=1.0,
                    observed_at=(START + timedelta(minutes=i)).isoformat(),
                )
                for i, text in enumerate(texts)
            ]
        )
    return [record.id for record in records]


def _call(
    db: Path, *calls: tuple[str, dict[str, Any]], **options: Any
) -> list[dict[str, Any]]:
    async def run() -> list[dict[str, Any]]:
        server = await V3StdioMCPServer.open(db, scope=SCOPE, **options)
        try:
            return [await server.call_tool(name, args) for name, args in calls]
        finally:
            await server.close()

    return asyncio.run(run())


def _search(db: Path, **options: Any) -> dict[str, Any]:
    arguments = {**QUESTION, **options.pop("arguments", {})}
    return _call(db, ("memory_search", arguments), **options)[0]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


def test_a_search_points_to_the_change_it_did_not_rank(db: Path) -> None:
    ids = _write(db, (*OLD, CHANGE))

    response = _search(db, response_format="full")

    assert {hit["id"] for hit in response["results"]} == set(ids[:2])
    (item,) = response["later_related"]
    assert item["id"] == ids[2]
    assert item["later_than"] == ids[1]
    assert item["content"] == CHANGE
    assert item["observed_at"] > max(h["observed_at"] for h in response["results"])
    assert item["trust"] == response["trust"]


@pytest.mark.parametrize(
    "update, expected",
    [
        ("Done. Rotor 1200 → 1350rpm.", True),
        ("Rotor 1200rpm -> 1350rpm.", True),
        ("Pump 1200 → 1350rpm.", False),
        ("Rotor backup spindle 1200 → 1350rpm.", False),
        ("Rotor 1200 → 1350ms.", False),
        ("Rotor 1200ms → 1350rpm.", False),
        ("Rotor 200 → 220rpm.", False),
        ("Rotor 1200 → 1200rpm.", False),
        ("Rotor -1200 → 1350rpm.", False),
        ("Rotor inspected.\nPump 1200 → 1350rpm.", False),
    ],
)
def test_short_measurement_change_links_to_the_result_with_the_old_value(
    db: Path, update: str, expected: bool
) -> None:
    ids = _write(
        db,
        [
            "The rotor speed for standard cooling is 1200rpm. Current inlet pressure 30bar.",
            "Rotor speed for standard cooling. Review inlet pressure and bearing temperature.",
            update,
        ],
    )
    arguments = {
        "query": "rotor speed standard cooling inlet pressure bearing temperature"
    }
    response = _search(db, arguments=arguments)
    if expected:
        (hint,) = response["later_related"]
        assert hint["later_than"] == ids[0]
        assert hint["id"] == ids[2]
        assert "later_related" not in _search(db, arguments=arguments, later_related=0)
    else:
        assert "later_related" not in response


def test_spare_hint_slot_can_cover_a_different_subject(db: Path) -> None:
    ids = _write(
        db,
        [
            "The rotor speed for standard cooling is 1200rpm. Current inlet pressure 30bar.",
            "Rotor speed for standard cooling. Review inlet pressure and bearing temperature.",
            *OLD,
            "Done. Rotor 1200 → 1350rpm.",
            CHANGE,
        ],
    )
    arguments = {
        "query": "rotor speed standard cooling inlet pressure bearing temperature",
        "queries": [QUESTION["query"]],
        "limit": 4,
    }
    one = _search(db, arguments=arguments, later_related=1)
    two = _search(db, arguments=arguments, later_related=2)
    assert [h["id"] for h in one["later_related"]] == [ids[5]]
    assert [h["id"] for h in two["later_related"]] == [ids[5], ids[4]]
    assert two["later_related"][1]["later_than"] == ids[0]


def test_the_compact_format_says_untrusted_once(db: Path) -> None:
    ids = _write(db, (*OLD, CHANGE))

    response = _search(db, response_format="compact")

    (item,) = response["later_related"]
    assert item == {
        "id": ids[2],
        "later_than": ids[1],
        "kind": "fact",
        "content": CHANGE,
        "observed_at": "2026-05-04T08:02:00Z",
    }
    assert response["trust"]


def test_times_in_one_response_can_be_compared(db: Path) -> None:
    moments = (START, START, START + timedelta(milliseconds=400))
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember_many(
            [
                MemoryWrite(
                    content=text,
                    kind=MemoryKind.FACT,
                    confidence=1.0,
                    observed_at=moment.isoformat(),
                )
                for text, moment in zip((*OLD, CHANGE), moments, strict=True)
            ]
        )

    response = _search(db, response_format="compact")

    assert [h["observed_at"] for h in response["results"]] == [
        "2026-05-04T08:00:00.000Z"
    ] * 2
    (item,) = response["later_related"]
    assert item["observed_at"] == "2026-05-04T08:00:00.400Z"


@pytest.mark.parametrize("response_format", ["full", "compact"])
def test_nothing_found_makes_no_claim(db: Path, response_format: str) -> None:
    _write(db, OLD)

    assert "later_related" not in _search(db, response_format=response_format)


def test_results_are_the_same_with_and_without_the_hint(db: Path) -> None:
    _write(db, (*OLD, CHANGE))

    with_hint, without = _search(db), _search(db, later_related=0)

    assert with_hint.pop("later_related")
    assert with_hint.keys() == without.keys()
    for one, other in zip(with_hint["results"], without["results"], strict=True):
        # Scores fade with the age of a memory, so they differ between two calls.
        assert one["score"] == pytest.approx(other["score"], abs=1e-3)
        assert {**one, "score": 0} == {**other, "score": 0}


def test_a_long_entry_is_cut_around_the_change(db: Path) -> None:
    filler = "Nothing of interest happened during this step of the run. " * 80
    ids = _write(db, (*OLD, f"{filler}Set the kiln from 1010 to 1040 now. {filler}"))

    (item,) = _search(db, response_format="full")["later_related"]

    assert item["id"] == ids[2]
    assert "Set the kiln from 1010 to 1040 now." in item["content"]
    assert len(item["content"]) <= 240
    assert item["content_truncated"] is True
    assert item["content_length"] > 9_000


def test_a_long_entry_with_marked_letters_is_cut_around_the_change(db: Path) -> None:
    change = "Bytt: gästnätet lösenordet blåbär till hallon."
    _write(
        db,
        (
            "Lösenordet för gästnätet är blåbär.",
            "Kontrollerade gästnätet: lösenordet blåbär gäller för gästnätet.",
            "Inget särskilt hände under den lugna timmen i verkstaden. " * 5 + change,
        ),
    )

    (item,) = _search(db, arguments={"query": "gästnätet lösenordet"})["later_related"]

    assert item["content_length"] > len(item["content"])
    assert change in item["content"]


def test_a_stale_derived_entry_keeps_its_warning(db: Path) -> None:
    _write(db, OLD)
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        source = memory.remember("Glaze card says 1040.", kind=MemoryKind.FACT)
        derived = memory.remember_derived(CHANGE, source_memory_ids=[source.id])
        moved = memory.supersede(
            source.id, "Glaze card says 1060.", effective_at=utc_now().isoformat()
        )

    (item,) = _search(db)["later_related"]

    assert moved.id != derived.id == item["id"]
    assert item["source_revised_since_derivation"] is True
    assert item["stale_source_ids"] == [source.id]


@pytest.mark.parametrize("response_format", ["full", "compact"])
def test_an_entry_says_where_it_comes_from(db: Path, response_format: str) -> None:
    ids = _write(db, OLD)
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember_derived(
            CHANGE, kind=MemoryKind.FACT, source_memory_ids=ids[:1], metadata={"x": 1}
        )

    (item,) = _search(db, response_format=response_format)["later_related"]

    assert item["metadata"].keys() == {"provenance"}
    assert item["metadata"]["provenance"]["derived_from"] == ids[:1]


def test_the_whole_entry_can_be_fetched(db: Path) -> None:
    _write(db, (*OLD, CHANGE))
    (item,) = _search(db)["later_related"]

    (record,) = _call(db, ("memory_get", {"memory_id": item["id"]}))

    assert CHANGE in json.dumps(record, ensure_ascii=False)


def test_hidden_kinds_stay_hidden(db: Path) -> None:
    _write(db, OLD)
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        later = (START + timedelta(hours=1)).isoformat()
        memory.remember(CHANGE, kind=MemoryKind.DECISION, observed_at=later)

    assert "later_related" in _search(db)
    found = _search(db, arguments={"kind": "fact"})
    assert found["count"] == 2 and "later_related" not in found


@pytest.mark.parametrize("value", [-1, 6, True, "2"])
def test_the_number_is_validated(db: Path, value: Any) -> None:
    with pytest.raises(ValueError, match="later_related"):
        _search(db, later_related=value)


def test_the_number_can_be_set_on_the_command_line() -> None:
    parser = build_parser()

    assert parser.parse_args(["--db", "m.db"]).later_related == 2
    assert (
        parser.parse_args(["--db", "m.db", "--later-related", "0"]).later_related == 0
    )


def test_the_tool_says_that_absence_proves_nothing(db: Path) -> None:
    async def describe() -> str:
        server = await V3StdioMCPServer.open(db, scope=SCOPE)
        try:
            tools = {tool["name"]: tool for tool in server.list_tools()}
        finally:
            await server.close()
        return str(tools["memory_search"]["description"])

    text = asyncio.run(describe())

    assert "[L1->2] (later_related)" in text  # The mark that an answer has.
    assert "proves nothing" in text


def test_multi_query_higher_idf_topic_does_not_mask_update_for_another(
    db: Path,
) -> None:
    rare_topic = (
        "The cryogenic interferometer quadrupole magnetometer calibration drift "
        "is 420 nT.",
        "Verified the cryogenic interferometer quadrupole magnetometer "
        "calibration drift at 420 nT.",
    )
    ids = _write(db, (*OLD, *rare_topic, CHANGE))

    response = _search(
        db,
        arguments={
            "query": "What is the firing temperature of the kiln?",
            "queries": [
                "cryogenic interferometer quadrupole magnetometer calibration drift"
            ],
            "limit": 4,
        },
        response_format="full",
    )

    shown_ids = {hit["id"] for hit in response["results"]}
    assert ids[1] in shown_ids
    assert ids[3] in shown_ids
    assert ids[4] not in shown_ids
    (item,) = response["later_related"]
    assert item["id"] == ids[4]
    assert item["later_than"] == ids[1]
    assert item["content"] == CHANGE


def test_multi_query_surfaces_updates_for_both_topics_fairly(db: Path) -> None:
    rare_topic = (
        "The cryogenic interferometer quadrupole magnetometer calibration drift "
        "is 420 nT.",
        "Verified the cryogenic interferometer quadrupole magnetometer "
        "calibration drift at 420 nT.",
    )
    ids = _write(
        db,
        (
            *OLD,
            *rare_topic,
            CHANGE,
            "Cryogenic interferometer 420 -> 390 nT.",
            "Cryogenic interferometer 420 -> 360 nT.",
        ),
    )

    response = _search(
        db,
        arguments={
            "query": "What is the firing temperature of the kiln?",
            "queries": [
                "cryogenic interferometer quadrupole magnetometer calibration drift"
            ],
            "limit": 4,
        },
        response_format="full",
    )

    later = response["later_related"]
    assert [item["id"] for item in later] == [ids[6], ids[5], ids[4]]
    assert [item["later_than"] for item in later] == [ids[3], ids[3], ids[1]]


@pytest.mark.parametrize(
    "query, other",
    [
        ("What is the firing temperature of the kiln?", "kiln as of 2026-05-05"),
        # The same question without its date, in the plural or in two sentences.
        (
            "What did the kilns run at on 2026-05-05?",
            "What is the firing temperature of the kiln?",
        ),
        (
            "What did the kiln run at on 2026-05-05?",
            "I ask about the kiln. Which firing temperature was right for it?",
        ),
        ("What is the firing temperature of the kiln?", "yesterday"),
        ("What is the firing temperature of the kiln?", "as of 2026-05-05"),
        ("What is the firing temperature of the kiln?", "pump on 5 May 2026"),
    ],
)
def test_a_date_in_any_question_keeps_the_hint_away(
    db: Path, query: str, other: str
) -> None:
    _write(db, (*OLD, "Kiln at 1040 C from now, 1010 no more."))

    assert "later_related" in _search(db)
    found = _search(db, arguments={"query": query, "queries": [other]})
    assert "later_related" not in found


@pytest.mark.parametrize("limit", [0, -1])
@pytest.mark.parametrize("questions", [1, 2, 3])
def test_merging_for_no_room_gives_nothing(
    db: Path, limit: int, questions: int
) -> None:
    _write(db, OLD)
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        items = [LaterRelated(record, "a", ("kiln",)) for record in memory.list()]

    assert _merge_per_query([items] * questions, limit) == ()
    assert len(_merge_per_query([items] * questions, 1)) == 1


def test_find_later_returns_empty_when_response_is_abstained(db: Path) -> None:
    from mnemocore.agent_memory import AgentMemory
    from mnemocore.hybrid import HybridMemoryRuntime, HybridRecallResult
    from mnemocore.hybrid.planner import plan_retrieval
    from mnemocore.hybrid.retrieval import AbstentionDecision
    from mnemocore.hybrid.runtime import PlannedRetrievalResponse

    _write(db, (*OLD, CHANGE))

    async def run() -> tuple[LaterRelated, ...]:
        memory = await AgentMemory.open(db, scope=SCOPE)
        try:
            records = await memory.list()
            async with HybridMemoryRuntime(memory, scope=SCOPE) as runtime:
                abstained = PlannedRetrievalResponse(
                    results=(
                        HybridRecallResult(
                            memory=records[0],
                            lexical_score=0.9,
                            hdv_score=0.0,
                            score=0.9,
                        ),
                    ),
                    plan=plan_retrieval(QUESTION["query"]),
                    abstained=True,
                    abstention=AbstentionDecision(
                        abstained=True,
                        reason="top_score_below_threshold",
                        top_score=0.9,
                        margin=0.0,
                    ),
                    fts_backend="fts5",
                    candidate_count=1,
                )
                return await runtime.find_later(SCOPE, QUESTION["query"], abstained)
        finally:
            await memory.close()

    assert asyncio.run(run()) == ()


def test_mcp_search_prioritizes_real_update_over_competing_field_collision(
    db: Path,
) -> None:
    """A real update crowds out a newer wrong-field change sharing the old value."""
    _write(
        db,
        (
            "Uttern starttryck är 1767. Kontrollera Uttern starttryck vid service.",
            "Uttern starttryck är 1767 för Uttern vid normal drift.",
            "Uttern reservgräns är 1767.",
            "Uttern starttryck 1767 → 2831.",
            "Uttern reservgräns 1767 → 9999.",
        ),
    )

    response = _search(
        db,
        arguments={"query": "Vilket värde gäller för Uttern starttryck?", "limit": 1},
        response_format="compact",
    )

    assert response["results"][0]["content"].startswith("Uttern starttryck är 1767")
    later = response.get("later_related", ())
    assert [item["content"] for item in later] == ["Uttern starttryck 1767 → 2831."]


def test_mcp_search_keeps_short_fieldless_arrow_when_competing_field_exists(
    db: Path,
) -> None:
    ids = _write(
        db,
        (
            "Uttern starttryck är 1767. Kontrollera Uttern starttryck vid service.",
            "Genomgång: Uttern starttryck är 1767 för Uttern.",
            "Uttern reservgräns är 1767.",
            "Uttern reservgräns 1767 → 9999.",
            "Uttern 1767 → 2831.",
        ),
    )

    response = _search(
        db,
        arguments={"query": "Vilket värde gäller för Uttern starttryck?", "limit": 2},
        response_format="compact",
    )

    later = response.get("later_related", ())
    assert [item["id"] for item in later] == [ids[4]]
    assert later[0]["content"] == "Uttern 1767 → 2831."

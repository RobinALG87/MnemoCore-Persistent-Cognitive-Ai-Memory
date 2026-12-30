"""Changes in plain words: a verb or another name for the setting hides nothing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mnemocore.agent_memory import MemoryKind, MemoryScope, MemoryWrite
from mnemocore.hybrid.later import split_sentences
from mnemocore.mcp.v3_stdio import V3StdioMCPServer

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
START = datetime(2026, 6, 12, 8, 0, tzinfo=timezone.utc)


async def _hints(tmp_path, question: str, *texts: str) -> list[str]:
    server = await V3StdioMCPServer.open(
        tmp_path / "m.db", scope=SCOPE, response_format="full"
    )
    try:
        await server._memory.remember_many(
            [
                MemoryWrite(
                    content=text,
                    kind=MemoryKind.OBSERVATION,
                    confidence=1.0,
                    observed_at=(START + timedelta(minutes=i)).isoformat(),
                )
                for i, text in enumerate(texts)
            ]
        )
        answer = await server.call_tool(
            "memory_search", {"query": question, "limit": 1}
        )
    finally:
        await server.close()
    return [item["content"] for item in answer.get("later_related", ())]


@pytest.mark.parametrize(
    "change",
    [
        "The kiln has been raised to 45 min.",
        "The kiln was raised from 30 min to 45 min.",
        "The kiln now runs at 45 min.",
        "The kiln: holding period changed from 30 min to 45 min.",
    ],
)
async def test_a_change_in_plain_words_is_pointed_to(tmp_path, change):
    hints = await _hints(
        tmp_path,
        "What is the soak time of the kiln?",
        "The kiln soak time is 30 min.",
        "The weekly meeting moved to room four.",
        change,
    )
    assert hints == [change]


async def test_the_same_verb_twice_does_not_hide_the_second_change(tmp_path):
    hints = await _hints(
        tmp_path,
        "What is the soak time of the kiln?",
        "The kiln soak time is 30 min.",
        "The kiln has been raised to 40 min.",
        "The kiln has been raised to 45 min.",
    )
    assert hints[0] == "The kiln has been raised to 45 min."


async def test_a_clear_change_keeps_its_place_among_newer_unclear_ones(tmp_path):
    hints = await _hints(
        tmp_path,
        "Vilket värde gäller för Uttern starttryck?",
        "Uttern starttryck är 1767.",
        "Uttern 1767 → 2831.",
        "Uttern reservgräns 1767 → 9991.",
        "Uttern larmgräns 1767 → 9992.",
        "Uttern stoppgräns 1767 → 9993.",
    )
    assert hints == ["Uttern 1767 → 2831."]


@pytest.mark.parametrize("end", ["SSH", "SQL", "MB", "kWh"])
def test_an_acronym_or_unit_ends_a_sentence(end):
    assert len(split_sentences(f"We use {end}. What is the timeout?")) == 2

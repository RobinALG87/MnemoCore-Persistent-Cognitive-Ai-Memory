"""The Nordic search profile: word forms, and the way to switch it on."""

from __future__ import annotations

import itertools
import json
import sqlite3
from contextlib import closing

import pytest

from benchmarks.nordic_word_forms import DIFFERENT_WORDS, FRESH_WORDS, SAME_WORD
from mnemocore import CacheStableContextConfig
from mnemocore._surface import compile_context
from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryScope,
    MemoryWrite,
    SyncAgentMemory,
)
from mnemocore.cli.v3_cli import main as cli_main
from mnemocore.hybrid import AbstentionConfig, SyncHybridMemoryRuntime
from mnemocore.hybrid.fts_index import ScopedFTSIndex, stem_nordic_token
from mnemocore.mcp.v3_stdio import V3StdioMCPServer

SCOPE = MemoryScope(tenant_id="local", user_id="default", agent_id="default")


def _linked_share(groups) -> float:
    pairs = [p for group in groups for p in itertools.combinations(group, 2)]
    return sum(stem_nordic_token(a) == stem_nordic_token(b) for a, b in pairs) / len(
        pairs
    )


@pytest.mark.parametrize("language", ["sv", "no"])
def test_most_forms_of_a_word_share_a_stem(language: str) -> None:
    assert _linked_share(SAME_WORD[language]) >= 0.95
    assert _linked_share(FRESH_WORDS[language]) >= 0.85


@pytest.mark.parametrize("language", ["sv", "no"])
def test_words_that_look_alike_rarely_share_a_stem(language: str) -> None:
    merged = [
        pair
        for pair in DIFFERENT_WORDS[language]
        if stem_nordic_token(pair[0]) == stem_nordic_token(pair[1])
    ]
    assert len(merged) <= 2, merged


@pytest.mark.parametrize(
    "word", ["data", "https", "sha256", "v7", "process", "status", "åäö", "id", ""]
)
def test_identifiers_and_short_words_are_left_alone(word: str) -> None:
    assert stem_nordic_token(word) == word


def test_summer_does_not_collide_with_stopword_and_kolleger_links_to_kollega() -> None:
    for word in (
        "sommar",
        "sommaren",
        "somrar",
        "somrarna",
        "sommer",
        "sommeren",
        "somre",
        "somrene",
    ):
        assert stem_nordic_token(word) != "som", word
    assert stem_nordic_token("sommar") == stem_nordic_token("sommaren")
    assert stem_nordic_token("sommer") == stem_nordic_token("sommeren")
    stems = {
        stem_nordic_token(form)
        for form in ("kollega", "kollegan", "kollegor", "kolleger", "kollegerna")
    }
    assert len(stems) == 1


def test_every_lookup_prefix_begins_the_word_forms_it_stands_for() -> None:
    index = ScopedFTSIndex(SCOPE, language="nordic")
    groups = [*SAME_WORD["sv"], *SAME_WORD["no"], *FRESH_WORDS["no"]]
    for group in groups:
        for query in group:
            _, beginnings = index.lookup_words(query)
            if not beginnings:
                continue  # a stop-word form such as "kunde"
            for form in group:
                if stem_nordic_token(form) == stem_nordic_token(query):
                    assert form.startswith(beginnings[0]), (query, form)
    index.close()
    default = ScopedFTSIndex(SCOPE)
    assert default.lookup_words("the mötet") == (("mötet",), ())
    default.close()


@pytest.fixture
def database(tmp_path) -> str:
    path = tmp_path / "m.db"
    with SyncAgentMemory.open(path, scope=SCOPE) as memory:
        memory.remember("Mötet med leverantören hålls på torsdagar.")
        memory.remember("Nyckeln till serverrummet finns i receptionen.")
        for index in range(12):
            memory.remember(f"Lunch nummer {index} serveras klockan tolv.")
    return str(path)


@pytest.mark.parametrize("budget", [5_000, 3])  # warm index, or found in the store
def test_the_runtime_finds_other_word_forms(database: str, budget: int) -> None:
    with SyncHybridMemoryRuntime.open(
        database, scope=SCOPE, language="nordic", candidate_budget=budget
    ) as runtime:
        for query, expected in (("möten", "Mötet"), ("nycklar", "Nyckeln")):
            hits = runtime.recall(SCOPE, query, limit=1)
            assert hits, query
            assert hits[0].memory.content.startswith(expected)


def test_an_unknown_language_is_refused(database: str) -> None:
    with pytest.raises(ValueError, match="language"):
        SyncHybridMemoryRuntime.open(database, scope=SCOPE, language="klingon")


def test_the_cli_takes_a_language(database: str, capsys) -> None:
    assert cli_main(["--db", database, "--json", "recall", "nycklar"]) == 0
    without = json.loads(capsys.readouterr().out)["results"]
    assert not any("Nyckeln" in hit["memory"]["content"] for hit in without)
    for command in (
        ["recall", "nycklar", "--language", "nordic"],
        [
            *("compile-context", "--query", "nycklar", "--language", "sv"),
            # Leave the memory out of the log, so only recall can bring it in.
            *("--observation-token-budget", "1", "--limit", "1"),
        ],
    ):
        assert cli_main(["--db", database, "--json", *command]) == 0
        payload = json.loads(capsys.readouterr().out)
        text = json.dumps(payload.get("results") or payload["dynamic_tail"])
        assert "receptionen" in text


@pytest.mark.asyncio
async def test_the_mcp_server_takes_a_language(database: str) -> None:
    server = await V3StdioMCPServer.open(database, scope=SCOPE, language="nordic")
    try:
        hits = await server._runtime.recall(SCOPE, "nycklar", limit=1)
    finally:
        await server.close()
    assert hits[0].memory.content.startswith("Nyckeln")


def test_the_http_app_takes_a_language(database: str) -> None:
    pytest.importorskip("fastapi")
    from mnemocore.api import create_v3_app

    assert create_v3_app(database, language="nordic").state.v3_search_language
    with pytest.raises(ValueError, match="language"):
        create_v3_app(database, language="klingon")


def _open(tmp_path, contents: list[tuple[str, MemoryKind]], **options):
    path = tmp_path / "m.db"
    with SyncAgentMemory.open(path, scope=SCOPE) as memory:
        for start in range(0, len(contents), 500):
            memory.remember_many(
                [
                    MemoryWrite(content=content, kind=kind, confidence=1.0)
                    for content, kind in contents[start : start + 500]
                ]
            )
    return SyncHybridMemoryRuntime.open(path, scope=SCOPE, **options)


@pytest.mark.parametrize("language", ["default", "nordic"])
def test_short_words_and_numbers_are_not_crowded_out(tmp_path, language: str) -> None:
    """``AI`` must not drown among names on "Ai...", nor ``7`` among ``7000``."""
    fact = MemoryKind.FACT
    contents = [("AI används för triage.", fact), ("Ärende 7 gäller port 90.", fact)]
    contents += [(f"Aina {i} har semester.", fact) for i in range(300)]
    contents += [(f"Ärende {7000 + i} är stängt.", fact) for i in range(300)]
    contents += [(f"Portfolio {i} är klar.", fact) for i in range(300)]
    with _open(tmp_path, contents, language=language, candidate_budget=50) as runtime:
        for query, expected in (
            ("AI", "AI används"),
            ("ärende 7", "Ärende 7 gäller"),
            ("port", "Ärende 7 gäller"),
        ):
            hits = runtime.recall(SCOPE, query, limit=3)
            assert any(hit.memory.content.startswith(expected) for hit in hits), query


def test_word_forms_are_found_with_a_kind_filter_too(tmp_path) -> None:
    """The warm index covers the newest memories, not the newest of one kind."""
    wanted = {"rum": "Rummet är bokat.", "möten": "Mötet är flyttat."}
    contents = [(content, MemoryKind.PREFERENCE) for content in wanted.values()]
    contents += [(f"Gillar kaffe {i}.", MemoryKind.PREFERENCE) for i in range(60)]
    contents += [(f"Servern heter srv{i}.", MemoryKind.FACT) for i in range(120)]
    for budget in (100, 5_000):
        with _open(
            tmp_path / str(budget), contents, language="nordic", candidate_budget=budget
        ) as runtime:
            for query, expected in wanted.items():
                hits = runtime.recall(SCOPE, query, limit=3, kind=MemoryKind.PREFERENCE)
                found = [hit.memory.content for hit in hits]
                assert found[:1] == [expected], (budget, query)


def test_abstention_knows_the_word_forms(tmp_path) -> None:
    contents = [("Rummet ligger på plan två.", MemoryKind.FACT)]
    contents += [(f"Lunch {i} serveras tolv.", MemoryKind.FACT) for i in range(12)]
    with _open(tmp_path, contents, language="nordic") as runtime:
        for query, answered in (
            ("rum", True),
            ("var är rummen", True),
            ("vad heter kungens katt", False),
        ):
            response = runtime.recall_with_plan(
                SCOPE, query, abstention=AbstentionConfig()
            )
            assert response.abstained is not answered, query


def test_a_saved_index_from_an_older_stemmer_is_built_again(tmp_path) -> None:
    path = tmp_path / "index.db"
    with SyncAgentMemory.open(tmp_path / "m.db", scope=SCOPE) as memory:
        record = memory.remember("Mötena hålls på torsdagar.")
    with ScopedFTSIndex(SCOPE, db_path=path, language="nordic") as index:
        index.rebuild([record])
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE fts_memories SET content = 'möten håll torsdag'")
        connection.execute("PRAGMA user_version = 0")  # as version 7.4.0 left it
    with ScopedFTSIndex(SCOPE, db_path=path, language="nordic") as index:
        assert [match.memory_id for match in index.search(SCOPE, "möte")] == [record.id]


@pytest.mark.asyncio
async def test_a_wrong_language_is_refused_without_a_query(database: str) -> None:
    async with await AgentMemory.open(database, scope=SCOPE) as memory:
        with pytest.raises(ValueError, match="language"):
            await compile_context(
                memory,
                SCOPE,
                config=CacheStableContextConfig(),
                language="klingon",
            )

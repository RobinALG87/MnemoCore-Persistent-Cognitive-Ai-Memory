"""The Nordic search profile: word forms, and the way to switch it on."""

from __future__ import annotations

import itertools
import json

import pytest

from benchmarks.nordic_word_forms import DIFFERENT_WORDS, FRESH_WORDS, SAME_WORD
from mnemocore.agent_memory import MemoryScope, SyncAgentMemory
from mnemocore.cli.v3_cli import main as cli_main
from mnemocore.hybrid import SyncHybridMemoryRuntime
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


def test_every_lookup_prefix_begins_the_word_forms_it_stands_for() -> None:
    index = ScopedFTSIndex(SCOPE, language="nordic")
    groups = [*SAME_WORD["sv"], *SAME_WORD["no"], *FRESH_WORDS["no"]]
    for group in groups:
        for query in group:
            prefixes = index.lookup_prefixes(query)
            if not prefixes:
                continue  # a stop-word form such as "kunde"
            for form in group:
                if stem_nordic_token(form) == stem_nordic_token(query):
                    assert form.startswith(prefixes[0]), (query, form, prefixes)
    index.close()
    default = ScopedFTSIndex(SCOPE)
    assert default.lookup_prefixes("mötet") == ()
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

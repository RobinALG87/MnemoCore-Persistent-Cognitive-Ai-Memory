"""What a search of a large scope keeps from the store, and when it lets go of it."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryWrite,
    SyncAgentMemory,
    sqlite_store,
    utc_now,
)
from mnemocore.hybrid import SyncHybridMemoryRuntime
from mnemocore.hybrid import runtime as runtime_module

SCOPE = MemoryScope(user_id="u", agent_id="a")
BUDGET = 4
SECRET = "The zanzibar vault code is heliotrope."
QUESTION = "zanzibar heliotrope"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


@pytest.fixture
def old(db: Path) -> MemoryRecord:
    """A memory that is too old for the in-memory index."""
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        record = memory.remember(
            SECRET, kind=MemoryKind.FACT, metadata={"recall_keywords": ["safe"]}
        )
        memory.remember_many(
            [
                MemoryWrite(
                    content=f"Routine entry {n}.", kind=MemoryKind.FACT, confidence=1.0
                )
                for n in range(BUDGET)
            ]
        )
    return record


@pytest.fixture
def runtime(db: Path, old: MemoryRecord) -> Iterator[SyncHybridMemoryRuntime]:
    with SyncHybridMemoryRuntime.open(
        db, scope=SCOPE, candidate_budget=BUDGET
    ) as opened:
        yield opened


@pytest.fixture
def lookups(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict[str, Any]]]:
    """Note the options of every read of the store's index and of its keywords."""
    seen: dict[str, list[dict[str, Any]]] = {"search": [], "keywords": []}

    def noting(kind: str, real: Callable[..., Any]) -> Callable[..., Any]:
        def note(*args: Any, **options: Any) -> Any:
            seen[kind].append(options)
            return real(*args, **options)

        return note

    for kind, name in (
        ("search", "_lexical_candidates"),
        ("keywords", "_recall_keyword_ids"),
    ):
        monkeypatch.setattr(
            sqlite_store, name, noting(kind, getattr(sqlite_store, name))
        )
    return seen


def _ask(runtime: SyncHybridMemoryRuntime, question: str = QUESTION) -> list[str]:
    """Search as the MCP tool does, with the hints about later changes."""

    async def both() -> list[str]:
        inner = runtime._runtime
        response = await inner.recall_multi_query(SCOPE, question, limit=3)
        later = await inner.find_later(SCOPE, question, response)
        return [
            *(hit.memory.content for hit in response.results),
            *(item.memory.content for item in later),
        ]

    return runtime._memory._run(both)


def test_a_question_reads_the_store_once(
    runtime: SyncHybridMemoryRuntime, lookups: dict[str, list[dict[str, Any]]]
) -> None:
    assert SECRET in _ask(runtime)
    assert SECRET in _ask(runtime)
    assert SECRET in _ask(runtime, "where is the safe")

    assert len(lookups["search"]) == 2
    assert len(lookups["keywords"]) == 1


@pytest.mark.parametrize("change", ["forget", "erase", "supersede", "quarantine"])
@pytest.mark.parametrize("by", ["this connection", "another one"])
def test_a_text_that_is_gone_is_not_kept(
    db: Path,
    old: MemoryRecord,
    runtime: SyncHybridMemoryRuntime,
    change: str,
    by: str,
) -> None:
    assert SECRET in _ask(runtime)

    def apply(memory: SyncAgentMemory) -> None:
        if change == "supersede":
            memory.supersede(
                old.id,
                "The zanzibar vault code is mauve.",
                effective_at=utc_now().isoformat(),
            )
        elif change == "erase":
            memory.erase([old.id])
        elif change == "quarantine":
            memory.quarantine(old.id, reason="doubt")
        else:
            memory.forget(old.id)

    if by == "this connection":
        apply(runtime._memory)
    else:
        with SyncAgentMemory.open(db, scope=SCOPE) as memory:
            apply(memory)

    assert SECRET not in _ask(runtime)
    kept = runtime._runtime._stored_matches.records.values()
    assert SECRET not in {record.content for found in kept for record in found}


def test_what_changes_during_the_search_is_not_kept(
    db: Path, runtime: SyncHybridMemoryRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    inner = runtime._runtime
    real = sqlite_store._lexical_candidates

    def moved_on(*args: Any, **options: Any) -> Any:
        found = real(*args, **options)
        inner._cache_epoch += 1  # As if another search had refreshed the cache.
        return found

    monkeypatch.setattr(sqlite_store, "_lexical_candidates", moved_on)
    _ask(runtime)

    assert not inner._stored_matches.records


def test_few_answers_are_kept(runtime: SyncHybridMemoryRuntime) -> None:
    for number in range(runtime_module._MAX_STORED_MATCHES + 5):
        _ask(runtime, f"zanzibar question{number}")

    kept = runtime._runtime._stored_matches.records
    assert len(kept) == runtime_module._MAX_STORED_MATCHES


def test_closing_lets_go_of_everything(db: Path, old: MemoryRecord) -> None:
    runtime = SyncHybridMemoryRuntime.open(db, scope=SCOPE, candidate_budget=BUDGET)
    _ask(runtime)
    matches = runtime._runtime._stored_matches
    assert matches.records and matches.keyword_ids
    runtime.close()
    assert not matches.records and not matches.keyword_ids


def test_with_many_keyword_memories_each_search_reads_them(
    runtime: SyncHybridMemoryRuntime,
    lookups: dict[str, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime_module, "_MAX_KEYWORD_IDS", 0)

    assert SECRET in _ask(runtime, "where is the safe")
    assert lookups["search"][0].get("keyword_ids") is None


def test_a_replaced_search_method_gets_only_the_options_it_knows(
    runtime: SyncHybridMemoryRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store of another kind, or a wrapper, may not take ``keyword_ids``."""
    asked: list[list[str]] = []
    store = runtime._memory._client._store
    real = store.lexical_candidates  # type: ignore[attr-defined]

    async def older(scope: MemoryScope, terms: Any, **options: Any) -> Any:
        asked.append(sorted(options))
        return await real(scope, terms, **options)

    monkeypatch.setattr(store, "lexical_candidates", older)

    assert SECRET in _ask(runtime)
    assert asked == [["kind", "limit", "prefixes", "status"]]

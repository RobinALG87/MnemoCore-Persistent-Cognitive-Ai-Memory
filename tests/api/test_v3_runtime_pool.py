"""The warm runtimes behind ``POST /v3/memories/recall``."""

from __future__ import annotations

import asyncio
import gc
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryScope,
    SyncAgentMemory,
)
from mnemocore.agent_memory.models import utc_now
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.api import v3_app
from mnemocore.api.routes.v3_memories import router as v3_memories_router
from mnemocore.api.runtime_pool import DEFAULT_MAX_WARM_SCOPES, WarmRuntimePool
from mnemocore.api.v3_app import create_v3_app
from mnemocore.hybrid import HybridMemoryRuntime
from mnemocore.hybrid.contracts import ExactScopeError


class _AllowAll:
    async def authorize(self, request: Any, scope: MemoryScope) -> bool:
        return True


def _ids(**overrides: Any) -> dict[str, Any]:
    return {
        "tenant_id": "tenant-a",
        "user_id": "user-a",
        "agent_id": "agent-a",
        "project_id": "project-a",
        **overrides,
    }


def _scope(**overrides: Any) -> MemoryScope:
    return MemoryScope(**_ids(**overrides))


def _app(path: Path, **options: Any) -> FastAPI:
    return create_v3_app(path, scope_authorizer=_AllowAll(), **options)


def _recall(client: TestClient, query: str, **overrides: Any) -> dict[str, Any]:
    response = client.post(
        "/v3/memories/recall", json={**_ids(**overrides), "query": query}
    )
    assert response.status_code == 200, response.text
    return response.json()


def _found(client: TestClient, query: str, **overrides: Any) -> list[str]:
    return [
        hit["memory"]["content"]
        for hit in _recall(client, query, **overrides)["results"]
    ]


def _write(client: TestClient, content: str, **overrides: Any) -> str:
    response = client.post(
        "/v3/memories", json={**_ids(**overrides), "content": content, "kind": "fact"}
    )
    assert response.status_code == 201, response.text
    return response.json()["memory"]["id"]


def _is_closed(runtime: HybridMemoryRuntime) -> bool:
    return runtime._memory._store._closed


@pytest.fixture
def used(monkeypatch: pytest.MonkeyPatch) -> list[HybridMemoryRuntime]:
    """Every runtime that a recall ran on, in order."""
    runtimes: list[HybridMemoryRuntime] = []
    recall_with_plan = HybridMemoryRuntime.recall_with_plan

    async def spy(self: HybridMemoryRuntime, *args: Any, **kwargs: Any) -> Any:
        runtimes.append(self)
        return await recall_with_plan(self, *args, **kwargs)

    monkeypatch.setattr(HybridMemoryRuntime, "recall_with_plan", spy)
    return runtimes


async def _prepare(path: Path, *scopes: MemoryScope) -> None:
    for scope in scopes:
        async with await AgentMemory.open(path, scope=scope) as memory:
            await memory.remember(f"note of {scope.tenant_id}", kind=MemoryKind.FACT)


def _borrow(pool: WarmRuntimePool, path: Path, scope: MemoryScope) -> Any:
    return pool.borrow(
        path,
        scope,
        lambda: HybridMemoryRuntime(
            AgentMemory(SQLiteMemoryStore(path), scope), scope=scope
        ),
    )


def _reachable_strings(root: object) -> Iterator[str]:
    """Every string that *root* still holds on to, modules and classes aside."""
    seen: set[int] = set()
    stack = [root]
    while stack:
        item = stack.pop()
        if id(item) in seen or isinstance(item, (type, type(sys))):
            continue
        seen.add(id(item))
        if isinstance(item, str):
            yield item
        else:
            stack.extend(gc.get_referents(item))


@pytest.mark.parametrize("bad", [-1, True, "4", 2.0, None])
def test_max_warm_scopes_must_be_a_count(tmp_path: Path, bad: Any) -> None:
    with pytest.raises(ValueError, match="max_warm_scopes"):
        _app(tmp_path / "db.sqlite", max_warm_scopes=bad)


def test_recalls_of_one_scope_share_a_runtime_until_shutdown(
    tmp_path: Path, used: list[HybridMemoryRuntime]
) -> None:
    assert DEFAULT_MAX_WARM_SCOPES == 8
    with TestClient(_app(tmp_path / "db.sqlite")) as client:
        _write(client, "The deployment freeze starts Monday.")
        for _ in range(3):
            assert _found(client, "deployment freeze")
        assert len(used) == 3 and len(set(map(id, used))) == 1
        assert not _is_closed(used[0])
    assert _is_closed(used[0])


def test_zero_warm_scopes_opens_and_closes_one_for_every_recall(
    tmp_path: Path, used: list[HybridMemoryRuntime]
) -> None:
    with TestClient(_app(tmp_path / "db.sqlite", max_warm_scopes=0)) as client:
        _write(client, "The deployment freeze starts Monday.")
        for _ in range(3):
            assert _found(client, "deployment freeze")
            assert _is_closed(used[-1])
    assert len(set(map(id, used))) == 3


def test_router_without_the_app_factory_still_recalls(
    tmp_path: Path, used: list[HybridMemoryRuntime]
) -> None:
    app = FastAPI()
    app.state.v3_sqlite_path = tmp_path / "db.sqlite"
    app.state.v3_scope_authorizer = _AllowAll()
    app.include_router(v3_memories_router)
    client = TestClient(app)
    _write(client, "Standalone router note")
    assert _found(client, "standalone router") == ["Standalone router note"]
    assert _is_closed(used[0])


def test_warm_answers_equal_cold_ones_with_every_warning(tmp_path: Path) -> None:
    """``weak_match``, dropped periods and source verdicts survive the pool."""
    path = tmp_path / "db.sqlite"
    with SyncAgentMemory.open(path, scope=_scope()) as memory:
        source = memory.remember(
            "The release train leaves on Tuesday.", kind=MemoryKind.FACT
        )
        memory.remember_derived(
            "Summary: release train on Tuesday.",
            source_memory_ids=[source.id],
            kind=MemoryKind.SUMMARY,
        )
        memory.supersede(
            source.id,
            "The release train leaves on Friday.",
            effective_at=utc_now().isoformat(),
        )
        for number in range(12):
            memory.remember(
                f"Harbour log entry {number}: calm sea", kind=MemoryKind.FACT
            )
    queries = [
        "when does the release train leave",
        "harbour log entry 7",
        "zebra quartz telescope train",
        "what did we write about the release train in March 1999",
    ]
    with (
        TestClient(_app(path)) as warm,
        TestClient(_app(path, max_warm_scopes=0)) as cold,
    ):
        answers = []
        for query in [*queries, *queries]:
            answer, expected = _recall(warm, query), _recall(cold, query)
            for hit, wanted in zip(answer["results"], expected["results"], strict=True):
                # Scores fade with age, so the two calls differ by a hair.
                assert hit.pop("score") == pytest.approx(wanted.pop("score"), abs=1e-4)
                hit.pop("score_components"), wanted.pop("score_components")
            assert answer == expected
            answers.append(answer)
    assert answers[4:] == answers[:4]
    assert any(answer.get("weak_match") for answer in answers)
    assert any(answer.get("time_window_dropped") for answer in answers)
    assert any(
        hit["memory"].get("stale_source_ids") == [source.id]
        for hit in answers[4]["results"]
    )


def test_two_scopes_never_share_anything(
    tmp_path: Path, used: list[HybridMemoryRuntime]
) -> None:
    others = [
        _ids(),
        _ids(tenant_id="tenant-b"),
        _ids(user_id="user-b"),
        _ids(agent_id="agent-b"),
        _ids(project_id=None),
        _ids(session_id="session-a"),
    ]
    with TestClient(_app(tmp_path / "db.sqlite")) as client:
        for number, ids in enumerate(others):
            _write(client, f"shared word secret{number}", **ids)
        for _ in range(2):
            for number, ids in enumerate(others):
                assert _found(client, "shared word secret", **ids) == [
                    f"shared word secret{number}"
                ]
        by_scope = used[: len(others)]
        assert used[len(others) :] == by_scope
        for field in ("_memory", "_fts_index", "_vector_cache", "_graph_index"):
            assert len({id(getattr(r, field)) for r in by_scope}) == len(others)
        for number, runtime in enumerate(by_scope):
            secrets = {s for s in _reachable_strings(runtime) if "secret" in s}
            assert not any(
                f"secret{other}" in text
                for text in secrets
                for other in range(len(others))
                if other != number
            )


async def test_a_lent_runtime_refuses_another_scope(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    await _prepare(path, _scope(), _scope(tenant_id="tenant-b"))
    pool = WarmRuntimePool()
    async with _borrow(pool, path, _scope()) as runtime:
        with pytest.raises(ExactScopeError):
            await runtime.recall_with_plan(_scope(tenant_id="tenant-b"), "note")
    await pool.close_all()


def test_another_database_gets_its_own_runtime(tmp_path: Path) -> None:
    app = _app(tmp_path / "one.sqlite")
    with TestClient(app) as client:
        _write(client, "note in database one")
        assert _found(client, "note in database") == ["note in database one"]
        app.state.v3_sqlite_path = tmp_path / "two.sqlite"
        assert _found(client, "note in database") == []


def test_writes_and_lifecycle_changes_show_at_once(
    tmp_path: Path, used: list[HybridMemoryRuntime]
) -> None:
    path = tmp_path / "db.sqlite"
    with TestClient(_app(path)) as client:
        first = _write(client, "The launch code is ORION.")
        assert _found(client, "launch code") == ["The launch code is ORION."]

        second = _write(client, "The canary token is NEBULA.")
        assert "The canary token is NEBULA." in _found(client, "canary token")

        response = client.post(
            f"/v3/memories/{first}/supersede",
            json={**_ids(), "content": "The launch code is VEGA."},
        )
        assert response.status_code == 201
        replacement = response.json()["memory"]["id"]
        found = _found(client, "launch code")
        assert "The launch code is VEGA." in found
        assert "The launch code is ORION." not in found

        client.delete(f"/v3/memories/{second}", params=_ids())
        assert "The canary token is NEBULA." not in _found(client, "canary token")

        with SyncAgentMemory.open(path, scope=_scope()) as memory:
            memory.quarantine(replacement, reason="audit")
            assert _found(client, "launch code") == []
            memory.restore(replacement, reason="cleared")
            assert _found(client, "launch code") == ["The launch code is VEGA."]
    assert len(set(map(id, used))) == 1


_ERASE = """
import sys
from mnemocore.agent_memory import MemoryScope, SyncAgentMemory
path, memory_id, *ids = sys.argv[1:]
names = ("tenant_id", "user_id", "agent_id", "project_id")
with SyncAgentMemory.open(path, scope=MemoryScope(**dict(zip(names, ids)))) as memory:
    assert memory.erase([memory_id], cascade=True).erased_count == 1
"""


def test_what_another_process_erases_is_gone_at_once_and_from_memory(
    tmp_path: Path, used: list[HybridMemoryRuntime]
) -> None:
    path = tmp_path / "db.sqlite"
    app = _app(path)
    with TestClient(app) as client:
        for number in range(8):
            _write(client, f"ordinary note {number}")
        doomed = _write(client, "the canary lives in Canary Street")
        assert "the canary lives in Canary Street" in _found(client, "canary street")
        pool = app.state.v3_runtime_pool
        assert any("Canary Street" in text for text in _reachable_strings(pool))

        subprocess.run(
            [sys.executable, "-c", _ERASE, str(path), doomed, *_ids().values()],
            check=True,
            timeout=60,
        )

        # Any recall in the scope takes the erasure in, not only one about it.
        assert _found(client, "ordinary note 3")
        assert not any("Canary Street" in text for text in _reachable_strings(pool))
        assert not any("anary" in text for text in _found(client, "canary street"))
    assert len(set(map(id, used))) == 1


async def test_idle_runtimes_are_dropped_with_their_text(tmp_path: Path) -> None:
    path, scope = tmp_path / "db.sqlite", _scope()
    await _prepare(path, scope)
    pool = WarmRuntimePool()
    async with _borrow(pool, path, scope) as runtime:
        assert (await runtime.recall_with_plan(scope, "note")).results
    await pool.close_idle(60)
    assert not _is_closed(runtime)
    await pool.close_idle(0)
    assert _is_closed(runtime)
    assert not any("note of" in text for text in _reachable_strings(pool))


def test_the_app_drops_idle_runtimes_by_itself(
    tmp_path: Path, used: list[HybridMemoryRuntime], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(v3_app, "_WARM_IDLE_SECONDS", 0.0)
    monkeypatch.setattr(v3_app, "_WARM_CHECK_SECONDS", 0.01)
    closed = threading.Event()
    close = HybridMemoryRuntime.close

    async def watched(self: HybridMemoryRuntime) -> None:
        await close(self)
        if used and self is used[0]:
            closed.set()

    monkeypatch.setattr(HybridMemoryRuntime, "close", watched)
    with TestClient(_app(tmp_path / "db.sqlite")) as client:
        _write(client, "note")
        assert _found(client, "note") == ["note"]
        assert closed.wait(10)
        assert _found(client, "note") == ["note"]


def test_a_mounted_app_keeps_nothing_in_memory(
    tmp_path: Path, used: list[HybridMemoryRuntime]
) -> None:
    """Nobody runs the lifespan of a mounted app, so nobody would drop its scopes."""
    app, outer = _app(tmp_path / "db.sqlite"), FastAPI()
    outer.mount("/memory", app)
    with TestClient(outer) as client:
        body = {**_ids(), "content": "the canary lives in Canary Street"}
        assert client.post("/memory/v3/memories", json=body).status_code == 201
        response = client.post(
            "/memory/v3/memories/recall", json={**_ids(), "query": "canary"}
        )
        assert len(response.json()["results"]) == 1
        assert _is_closed(used[0])
        assert not any("Canary Street" in s for s in _reachable_strings(app.state))


def test_a_newer_schema_is_refused_while_the_scope_is_warm(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    with TestClient(_app(path)) as client:
        _write(client, "note")
        assert _found(client, "note") == ["note"]
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA user_version=99")
        connection.close()
        response = client.post("/v3/memories/recall", json={**_ids(), "query": "note"})
        assert response.status_code == 503
        assert "unsupported schema version 99" in response.json()["detail"]


async def test_the_least_recently_used_scope_makes_room(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    scopes = [_scope(tenant_id=f"tenant-{number}") for number in range(3)]
    await _prepare(path, *scopes)
    pool = WarmRuntimePool(2)
    lent = []
    for scope in (scopes[0], scopes[1], scopes[0], scopes[2]):
        async with _borrow(pool, path, scope) as runtime:
            lent.append(runtime)
    assert lent[2] is lent[0]
    assert [_is_closed(runtime) for runtime in lent] == [False, True, False, False]
    await pool.close_all()
    assert all(map(_is_closed, lent))


@pytest.mark.parametrize("how", ["evict", "close_all"])
async def test_a_runtime_in_use_is_closed_by_its_last_user(
    tmp_path: Path, how: str
) -> None:
    path, scope, other = tmp_path / "db.sqlite", _scope(), _scope(tenant_id="other")
    await _prepare(path, scope, other)
    pool = WarmRuntimePool(1)
    async with _borrow(pool, path, scope) as first:
        async with _borrow(pool, path, scope) as second:
            assert second is first
            if how == "evict":
                async with _borrow(pool, path, other):
                    pass
            else:
                await pool.close_all()
            async with _borrow(pool, path, scope) as newer:
                assert newer is not first
        assert not _is_closed(first)
        assert (await first.recall_with_plan(scope, "note")).results
    assert _is_closed(first)
    await pool.close_all()
    assert _is_closed(newer)


async def test_many_recalls_under_eviction_and_writes_all_answer(
    tmp_path: Path,
) -> None:
    """More scopes at once than may stay warm, while others write and close."""
    path = tmp_path / "db.sqlite"
    scopes = [_scope(tenant_id=f"tenant-{number}") for number in range(5)]
    await _prepare(path, *scopes)
    pool = WarmRuntimePool(2)
    lent: list[HybridMemoryRuntime] = []

    async def read(scope: MemoryScope) -> bool:
        async with _borrow(pool, path, scope) as runtime:
            lent.append(runtime)
            hits = (await runtime.recall_with_plan(scope, "note")).results
            return bool(hits) and all(hit.memory.scope == scope for hit in hits)

    async def write(scope: MemoryScope, number: int) -> bool:
        async with await AgentMemory.open(path, scope=scope) as memory:
            record = await memory.remember(f"note marker{number}", kind=MemoryKind.FACT)
        async with _borrow(pool, path, scope) as runtime:
            lent.append(runtime)
            hits = (await runtime.recall_with_plan(scope, f"marker{number}")).results
            return record.id in {hit.memory.id for hit in hits}

    jobs = [read(scope) for scope in scopes * 4]
    jobs += [write(scopes[number % 5], number) for number in range(10)]
    answers = asyncio.gather(*jobs)
    for _ in range(3):
        await asyncio.sleep(0.01)
        await pool.close_idle(0)
    assert all(await answers)
    await pool.close_all()
    assert all(map(_is_closed, lent))


async def test_a_cancelled_close_all_closes_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "db.sqlite"
    scopes = [_scope(tenant_id=f"tenant-{number}") for number in range(4)]
    await _prepare(path, *scopes)
    pool, lent = WarmRuntimePool(), []
    for scope in scopes:
        async with _borrow(pool, path, scope) as runtime:
            lent.append(runtime)
    started = asyncio.Event()

    async def hang() -> None:
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(lent[1], "close", hang)
    closing = asyncio.create_task(pool.close_all())
    await started.wait()
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    assert [_is_closed(runtime) for runtime in lent] == [True, False, True, True]
    await SQLiteMemoryStore.close(lent[1]._memory._store)


async def test_one_failing_close_does_not_stop_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "db.sqlite"
    scopes = [_scope(tenant_id=f"tenant-{number}") for number in range(2)]
    await _prepare(path, *scopes)
    pool, lent = WarmRuntimePool(), []
    for scope in scopes:
        async with _borrow(pool, path, scope) as runtime:
            lent.append(runtime)

    async def fail() -> None:
        raise OSError("disk gone")

    monkeypatch.setattr(lent[0], "close", fail)
    await pool.close_all()
    assert _is_closed(lent[1])
    assert "Failed to close a warm runtime" in caplog.text
    await SQLiteMemoryStore.close(lent[0]._memory._store)


async def test_a_cancelled_request_leaves_the_runtime_usable(tmp_path: Path) -> None:
    path, scope = tmp_path / "db.sqlite", _scope()
    await _prepare(path, scope)
    pool, lent = WarmRuntimePool(), []

    async def request() -> int:
        async with _borrow(pool, path, scope) as runtime:
            lent.append(runtime)
            return len((await runtime.recall_with_plan(scope, "note")).results)

    for delay in (0, 0.001, 0.005, 0.02):
        task = asyncio.create_task(request())
        await asyncio.sleep(delay)
        task.cancel()
        await asyncio.wait([task])
    assert await request() == 1
    assert len(set(map(id, lent))) == 1
    await pool.close_all()
    assert _is_closed(lent[0])


async def test_a_runtime_that_failed_is_not_lent_again(tmp_path: Path) -> None:
    path, scope = tmp_path / "db.sqlite", _scope()
    await _prepare(path, scope)
    pool = WarmRuntimePool()
    with pytest.raises(RuntimeError, match="broken"):
        async with _borrow(pool, path, scope) as first:
            raise RuntimeError("broken")
    assert _is_closed(first)
    async with _borrow(pool, path, scope) as second:
        assert second is not first
        assert (await second.recall_with_plan(scope, "note")).results
    await pool.close_all()


def test_event_loops_in_several_threads_can_use_one_app(tmp_path: Path) -> None:
    """A TestClient without a lifespan brings a new event loop for every call."""
    app = _app(tmp_path / "db.sqlite")
    answers: list[list[str]] = []

    def ask() -> None:
        client = TestClient(app)
        for _ in range(5):
            answers.append(_found(client, "note for every loop"))

    with TestClient(app) as running:
        _write(running, "note for every loop")
        threads = [threading.Thread(target=ask, daemon=True) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(15)
        assert answers == [["note for every loop"]] * 20

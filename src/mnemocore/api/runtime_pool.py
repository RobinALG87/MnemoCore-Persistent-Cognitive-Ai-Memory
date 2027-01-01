"""Warm search runtimes for the HTTP API, one per exact scope."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from mnemocore.agent_memory import MemoryScope
from mnemocore.hybrid import HybridMemoryRuntime

logger = logging.getLogger(__name__)

# About 29 MB each for a scope of 5,000 memories.
DEFAULT_MAX_WARM_SCOPES = 8


@dataclass(slots=True)
class _Entry:
    runtime: HybridMemoryRuntime
    loop: asyncio.AbstractEventLoop
    borrowed_at: float = 0.0
    users: int = 0
    retired: bool = False


async def _close_runtimes(runtimes: list[HybridMemoryRuntime]) -> None:
    """Close every one of *runtimes*, also when one fails or is cancelled."""
    interrupted: BaseException | None = None
    for runtime in runtimes:
        try:
            await runtime.close()
        except Exception:
            logger.warning("Failed to close a warm runtime", exc_info=True)
        except BaseException as error:
            interrupted = error
    if interrupted is not None:
        raise interrupted


class WarmRuntimePool:
    """Keep the runtimes of the *max_scopes* latest used scopes open.

    A runtime builds its search index at the first recall, which is most of what
    a recall costs. It reads the scope's change marker before every later one, so
    what any process writes, forgets or erases shows at once.

    A runtime that leaves the pool while requests use it is closed by the last of
    them. With *max_scopes* 0 that is every runtime, after its one request.
    """

    def __init__(self, max_scopes: int = DEFAULT_MAX_WARM_SCOPES) -> None:
        self._max_scopes = max_scopes
        # Never held across an await. Threads that each run an event loop can
        # share one app.
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[Path, MemoryScope], _Entry] = OrderedDict()

    @asynccontextmanager
    async def borrow(
        self,
        path: Path,
        scope: MemoryScope,
        new_runtime: Callable[[], HybridMemoryRuntime],
    ) -> AsyncIterator[HybridMemoryRuntime]:
        """Lend the runtime of *scope* in the database at *path*.

        *new_runtime* makes one when none is warm. It must not do any I/O.
        """
        key, loop = (path, scope), asyncio.get_running_loop()
        unused: list[HybridMemoryRuntime] = []
        with self._lock:
            entry = self._entries.get(key)
            # The locks inside a runtime belong to the event loop it ran in.
            if entry is None or entry.loop is not loop:
                fresh = _Entry(new_runtime(), loop)
                if entry is not None:
                    unused += self._retire(entry)
                entry = self._entries[key] = fresh
            entry.users += 1
            entry.borrowed_at = time.monotonic()
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_scopes:
                unused += self._retire(self._entries.popitem(last=False)[1])
        try:
            await _close_runtimes(unused)
            yield entry.runtime
        except Exception:
            # Whatever broke, the next request starts with a new runtime.
            with self._lock:
                entry.retired = True
                if self._entries.get(key) is entry:
                    del self._entries[key]
            raise
        finally:
            with self._lock:
                entry.users -= 1
                last = entry.retired and not entry.users
            if last:
                await _close_runtimes([entry.runtime])

    @staticmethod
    def _retire(entry: _Entry) -> list[HybridMemoryRuntime]:
        """Mark *entry*, just taken out, and return its runtime if nobody uses it."""
        entry.retired = True
        return [] if entry.users else [entry.runtime]

    async def close_idle(self, seconds: float) -> None:
        """Close the runtimes that were last borrowed at least *seconds* ago."""
        limit = time.monotonic() - seconds
        unused: list[HybridMemoryRuntime] = []
        with self._lock:
            for key, entry in list(self._entries.items()):
                if entry.borrowed_at <= limit:
                    del self._entries[key]
                    unused += self._retire(entry)
        await _close_runtimes(unused)

    async def close_all(self) -> None:
        """Close every runtime; one in use is closed when its requests are done."""
        await self.close_idle(0.0)

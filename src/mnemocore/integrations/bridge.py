"""Shared, policy-controlled bridge used by framework adapters."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional

from ..agent_memory import (
    AgentMemory,
    MemoryKind,
    MemorySession,
    MemoryWrite,
    StorageError,
    ValidationError,
)

logger = logging.getLogger(__name__)


class IntegrationError(ValidationError):
    """Raised when an adapter request violates its local integration policy."""


@dataclass(frozen=True, slots=True)
class IntegrationPolicy:
    """Small guardrail set shared by all adapters."""

    max_context_tokens: int = 1200
    include_ancestors: bool = True
    allow_writes: bool = True

    def __post_init__(self) -> None:
        if (
            not isinstance(self.max_context_tokens, int)
            or isinstance(self.max_context_tokens, bool)
            or not 1 <= self.max_context_tokens <= 100_000
        ):
            raise IntegrationError("max_context_tokens must be between 1 and 100000")
        if not isinstance(self.include_ancestors, bool):
            raise IntegrationError("include_ancestors must be a boolean")
        if not isinstance(self.allow_writes, bool):
            raise IntegrationError("allow_writes must be a boolean")


_FLUSH_SCAN_PAGE_SIZE = 1000


@dataclass(frozen=True, slots=True)
class CompactionFlushReceipt:
    """Outcome receipt for a bounded, zero-LLM pre-compaction transcript flush."""

    flush_id: str
    mode: str  # "direct_write" | "assisted_queue"
    written_ids: tuple[str, ...]
    queued_proposal_ids: tuple[str, ...]
    skipped_duplicate: bool
    truncated_items: int
    elapsed_ms: float
    timed_out: bool


class AgentMemoryBridge:
    """Framework-neutral async facade with one enforced integration policy."""

    def __init__(
        self,
        memory: AgentMemory,
        *,
        policy: Optional[IntegrationPolicy] = None,
    ) -> None:
        self.memory = memory
        self.policy = policy or IntegrationPolicy()

    async def context(
        self,
        query: str,
        *,
        token_budget: Optional[int] = None,
        include_ancestors: Optional[bool] = None,
    ) -> Any:
        budget = (
            self.policy.max_context_tokens if token_budget is None else token_budget
        )
        if not isinstance(budget, int) or isinstance(budget, bool):
            raise IntegrationError("token_budget must be an integer")
        if not 1 <= budget <= self.policy.max_context_tokens:
            raise IntegrationError(
                f"token_budget must be between 1 and {self.policy.max_context_tokens}"
            )
        if include_ancestors is not None:
            if not isinstance(include_ancestors, bool):
                raise IntegrationError("include_ancestors must be a boolean")
            if include_ancestors and not self.policy.include_ancestors:
                raise IntegrationError(
                    "include_ancestors=True is disallowed by integration policy"
                )
        effective_include_ancestors = (
            self.policy.include_ancestors
            if include_ancestors is None
            else include_ancestors
        )
        try:
            return await self.memory.compile_context(
                query,
                token_budget=budget,
                include_ancestors=effective_include_ancestors,
            )
        except StorageError as exc:
            logger.error(
                "StorageError in AgentMemoryBridge.context: %s", exc, exc_info=exc
            )
            raise StorageError("storage backend unavailable") from None

    async def remember(
        self,
        content: str,
        *,
        kind: MemoryKind | str = MemoryKind.OBSERVATION,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Any:
        self._ensure_writes()
        normalized_kind = _normalize_kind(kind)
        kwargs: dict[str, Any] = {"kind": normalized_kind}
        if metadata is not None:
            kwargs["metadata"] = metadata
        try:
            return await self.memory.remember(content, **kwargs)
        except StorageError as exc:
            logger.error(
                "StorageError in AgentMemoryBridge.remember: %s", exc, exc_info=exc
            )
            raise StorageError("storage backend unavailable") from None

    async def observe(
        self, content: str, *, metadata: Optional[dict[str, Any]] = None
    ) -> Any:
        return await self.remember(
            content, kind=MemoryKind.OBSERVATION, metadata=metadata
        )

    async def finish(
        self,
        session: MemorySession,
        *,
        outcome: str = "success",
        reward: float = 0.0,
        notes: Optional[str] = None,
    ) -> Any:
        self._ensure_writes()
        if not isinstance(session, MemorySession):
            raise IntegrationError("session must be a MemorySession instance")
        if (
            not hasattr(self.memory, "_store")
            or session._store is not self.memory._store
        ):
            raise IntegrationError(
                "session does not belong to this bridge's memory store"
            )
        if not hasattr(self.memory, "_scope"):
            raise IntegrationError("bridge memory does not expose a scope")
        bridge_scope = self.memory._scope
        session_scope = session._scope
        if (
            session_scope.tenant_id != bridge_scope.tenant_id
            or session_scope.user_id != bridge_scope.user_id
            or session_scope.agent_id != bridge_scope.agent_id
            or session_scope.project_id != bridge_scope.project_id
        ):
            raise IntegrationError(
                "session scope does not match this bridge's memory scope"
            )
        try:
            return await session.finish(outcome=outcome, reward=reward, notes=notes)
        except StorageError as exc:
            logger.error(
                "StorageError in AgentMemoryBridge.finish: %s", exc, exc_info=exc
            )
            raise StorageError("storage backend unavailable") from None

    async def pre_compaction_flush(
        self,
        transcript: Sequence[str],
        *,
        flush_id: str,
        kind: MemoryKind | str = MemoryKind.OBSERVATION,
        max_items: int = 20,
        max_item_chars: int = 2000,
        deadline_s: float = 5.0,
        proposal_queue: Any | None = None,
    ) -> CompactionFlushReceipt:
        """Flush a bounded transcript before context compaction (zero LLM calls).

        - Requires either ``policy.allow_writes=True`` (atomic ``remember_many``)
          or an explicit ``proposal_queue`` (assisted review mode, zero direct writes).
        - Idempotent on ``flush_id`` within the bound exact scope.
        - Enforces ``max_items``, ``max_item_chars``, and shared ``deadline_s``.
        """
        if not isinstance(flush_id, str) or not flush_id.strip():
            raise IntegrationError("flush_id must be a non-empty string")
        if isinstance(transcript, (str, bytes)):
            raise IntegrationError("transcript must be a sequence of strings")
        if (
            isinstance(max_items, bool)
            or not isinstance(max_items, int)
            or max_items < 1
        ):
            raise IntegrationError("max_items must be a positive integer")
        if (
            isinstance(max_item_chars, bool)
            or not isinstance(max_item_chars, int)
            or max_item_chars < 1
        ):
            raise IntegrationError("max_item_chars must be a positive integer")
        if (
            isinstance(deadline_s, bool)
            or not isinstance(deadline_s, (int, float))
            or deadline_s <= 0
        ):
            raise IntegrationError("deadline_s must be a positive number")

        clean_flush_id = flush_id.strip()
        normalized_kind = _normalize_kind(kind)
        start = time.monotonic()
        deadline = start + float(deadline_s)

        non_blank = [
            item.strip()[:max_item_chars]
            for item in transcript
            if isinstance(item, str) and item.strip()
        ]
        bounded = non_blank[:max_items]
        truncated = max(0, len(non_blank) - len(bounded))

        # Assisted review path (no direct writes to memories table).
        if proposal_queue is not None:
            scope = self.memory._scope
            queued_ids: list[str] = []
            timed_out = False
            for idx, text in enumerate(bounded):
                if time.monotonic() > deadline:
                    timed_out = True
                    break
                # The queue is synchronous SQLite + file locking: keep it off
                # the event loop.
                prop = await asyncio.to_thread(
                    proposal_queue.submit,
                    scope,
                    content=text,
                    kind=normalized_kind,
                    metadata={
                        "compaction_flush_id": clean_flush_id,
                        "flush_index": idx,
                    },
                )
                queued_ids.append(prop.id)
            return CompactionFlushReceipt(
                flush_id=clean_flush_id,
                mode="assisted_queue",
                written_ids=(),
                queued_proposal_ids=tuple(queued_ids),
                skipped_duplicate=False,
                truncated_items=truncated,
                elapsed_ms=round((time.monotonic() - start) * 1000.0, 2),
                timed_out=timed_out,
            )

        self._ensure_writes()
        prior_matches_unsorted: list[Any] = []
        offset = 0
        while True:
            page = await self.memory.list(limit=_FLUSH_SCAN_PAGE_SIZE, offset=offset)
            prior_matches_unsorted.extend(
                rec
                for rec in page
                if rec.metadata.get("compaction_flush_id") == clean_flush_id
            )
            if len(page) < _FLUSH_SCAN_PAGE_SIZE:
                break
            offset += _FLUSH_SCAN_PAGE_SIZE
        prior_matches = sorted(
            prior_matches_unsorted,
            key=lambda r: int(r.metadata.get("flush_index", 0)),
        )
        prior_ids = tuple(rec.id for rec in prior_matches)
        if prior_ids:
            return CompactionFlushReceipt(
                flush_id=clean_flush_id,
                mode="direct_write",
                written_ids=prior_ids,
                queued_proposal_ids=(),
                skipped_duplicate=True,
                truncated_items=truncated,
                elapsed_ms=round((time.monotonic() - start) * 1000.0, 2),
                timed_out=False,
            )

        if time.monotonic() > deadline or not bounded:
            return CompactionFlushReceipt(
                flush_id=clean_flush_id,
                mode="direct_write",
                written_ids=(),
                queued_proposal_ids=(),
                skipped_duplicate=False,
                truncated_items=truncated,
                elapsed_ms=round((time.monotonic() - start) * 1000.0, 2),
                timed_out=time.monotonic() > deadline,
            )

        writes = [
            MemoryWrite(
                content=text,
                kind=normalized_kind,
                confidence=1.0,
                metadata={"compaction_flush_id": clean_flush_id, "flush_index": idx},
            )
            for idx, text in enumerate(bounded)
        ]
        created = await self.memory.remember_many(writes)
        return CompactionFlushReceipt(
            flush_id=clean_flush_id,
            mode="direct_write",
            written_ids=tuple(rec.id for rec in created),
            queued_proposal_ids=(),
            skipped_duplicate=False,
            truncated_items=truncated,
            elapsed_ms=round((time.monotonic() - start) * 1000.0, 2),
            timed_out=False,
        )

    def _ensure_writes(self) -> None:
        if not self.policy.allow_writes:
            raise IntegrationError("memory writes are disabled by integration policy")


def _normalize_kind(kind: MemoryKind | str) -> MemoryKind:
    try:
        return kind if isinstance(kind, MemoryKind) else MemoryKind(kind)
    except (TypeError, ValueError) as error:
        raise IntegrationError(f"unknown memory kind: {kind!r}") from error

"""Public asynchronous and explicit synchronous agent-memory clients."""

from __future__ import annotations

import asyncio
import builtins
import inspect
import threading
from collections.abc import Callable, Coroutine, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, TypeGuard, TypeVar
from uuid import uuid4

from .blocks import MemoryBlock
from .context import CONTEXT_LEVELS, compile_context_pack, holds_now
from .erasure import ErasureReceipt
from .errors import (
    AgentMemoryError,
    ClosedStoreError,
    ScopeError,
    StorageError,
    ValidationError,
)
from .hashchain import ChainVerificationResult, CommitmentVerificationResult
from .manifest import StoreManifest
from .models import (
    ContextPack,
    MemoryHistoryEntry,
    MemoryKind,
    MemoryReceipt,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    RecallResult,
    SourceRevision,
)
from .observation import MemoryInputObservations
from .provenance import (
    DownstreamBlastRadius,
    SourceTrust,
)
from .sqlite_relations import MemoryRelation
from .sqlite_revision import DEFAULT_MAX_LINEAGE_DEPTH, _validate_max_depth
from .sqlite_store import SQLiteMemoryStore
from .store import MemoryStore, MemoryWrite
from .utility import OutcomeSource, PrunePolicy, UtilityStats

if TYPE_CHECKING:
    from .admission import AdmissionFilter
    from .portable import ImportReport

_T = TypeVar("_T")


_PROPOSAL_ID_METADATA_KEY = "review_proposal_id"
_PROPOSAL_IDEMPOTENCY_PREFIX = "proposal:"
_ACTIVE_PROPOSAL_APPLIES_LOCK = threading.Lock()
_ACTIVE_PROPOSAL_APPLIES: dict[tuple[str, str], int] = {}


@contextmanager
def _authorize_proposal_apply(scope_key: str, proposal_id: str) -> Iterator[None]:
    """Internal guard allowing only ``PersistentProposalQueue`` to stamp proposal writes."""
    token = (scope_key, proposal_id)
    with _ACTIVE_PROPOSAL_APPLIES_LOCK:
        _ACTIVE_PROPOSAL_APPLIES[token] = _ACTIVE_PROPOSAL_APPLIES.get(token, 0) + 1
    try:
        yield
    finally:
        with _ACTIVE_PROPOSAL_APPLIES_LOCK:
            remaining = _ACTIVE_PROPOSAL_APPLIES.get(token, 0) - 1
            if remaining <= 0:
                _ACTIVE_PROPOSAL_APPLIES.pop(token, None)
            else:
                _ACTIVE_PROPOSAL_APPLIES[token] = remaining


def _is_proposal_apply_authorized(scope_key: str | None, proposal_id: Any) -> bool:
    if scope_key is None or not isinstance(proposal_id, str) or not proposal_id:
        return False
    with _ACTIVE_PROPOSAL_APPLIES_LOCK:
        return _ACTIVE_PROPOSAL_APPLIES.get((scope_key, proposal_id), 0) > 0


def _reject_caller_supplied_provenance(
    metadata: Optional[Mapping[str, Any]],
    *,
    operation: str,
    idempotency_key: Optional[str] = None,
    scope_key: Optional[str] = None,
) -> None:
    """Fail closed on caller-asserted provenance and proposal stamps.

    ``metadata['provenance']`` may only be minted server-side by
    ``remember_derived()`` or by a signing-key-verified bundle import.
    ``metadata['review_proposal_id']`` and ``proposal:*`` idempotency keys
    may only be minted by :class:`PersistentProposalQueue.apply`.
    """
    if isinstance(idempotency_key, str) and idempotency_key.startswith(
        _PROPOSAL_IDEMPOTENCY_PREFIX
    ):
        claimed_pid = idempotency_key[len(_PROPOSAL_IDEMPOTENCY_PREFIX) :]
        if not _is_proposal_apply_authorized(scope_key, claimed_pid):
            raise ValidationError(
                f"{operation}: idempotency_key prefix {_PROPOSAL_IDEMPOTENCY_PREFIX!r} "
                "is reserved for PersistentProposalQueue.apply()"
            )
    if metadata is None:
        return
    if not isinstance(metadata, Mapping):
        raise ValidationError(f"{operation}: metadata must be a mapping or None")
    if "provenance" in metadata:
        raise ValidationError(
            f"{operation}: caller-supplied metadata['provenance'] is not allowed; "
            "provenance is minted only via remember_derived() or a "
            "signing-key-verified bundle import"
        )
    if _PROPOSAL_ID_METADATA_KEY in metadata:
        claimed_pid = metadata.get(_PROPOSAL_ID_METADATA_KEY)
        expected_key = (
            f"{_PROPOSAL_IDEMPOTENCY_PREFIX}{claimed_pid}"
            if isinstance(claimed_pid, str)
            else None
        )
        if not (
            expected_key is not None
            and idempotency_key == expected_key
            and _is_proposal_apply_authorized(scope_key, claimed_pid)
        ):
            raise ValidationError(
                f"{operation}: caller-supplied metadata[{_PROPOSAL_ID_METADATA_KEY!r}] "
                "is reserved for PersistentProposalQueue.apply()"
            )


def _materialize_writes(
    writes: Sequence[MemoryWrite], *, operation: str, scope_key: Optional[str] = None
) -> tuple[MemoryWrite, ...]:
    if isinstance(writes, (str, bytes, Mapping)) or not isinstance(writes, Iterable):
        raise ValidationError(
            f"{operation}: writes must be a sequence of MemoryWrite instances"
        )
    materialized = tuple(writes)
    for write in materialized:
        if not isinstance(write, MemoryWrite):
            raise ValidationError(
                f"{operation}: writes must contain only MemoryWrite instances"
            )
        _reject_caller_supplied_provenance(
            write.metadata,
            operation=operation,
            idempotency_key=getattr(write, "idempotency_key", None),
            scope_key=scope_key,
        )
    return materialized


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """Whether *fn* accepts keyword argument *name* (or ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        param.kind is inspect.Parameter.VAR_KEYWORD
        or (
            param.name == name
            and param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        )
        for param in params
    )


async def _call_source_revisions(
    store: MemoryStore,
    scope: MemoryScope,
    memory_ids: Sequence[str],
    max_depth: int,
) -> dict[str, SourceRevision]:
    depth = _validate_max_depth(max_depth)
    fn: Any = store.source_revisions
    if _accepts_kwarg(fn, "max_depth"):
        result: dict[str, SourceRevision] = await fn(scope, memory_ids, max_depth=depth)
        return result
    if depth == DEFAULT_MAX_LINEAGE_DEPTH:
        result = await fn(scope, memory_ids)
        return result
    raise StorageError(
        "This memory store does not support max_depth on source_revisions()"
    )


async def _call_revalidate(
    store: MemoryStore,
    scope: MemoryScope,
    memory_id: str,
    reason: str,
    actor: str,
    max_depth: int,
) -> SourceRevision:
    depth = _validate_max_depth(max_depth)
    fn: Any = store.revalidate
    if _accepts_kwarg(fn, "max_depth"):
        result: SourceRevision = await fn(
            scope, memory_id, reason=reason, actor=actor, max_depth=depth
        )
        return result
    if depth == DEFAULT_MAX_LINEAGE_DEPTH:
        result = await fn(scope, memory_id, reason=reason, actor=actor)
        return result
    raise StorageError("This memory store does not support max_depth on revalidate()")


# The native read methods that ``compile_context_snapshot()`` re-implements
# inside one SQLite snapshot, captured at import time so a later override or
# patch is detected.
_NATIVE_SNAPSHOT_READS: tuple[tuple[str, Any], ...] = (
    ("recall", SQLiteMemoryStore.recall),
    ("source_revisions", SQLiteMemoryStore.source_revisions),
)


def _uses_native_snapshot_reads(store: MemoryStore) -> TypeGuard[SQLiteMemoryStore]:
    """Whether ``compile_context()`` may read through the single-snapshot path.

    The snapshot path does not call ``store.recall()`` or
    ``store.source_revisions()``. It is taken only for a
    :class:`SQLiteMemoryStore` whose two methods are the native ones, so a
    subclass, instance attribute or patch that overrides either of them is
    still honored through the per-call path instead of being bypassed.
    """
    if not isinstance(store, SQLiteMemoryStore):
        return False
    if not callable(getattr(store, "compile_context_snapshot", None)):
        return False
    for name, native in _NATIVE_SNAPSHOT_READS:
        bound = getattr(store, name, None)
        if (
            getattr(bound, "__self__", None) is not store
            or getattr(bound, "__func__", None) is not native
        ):
            return False
    return True


async def _compile_context(
    store: MemoryStore,
    scope: MemoryScope,
    query: str,
    *,
    token_budget: int,
    include_ancestors: bool,
) -> ContextPack:
    """Recall every context level and pack it with source-revision verdicts.

    For a :class:`SQLiteMemoryStore` with native ``recall`` and
    ``source_revisions``, all five recall levels and their verdicts are read
    inside one SQLite read snapshot. Any other store, including a subclass
    that overrides either method, is read through those methods. A custom
    store without ``source_revisions`` compiles without verdicts and the pack
    reports ``source_revisions_checked=False`` (see
    :func:`_recall_source_revisions`).
    """
    if _uses_native_snapshot_reads(store):
        results_by_level, revisions = await store.compile_context_snapshot(
            scope, query, include_ancestors=include_ancestors
        )
        return compile_context_pack(
            query,
            token_budget=token_budget,
            results_by_level=results_by_level,
            source_revisions=revisions,
        )
    results_by_level = {}
    for level, kinds in CONTEXT_LEVELS:
        results_by_level[level] = await store.recall(
            scope,
            query,
            kinds=kinds,
            limit=10,
            include_ancestors=include_ancestors,
        )
    return compile_context_pack(
        query,
        token_budget=token_budget,
        results_by_level=results_by_level,
        source_revisions=await _recall_source_revisions(store, results_by_level),
    )


async def _recall_source_revisions(
    store: MemoryStore,
    results_by_level: Mapping[str, Sequence[RecallResult]],
) -> dict[str, SourceRevision] | None:
    """Return staleness verdicts for every active recalled memory.

    Each memory's lineage is walked in its own exact scope, which is the scope
    recall already returned it from (ancestor scopes included). Verdicts never
    depend on the token budget: a memory is judged even when its sources are
    not selected.

    Legacy compatibility, fail-open by necessity: a custom store that does not
    implement ``source_revisions`` yields ``None`` rather than verdicts, so its
    packs still compile instead of failing, but report
    ``source_revisions_checked=False`` instead of looking checked and clean.
    """
    lookup = getattr(store, "source_revisions", None)
    if not callable(lookup):
        return None
    ids_by_scope: dict[MemoryScope, dict[str, None]] = {}
    for results in results_by_level.values():
        for result in results:
            if isinstance(result, RecallResult) and holds_now(result.memory):
                memory = result.memory
                ids_by_scope.setdefault(memory.scope, {})[memory.id] = None
    revisions: dict[str, SourceRevision] = {}
    for memory_scope, memory_ids in ids_by_scope.items():
        revisions.update(await lookup(memory_scope, tuple(memory_ids)))
    return revisions


async def _observe_memory_inputs(
    store: Any,
    scope: MemoryScope,
    memory_ids: Sequence[str],
    max_depth: int,
) -> MemoryInputObservations:
    """Dispatch to the store, failing closed for a store without support.

    ``observe_memory_inputs`` is an optional store capability (it is not part
    of the :class:`MemoryStore` protocol, so existing custom stores stay
    conforming). A store without it raises instead of returning an empty or
    clean-looking result.
    """
    observe = getattr(store, "observe_memory_inputs", None)
    if not callable(observe):
        raise StorageError(
            "This memory store does not support observe_memory_inputs(); "
            "no observation was made"
        )
    return await observe(scope, memory_ids, max_depth=max_depth)


class AgentMemory:
    """Scope-bound asynchronous facade over a memory store."""

    def __init__(self, store: MemoryStore, scope: MemoryScope) -> None:
        if not isinstance(scope, MemoryScope):
            raise ValidationError("scope must be a MemoryScope")
        self._store = store
        self._scope = scope
        self._closed = False

    @classmethod
    async def open(cls, path: str | Path, *, scope: MemoryScope) -> AgentMemory:
        """Open a persistent SQLite-backed memory client for one exact scope."""
        if not isinstance(scope, MemoryScope):
            raise ValidationError("scope must be a MemoryScope")
        store = await SQLiteMemoryStore.open(path)
        return cls(store, scope)

    def _ensure_open(self) -> None:
        if self._closed:
            raise ClosedStoreError("Agent memory store is closed")

    async def remember(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: Optional[Mapping[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        confidence: float = 1.0,
        observed_at: Optional[str] = None,
        valid_from: Optional[str] = None,
        valid_to: Optional[str] = None,
    ) -> MemoryRecord:
        self._ensure_open()
        _reject_caller_supplied_provenance(
            metadata,
            operation="remember",
            idempotency_key=idempotency_key,
            scope_key=self._scope.scope_key,
        )
        return await self._store.remember(
            self._scope,
            content,
            kind=kind,
            metadata=metadata,
            idempotency_key=idempotency_key,
            confidence=confidence,
            observed_at=observed_at,
            valid_from=valid_from,
            valid_to=valid_to,
        )

    async def remember_many(
        self, writes: Sequence[MemoryWrite]
    ) -> builtins.list[MemoryRecord]:
        """Atomically persist a non-empty sequence of remember-only writes."""
        self._ensure_open()
        materialized = _materialize_writes(
            writes, operation="remember_many", scope_key=self._scope.scope_key
        )
        return await self._store.remember_many(self._scope, materialized)

    async def remember_many_with_active_sources(
        self,
        writes: Sequence[MemoryWrite],
        *,
        source_memory_ids: Sequence[str],
    ) -> builtins.list[MemoryRecord]:
        """Atomically require active exact-scope sources before a batch write."""
        self._ensure_open()
        materialized = _materialize_writes(
            writes,
            operation="remember_many_with_active_sources",
            scope_key=self._scope.scope_key,
        )
        return await self._store.remember_many_with_active_sources(
            self._scope, materialized, source_memory_ids=source_memory_ids
        )

    async def recall(
        self,
        query: str,
        *,
        kinds: Sequence[MemoryKind] = (),
        limit: int = 10,
        as_of: Optional[str] = None,
        use_hdv_rerank: bool = False,
        embedder: Optional[Callable[[str], Any]] = None,
        include_ancestors: bool = False,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> builtins.list[RecallResult]:
        self._ensure_open()
        return await self._store.recall(
            self._scope,
            query,
            kinds=kinds,
            limit=limit,
            as_of=as_of,
            use_hdv_rerank=use_hdv_rerank,
            embedder=embedder,
            include_ancestors=include_ancestors,
            valid_at=valid_at,
            known_at=known_at,
        )

    async def supersede(
        self,
        memory_id: str,
        content: str,
        *,
        effective_at: str,
        reason: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        confidence: float = 1.0,
        idempotency_key: Optional[str] = None,
    ) -> MemoryRecord:
        self._ensure_open()
        _reject_caller_supplied_provenance(
            metadata,
            operation="supersede",
            idempotency_key=idempotency_key,
            scope_key=self._scope.scope_key,
        )
        return await self._store.supersede(
            self._scope,
            memory_id,
            content,
            effective_at=effective_at,
            reason=reason,
            metadata=metadata,
            confidence=confidence,
            idempotency_key=idempotency_key,
        )

    async def explain(
        self,
        memory_id: str,
        *,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> MemoryReceipt:
        self._ensure_open()
        return await self._store.explain(
            self._scope,
            memory_id,
            valid_at=valid_at,
            known_at=known_at,
        )

    async def get(
        self,
        memory_id: str,
        *,
        include_forgotten: bool = False,
        include_quarantined: bool = False,
    ) -> MemoryRecord:
        self._ensure_open()
        return await self._store.get(
            self._scope,
            memory_id,
            include_forgotten=include_forgotten,
            include_quarantined=include_quarantined,
        )

    async def resolve_id_prefix(self, memory_id: str) -> str:
        """Resolve a unique 8..31-char hex prefix in this exact scope (fail closed)."""
        self._ensure_open()
        resolver = getattr(self._store, "resolve_id_prefix", None)
        if not callable(resolver):
            return memory_id
        resolved: str = await resolver(self._scope, memory_id)
        return resolved

    async def unique_short_ids(
        self,
        memory_ids: Sequence[str],
        *,
        min_len: int = 8,
    ) -> dict[str, str]:
        """Compute exact-scope collision-free short handles for 32-char hex IDs."""
        self._ensure_open()
        shortener = getattr(self._store, "unique_short_ids", None)
        if not callable(shortener):
            return {mid: mid for mid in memory_ids}
        mapping: dict[str, str] = await shortener(
            self._scope, memory_ids, min_len=min_len
        )
        return mapping

    async def compile_context(
        self,
        query: str,
        *,
        token_budget: int = 1200,
        include_ancestors: bool = False,
    ) -> ContextPack:
        """Compile exact-scope recall into a bounded, receipt-bearing briefing."""
        self._ensure_open()
        return await _compile_context(
            self._store,
            self._scope,
            query,
            token_budget=token_budget,
            include_ancestors=include_ancestors,
        )

    async def list(
        self,
        *,
        kind: Optional[MemoryKind] = None,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        limit: int = 100,
        offset: int = 0,
    ) -> builtins.list[MemoryRecord]:
        self._ensure_open()
        return await self._store.list(
            self._scope,
            kind=kind,
            status=status,
            limit=limit,
            offset=offset,
        )

    async def history(self, memory_id: str) -> builtins.list[MemoryHistoryEntry]:
        self._ensure_open()
        return await self._store.history(self._scope, memory_id)

    async def forget(
        self,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        self._ensure_open()
        return await self._store.forget(self._scope, memory_id, reason=reason)

    async def quarantine(
        self,
        memory_id: str,
        *,
        reason: str,
    ) -> MemoryRecord:
        """Quarantine an active memory so it cannot be retrieved or used as a source."""
        self._ensure_open()
        return await self._store.quarantine(self._scope, memory_id, reason=reason)

    async def restore(
        self,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        """Restore a quarantined memory back to active status."""
        self._ensure_open()
        return await self._store.restore(self._scope, memory_id, reason=reason)

    async def remember_derived(
        self,
        content: str,
        *,
        source_memory_ids: Sequence[str],
        kind: MemoryKind = MemoryKind.SUMMARY,
        requested_trust: SourceTrust = SourceTrust.DERIVED_SUMMARY,
        origin: str | None = None,
        caveats: Sequence[str] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        confidence: float = 1.0,
        idempotency_key: Optional[str] = None,
    ) -> MemoryRecord:
        """Persist a derived memory with monotonic provenance and source caveats."""
        self._ensure_open()
        _reject_caller_supplied_provenance(
            metadata,
            operation="remember_derived",
            idempotency_key=idempotency_key,
            scope_key=self._scope.scope_key,
        )
        return await self._store.remember_derived(
            self._scope,
            content,
            source_memory_ids=source_memory_ids,
            kind=kind,
            requested_trust=requested_trust,
            origin=origin,
            caveats=caveats,
            metadata=metadata,
            confidence=confidence,
            idempotency_key=idempotency_key,
        )

    async def trace_downstream(self, memory_id: str) -> DownstreamBlastRadius:
        """Trace all memories in this scope transitively derived from ``memory_id``."""
        self._ensure_open()
        return await self._store.trace_downstream(self._scope, memory_id)

    async def source_revisions(
        self,
        memory_ids: Sequence[str],
        *,
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> dict[str, SourceRevision]:
        """Return whether each memory's transitive sources were revised since it was derived.

        Read-only. Ids that do not exist in this exact scope are omitted.
        """
        self._ensure_open()
        return await _call_source_revisions(
            self._store, self._scope, memory_ids, max_depth
        )

    async def observe_memory_inputs(
        self,
        memory_ids: Sequence[str],
        *,
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> MemoryInputObservations:
        """Observe derived-memory inputs from one read snapshot of this scope.

        Read-only and additive: for each distinct requested id returns a
        :class:`MemoryInputObservation` separating the record's own state,
        origin identity, eligibility history, native and strict review and
        ancestor coverage; ids absent from this exact scope get an opaque
        unavailable result. Nothing is written and no trust is granted. See
        ``docs/MEMORY_INPUT_OBSERVATION.md``.
        """
        self._ensure_open()
        return await _observe_memory_inputs(
            self._store, self._scope, memory_ids, max_depth
        )

    async def revalidate(
        self,
        memory_id: str,
        *,
        reason: str = "",
        actor: str = "",
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> SourceRevision:
        """Record that an active derived memory still holds for its current sources.

        Appends one content-free audit-journal entry; the memory itself, its
        trust and its attestation are never changed. Only the reason's digest
        is journaled, never its text.
        """
        self._ensure_open()
        return await _call_revalidate(
            self._store, self._scope, memory_id, reason, actor, max_depth
        )

    async def rebuild(self) -> int:
        """Repair this exact scope's projections from its immutable ledger."""
        self._ensure_open()
        return await self._store.rebuild(self._scope)

    async def erase(
        self,
        memory_ids: Sequence[str],
        *,
        cascade: bool = False,
        erase_blocks: bool = False,
    ) -> ErasureReceipt:
        """Physically erase selected memories in this exact scope.

        ``erase_blocks=True`` also removes this scope's pinned memory blocks and
        block ownership rows; per-memory erasure never redacts block content by
        default.
        """
        self._ensure_open()
        return await self._store.erase(
            self._scope,
            memory_ids,
            cascade=cascade,
            erase_blocks=erase_blocks,
        )

    async def upsert_block(
        self,
        label: str,
        value: str,
        *,
        description: str = "",
        char_limit: int = 4000,
        read_only: bool = False,
        owner_agent_id: str | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        self._ensure_open()
        return await self._store.upsert_block(
            self._scope,
            label,
            value,
            description=description,
            char_limit=char_limit,
            read_only=read_only,
            owner_agent_id=owner_agent_id,
            caller_agent_id=caller_agent_id,
        )

    async def get_block(self, label: str) -> MemoryBlock | None:
        self._ensure_open()
        return await self._store.get_block(self._scope, label)

    async def list_blocks(self) -> builtins.list[MemoryBlock]:
        self._ensure_open()
        return await self._store.list_blocks(self._scope)

    async def append_block(
        self,
        label: str,
        text: str,
        *,
        separator: str = "\n",
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        self._ensure_open()
        return await self._store.append_block(
            self._scope,
            label,
            text,
            separator=separator,
            expected_version=expected_version,
            caller_agent_id=caller_agent_id,
        )

    async def replace_block(
        self,
        label: str,
        old_text: str,
        new_text: str,
        *,
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        self._ensure_open()
        return await self._store.replace_block(
            self._scope,
            label,
            old_text,
            new_text,
            expected_version=expected_version,
            caller_agent_id=caller_agent_id,
        )

    async def delete_block(
        self,
        label: str,
        *,
        caller_agent_id: str | None = None,
    ) -> bool:
        self._ensure_open()
        return await self._store.delete_block(
            self._scope, label, caller_agent_id=caller_agent_id
        )

    async def verify_chain(self) -> ChainVerificationResult:
        self._ensure_open()
        return await self._store.verify_chain(self._scope)

    async def verify_commitments(self) -> CommitmentVerificationResult:
        self._ensure_open()
        return await self._store.verify_commitments(self._scope)

    async def manifest(self) -> StoreManifest:
        self._ensure_open()
        return await self._store.manifest(self._scope)

    async def add_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        *,
        valid_from: datetime | str | None = None,
        valid_to: datetime | str | None = None,
        confidence: float = 1.0,
    ) -> MemoryRelation:
        self._ensure_open()
        return await self._store.add_relation(
            self._scope,
            source_id,
            target_id,
            relation_type,
            valid_from=valid_from,
            valid_to=valid_to,
            confidence=confidence,
        )

    async def invalidate_relation(
        self,
        relation_id: str,
        *,
        effective_at: datetime | str,
        reason: str | None = None,
    ) -> MemoryRelation:
        self._ensure_open()
        return await self._store.invalidate_relation(
            self._scope,
            relation_id,
            effective_at=effective_at,
            reason=reason,
        )

    async def supersede_relation(
        self,
        relation_id: str,
        *,
        new_target_id: str,
        effective_at: datetime | str,
        relation_type: str | None = None,
        confidence: float = 1.0,
    ) -> tuple[MemoryRelation, MemoryRelation]:
        self._ensure_open()
        return await self._store.supersede_relation(
            self._scope,
            relation_id,
            new_target_id=new_target_id,
            effective_at=effective_at,
            relation_type=relation_type,
            confidence=confidence,
        )

    async def relation_timeline(
        self,
        *,
        memory_id: str | None = None,
        relation_type: str | None = None,
        valid_at: datetime | str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[MemoryRelation, ...]:
        self._ensure_open()
        return await self._store.relation_timeline(
            self._scope,
            memory_id=memory_id,
            relation_type=relation_type,
            valid_at=valid_at,
            limit=limit,
            offset=offset,
        )

    async def export_bundle(
        self,
        *,
        include_blocks: bool = True,
        include_utility: bool = True,
        allow_secrets: bool = False,
        signing_key: bytes | str | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        return await self._store.export_bundle(
            self._scope,
            include_blocks=include_blocks,
            include_utility=include_utility,
            allow_secrets=allow_secrets,
            signing_key=signing_key,
        )

    async def import_bundle(
        self,
        bundle: Mapping[str, Any],
        *,
        admission_filter: AdmissionFilter | None = None,
        trust_ledger: bool = False,
        allow_rescope: bool = False,
        allow_secrets: bool = False,
        signing_key: bytes | str | None = None,
        overwrite_blocks: bool = False,
    ) -> ImportReport:
        self._ensure_open()
        # Passed only when used, so a store written before it existed still works.
        extra: dict[str, Any] = {"allow_secrets": True} if allow_secrets else {}
        return await self._store.import_bundle(
            self._scope,
            bundle,
            admission_filter=admission_filter,
            trust_ledger=trust_ledger,
            allow_rescope=allow_rescope,
            signing_key=signing_key,
            overwrite_blocks=overwrite_blocks,
            **extra,
        )

    async def record_outcome(
        self,
        memory_id: str,
        task_id: str,
        delta: float,
        *,
        source: OutcomeSource = OutcomeSource.COUNTERFACTUAL,
        situation_key: str = "",
        model_id: str = "",
        agent_id: str = "",
        verdict: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        policy: PrunePolicy | None = None,
    ) -> bool:
        self._ensure_open()
        return await self._store.record_outcome(
            self._scope,
            memory_id,
            task_id,
            delta,
            source=source,
            situation_key=situation_key,
            model_id=model_id,
            agent_id=agent_id,
            verdict=verdict,
            idempotency_key=idempotency_key,
            policy=policy,
        )

    async def utility_stats(self, memory_id: str) -> UtilityStats:
        self._ensure_open()
        return await self._store.utility_stats(self._scope, memory_id)

    async def hidden_for(
        self,
        model_id: str,
        memory_ids: Sequence[str] | None = None,
        *,
        policy: PrunePolicy | None = None,
    ) -> set[str]:
        self._ensure_open()
        return await self._store.hidden_for(
            self._scope, model_id, memory_ids, policy=policy
        )

    async def unretire(
        self,
        memory_id: str,
        model_id: str | None = None,
    ) -> None:
        self._ensure_open()
        await self._store.unretire(self._scope, memory_id, model_id)

    async def start_session(
        self,
        goal: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> "MemorySession":
        """Start a child session scope for grouped episodic work.

        Creates (or accepts) a session_id and returns a lightweight MemorySession
        whose operations are automatically scoped to base_scope + session_id.
        """
        self._ensure_open()
        if session_id is None:
            resolved_session_id = uuid4().hex
        else:
            if not isinstance(session_id, str) or not session_id.strip():
                raise ScopeError("session_id must not be blank")
            resolved_session_id = session_id.strip()
        child_scope = MemoryScope(
            tenant_id=self._scope.tenant_id,
            user_id=self._scope.user_id,
            agent_id=self._scope.agent_id,
            project_id=self._scope.project_id,
            session_id=resolved_session_id,
        )
        return MemorySession(self._store, child_scope, goal=goal, _parent=self)

    async def close(self) -> None:
        if self._closed:
            return
        try:
            await self._store.close()
        finally:
            self._closed = True

    async def __aenter__(self) -> AgentMemory:
        self._ensure_open()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.close()


class SyncAgentMemory:
    """Explicit synchronous facade backed by one private event loop."""

    def __init__(self, client: AgentMemory, loop: asyncio.AbstractEventLoop) -> None:
        self._client = client
        self._loop = loop
        self._lock = threading.Lock()
        self._closed = False

    @staticmethod
    def _reject_running_loop() -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        raise AgentMemoryError("Use AgentMemory inside async code")

    @classmethod
    def open(cls, path: str | Path, *, scope: MemoryScope) -> SyncAgentMemory:
        """Open a scope-bound sync client outside asynchronous code."""
        cls._reject_running_loop()
        if not isinstance(scope, MemoryScope):
            raise ValidationError("scope must be a MemoryScope")
        loop = asyncio.new_event_loop()
        try:
            client = loop.run_until_complete(AgentMemory.open(path, scope=scope))
        except BaseException:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                pass
            try:
                loop.run_until_complete(loop.shutdown_default_executor())
            except Exception:
                pass
            loop.close()
            raise
        return cls(client, loop)

    def _run(self, operation: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
        self._reject_running_loop()
        with self._lock:
            if self._closed:
                raise ClosedStoreError("Agent memory store is closed")
            return self._loop.run_until_complete(operation())

    def remember(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: Optional[Mapping[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        confidence: float = 1.0,
        observed_at: Optional[str] = None,
        valid_from: Optional[str] = None,
        valid_to: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._client.remember(
                content,
                kind=kind,
                metadata=metadata,
                idempotency_key=idempotency_key,
                confidence=confidence,
                observed_at=observed_at,
                valid_from=valid_from,
                valid_to=valid_to,
            )
        )

    def remember_many(
        self, writes: Sequence[MemoryWrite]
    ) -> builtins.list[MemoryRecord]:
        """Synchronously persist a remember-only batch in one transaction."""
        return self._run(lambda: self._client.remember_many(writes))

    def remember_many_with_active_sources(
        self,
        writes: Sequence[MemoryWrite],
        *,
        source_memory_ids: Sequence[str],
    ) -> builtins.list[MemoryRecord]:
        """Synchronously run an atomic active-source batch write."""
        return self._run(
            lambda: self._client.remember_many_with_active_sources(
                writes, source_memory_ids=source_memory_ids
            )
        )

    def recall(
        self,
        query: str,
        *,
        kinds: Sequence[MemoryKind] = (),
        limit: int = 10,
        as_of: Optional[str] = None,
        use_hdv_rerank: bool = False,
        embedder: Optional[Callable[[str], Any]] = None,
        include_ancestors: bool = False,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> builtins.list[RecallResult]:
        return self._run(
            lambda: self._client.recall(
                query,
                kinds=kinds,
                limit=limit,
                as_of=as_of,
                use_hdv_rerank=use_hdv_rerank,
                embedder=embedder,
                include_ancestors=include_ancestors,
                valid_at=valid_at,
                known_at=known_at,
            )
        )

    def supersede(
        self,
        memory_id: str,
        content: str,
        *,
        effective_at: str,
        reason: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        confidence: float = 1.0,
        idempotency_key: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._client.supersede(
                memory_id,
                content,
                effective_at=effective_at,
                reason=reason,
                metadata=metadata,
                confidence=confidence,
                idempotency_key=idempotency_key,
            )
        )

    def explain(
        self,
        memory_id: str,
        *,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> MemoryReceipt:
        return self._run(
            lambda: self._client.explain(
                memory_id,
                valid_at=valid_at,
                known_at=known_at,
            )
        )

    def get(
        self,
        memory_id: str,
        *,
        include_forgotten: bool = False,
        include_quarantined: bool = False,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._client.get(
                memory_id,
                include_forgotten=include_forgotten,
                include_quarantined=include_quarantined,
            )
        )

    def resolve_id_prefix(self, memory_id: str) -> str:
        """Resolve a unique 8..31-char hex prefix in this exact scope (fail closed)."""
        return self._run(lambda: self._client.resolve_id_prefix(memory_id))

    def unique_short_ids(
        self,
        memory_ids: Sequence[str],
        *,
        min_len: int = 8,
    ) -> dict[str, str]:
        """Compute exact-scope collision-free short handles for 32-char hex IDs."""
        return self._run(
            lambda: self._client.unique_short_ids(memory_ids, min_len=min_len)
        )

    def compile_context(
        self,
        query: str,
        *,
        token_budget: int = 1200,
        include_ancestors: bool = False,
    ) -> ContextPack:
        return self._run(
            lambda: self._client.compile_context(
                query,
                token_budget=token_budget,
                include_ancestors=include_ancestors,
            )
        )

    def list(
        self,
        *,
        kind: Optional[MemoryKind] = None,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        limit: int = 100,
        offset: int = 0,
    ) -> builtins.list[MemoryRecord]:
        return self._run(
            lambda: self._client.list(
                kind=kind, status=status, limit=limit, offset=offset
            )
        )

    def history(self, memory_id: str) -> builtins.list[MemoryHistoryEntry]:
        return self._run(lambda: self._client.history(memory_id))

    def forget(
        self,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(lambda: self._client.forget(memory_id, reason=reason))

    def quarantine(
        self,
        memory_id: str,
        *,
        reason: str,
    ) -> MemoryRecord:
        return self._run(lambda: self._client.quarantine(memory_id, reason=reason))

    def restore(
        self,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(lambda: self._client.restore(memory_id, reason=reason))

    def remember_derived(
        self,
        content: str,
        *,
        source_memory_ids: Sequence[str],
        kind: MemoryKind = MemoryKind.SUMMARY,
        requested_trust: SourceTrust = SourceTrust.DERIVED_SUMMARY,
        origin: str | None = None,
        caveats: Sequence[str] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        confidence: float = 1.0,
        idempotency_key: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._client.remember_derived(
                content,
                source_memory_ids=source_memory_ids,
                kind=kind,
                requested_trust=requested_trust,
                origin=origin,
                caveats=caveats,
                metadata=metadata,
                confidence=confidence,
                idempotency_key=idempotency_key,
            )
        )

    def trace_downstream(self, memory_id: str) -> DownstreamBlastRadius:
        return self._run(lambda: self._client.trace_downstream(memory_id))

    def source_revisions(
        self,
        memory_ids: Sequence[str],
        *,
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> dict[str, SourceRevision]:
        return self._run(
            lambda: self._client.source_revisions(memory_ids, max_depth=max_depth)
        )

    def observe_memory_inputs(
        self,
        memory_ids: Sequence[str],
        *,
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> MemoryInputObservations:
        return self._run(
            lambda: self._client.observe_memory_inputs(memory_ids, max_depth=max_depth)
        )

    def revalidate(
        self,
        memory_id: str,
        *,
        reason: str = "",
        actor: str = "",
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> SourceRevision:
        return self._run(
            lambda: self._client.revalidate(
                memory_id, reason=reason, actor=actor, max_depth=max_depth
            )
        )

    def rebuild(self) -> int:
        return self._run(self._client.rebuild)

    def erase(
        self,
        memory_ids: Sequence[str],
        *,
        cascade: bool = False,
        erase_blocks: bool = False,
    ) -> ErasureReceipt:
        """Synchronously physically erase selected memories in this exact scope."""
        return self._run(
            lambda: self._client.erase(
                memory_ids,
                cascade=cascade,
                erase_blocks=erase_blocks,
            )
        )

    def upsert_block(
        self,
        label: str,
        value: str,
        *,
        description: str = "",
        char_limit: int = 4000,
        read_only: bool = False,
        owner_agent_id: str | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        return self._run(
            lambda: self._client.upsert_block(
                label,
                value,
                description=description,
                char_limit=char_limit,
                read_only=read_only,
                owner_agent_id=owner_agent_id,
                caller_agent_id=caller_agent_id,
            )
        )

    def get_block(self, label: str) -> MemoryBlock | None:
        return self._run(lambda: self._client.get_block(label))

    def list_blocks(self) -> builtins.list[MemoryBlock]:
        return self._run(self._client.list_blocks)

    def append_block(
        self,
        label: str,
        text: str,
        *,
        separator: str = "\n",
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        return self._run(
            lambda: self._client.append_block(
                label,
                text,
                separator=separator,
                expected_version=expected_version,
                caller_agent_id=caller_agent_id,
            )
        )

    def replace_block(
        self,
        label: str,
        old_text: str,
        new_text: str,
        *,
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        return self._run(
            lambda: self._client.replace_block(
                label,
                old_text,
                new_text,
                expected_version=expected_version,
                caller_agent_id=caller_agent_id,
            )
        )

    def delete_block(
        self,
        label: str,
        *,
        caller_agent_id: str | None = None,
    ) -> bool:
        return self._run(
            lambda: self._client.delete_block(label, caller_agent_id=caller_agent_id)
        )

    def verify_chain(self) -> ChainVerificationResult:
        return self._run(self._client.verify_chain)

    def verify_commitments(self) -> CommitmentVerificationResult:
        return self._run(self._client.verify_commitments)

    def manifest(self) -> StoreManifest:
        return self._run(self._client.manifest)

    def add_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        *,
        valid_from: datetime | str | None = None,
        valid_to: datetime | str | None = None,
        confidence: float = 1.0,
    ) -> MemoryRelation:
        return self._run(
            lambda: self._client.add_relation(
                source_id,
                target_id,
                relation_type,
                valid_from=valid_from,
                valid_to=valid_to,
                confidence=confidence,
            )
        )

    def invalidate_relation(
        self,
        relation_id: str,
        *,
        effective_at: datetime | str,
        reason: str | None = None,
    ) -> MemoryRelation:
        return self._run(
            lambda: self._client.invalidate_relation(
                relation_id,
                effective_at=effective_at,
                reason=reason,
            )
        )

    def supersede_relation(
        self,
        relation_id: str,
        *,
        new_target_id: str,
        effective_at: datetime | str,
        relation_type: str | None = None,
        confidence: float = 1.0,
    ) -> tuple[MemoryRelation, MemoryRelation]:
        return self._run(
            lambda: self._client.supersede_relation(
                relation_id,
                new_target_id=new_target_id,
                effective_at=effective_at,
                relation_type=relation_type,
                confidence=confidence,
            )
        )

    def relation_timeline(
        self,
        *,
        memory_id: str | None = None,
        relation_type: str | None = None,
        valid_at: datetime | str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[MemoryRelation, ...]:
        return self._run(
            lambda: self._client.relation_timeline(
                memory_id=memory_id,
                relation_type=relation_type,
                valid_at=valid_at,
                limit=limit,
                offset=offset,
            )
        )

    def export_bundle(
        self,
        *,
        include_blocks: bool = True,
        include_utility: bool = True,
        allow_secrets: bool = False,
        signing_key: bytes | str | None = None,
    ) -> dict[str, Any]:
        return self._run(
            lambda: self._client.export_bundle(
                include_blocks=include_blocks,
                include_utility=include_utility,
                allow_secrets=allow_secrets,
                signing_key=signing_key,
            )
        )

    def import_bundle(
        self,
        bundle: Mapping[str, Any],
        *,
        admission_filter: AdmissionFilter | None = None,
        trust_ledger: bool = False,
        allow_rescope: bool = False,
        allow_secrets: bool = False,
        signing_key: bytes | str | None = None,
        overwrite_blocks: bool = False,
    ) -> ImportReport:
        return self._run(
            lambda: self._client.import_bundle(
                bundle,
                admission_filter=admission_filter,
                trust_ledger=trust_ledger,
                allow_rescope=allow_rescope,
                allow_secrets=allow_secrets,
                signing_key=signing_key,
                overwrite_blocks=overwrite_blocks,
            )
        )

    def record_outcome(
        self,
        memory_id: str,
        task_id: str,
        delta: float,
        *,
        source: OutcomeSource = OutcomeSource.COUNTERFACTUAL,
        situation_key: str = "",
        model_id: str = "",
        agent_id: str = "",
        verdict: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        policy: PrunePolicy | None = None,
    ) -> bool:
        return self._run(
            lambda: self._client.record_outcome(
                memory_id,
                task_id,
                delta,
                source=source,
                situation_key=situation_key,
                model_id=model_id,
                agent_id=agent_id,
                verdict=verdict,
                idempotency_key=idempotency_key,
                policy=policy,
            )
        )

    def utility_stats(self, memory_id: str) -> UtilityStats:
        return self._run(lambda: self._client.utility_stats(memory_id))

    def hidden_for(
        self,
        model_id: str,
        memory_ids: Sequence[str] | None = None,
        *,
        policy: PrunePolicy | None = None,
    ) -> set[str]:
        return self._run(
            lambda: self._client.hidden_for(
                model_id,
                memory_ids,
                policy=policy,
            )
        )

    def unretire(
        self,
        memory_id: str,
        model_id: str | None = None,
    ) -> None:
        self._run(lambda: self._client.unretire(memory_id, model_id))

    def start_session(
        self,
        goal: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> SyncMemorySession:
        """Start session (sync version): returns SyncMemorySession that delegates via the loop."""

        async def _start() -> MemorySession:
            return await self._client.start_session(goal=goal, session_id=session_id)

        async_sess = self._run(_start)
        return SyncMemorySession(async_sess, self._loop, self._lock)

    def close(self) -> None:
        self._reject_running_loop()
        with self._lock:
            if self._closed:
                return
            try:
                self._loop.run_until_complete(self._client.close())
            finally:
                self._closed = True
                try:
                    self._loop.run_until_complete(self._loop.shutdown_asyncgens())
                except Exception:
                    pass
                try:
                    self._loop.run_until_complete(
                        self._loop.shutdown_default_executor()
                    )
                except Exception:
                    pass
                self._loop.close()

    def __enter__(self) -> SyncAgentMemory:
        self._reject_running_loop()
        with self._lock:
            if self._closed:
                raise ClosedStoreError("Agent memory store is closed")
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


class MemorySession:
    """Lightweight session-scoped memory handle.

    All remember/recall/etc. are automatically bound to a child scope
    (base + session_id). finish() records an EPISODE summary in the session scope.
    """

    def __init__(
        self,
        store: MemoryStore,
        scope: MemoryScope,
        goal: Optional[str] = None,
        *,
        _parent: Optional[AgentMemory] = None,
    ) -> None:
        if not isinstance(scope, MemoryScope):
            raise ValidationError("scope must be a MemoryScope")
        self._store = store
        self._scope = scope
        self._parent = _parent
        self.goal = goal
        self.session_id = scope.session_id
        self._finished = False
        self._finish_lock = asyncio.Lock()
        self._final_episode: Optional[MemoryRecord] = None

    def _ensure_open(self) -> None:
        if self._parent is not None:
            self._parent._ensure_open()

    async def remember(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: Optional[Mapping[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        confidence: float = 1.0,
        observed_at: Optional[str] = None,
        valid_from: Optional[str] = None,
        valid_to: Optional[str] = None,
    ) -> MemoryRecord:
        self._ensure_open()
        _reject_caller_supplied_provenance(
            metadata,
            operation="MemorySession.remember",
            idempotency_key=idempotency_key,
            scope_key=self._scope.scope_key,
        )
        return await self._store.remember(
            self._scope,
            content,
            kind=kind,
            metadata=metadata,
            idempotency_key=idempotency_key,
            confidence=confidence,
            observed_at=observed_at,
            valid_from=valid_from,
            valid_to=valid_to,
        )

    async def recall(
        self,
        query: str,
        *,
        kinds: Sequence[MemoryKind] = (),
        limit: int = 10,
        as_of: Optional[str] = None,
        use_hdv_rerank: bool = False,
        embedder: Optional[Callable[[str], Any]] = None,
        include_ancestors: bool = True,  # sessions benefit from project/agent level knowledge by default
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> builtins.list[RecallResult]:
        self._ensure_open()
        return await self._store.recall(
            self._scope,
            query,
            kinds=kinds,
            limit=limit,
            as_of=as_of,
            use_hdv_rerank=use_hdv_rerank,
            embedder=embedder,
            include_ancestors=include_ancestors,
            valid_at=valid_at,
            known_at=known_at,
        )

    async def get(
        self,
        memory_id: str,
        *,
        include_forgotten: bool = False,
        include_quarantined: bool = False,
    ) -> MemoryRecord:
        self._ensure_open()
        return await self._store.get(
            self._scope,
            memory_id,
            include_forgotten=include_forgotten,
            include_quarantined=include_quarantined,
        )

    async def resolve_id_prefix(self, memory_id: str) -> str:
        """Resolve a unique 8..31-char hex prefix in this exact scope (fail closed)."""
        self._ensure_open()
        resolver = getattr(self._store, "resolve_id_prefix", None)
        if not callable(resolver):
            return memory_id
        resolved: str = await resolver(self._scope, memory_id)
        return resolved

    async def unique_short_ids(
        self,
        memory_ids: Sequence[str],
        *,
        min_len: int = 8,
    ) -> dict[str, str]:
        """Compute exact-scope collision-free short handles for 32-char hex IDs."""
        self._ensure_open()
        shortener = getattr(self._store, "unique_short_ids", None)
        if not callable(shortener):
            return {mid: mid for mid in memory_ids}
        mapping: dict[str, str] = await shortener(
            self._scope, memory_ids, min_len=min_len
        )
        return mapping

    async def compile_context(
        self,
        query: str,
        *,
        token_budget: int = 1200,
        include_ancestors: bool = True,
    ) -> ContextPack:
        """Compile session and permitted ancestor memory into a mission briefing."""
        self._ensure_open()
        return await _compile_context(
            self._store,
            self._scope,
            query,
            token_budget=token_budget,
            include_ancestors=include_ancestors,
        )

    async def list(
        self,
        *,
        kind: Optional[MemoryKind] = None,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        limit: int = 100,
        offset: int = 0,
    ) -> builtins.list[MemoryRecord]:
        self._ensure_open()
        return await self._store.list(
            self._scope,
            kind=kind,
            status=status,
            limit=limit,
            offset=offset,
        )

    async def history(self, memory_id: str) -> builtins.list[MemoryHistoryEntry]:
        self._ensure_open()
        return await self._store.history(self._scope, memory_id)

    async def source_revisions(
        self,
        memory_ids: Sequence[str],
        *,
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> dict[str, SourceRevision]:
        """Return source-revision verdicts for memories in the session scope."""
        self._ensure_open()
        return await _call_source_revisions(
            self._store, self._scope, memory_ids, max_depth
        )

    async def observe_memory_inputs(
        self,
        memory_ids: Sequence[str],
        *,
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> MemoryInputObservations:
        """Observe derived-memory inputs in the session scope (read-only)."""
        self._ensure_open()
        return await _observe_memory_inputs(
            self._store, self._scope, memory_ids, max_depth
        )

    async def forget(
        self,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        self._ensure_open()
        return await self._store.forget(self._scope, memory_id, reason=reason)

    async def erase(
        self,
        memory_ids: Sequence[str],
        *,
        cascade: bool = False,
        erase_blocks: bool = False,
    ) -> ErasureReceipt:
        self._ensure_open()
        return await self._store.erase(
            self._scope,
            memory_ids,
            cascade=cascade,
            erase_blocks=erase_blocks,
        )

    async def observe(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> MemoryRecord:
        """Convenience alias for remember(..., kind=OBSERVATION) or with explicit kind."""
        self._ensure_open()
        return await self.remember(content, kind=kind, metadata=metadata, **kwargs)

    async def finish(
        self,
        outcome: str = "success",
        reward: float = 0.0,
        notes: Optional[str] = None,
    ) -> MemoryRecord:
        """Close the session by recording an EPISODE memory with outcome/reward.

        The EPISODE is stored in the *session* scope.
        """
        async with self._finish_lock:
            return await self._finish_once(outcome, reward, notes)

    async def _finish_once(
        self, outcome: str, reward: float, notes: Optional[str]
    ) -> MemoryRecord:
        self._ensure_open()
        if self._final_episode is not None:
            return self._final_episode
        meta: dict[str, Any] = {
            "goal": self.goal,
            "outcome": outcome,
            "reward": reward,
        }
        if notes is not None:
            meta["notes"] = notes
        content = f"Session goal={self.goal!r} outcome={outcome!r} reward={reward}"
        rec = await self.remember(
            content,
            kind=MemoryKind.EPISODE,
            metadata=meta,
        )
        self._final_episode = rec
        self._finished = True
        return rec


class SyncMemorySession:
    """Explicit synchronous wrapper around a MemorySession (reuses parent's loop)."""

    def __init__(
        self,
        session: MemorySession,
        loop: asyncio.AbstractEventLoop,
        lock: Optional[threading.Lock] = None,
    ) -> None:
        self._session = session
        self._loop = loop
        self._lock = lock if lock is not None else threading.Lock()
        self.goal = session.goal
        self.session_id = session.session_id

    def _run(self, operation: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
        SyncAgentMemory._reject_running_loop()
        with self._lock:
            if self._loop.is_closed():
                raise ClosedStoreError("Agent memory store is closed")
            return self._loop.run_until_complete(operation())

    def remember(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: Optional[Mapping[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        confidence: float = 1.0,
        observed_at: Optional[str] = None,
        valid_from: Optional[str] = None,
        valid_to: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._session.remember(
                content,
                kind=kind,
                metadata=metadata,
                idempotency_key=idempotency_key,
                confidence=confidence,
                observed_at=observed_at,
                valid_from=valid_from,
                valid_to=valid_to,
            )
        )

    def recall(
        self,
        query: str,
        *,
        kinds: Sequence[MemoryKind] = (),
        limit: int = 10,
        as_of: Optional[str] = None,
        use_hdv_rerank: bool = False,
        embedder: Optional[Callable[[str], Any]] = None,
        include_ancestors: bool = True,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> builtins.list[RecallResult]:
        return self._run(
            lambda: self._session.recall(
                query,
                kinds=kinds,
                limit=limit,
                as_of=as_of,
                use_hdv_rerank=use_hdv_rerank,
                embedder=embedder,
                include_ancestors=include_ancestors,
                valid_at=valid_at,
                known_at=known_at,
            )
        )

    def get(
        self,
        memory_id: str,
        *,
        include_forgotten: bool = False,
        include_quarantined: bool = False,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._session.get(
                memory_id,
                include_forgotten=include_forgotten,
                include_quarantined=include_quarantined,
            )
        )

    def resolve_id_prefix(self, memory_id: str) -> str:
        """Resolve a unique 8..31-char hex prefix in this exact scope (fail closed)."""
        return self._run(lambda: self._session.resolve_id_prefix(memory_id))

    def unique_short_ids(
        self,
        memory_ids: Sequence[str],
        *,
        min_len: int = 8,
    ) -> dict[str, str]:
        """Compute exact-scope collision-free short handles for 32-char hex IDs."""
        return self._run(
            lambda: self._session.unique_short_ids(memory_ids, min_len=min_len)
        )

    def compile_context(
        self,
        query: str,
        *,
        token_budget: int = 1200,
        include_ancestors: bool = True,
    ) -> ContextPack:
        return self._run(
            lambda: self._session.compile_context(
                query,
                token_budget=token_budget,
                include_ancestors=include_ancestors,
            )
        )

    def list(
        self,
        *,
        kind: Optional[MemoryKind] = None,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        limit: int = 100,
        offset: int = 0,
    ) -> builtins.list[MemoryRecord]:
        return self._run(
            lambda: self._session.list(
                kind=kind, status=status, limit=limit, offset=offset
            )
        )

    def history(self, memory_id: str) -> builtins.list[MemoryHistoryEntry]:
        return self._run(lambda: self._session.history(memory_id))

    def source_revisions(
        self,
        memory_ids: Sequence[str],
        *,
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> dict[str, SourceRevision]:
        return self._run(
            lambda: self._session.source_revisions(memory_ids, max_depth=max_depth)
        )

    def observe_memory_inputs(
        self,
        memory_ids: Sequence[str],
        *,
        max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    ) -> MemoryInputObservations:
        return self._run(
            lambda: self._session.observe_memory_inputs(memory_ids, max_depth=max_depth)
        )

    def forget(
        self,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(lambda: self._session.forget(memory_id, reason=reason))

    def erase(
        self,
        memory_ids: Sequence[str],
        *,
        cascade: bool = False,
        erase_blocks: bool = False,
    ) -> ErasureReceipt:
        return self._run(
            lambda: self._session.erase(
                memory_ids,
                cascade=cascade,
                erase_blocks=erase_blocks,
            )
        )

    def observe(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._session.observe(
                content, kind=kind, metadata=metadata, **kwargs
            )
        )

    def finish(
        self,
        outcome: str = "success",
        reward: float = 0.0,
        notes: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._session.finish(outcome=outcome, reward=reward, notes=notes)
        )

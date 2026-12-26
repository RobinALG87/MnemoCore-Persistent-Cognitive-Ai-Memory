"""Private helpers shared by the CLI, MCP, API and hybrid runtime surfaces.

Everything here has exactly one implementation so the surfaces cannot drift:
record/scope/history/block serialization, identifier validation, ``list()``
paging, stats collection and cache-stable context compilation.  Async
implementations are canonical; ``*_sync`` adapters drive them on the private
event loop of a :class:`SyncAgentMemory`.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import (
    AsyncIterator,
    Callable,
    Coroutine,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, TypeVar

from mnemocore.agent_memory import (
    AgentMemory,
    BundleError,
    CacheStableContextConfig,
    CacheStableContextResult,
    MemoryBlock,
    MemoryHistoryEntry,
    MemoryKind,
    MemoryNotFoundError,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
    UtilityStats,
    compile_cache_stable_context,
    utc_now,
)
from mnemocore.agent_memory.models import MAX_IDENTIFIER_LENGTH, SourceRevision
from mnemocore.agent_memory.sqlite_observation import MAX_OBSERVATION_IDS
from mnemocore.agent_memory.sqlite_revision import (
    DEFAULT_MAX_LINEAGE_DEPTH,
    MAX_LINEAGE_DEPTH,
)
from mnemocore.agent_memory.sqlite_store import store_read

if TYPE_CHECKING:
    from mnemocore.hybrid import HybridMemoryRuntime, HybridRecallResult

UNTRUSTED_CONTENT_TRUST_TAG = "untrusted-stored-content"
#: What a search says when it had to leave the period that the question names.
TIME_WINDOW_DROPPED = "no good match in that period, so all dates were searched"
DEFAULT_PAGE_SIZE = 1000
MAX_REPORTED_VERIFY_IDS = 100

MAX_PINNED_BYTES_LIMIT = 1_000_000
MAX_PINNED_LINES_LIMIT = 10_000
MAX_OBSERVATION_TOKEN_BUDGET = 500_000
MAX_TAIL_TOKEN_BUDGET = 500_000
_CONTEXT_CONFIG_LIMITS = (
    ("max_pinned_bytes", MAX_PINNED_BYTES_LIMIT),
    ("max_pinned_lines", MAX_PINNED_LINES_LIMIT),
    ("observation_token_budget", MAX_OBSERVATION_TOKEN_BUDGET),
    ("tail_token_budget", MAX_TAIL_TOKEN_BUDGET),
)

_T = TypeVar("_T")


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def serialize_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "value") and not isinstance(value, (str, bytes)):
        return value.value
    if isinstance(value, Mapping):
        return {str(k): serialize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize_value(item) for item in value]
    return value


def serialize_scope(scope: MemoryScope) -> dict[str, Any]:
    return {
        "tenant_id": scope.tenant_id,
        "user_id": scope.user_id,
        "agent_id": scope.agent_id,
        "project_id": scope.project_id,
        "session_id": scope.session_id,
    }


def _verdict_fields(revision: SourceRevision) -> dict[str, Any]:
    return {
        "source_revised_since_derivation": revision.source_revised_since_derivation,
        "stale_source_ids": list(revision.stale_source_ids),
        "revalidated": revision.revalidated,
        "unavailable_source_ids": list(revision.unavailable_source_ids),
        "eligibility_changed_since_review": revision.eligibility_changed_since_review,
        "review_current": revision.review_current,
    }


def serialize_source_revision(revision: SourceRevision) -> dict[str, Any]:
    """Serialize a read-time source revision verdict."""
    return {"memory_id": revision.memory_id, **_verdict_fields(revision)}


def _with_source_revision(
    payload: dict[str, Any], memory_id: str, revision: SourceRevision | None
) -> dict[str, Any]:
    """Append *revision*'s staleness keys to a record payload, if supplied.

    A verdict for another memory is rejected rather than attached.
    """
    if revision is None:
        return payload
    if not isinstance(revision, SourceRevision) or revision.memory_id != memory_id:
        raise ValueError(f"source_revision does not describe memory {memory_id!r}")
    return {**payload, **_verdict_fields(revision)}


def serialize_record(
    record: MemoryRecord, *, source_revision: SourceRevision | None = None
) -> dict[str, Any]:
    """Serialize *record*; a supplied verdict adds its staleness keys."""
    payload: dict[str, Any] = {
        "id": record.id,
        "scope": serialize_scope(record.scope),
        "kind": record.kind.value,
        "content": record.content,
        "trust": UNTRUSTED_CONTENT_TRUST_TAG,
        "metadata": serialize_value(record.metadata),
        "status": record.status.value,
        "confidence": float(record.confidence),
        "observed_at": record.observed_at.isoformat(),
        "valid_from": record.valid_from.isoformat() if record.valid_from else None,
        "valid_to": record.valid_to.isoformat() if record.valid_to else None,
        "created_at": record.created_at.isoformat(),
        "updated_at": record.updated_at.isoformat(),
    }
    return _with_source_revision(payload, record.id, source_revision)


def serialize_recall_hit(
    hit: HybridRecallResult, *, source_revision: SourceRevision | None = None
) -> dict[str, Any]:
    """Serialize *hit*; a supplied verdict adds its staleness keys."""
    payload: dict[str, Any] = {
        "id": hit.memory.id,
        "kind": hit.memory.kind.value,
        "content": hit.memory.content,
        "trust": UNTRUSTED_CONTENT_TRUST_TAG,
        "score": float(hit.score),
        "lexical_score": float(hit.lexical_score),
        "hdv_score": float(hit.hdv_score),
        "confidence": float(hit.memory.confidence),
        "status": hit.memory.status.value,
        "metadata": serialize_value(hit.memory.metadata),
        "observed_at": hit.memory.observed_at.isoformat(),
        "valid_from": (
            hit.memory.valid_from.isoformat() if hit.memory.valid_from else None
        ),
        "valid_to": hit.memory.valid_to.isoformat() if hit.memory.valid_to else None,
        "created_at": hit.memory.created_at.isoformat(),
    }
    return _with_source_revision(payload, hit.memory.id, source_revision)


#: Values that say nothing. A compact hit leaves them out; anything else stays,
#: also keys added later, so a new warning can never be hidden by accident.
_SILENT_HIT_VALUES: Mapping[str, Any] = {
    "kind": MemoryKind.OBSERVATION.value,
    "confidence": 1.0,
    "status": MemoryStatus.ACTIVE.value,
    "metadata": {},
    "valid_from": None,
    "valid_to": None,
    "source_revised_since_derivation": False,
    "stale_source_ids": [],
    "revalidated": False,
    "unavailable_source_ids": [],
    "eligibility_changed_since_review": False,
}


def _short_times(payloads: Sequence[dict[str, Any]], key: str) -> None:
    """Write UTC times in whole seconds, or as finely as keeps them apart."""
    times = {p[key]: datetime.fromisoformat(p[key]) for p in payloads if p.get(key)}
    for unit in ("seconds", "milliseconds"):
        short = {
            text: moment.astimezone(timezone.utc)
            .isoformat(timespec=unit)
            .replace("+00:00", "Z")
            for text, moment in times.items()
        }
        if len(set(short.values())) == len(set(times.values())):
            for payload in payloads:
                if payload.get(key):
                    payload[key] = short[payload[key]]
            return


def _drop_silent_values(payload: dict[str, Any]) -> None:
    """Leave out what says nothing; a verdict that was never read says so."""
    if "source_revised_since_derivation" not in payload:
        payload["source_revision_checked"] = False
    elif not (payload["revalidated"] or payload["eligibility_changed_since_review"]):
        # Never reviewed: there is no review that could be out of date.
        payload.pop("review_current", None)
    for key, silent in _SILENT_HIT_VALUES.items():
        # ``True == 1.0`` and ``0 == False``, but a reader would not assume them.
        if (
            key in payload
            and payload[key] == silent
            and type(payload[key]) is type(silent)
        ):
            del payload[key]


def _provenance_only(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metadata.items() if key == "provenance"}


def compact_recall_hits(
    payloads: Sequence[Mapping[str, Any]],
    pointers: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Shorten :func:`serialize_recall_hit` payloads without hiding a deviation.

    Left out: the per-hit trust tag (the response carries it once), component
    scores, metadata other than provenance, and every value that is at its
    default. An absent revision key thus means "checked, nothing to report"; a
    hit that was not checked says so with ``source_revision_checked: false``.
    ``valid_from`` is given where it differs from ``observed_at``, and
    ``created_at`` where several hits have the same ``observed_at``.

    The times of *pointers*, entries that point to later memories, are shortened
    in place together with those of the hits, so that they can be compared.
    """
    hits = [dict(payload) for payload in payloads]
    seen = Counter(hit["observed_at"] for hit in hits)
    for hit in hits:
        for key in ("trust", "lexical_score", "hdv_score", "content_truncated"):
            hit.pop(key, None)
        # Significant digits, not decimals: fused scores differ from 0.01 down.
        hit["score"] = float(f"{hit['score']:.3g}")
        hit["metadata"] = _provenance_only(hit["metadata"])
        if hit.get("valid_from") == hit["observed_at"]:
            del hit["valid_from"]
        if seen[hit["observed_at"]] == 1:
            hit.pop("created_at", None)
        _drop_silent_values(hit)
    for key in ("observed_at", "valid_from", "valid_to", "created_at"):
        _short_times([*hits, *pointers], key)
    return hits


def serialize_later_related(
    record: MemoryRecord,
    *,
    later_than: str,
    source_revision: SourceRevision | None = None,
) -> dict[str, Any]:
    """Serialize a pointer to *record*: short, but with every deviation it has."""
    payload = {
        "id": record.id,
        "later_than": later_than,
        **serialize_record(record, source_revision=source_revision),
    }
    for key in ("scope", "created_at", "updated_at"):
        del payload[key]
    payload["metadata"] = _provenance_only(payload["metadata"])
    if payload["valid_from"] == payload["observed_at"]:
        del payload["valid_from"]
    _drop_silent_values(payload)
    return payload


def serialize_history_entry(entry: MemoryHistoryEntry) -> dict[str, Any]:
    return {
        "id": entry.id,
        "memory_id": entry.memory_id,
        "event_id": entry.event_id,
        "action": entry.action.value,
        "status": entry.status.value,
        "created_at": entry.created_at.isoformat(),
        "trust": UNTRUSTED_CONTENT_TRUST_TAG,
        "details": serialize_value(entry.details),
    }


def serialize_block(block: MemoryBlock) -> dict[str, Any]:
    return {
        "scope_key": block.scope_key,
        "label": block.label,
        "value": block.value,
        "description": block.description,
        "char_limit": block.char_limit,
        "read_only": block.read_only,
        "version": block.version,
        "updated_at": block.updated_at.isoformat(),
        "trust": UNTRUSTED_CONTENT_TRUST_TAG,
    }


def serialize_utility_stats(stats: UtilityStats) -> dict[str, Any]:
    return {
        "memory_id": stats.memory_id,
        "cf_helps": float(stats.cf_helps),
        "cf_hurts": float(stats.cf_hurts),
        "cf_neutral": stats.cf_neutral,
        "online_helps": float(stats.online_helps),
        "online_hurts": float(stats.online_hurts),
        "distinct_harmful_tasks": stats.distinct_harmful_tasks,
        "retired": stats.retired,
        "retired_reason": stats.retired_reason,
        "score": float(stats.score),
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_max_lineage_depth(value: Any, label: str = "max_depth") -> int:
    """Validate a derivation lineage depth in ``1..MAX_LINEAGE_DEPTH``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= MAX_LINEAGE_DEPTH
    ):
        raise ValueError(
            f"{label} must be an integer between 1 and {MAX_LINEAGE_DEPTH}"
        )
    return value


def validate_observation_ids(memory_ids: Any, label: str = "memory_ids") -> list[str]:
    """Validate and deduplicate a bounded sequence of memory IDs."""
    if isinstance(memory_ids, (str, bytes)) or not isinstance(memory_ids, Sequence):
        raise ValueError(f"{label} must be a sequence of memory IDs")
    if any(not isinstance(item, str) or not item.strip() for item in memory_ids):
        raise ValueError(f"{label} must contain only non-blank strings")
    unique_ids = list(dict.fromkeys(item.strip() for item in memory_ids))
    if len(unique_ids) > MAX_OBSERVATION_IDS:
        raise ValueError(f"{label} accepts at most {MAX_OBSERVATION_IDS} distinct ids")
    return unique_ids


def validate_identifier_text(value: Any, label: str) -> str:
    """Strip and validate a short identifier (no control characters).

    *label* is used verbatim in error messages so each surface keeps its own
    quoting convention.  Raises :class:`ValueError`.
    """
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{label} must not be blank")
    if len(normalized) > MAX_IDENTIFIER_LENGTH:
        raise ValueError(f"{label} must be at most {MAX_IDENTIFIER_LENGTH} characters")
    if any(unicodedata.category(ch) == "Cc" for ch in normalized):
        raise ValueError(f"{label} must not contain control characters")
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in normalized):
        raise ValueError(f"{label} must not contain surrogate characters")
    return normalized


# ---------------------------------------------------------------------------
# Paging, stats and context compilation (async canonical implementations)
# ---------------------------------------------------------------------------


async def iter_pages(
    memory: AgentMemory,
    *,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    kind: MemoryKind | None = None,
    max_records: int | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> AsyncIterator[Sequence[MemoryRecord]]:
    """Yield successive ``memory.list()`` pages until exhausted or capped."""
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        raise ValueError("page_size must be a positive integer")
    scanned = 0
    offset = 0
    while max_records is None or scanned < max_records:
        page_limit = (
            page_size if max_records is None else min(page_size, max_records - scanned)
        )
        if kind is not None:
            page = await memory.list(
                kind=kind, status=status, limit=page_limit, offset=offset
            )
        else:
            page = await memory.list(status=status, limit=page_limit, offset=offset)
        scanned += len(page)
        yield page
        if len(page) < page_limit:
            return
        offset += len(page)


async def list_all(
    memory: AgentMemory,
    *,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    kind: MemoryKind | None = None,
    max_records: int | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> list[MemoryRecord]:
    """Collect every record with *status* (optionally capped at *max_records*)."""
    records: list[MemoryRecord] = []
    async for page in iter_pages(
        memory,
        status=status,
        kind=kind,
        max_records=max_records,
        page_size=page_size,
    ):
        records.extend(page)
    return records


async def collect_stats(memory: AgentMemory, scope: MemoryScope) -> dict[str, Any]:
    """Count records by status (and active records by kind) for *scope*."""
    by_status: dict[str, int] = {status.value: 0 for status in MemoryStatus}
    active_by_kind: dict[str, int] = {}
    count = store_read(memory._store, "counts")
    if count is not None:
        groups = await count(scope)
    else:
        groups = [
            (status, record.kind, 1)
            for status in MemoryStatus
            for record in await list_all(memory, status=status)
        ]
    for status, kind, number in groups:
        by_status[status.value] += number
        if status is MemoryStatus.ACTIVE:
            active_by_kind[kind.value] = active_by_kind.get(kind.value, 0) + number
    return {
        "scope": serialize_scope(scope),
        "total": sum(by_status.values()),
        "by_status": by_status,
        "active_by_kind": dict(sorted(active_by_kind.items())),
    }


def build_context_config(arguments: Mapping[str, Any]) -> CacheStableContextConfig:
    """Build a bounded ``CacheStableContextConfig`` from optional overrides.

    Absent keys keep the library defaults; present keys must be integers in
    ``1..limit``.  Shared by the MCP tool arguments and the CLI flags.
    """
    defaults = CacheStableContextConfig()
    values: dict[str, Any] = {}
    for field, max_value in _CONTEXT_CONFIG_LIMITS:
        raw = arguments.get(field, getattr(defaults, field))
        if (
            isinstance(raw, bool)
            or not isinstance(raw, int)
            or not 1 <= raw <= max_value
        ):
            raise ValueError(f"{field!r} must be an integer between 1 and {max_value}")
        values[field] = raw
    return CacheStableContextConfig(**values)


def source_revisions_available(memory: AgentMemory) -> bool:
    """Whether *memory* can actually read source revision verdicts.

    False for a legacy duck-typed facade without ``source_revisions`` and for
    a client whose underlying store lacks it (the client method exists but
    would raise ``AttributeError``).
    """
    if not callable(getattr(memory, "source_revisions", None)):
        return False
    # Relies on AgentMemory / MemorySession keeping their store in
    # ``_store``; if that is renamed this degrades to the old AttributeError
    # (fail-closed), never to a false "checked".
    store = getattr(memory, "_store", None)
    return store is None or callable(getattr(store, "source_revisions", None))


async def fetch_source_revisions(
    memory: AgentMemory,
    memory_ids: Sequence[str],
    *,
    max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
) -> Mapping[str, SourceRevision]:
    """Read source revision verdicts for *memory_ids* in one read-only call.

    Ids are deduplicated in order.  A legacy duck-typed memory facade without
    ``source_revisions`` yields no verdicts; storage errors propagate.
    """
    depth = validate_max_lineage_depth(max_depth, "max_depth")
    unique_ids = list(dict.fromkeys(memory_ids))
    read_verdicts = getattr(memory, "source_revisions", None)
    if not unique_ids or not callable(read_verdicts):
        return {}
    if depth == DEFAULT_MAX_LINEAGE_DEPTH:
        revisions: Mapping[str, SourceRevision] = await read_verdicts(unique_ids)
    else:
        revisions = await read_verdicts(unique_ids, max_depth=depth)
    return revisions


async def _quarantine_histories(
    memory: AgentMemory, records: Sequence[MemoryRecord]
) -> Mapping[str, Sequence[MemoryHistoryEntry]]:
    """Histories of the *records* that were quarantined and later restored.

    The compiler only looks for quarantine entries, so the store returns those in
    one query. A custom store without that query is read one record at a time.
    """
    read_bulk = getattr(
        getattr(memory, "_store", None), "active_quarantine_histories", None
    )
    if callable(read_bulk):
        histories: Mapping[str, Sequence[MemoryHistoryEntry]] = await read_bulk(
            memory._scope
        )
        return histories
    history_by_id: dict[str, Sequence[MemoryHistoryEntry]] = {}
    for record in records:
        try:
            history_by_id[record.id] = await memory.history(record.id)
        except MemoryNotFoundError:
            continue
    return history_by_id


async def supersede_memory(
    memory: AgentMemory,
    memory_id: str,
    content: str,
    *,
    effective_at: str | None = None,
    reason: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    confidence: float = 1.0,
    idempotency_key: str | None = None,
) -> MemoryRecord:
    """Replace one active fact; *effective_at* defaults to now.

    Two replacements within one clock tick would get the same boundary, so the
    default steps just past a boundary that was set less than a second ago.
    """
    if effective_at is None:
        boundary = utc_now()
        current = await memory.get(memory_id)
        if current.valid_from is not None and timedelta(
            0
        ) <= current.valid_from - boundary < timedelta(seconds=1):
            boundary = current.valid_from + timedelta(microseconds=1)
        effective_at = boundary.isoformat()
    return await memory.supersede(
        memory_id,
        content,
        effective_at=effective_at,
        reason=reason,
        metadata=metadata,
        confidence=confidence,
        idempotency_key=idempotency_key,
    )


async def verify_integrity(memory: AgentMemory) -> dict[str, Any]:
    """Verify the journal chain and the stored content; ``valid`` needs both.

    The chain alone proves nothing about the memory rows: content edited straight
    in the database leaves it intact. Long id lists are cut, with their counts kept.
    """
    chain = await memory.verify_chain()
    commitments = await memory.verify_commitments()
    details: dict[str, Any] = {}
    for key, value in asdict(commitments).items():
        if isinstance(value, tuple):
            details[f"{key}_count"] = len(value)
            details[key] = list(value[:MAX_REPORTED_VERIFY_IDS])
        else:
            details[key] = value
    return {
        **asdict(chain),
        "valid": chain.valid and commitments.valid,
        "chain_valid": chain.valid,
        "commitments": details,
    }


def split_corrections(
    rows: Iterable[tuple[MemoryRecord, Sequence[str]]], moment: datetime
) -> tuple[tuple[MemoryRecord, ...], frozenset[str]]:
    """Return the records still valid at *moment* although replaced, and the ids
    of the replacements that do not hold yet.

    ``supersede()`` can take effect later. Until then the old value is the
    answer, and the new one would be wrong. *rows* come from the store's
    ``replaced_after``.
    """
    still_valid: list[MemoryRecord] = []
    not_yet: set[str] = set()
    for record, replacements in rows:
        if record.valid_to is not None and record.valid_to > moment:
            not_yet.update(replacements)
            if record.valid_from is None or record.valid_from <= moment:
                still_valid.append(record)
    return tuple(still_valid), frozenset(not_yet)


async def _records_that_hold(
    memory: AgentMemory, scope: MemoryScope, active: Sequence[MemoryRecord]
) -> list[MemoryRecord]:
    """Return *active* with the old value of each correction that comes later."""
    read = store_read(memory._store, "replaced_after")
    if read is None:
        return list(active)
    # A replacement made just now may start within the same second.
    moment = utc_now() + timedelta(seconds=1)
    still_valid, not_yet = split_corrections(await read(scope, moment), moment)
    return [r for r in (*active, *still_valid) if r.id not in not_yet]


async def compile_context(
    memory: AgentMemory,
    scope: MemoryScope,
    *,
    config: CacheStableContextConfig,
    query: str | None = None,
    limit: int = 10,
    model_id: str | None = None,
    runtime: HybridMemoryRuntime | None = None,
    max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
    language: str = "default",
) -> CacheStableContextResult:
    """Compile the prompt-cache-stable context exactly as the MCP tool does.

    Records hidden for *model_id* are removed from both the stable prefix and
    the dynamic tail.  When *query* is set and no *runtime* is supplied, a
    temporary exact-scope runtime searching in *language* is used for the tail
    recall (it never closes the borrowed *memory*).  Source revision verdicts for every record shown
    are read in one call, so stale derived records carry the staleness marker; a
    legacy facade or store without ``source_revisions`` yields a result with
    ``source_revisions_checked=False`` instead of failing.
    """
    from mnemocore.hybrid.fts_index import SEARCH_LANGUAGES

    if language not in SEARCH_LANGUAGES:
        raise ValueError(f"language must be one of {sorted(SEARCH_LANGUAGES)}")
    depth = validate_max_lineage_depth(max_depth, "max_depth")
    if runtime is not None:
        cached_active = await runtime.active_records_snapshot()
        if len(cached_active) < runtime._candidate_budget:
            active_records = list(cached_active)
        else:
            active_records = await list_all(memory)
    else:
        active_records = await list_all(memory)
    active_records = await _records_that_hold(memory, scope, active_records)
    blocks = await memory.list_blocks()
    hidden_ids = await memory.hidden_for(model_id) if model_id else None
    if hidden_ids:
        active_records = [r for r in active_records if r.id not in hidden_ids]
    history_by_id = await _quarantine_histories(memory, active_records)
    dynamic_hits: Sequence[HybridRecallResult] = ()
    if query is not None:
        if runtime is not None:
            dynamic_hits = await runtime.recall(
                scope, query, limit=limit, hidden_memory_ids=hidden_ids
            )
        else:
            from mnemocore.hybrid import DecayConfig, HybridMemoryRuntime

            temp_runtime = HybridMemoryRuntime(
                memory,
                scope=scope,
                decay=DecayConfig.kind_aware(),
                language=language,
            )
            try:
                dynamic_hits = await temp_runtime.recall(
                    scope, query, limit=limit, hidden_memory_ids=hidden_ids
                )
            finally:
                temp_runtime._release_projections()

    def compiled(
        source_revisions: Mapping[str, SourceRevision] | None,
    ) -> CacheStableContextResult:
        return compile_cache_stable_context(
            active_records,
            blocks=blocks,
            dynamic_hits=dynamic_hits,
            config=config,
            history_by_id=history_by_id,
            source_revisions=source_revisions,
        )

    # A verdict never changes what fits, so a first pass without them tells which
    # few of the scope's records are shown and need one.
    unchecked = compiled(None)
    if not source_revisions_available(memory):
        # A legacy facade or store without ``source_revisions`` is never checked:
        # the result says so instead of looking checked and clean.
        return unchecked
    shown = (*unchecked.observation_ids, *unchecked.tail_ids)
    return compiled(await fetch_source_revisions(memory, shown, max_depth=depth))


# ---------------------------------------------------------------------------
# Sync adapters
# ---------------------------------------------------------------------------


def run_sync(
    memory: SyncAgentMemory,
    operation: Callable[[AgentMemory], Coroutine[Any, Any, _T]],
) -> _T:
    """Run an async helper against *memory*'s underlying client on its loop."""
    return memory._run(lambda: operation(memory._client))


def list_all_sync(
    memory: SyncAgentMemory,
    *,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    kind: MemoryKind | None = None,
    max_records: int | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> list[MemoryRecord]:
    return run_sync(
        memory,
        lambda client: list_all(
            client,
            status=status,
            kind=kind,
            max_records=max_records,
            page_size=page_size,
        ),
    )


def collect_stats_sync(memory: SyncAgentMemory, scope: MemoryScope) -> dict[str, Any]:
    return run_sync(memory, lambda client: collect_stats(client, scope))


def fetch_source_revisions_sync(
    memory: SyncAgentMemory,
    memory_ids: Sequence[str],
    *,
    max_depth: int = DEFAULT_MAX_LINEAGE_DEPTH,
) -> Mapping[str, SourceRevision]:
    depth = validate_max_lineage_depth(max_depth, "max_depth")
    return run_sync(
        memory,
        lambda client: fetch_source_revisions(client, memory_ids, max_depth=depth),
    )


def export_jsonl_records_sync(
    memory: SyncAgentMemory, *, allow_secrets: bool = False
) -> list[dict[str, Any]]:
    """Read plain records from the CLI client's bound scope."""
    from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore

    async def read(client: AgentMemory) -> list[dict[str, Any]]:
        client._ensure_open()
        if not isinstance(client._store, SQLiteMemoryStore):
            raise BundleError("JSONL export requires a SQLite memory store")
        return await client._store.export_jsonl_records(
            client._scope, allow_secrets=allow_secrets
        )

    return run_sync(memory, read)

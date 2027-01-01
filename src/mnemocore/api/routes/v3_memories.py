"""Scoped v3 memory API over SQLite.

Recall borrows a warm runtime; every other request opens and closes its own.
"""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from mnemocore._paths import sqlite_file_uri
from mnemocore._surface import (
    fetch_source_revisions,
    serialize_record,
    supersede_memory,
    validate_identifier_text,
)
from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryNotFoundError,
    MemoryScope,
    StorageError,
    ValidationError,
)
from mnemocore.agent_memory.erasure import database_operation_lock
from mnemocore.agent_memory.metadata_validation import validate_bounded_metadata
from mnemocore.agent_memory.models import (
    MAX_CONTENT_LENGTH,
    MAX_IDENTIFIER_LENGTH,
    MEMORY_ID_PATTERN,
)
from mnemocore.agent_memory.schema import SCHEMA_VERSION, _is_up_to_date
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.api.runtime_pool import WarmRuntimePool
from mnemocore.api.scope_authorization import ScopeAuthorizer
from mnemocore.hybrid import DecayConfig, HybridMemoryRuntime

router = APIRouter(prefix="/v3/memories", tags=["v3 memories"])


def _validate_memory_id(memory_id: str) -> str:
    if (
        not isinstance(memory_id, str)
        or not memory_id
        or len(memory_id) > MAX_IDENTIFIER_LENGTH
        or MEMORY_ID_PATTERN.fullmatch(memory_id) is None
    ):
        raise ValidationError("memory_id contains invalid characters or invalid length")
    return memory_id


def _validate_scope_identifier(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    return validate_identifier_text(value, field_name)


class V3ScopeRequest(BaseModel):
    """Every v3 operation must provide an exact scope; no defaults exist."""

    model_config = ConfigDict(extra="forbid")
    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    project_id: str | None = Field(default=None, min_length=1)
    session_id: str | None = Field(default=None, min_length=1)

    @field_validator("tenant_id", "user_id", "agent_id", "project_id", "session_id")
    @classmethod
    def validate_scope_identifiers(
        cls, value: str | None, info: ValidationInfo
    ) -> str | None:
        return _validate_scope_identifier(value, str(info.field_name or "identifier"))

    def scope(self) -> MemoryScope:
        return MemoryScope(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            agent_id=self.agent_id,
            project_id=self.project_id,
            session_id=self.session_id,
        )


class V3RememberRequest(V3ScopeRequest):
    content: str = Field(min_length=1, max_length=MAX_CONTENT_LENGTH)
    kind: MemoryKind = MemoryKind.OBSERVATION
    metadata: dict[str, Any] | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("content")
    @classmethod
    def validate_content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value

    @field_validator("metadata")
    @classmethod
    def validate_metadata(
        cls, metadata: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if metadata is None:
            return metadata
        return validate_bounded_metadata(metadata)


class V3SupersedeRequest(V3RememberRequest):
    """A replacement for one active record, which keeps that record's kind.

    ``kind`` can be left out. Anything but ``fact``, the default, must be the
    kind that the record has.
    """

    kind: MemoryKind = MemoryKind.FACT
    effective_at: str | None = Field(default=None, min_length=1, max_length=64)
    reason: str | None = Field(default=None, min_length=1, max_length=1000)


class V3RecallRequest(V3ScopeRequest):
    query: str = Field(min_length=1, max_length=MAX_CONTENT_LENGTH)
    limit: int = Field(default=10, ge=1, le=100)

    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


class V3ForgetRequest(V3ScopeRequest):
    reason: str | None = Field(default=None, min_length=1, max_length=1000)

    @field_validator("reason")
    @classmethod
    def validate_reason_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("reason must not be blank")
        return value


def _sqlite_path(request: Request) -> Path:
    configured = getattr(request.app.state, "v3_sqlite_path", None)
    if configured is None:
        raise RuntimeError("v3 SQLite path is not configured")
    return Path(configured)


def _reject_unknown_query(request: Request, model: type[BaseModel]) -> None:
    """Refuse misspelled scope parameters instead of using a wider scope.

    FastAPI fills a ``Depends()`` model field by field, so ``extra="forbid"``
    never sees a query parameter such as ``projct_id``.
    """
    unknown = sorted(set(request.query_params) - set(model.model_fields))
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=[
                {
                    "loc": ["query", name[:64]],
                    "msg": "Extra inputs are not permitted",
                    "type": "extra_forbidden",
                }
                for name in unknown[:10]
            ],
        )


async def _authorize(request: Request, scope: MemoryScope) -> None:
    authorizer: ScopeAuthorizer | None = getattr(
        request.app.state, "v3_scope_authorizer", None
    )
    if authorizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="v3 scope authorization is not configured",
        )
    if (await authorizer.authorize(request, scope)) is not True:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="scope is not authorized"
        )


def _validate_ready_schema(path: Path) -> None:
    """Read-only schema check for pre-initialised DB paths.

    Runs under the cooperative database operation lock in read-only URI mode
    so a missing file never creates a 0-byte database and concurrent erasure
    or migration operations cannot race with schema validation.
    """
    uri = sqlite_file_uri(path)
    with database_operation_lock(path):
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=10)) as connection:
                row = connection.execute("PRAGMA user_version").fetchone()
                if row and row[0] == SCHEMA_VERSION and not _is_up_to_date(connection):
                    raise StorageError("incomplete memory schema")
        except sqlite3.Error as error:
            raise StorageError(f"schema check failed for {path}: {error}") from error
    if row is None:
        raise StorageError(f"schema check returned no version row for {path}")
    version = row[0]
    if version != SCHEMA_VERSION:
        raise StorageError(
            f"unsupported schema version {version}; expected {SCHEMA_VERSION}"
        )


async def _ready_path(request: Request) -> Path:
    """Return the database path, its schema initialised and of this version.

    Paths initialised once at app lifespan (or by a previous request) skip
    the per-request ``BEGIN IMMEDIATE`` schema initialisation/migration while
    still validating the schema version cheaply off the event loop; unknown
    or missing paths are initialised.
    """
    path = _sqlite_path(request).expanduser().resolve()
    cache = getattr(request.app.state, "v3_sqlite_init_cache", None)
    if cache is not None and cache.is_ready(path) and path.exists():
        try:
            await asyncio.to_thread(_validate_ready_schema, path)
        except Exception:
            cache.evict(path)
            raise
        return path
    store = await SQLiteMemoryStore.open(path)
    await store.close()
    if cache is not None:
        cache.mark_ready(path)
    return path


def _new_runtime(
    request: Request, path: Path, scope: MemoryScope
) -> HybridMemoryRuntime:
    """Return a runtime bound to *scope*, which opens *path* when first used."""
    return HybridMemoryRuntime(
        AgentMemory(SQLiteMemoryStore(path), scope),
        scope=scope,
        decay=DecayConfig.kind_aware(),
        language=getattr(request.app.state, "v3_search_language", "default"),
    )


async def _open(request: Request, scope: MemoryScope) -> HybridMemoryRuntime:
    """Return a runtime for this request alone, which has to close it."""
    return _new_runtime(request, await _ready_path(request), scope)


@router.post("", status_code=status.HTTP_201_CREATED)
async def remember(request: Request, body: V3RememberRequest):
    scope = body.scope()
    await _authorize(request, scope)
    runtime = await _open(request, scope)
    try:
        record = await runtime.remember(
            body.content,
            kind=body.kind,
            metadata=body.metadata,
            confidence=body.confidence,
        )
        return {"scope_key": scope.scope_key, "memory": serialize_record(record)}
    finally:
        await runtime.close()


@router.post("/recall")
async def recall(request: Request, body: V3RecallRequest):
    scope = body.scope()
    await _authorize(request, scope)
    pool = getattr(request.app.state, "v3_runtime_pool", None)
    if pool is None:
        pool = WarmRuntimePool(0)
    path = await _ready_path(request)
    async with pool.borrow(
        path, scope, lambda: _new_runtime(request, path, scope)
    ) as runtime:
        response = await runtime.recall_with_plan(
            scope, body.query, limit=body.limit, drop_empty_time_window=True
        )
        revisions = await fetch_source_revisions(
            runtime._memory, [hit.memory.id for hit in response.results]
        )
    return {
        "scope_key": scope.scope_key,
        **({"time_window_dropped": True} if response.time_window_dropped else {}),
        **({"weak_match": True} if response.weak_match else {}),
        "results": [
            {
                "memory": serialize_record(
                    result.memory, source_revision=revisions.get(result.memory.id)
                ),
                "score": result.score,
                "scoring_version": result.scoring_version,
                "score_components": dict(result.score_components),
            }
            for result in response.results
        ],
    }


@router.post("/{memory_id}/supersede", status_code=status.HTTP_201_CREATED)
async def supersede(memory_id: str, request: Request, body: V3SupersedeRequest):
    _validate_memory_id(memory_id)
    scope = body.scope()
    await _authorize(request, scope)
    runtime = await _open(request, scope)
    try:
        if body.kind is not MemoryKind.FACT:
            current = await runtime.get(memory_id)
            if current.kind is not body.kind:
                raise HTTPException(
                    status_code=422,
                    detail=f"kind must be {current.kind.value!r}, as in the memory it replaces",
                )
        record = await supersede_memory(
            runtime._memory,  # noqa: SLF001 - request-owned runtime
            memory_id,
            body.content,
            effective_at=body.effective_at,
            reason=body.reason,
            metadata=body.metadata,
            confidence=body.confidence,
        )
        return {
            "scope_key": scope.scope_key,
            "superseded_id": memory_id,
            "memory": serialize_record(record),
        }
    except MemoryNotFoundError as error:
        raise HTTPException(status_code=404, detail="memory not found") from error
    finally:
        await runtime.close()


@router.get("/{memory_id}")
async def get(memory_id: str, request: Request, scope: V3ScopeRequest = Depends()):
    _validate_memory_id(memory_id)
    _reject_unknown_query(request, V3ScopeRequest)
    exact_scope = scope.scope()
    await _authorize(request, exact_scope)
    runtime = await _open(request, exact_scope)
    try:
        record = await runtime.get(memory_id)
        revisions = await fetch_source_revisions(runtime._memory, [record.id])
        return {
            "scope_key": exact_scope.scope_key,
            "memory": serialize_record(
                record, source_revision=revisions.get(record.id)
            ),
        }
    except MemoryNotFoundError as error:
        raise HTTPException(status_code=404, detail="memory not found") from error
    finally:
        await runtime.close()


@router.delete("/{memory_id}")
async def forget(memory_id: str, request: Request, scope: V3ForgetRequest = Depends()):
    _validate_memory_id(memory_id)
    _reject_unknown_query(request, V3ForgetRequest)
    exact_scope = scope.scope()
    await _authorize(request, exact_scope)
    runtime = await _open(request, exact_scope)
    try:
        record = await runtime.forget(memory_id, reason=scope.reason)
        return {"scope_key": exact_scope.scope_key, "memory": serialize_record(record)}
    except MemoryNotFoundError as error:
        raise HTTPException(status_code=404, detail="memory not found") from error
    finally:
        await runtime.close()

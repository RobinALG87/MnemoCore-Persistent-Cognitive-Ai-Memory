"""Private SQLite value and row codecs for agent memory persistence."""

from __future__ import annotations

import json
import sqlite3
import sys
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Optional, TypeVar

from ._util import format_utc_micro
from .errors import AgentMemoryError, StorageError, ValidationError
from .models import (
    MemoryEvent,
    MemoryEventType,
    MemoryHistoryEntry,
    MemoryKind,
    MemoryRecord,
    MemoryRelation,
    MemoryScope,
    MemoryStatus,
)

_EnumT = TypeVar("_EnumT", bound=Enum)
_EMPTY_METADATA: Mapping[str, Any] = MappingProxyType({})
_PY311_PLUS = sys.version_info >= (3, 11)


_timestamp_to_storage = format_utc_micro


def _timestamp_from_storage(value: str, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValidationError(f"stored {name} must be a string")
    try:
        parsed = (
            datetime.fromisoformat(value)
            if _PY311_PLUS
            else datetime.fromisoformat(value.replace("Z", "+00:00"))
        )
    except (ValueError, OverflowError) as error:
        raise ValidationError(
            f"stored {name} must be a valid ISO-8601 string"
        ) from error
    if parsed.tzinfo is timezone.utc:
        return parsed
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValidationError(f"stored {name} is not timezone-aware")
    try:
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError) as error:
        raise ValidationError(
            f"stored {name} must be a valid timezone-aware datetime"
        ) from error


def _enum_from_storage(value: Any, enum_cls: type[_EnumT], name: str) -> _EnumT:
    try:
        return enum_cls(value)
    except ValueError as error:
        allowed = ", ".join(repr(item.value) for item in enum_cls)
        raise ValidationError(
            f"stored {name} must be one of {allowed}, got {value!r}"
        ) from error


def _timestamp_from_input(value: Optional[str], name: str) -> Optional[datetime]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValidationError(f"{name} must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("timestamp is not timezone-aware")
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError) as error:
        raise ValidationError(
            f"{name} must be a valid timezone-aware ISO-8601 string"
        ) from error


def _scope_from_row(row: sqlite3.Row) -> MemoryScope:
    return MemoryScope(
        tenant_id=row["tenant_id"],
        user_id=row["user_id"],
        agent_id=row["agent_id"],
        project_id=row["project_id"],
        session_id=row["session_id"],
    )


def _row_to_record(
    path: Path,
    row: sqlite3.Row,
    *,
    expected_scope: MemoryScope | None = None,
) -> MemoryRecord:
    try:
        raw_metadata = row["metadata_json"]
        if raw_metadata == "{}":
            metadata: Mapping[str, Any] = _EMPTY_METADATA
        else:
            parsed_metadata = json.loads(raw_metadata)
            if not isinstance(parsed_metadata, Mapping):
                raise ValidationError("stored memory metadata must be a mapping")
            metadata = dict(parsed_metadata)

        if (
            expected_scope is not None
            and row["tenant_id"] == expected_scope.tenant_id
            and row["user_id"] == expected_scope.user_id
            and row["agent_id"] == expected_scope.agent_id
            and row["project_id"] == expected_scope.project_id
            and row["session_id"] == expected_scope.session_id
        ):
            scope = expected_scope
        else:
            scope = _scope_from_row(row)

        valid_from_raw = row["valid_from"]
        valid_to_raw = row["valid_to"]
        # Standard `memories` rows have 17 columns; avoid allocating row.keys()
        # twice per row unless extra columns (e.g. prior-interval join) exist.
        superseded_at = None
        previous_valid_to = None
        if len(row) > 17:
            keys = row.keys()
            if "superseded_at" in keys and row["superseded_at"] is not None:
                superseded_at = _timestamp_from_storage(
                    row["superseded_at"], "superseded_at"
                )
            if "previous_valid_to" in keys and row["previous_valid_to"] is not None:
                previous_valid_to = _timestamp_from_storage(
                    row["previous_valid_to"], "previous_valid_to"
                )

        return MemoryRecord(
            id=row["id"],
            scope=scope,
            kind=_enum_from_storage(row["kind"], MemoryKind, "kind"),
            content=row["content"],
            metadata=metadata,
            status=_enum_from_storage(row["status"], MemoryStatus, "status"),
            confidence=row["confidence"],
            observed_at=_timestamp_from_storage(row["observed_at"], "observed_at"),
            valid_from=(
                _timestamp_from_storage(valid_from_raw, "valid_from")
                if valid_from_raw is not None
                else None
            ),
            valid_to=(
                _timestamp_from_storage(valid_to_raw, "valid_to")
                if valid_to_raw is not None
                else None
            ),
            created_at=_timestamp_from_storage(row["created_at"], "created_at"),
            updated_at=_timestamp_from_storage(row["updated_at"], "updated_at"),
            superseded_at=superseded_at,
            previous_valid_to=previous_valid_to,
        )
    except AgentMemoryError:
        # Domain errors (e.g. ValidationError) keep their type so callers can
        # map them to the right status code instead of a storage failure.
        raise
    except Exception as error:
        raise StorageError(
            f"Failed to hydrate memory row from {path}: {error}"
        ) from error


def _row_to_event(path: Path, row: sqlite3.Row) -> MemoryEvent:
    try:
        payload = json.loads(row["payload_json"])
        return MemoryEvent(
            id=row["id"],
            scope=_scope_from_row(row),
            event_type=_enum_from_storage(
                row["event_type"], MemoryEventType, "event_type"
            ),
            payload=payload,
            occurred_at=_timestamp_from_storage(row["occurred_at"], "occurred_at"),
            created_at=_timestamp_from_storage(row["created_at"], "created_at"),
            memory_id=row["memory_id"],
            idempotency_key=row["idempotency_key"],
        )
    except AgentMemoryError:
        raise
    except Exception as error:
        raise StorageError(
            f"Failed to hydrate memory event from {path}: {error}"
        ) from error


def _row_to_history(path: Path, row: sqlite3.Row) -> MemoryHistoryEntry:
    try:
        details = json.loads(row["details_json"])
        if not isinstance(details, Mapping):
            raise ValidationError("stored memory history details must be a mapping")
        return MemoryHistoryEntry(
            id=row["id"],
            memory_id=row["memory_id"],
            event_id=row["event_id"],
            action=_enum_from_storage(row["action"], MemoryEventType, "action"),
            status=_enum_from_storage(row["status"], MemoryStatus, "status"),
            details=dict(details),
            created_at=_timestamp_from_storage(row["created_at"], "created_at"),
        )
    except AgentMemoryError:
        raise
    except Exception as error:
        raise StorageError(
            f"Failed to hydrate memory history from {path}: {error}"
        ) from error


def _row_to_relation(
    path: Path,
    row: sqlite3.Row,
    scope: MemoryScope,
) -> MemoryRelation:
    try:
        return MemoryRelation(
            id=row["id"],
            scope=scope,
            source_id=row["source_id"],
            target_id=row["target_id"],
            relation_type=row["relation_type"],
            valid_from=(
                _timestamp_from_storage(row["valid_from"], "valid_from")
                if row["valid_from"] is not None
                else None
            ),
            valid_to=(
                _timestamp_from_storage(row["valid_to"], "valid_to")
                if row["valid_to"] is not None
                else None
            ),
            confidence=row["confidence"],
            event_id=row["event_id"],
            created_at=_timestamp_from_storage(row["created_at"], "created_at"),
        )
    except AgentMemoryError:
        raise
    except Exception as error:
        raise StorageError(
            f"Failed to hydrate memory relation from {path}: {error}"
        ) from error


def _row_to_lifecycle_record(
    path: Path,
    row: sqlite3.Row,
    *,
    base_record: MemoryRecord | None = None,
) -> MemoryRecord:
    try:
        base = _row_to_record(path, row) if base_record is None else base_record
        l_status = _enum_from_storage(
            row["lifecycle_status"], MemoryStatus, "lifecycle_status"
        )
        l_valid_from = (
            _timestamp_from_storage(row["lifecycle_valid_from"], "valid_from")
            if row["lifecycle_valid_from"] is not None
            else None
        )
        l_valid_to = (
            _timestamp_from_storage(row["lifecycle_valid_to"], "valid_to")
            if row["lifecycle_valid_to"] is not None
            else None
        )
        if (
            l_status == base.status
            and l_valid_from == base.valid_from
            and l_valid_to == base.valid_to
        ):
            return base
        return replace(
            base,
            status=l_status,
            valid_from=l_valid_from,
            valid_to=l_valid_to,
        )
    except AgentMemoryError:
        # StorageError and ValidationError both keep their original type.
        raise
    except Exception as error:
        raise StorageError(
            f"Failed to hydrate memory lifecycle from {path}: {error}"
        ) from error

"""Typed public models for MnemoCore's agent-memory API."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import Any, Optional, TypeVar

from ._util import reject_surrogates
from .errors import ScopeError, ValidationError

MAX_IDENTIFIER_LENGTH = 256
MAX_CONTENT_LENGTH = 100_000
MEMORY_ID_PATTERN = re.compile(r"\A[A-Za-z0-9_.:-]{1,64}\Z")
# Bound on nested JSON values accepted by ``_freeze_json_value``. The HTTP API
# layers a stricter policy on top (metadata depth 3); this cap only guards the
# model layer against pathological nesting and cyclic structures.
MAX_JSON_NESTING_DEPTH = 100


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


_EMPTY_FROZEN_MAPPING: Mapping[str, Any] = MappingProxyType({})


def _reject_surrogates(value: str, name: str) -> None:
    if value.isascii():
        return
    reject_surrogates(value, "{} must not contain lone UTF-16 surrogates", name)


def _normalize_identifier(
    value: Optional[str], name: str, *, required: bool
) -> Optional[str]:
    if value is None:
        if required:
            raise ScopeError(f"{name} is required")
        return None
    if not isinstance(value, str):
        raise ScopeError(f"{name} must be a string")

    normalized = value.strip()
    if not normalized:
        if required:
            raise ScopeError(f"{name} must not be blank")
        return None
    if len(normalized) > MAX_IDENTIFIER_LENGTH:
        raise ScopeError(f"{name} must be at most {MAX_IDENTIFIER_LENGTH} characters")
    if any(unicodedata.category(character) == "Cc" for character in normalized):
        raise ScopeError(f"{name} must not contain control characters")
    try:
        normalized.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ScopeError(f"{name} must not contain lone UTF-16 surrogates") from error
    return normalized


def _normalize_datetime(
    value: Any, name: str, *, required: bool = True
) -> Optional[datetime]:
    if value is None:
        if required:
            raise ValidationError(f"{name} is required")
        return None
    if type(value) is datetime and value.tzinfo is timezone.utc:
        return value
    if not isinstance(value, datetime):
        raise ValidationError(f"{name} must be a datetime")
    try:
        offset = value.utcoffset()
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(f"{name} must be timezone-aware") from error
    if value.tzinfo is None or offset is None:
        raise ValidationError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(
            f"{name} must be a valid timezone-aware datetime"
        ) from error


def _freeze_json_value(
    value: Any,
    name: str,
    _depth: int = 0,
    _ancestors: frozenset[int] = frozenset(),
) -> Any:
    if _depth > MAX_JSON_NESTING_DEPTH:
        raise ValidationError(
            f"{name} exceeds the maximum nesting depth of {MAX_JSON_NESTING_DEPTH}"
        )
    if isinstance(value, Mapping):
        if not value:
            return _EMPTY_FROZEN_MAPPING
        if id(value) in _ancestors:
            raise ValidationError(f"{name} contains a cyclic reference")
        _ancestors = _ancestors | {id(value)}
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValidationError(f"{name} keys must be strings")
            _reject_surrogates(key, f"{name} key")
            frozen[key] = _freeze_json_value(
                item, f"{name}.{key}", _depth + 1, _ancestors
            )
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        if not value:
            return ()
        if id(value) in _ancestors:
            raise ValidationError(f"{name} contains a cyclic reference")
        _ancestors = _ancestors | {id(value)}
        return tuple(
            _freeze_json_value(item, name, _depth + 1, _ancestors) for item in value
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise ValidationError(f"{name} must not contain non-finite floats")
    if isinstance(value, str):
        _reject_surrogates(value, name)
        return value
    if value is None or isinstance(value, (int, float, bool)):
        return value
    raise ValidationError(f"{name} must contain only JSON-compatible values")


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


def _is_probability(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(value) and 0 <= value <= 1
    except (TypeError, ValueError, OverflowError):
        return False


class MemoryKind(str, Enum):
    OBSERVATION = "observation"
    FACT = "fact"
    EPISODE = "episode"
    PROCEDURE = "procedure"
    PREFERENCE = "preference"
    DECISION = "decision"
    SUMMARY = "summary"


class MemoryStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    CONTRADICTED = "contradicted"
    QUARANTINED = "quarantined"
    FORGOTTEN = "forgotten"


class MemoryEventType(str, Enum):
    REMEMBERED = "remembered"
    REINFORCED = "reinforced"
    SUPERSEDED = "superseded"
    CONTRADICTED = "contradicted"
    QUARANTINED = "quarantined"
    FORGOTTEN = "forgotten"
    RESTORED = "restored"


_EnumT = TypeVar("_EnumT", bound=Enum)


def _coerce_enum(value: Any, enum_cls: type[_EnumT], name: str) -> _EnumT:
    """Coerce a raw string value to *enum_cls*, rejecting anything invalid."""
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value)
        except ValueError as error:
            allowed = ", ".join(repr(item.value) for item in enum_cls)
            raise ValidationError(
                f"{name} must be one of {allowed}, got {value!r}"
            ) from error
    raise ValidationError(
        f"{name} must be a {enum_cls.__name__} member or its string value, "
        f"got {type(value).__name__}"
    )


@dataclass(frozen=True, slots=True)
class MemoryScope:
    user_id: str
    agent_id: str
    tenant_id: str = "local"
    project_id: Optional[str] = None
    session_id: Optional[str] = None

    def __post_init__(self) -> None:
        for name, required in (
            ("tenant_id", True),
            ("user_id", True),
            ("agent_id", True),
            ("project_id", False),
            ("session_id", False),
        ):
            value = _normalize_identifier(getattr(self, name), name, required=required)
            object.__setattr__(self, name, value)

    @property
    def scope_key(self) -> str:
        """Return an unambiguous stable key for this exact scope."""
        return json.dumps(
            [
                self.tenant_id,
                self.user_id,
                self.agent_id,
                self.project_id,
                self.session_id,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    id: str
    scope: MemoryScope
    kind: MemoryKind
    content: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    status: MemoryStatus = MemoryStatus.ACTIVE
    confidence: float = 1.0
    observed_at: datetime = field(default_factory=utc_now)
    valid_from: Optional[datetime] = None
    valid_to: Optional[datetime] = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    # A missing supersession timestamp means the prior interval is unknown.
    # With a timestamp, previous_valid_to=None means it was open-ended.
    superseded_at: Optional[datetime] = None
    previous_valid_to: Optional[datetime] = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not MEMORY_ID_PATTERN.fullmatch(self.id):
            raise ValidationError("id must match ^[A-Za-z0-9_.:-]{1,64}$")
        object.__setattr__(self, "kind", _coerce_enum(self.kind, MemoryKind, "kind"))
        object.__setattr__(
            self, "status", _coerce_enum(self.status, MemoryStatus, "status")
        )
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValidationError("content must not be blank")
        _reject_surrogates(self.content, "content")
        if len(self.content) > MAX_CONTENT_LENGTH:
            raise ValidationError(
                f"content must be at most {MAX_CONTENT_LENGTH} characters"
            )
        if not _is_probability(self.confidence):
            raise ValidationError("confidence must be between 0 and 1")
        if not isinstance(self.metadata, Mapping):
            raise ValidationError("metadata must be a mapping")
        object.__setattr__(
            self, "metadata", _freeze_json_value(self.metadata, "metadata")
        )
        for name, required in (
            ("observed_at", True),
            ("valid_from", False),
            ("valid_to", False),
            ("created_at", True),
            ("updated_at", True),
            ("superseded_at", False),
            ("previous_valid_to", False),
        ):
            value = _normalize_datetime(getattr(self, name), name, required=required)
            object.__setattr__(self, name, value)
        if (
            self.valid_from is not None
            and self.valid_to is not None
            and self.valid_to <= self.valid_from
        ):
            raise ValidationError("valid_to must be after valid_from")
        _validate_supersession_fields(self)

    def __hash__(self) -> int:
        # ``metadata`` is a (possibly nested) immutable mapping and therefore
        # unhashable, so it is excluded from the hash. This stays consistent
        # with ``__eq__``: equal records always hash equal.
        return hash(
            (
                self.id,
                self.scope,
                self.kind,
                self.content,
                self.status,
                self.confidence,
                self.observed_at,
                self.valid_from,
                self.valid_to,
                self.created_at,
                self.updated_at,
                self.superseded_at,
                self.previous_valid_to,
            )
        )


def _validate_supersession_fields(record: MemoryRecord) -> None:
    """Enforce the documented supersession invariants on one record.

    1. ``previous_valid_to`` requires ``superseded_at``: a missing
       supersession timestamp means the prior interval is unknown.
    2. ``superseded_at`` must not be set on an active record.
    3. ``superseded_at`` must not predate ``created_at`` (knowledge-time order).
    4. ``previous_valid_to`` must leave a non-empty prior interval when
       ``valid_from`` is known (``previous_valid_to=None`` means open-ended).
    5. ``previous_valid_to`` must be strictly after the shortened ``valid_to``
       when both valid-time bounds are set (supersession narrows valid-time
       and is independent of knowledge-time ``superseded_at``).
    """
    if record.previous_valid_to is not None and record.superseded_at is None:
        raise ValidationError(
            "previous_valid_to requires superseded_at; without a supersession "
            "timestamp the prior interval is unknown"
        )
    if record.superseded_at is not None:
        if record.status is MemoryStatus.ACTIVE:
            raise ValidationError(
                "superseded_at must not be set while status is active"
            )
        if record.superseded_at < record.created_at:
            raise ValidationError("superseded_at must not be before created_at")
    if (
        record.previous_valid_to is not None
        and record.valid_from is not None
        and record.previous_valid_to <= record.valid_from
    ):
        raise ValidationError("previous_valid_to must be after valid_from")
    if (
        record.previous_valid_to is not None
        and record.valid_to is not None
        and record.previous_valid_to <= record.valid_to
    ):
        raise ValidationError("previous_valid_to must be after valid_to")


@dataclass(frozen=True, slots=True)
class MemoryEvent:
    id: str
    scope: MemoryScope
    event_type: MemoryEventType
    payload: Mapping[str, Any]
    occurred_at: datetime = field(default_factory=utc_now)
    created_at: datetime = field(default_factory=utc_now)
    memory_id: Optional[str] = None
    idempotency_key: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.payload, Mapping):
            raise ValidationError("payload must be a mapping")
        object.__setattr__(self, "payload", _freeze_json_value(self.payload, "payload"))
        for name in ("occurred_at", "created_at"):
            value = _normalize_datetime(getattr(self, name), name)
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class MemoryHistoryEntry:
    id: str
    memory_id: str
    event_id: str
    action: MemoryEventType
    status: MemoryStatus
    created_at: datetime = field(default_factory=utc_now)
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.details, Mapping):
            raise ValidationError("details must be a mapping")
        object.__setattr__(self, "details", _freeze_json_value(self.details, "details"))
        object.__setattr__(
            self, "created_at", _normalize_datetime(self.created_at, "created_at")
        )


@dataclass(frozen=True, slots=True)
class MemoryRelation:
    id: str
    scope: MemoryScope
    source_id: str
    target_id: str
    relation_type: str
    valid_from: Optional[datetime]
    valid_to: Optional[datetime]
    confidence: float
    event_id: str
    created_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        for name in ("id", "source_id", "target_id", "relation_type", "event_id"):
            try:
                value = _normalize_identifier(getattr(self, name), name, required=True)
            except ScopeError as error:
                raise ValidationError(str(error)) from error
            object.__setattr__(self, name, value)
        if not isinstance(self.scope, MemoryScope):
            raise ValidationError("scope must be a MemoryScope")
        if not _is_probability(self.confidence):
            raise ValidationError("confidence must be between 0 and 1")
        for name, required in (
            ("valid_from", False),
            ("valid_to", False),
            ("created_at", True),
        ):
            normalized_relation_datetime = _normalize_datetime(
                getattr(self, name), name, required=required
            )
            object.__setattr__(self, name, normalized_relation_datetime)
        if (
            self.valid_from is not None
            and self.valid_to is not None
            and self.valid_to <= self.valid_from
        ):
            raise ValidationError("valid_to must be after valid_from")


@dataclass(frozen=True, slots=True)
class RecallResult:
    memory: MemoryRecord
    score: float
    score_components: Mapping[str, Any] = field(default_factory=dict)
    reason: str = ""
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not _is_finite_number(self.score):
            raise ValidationError("score must be finite")
        if not isinstance(self.score_components, Mapping):
            raise ValidationError("score_components must be a mapping")
        object.__setattr__(
            self,
            "score_components",
            _freeze_json_value(self.score_components, "score_components"),
        )
        if not isinstance(self.reason, str):
            raise ValidationError("reason must be a string")
        _reject_surrogates(self.reason, "reason")
        if isinstance(self.evidence_ids, (str, bytes)):
            raise ValidationError("evidence_ids must be a sequence of strings")
        try:
            evidence_ids = tuple(self.evidence_ids)
        except TypeError as error:
            raise ValidationError(
                "evidence_ids must be a sequence of strings"
            ) from error
        if any(
            not isinstance(event_id, str) or not event_id for event_id in evidence_ids
        ):
            raise ValidationError("evidence_ids must contain non-empty strings")
        for event_id in evidence_ids:
            _reject_surrogates(event_id, "evidence_ids")
        object.__setattr__(self, "evidence_ids", evidence_ids)


def _validate_finite_score(score: Any) -> None:
    if not _is_finite_number(score):
        raise ValidationError("score must be finite")


def _freeze_score_components(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValidationError("score_components must be a mapping")
    frozen = _freeze_json_value(value, "score_components")
    if not isinstance(frozen, Mapping):
        raise ValidationError("score_components must be a mapping")
    return frozen


def _normalize_evidence_ids(value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise ValidationError("evidence_ids must be a sequence of strings")
    try:
        evidence_ids = tuple(value)
    except TypeError as error:
        raise ValidationError("evidence_ids must be a sequence of strings") from error
    if any(not isinstance(event_id, str) or not event_id for event_id in evidence_ids):
        raise ValidationError("evidence_ids must contain non-empty strings")
    return evidence_ids


def _validate_non_negative_integer(value: Any, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValidationError(f"{name} must be a non-negative integer")


def _normalize_context_items(
    value: Any,
    name: str,
    seen_memory_ids: set[str],
) -> tuple["ContextItem", ...]:
    if isinstance(value, (str, bytes)):
        raise ValidationError(f"{name} must be a sequence of ContextItem")
    try:
        items = tuple(value)
    except TypeError as error:
        raise ValidationError(f"{name} must be a sequence of ContextItem") from error
    if any(not isinstance(item, ContextItem) for item in items):
        raise ValidationError(f"{name} must contain only ContextItem")
    for item in items:
        if item.receipt.memory_id in seen_memory_ids:
            raise ValidationError("context items must not repeat a memory_id")
        seen_memory_ids.add(item.receipt.memory_id)
    return items


def _normalize_memory_id_tuple(value: Any, name: str) -> tuple[str, ...]:
    """Return *value* as an order-preserving, deduplicated tuple of memory ids."""
    if isinstance(value, (str, bytes)):
        raise ValidationError(f"{name} must be a sequence of strings")
    try:
        items = tuple(value)
    except TypeError as error:
        raise ValidationError(f"{name} must be a sequence of strings") from error
    if any(not isinstance(item, str) or not item for item in items):
        raise ValidationError(f"{name} must contain non-empty strings")
    for item in items:
        _reject_surrogates(item, name)
    return tuple(dict.fromkeys(items))


def _normalize_source_revision_fields(
    revised: Any, stale_source_ids: Any
) -> tuple[str, ...]:
    """Validate the paired staleness fields and return the normalized ids.

    The flag and the id list always travel together: a revised memory names at
    least one stale source, and a memory that is not revised names none.
    """
    if not isinstance(revised, bool):
        raise ValidationError("source_revised_since_derivation must be a boolean")
    stale_ids = _normalize_memory_id_tuple(stale_source_ids, "stale_source_ids")
    if revised and not stale_ids:
        raise ValidationError(
            "source_revised_since_derivation requires at least one stale_source_id"
        )
    if stale_ids and not revised:
        raise ValidationError(
            "stale_source_ids requires source_revised_since_derivation"
        )
    return stale_ids


def _normalize_unavailable_source_ids(
    unavailable_source_ids: Any, stale_source_ids: tuple[str, ...]
) -> tuple[str, ...]:
    """Validate ``unavailable_source_ids`` as a subset of the stale ids."""
    unavailable = _normalize_memory_id_tuple(
        unavailable_source_ids, "unavailable_source_ids"
    )
    if not set(unavailable) <= set(stale_source_ids):
        raise ValidationError("unavailable_source_ids must be among stale_source_ids")
    return unavailable


def _validate_verdict_flags(revalidated: Any, revised: bool) -> None:
    if not isinstance(revalidated, bool):
        raise ValidationError("revalidated must be a boolean")
    if revalidated and revised:
        raise ValidationError("a revalidated memory cannot also be source-revised")


@dataclass(frozen=True, slots=True)
class SourceRevision:
    """Read-time verdict on whether a derived memory's sources moved on.

    ``source_revised_since_derivation`` is true when any transitive
    ``derived_from`` ancestor is no longer the live, active revision the memory
    was derived from, and no explicit revalidation of this exact memory still
    holds. ``stale_source_ids`` names those ancestors. ``revalidated`` is true
    only while a recorded revalidation of this memory matches every ancestor's
    current supersession head.

    ``unavailable_source_ids`` is the subset of ``stale_source_ids`` that no
    longer has a trustworthy current revision in this scope: the ancestor (or
    the head of its supersession chain) is quarantined, forgotten, of unknown
    status, forked or cyclic, or it has no row in the scope at all (erased,
    or left out of an imported bundle). Such a memory is rendered with a
    companion marker, so a reader can tell "a source was quarantined or
    removed" apart from a routine supersession. Every unavailable source
    except an absent one also blocks ``revalidate()``; an absent one can be
    re-anchored explicitly as absent.
    """

    memory_id: str
    source_revised_since_derivation: bool = False
    stale_source_ids: tuple[str, ...] = ()
    revalidated: bool = False
    unavailable_source_ids: tuple[str, ...] = ()
    eligibility_changed_since_review: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.memory_id, str) or not self.memory_id:
            raise ValidationError("memory_id must be a non-empty string")
        _reject_surrogates(self.memory_id, "memory_id")
        stale_ids = _normalize_source_revision_fields(
            self.source_revised_since_derivation, self.stale_source_ids
        )
        object.__setattr__(self, "stale_source_ids", stale_ids)
        _validate_verdict_flags(self.revalidated, self.source_revised_since_derivation)
        if not isinstance(self.eligibility_changed_since_review, bool):
            raise ValidationError("eligibility_changed_since_review must be a boolean")
        object.__setattr__(
            self,
            "unavailable_source_ids",
            _normalize_unavailable_source_ids(self.unavailable_source_ids, stale_ids),
        )

    @property
    def review_current(self) -> bool:
        """Whether a live native review has not been invalidated by eligibility changes.

        ``observe_memory_inputs().review_current`` is stricter and also checks
        active status, complete lineage and journaled eligibility history.
        """
        return self.revalidated and not self.eligibility_changed_since_review


@dataclass(frozen=True, slots=True)
class MemoryReceipt:
    """Provenance for either a timeline explanation or a compiled context item.

    The trailing verdict fields mirror :class:`SourceRevision`.
    ``source_revision_checked`` is True when a verdict for this memory was
    actually read; False means "not checked", so a False
    ``source_revised_since_derivation`` then says nothing. A receipt that
    carries any positive verdict (revised or revalidated) is always checked.
    ``revalidated`` distinguishes "reviewed after a source moved" from
    "derived from the current head and never reviewed": both have no stale
    sources.
    """

    memory: Optional[MemoryRecord] = None
    memory_id: Optional[str] = None
    scope: Optional[MemoryScope] = None
    kind: Optional[MemoryKind] = None
    score: Optional[float] = None
    score_components: Mapping[str, Any] = field(default_factory=dict)
    reason: str = ""
    evidence_ids: tuple[str, ...] = ()
    estimated_tokens: int = 1
    evidence_event_ids: tuple[str, ...] = ()
    evidence_memory_ids: tuple[str, ...] = ()
    relations: tuple[MemoryRelation, ...] = ()
    history: tuple[MemoryHistoryEntry, ...] = ()
    explanation: str = ""
    source_revised_since_derivation: bool = False
    stale_source_ids: tuple[str, ...] = ()
    revalidated: bool = False
    unavailable_source_ids: tuple[str, ...] = ()
    source_revision_checked: bool = False
    eligibility_changed_since_review: bool = False

    def __post_init__(self) -> None:
        stale_ids = _normalize_source_revision_fields(
            self.source_revised_since_derivation, self.stale_source_ids
        )
        object.__setattr__(self, "stale_source_ids", stale_ids)
        _validate_verdict_flags(self.revalidated, self.source_revised_since_derivation)
        object.__setattr__(
            self,
            "unavailable_source_ids",
            _normalize_unavailable_source_ids(self.unavailable_source_ids, stale_ids),
        )
        if not isinstance(self.source_revision_checked, bool):
            raise ValidationError("source_revision_checked must be a boolean")
        if not isinstance(self.eligibility_changed_since_review, bool):
            raise ValidationError("eligibility_changed_since_review must be a boolean")
        if (
            self.source_revised_since_derivation
            or self.revalidated
            or self.eligibility_changed_since_review
        ):
            object.__setattr__(self, "source_revision_checked", True)
        if self.memory is not None:
            if not isinstance(self.memory, MemoryRecord):
                raise ValidationError("memory must be a MemoryRecord")
            for name in ("evidence_event_ids", "evidence_memory_ids"):
                value = getattr(self, name)
                if isinstance(value, (str, bytes)):
                    raise ValidationError(f"{name} must be a sequence of strings")
                try:
                    normalized = tuple(
                        _normalize_identifier(item, name, required=True)
                        for item in value
                    )
                except (TypeError, ScopeError) as error:
                    raise ValidationError(
                        f"{name} must contain nonblank strings"
                    ) from error
                object.__setattr__(self, name, normalized)
            for name, expected_type in (
                ("relations", MemoryRelation),
                ("history", MemoryHistoryEntry),
            ):
                value = getattr(self, name)
                if isinstance(value, (str, bytes)):
                    raise ValidationError(f"{name} must be a sequence")
                try:
                    normalized = tuple(value)
                except TypeError as error:
                    raise ValidationError(f"{name} must be a sequence") from error
                if any(not isinstance(item, expected_type) for item in normalized):
                    raise ValidationError(f"{name} contains an invalid item")
                object.__setattr__(self, name, normalized)
            if not isinstance(self.explanation, str) or not self.explanation.strip():
                raise ValidationError("explanation must not be blank")
            _reject_surrogates(self.explanation, "explanation")
            return
        if not isinstance(self.memory_id, str) or not self.memory_id:
            raise ValidationError("memory_id must be a non-empty string")
        _reject_surrogates(self.memory_id, "memory_id")
        if not isinstance(self.scope, MemoryScope):
            raise ValidationError("scope must be a MemoryScope")
        _validate_finite_score(self.score)
        object.__setattr__(
            self,
            "score_components",
            _freeze_score_components(self.score_components),
        )
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValidationError("reason must not be blank")
        _reject_surrogates(self.reason, "reason")
        object.__setattr__(
            self, "evidence_ids", _normalize_evidence_ids(self.evidence_ids)
        )
        _validate_non_negative_integer(self.estimated_tokens, "estimated_tokens")
        if self.estimated_tokens < 1:
            raise ValidationError("estimated_tokens must be a positive integer")

    @property
    def review_current(self) -> bool:
        """Whether a live native review has not been invalidated by eligibility changes."""
        return self.revalidated and not self.eligibility_changed_since_review


@dataclass(frozen=True, slots=True)
class ContextItem:
    """One context item and the receipt that explains why it was selected."""

    content: str
    receipt: MemoryReceipt

    def __post_init__(self) -> None:
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValidationError("content must not be blank")
        _reject_surrogates(self.content, "content")
        if not isinstance(self.receipt, MemoryReceipt):
            raise ValidationError("receipt must be a MemoryReceipt")

    @property
    def source_revised_since_derivation(self) -> bool:
        """Whether a source of this item was revised after it was derived."""
        return self.receipt.source_revised_since_derivation

    @property
    def stale_source_ids(self) -> tuple[str, ...]:
        """The transitive sources that make this item stale, if any."""
        return self.receipt.stale_source_ids

    @property
    def revalidated(self) -> bool:
        """Whether a recorded review re-affirmed this item against current heads."""
        return self.receipt.revalidated

    @property
    def unavailable_source_ids(self) -> tuple[str, ...]:
        """Stale sources that were quarantined or removed, not just revised."""
        return self.receipt.unavailable_source_ids

    @property
    def source_revision_checked(self) -> bool:
        """Whether a source-revision verdict was read for this item."""
        return self.receipt.source_revision_checked

    @property
    def eligibility_changed_since_review(self) -> bool:
        """Whether an eligibility event followed this item's live native review."""
        return self.receipt.eligibility_changed_since_review

    @property
    def review_current(self) -> bool:
        """Whether a live native review has not been invalidated by eligibility changes."""
        return self.receipt.review_current


@dataclass(frozen=True, slots=True)
class ContextPack:
    """A bounded, leveled briefing assembled from explainable recall results."""

    query: str
    token_budget: int
    estimated_tokens: int
    core: tuple[ContextItem, ...] = ()
    working: tuple[ContextItem, ...] = ()
    episodic: tuple[ContextItem, ...] = ()
    semantic: tuple[ContextItem, ...] = ()
    procedural: tuple[ContextItem, ...] = ()
    # Active recall results that matched but did not fit the remaining budget.
    skipped_ids: tuple[str, ...] = ()
    # True only when the store supplied source-revision verdicts for this pack.
    # False means "not checked": a False ``source_revised_since_derivation`` on
    # an item then says nothing about whether its sources changed.
    source_revisions_checked: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValidationError("query must not be blank")
        _reject_surrogates(self.query, "query")
        if not isinstance(self.source_revisions_checked, bool):
            raise ValidationError("source_revisions_checked must be a boolean")
        _validate_non_negative_integer(self.token_budget, "token_budget")
        _validate_non_negative_integer(self.estimated_tokens, "estimated_tokens")
        if self.token_budget < 1:
            raise ValidationError("token_budget must be a positive integer")
        if self.estimated_tokens > self.token_budget:
            raise ValidationError("estimated_tokens must not exceed token_budget")
        seen_memory_ids: set[str] = set()
        for name in ("core", "working", "episodic", "semantic", "procedural"):
            items = _normalize_context_items(getattr(self, name), name, seen_memory_ids)
            object.__setattr__(self, name, items)
        skipped_ids = _normalize_memory_id_tuple(self.skipped_ids, "skipped_ids")
        if not seen_memory_ids.isdisjoint(skipped_ids):
            raise ValidationError("skipped_ids must not name a selected memory_id")
        object.__setattr__(self, "skipped_ids", skipped_ids)

    def _items(self) -> tuple[ContextItem, ...]:
        return (
            *self.core,
            *self.working,
            *self.episodic,
            *self.semantic,
            *self.procedural,
        )

    @property
    def source_revisions_expected_count(self) -> int:
        """How many selected items a full verdict set would cover."""
        return len(self._items())

    @property
    def source_revisions_checked_count(self) -> int:
        """How many selected items carry a verdict that was actually read.

        ``source_revisions_checked`` only says that verdicts were supplied at
        all; a partial mapping still sets it. Compare this count with
        :attr:`source_revisions_expected_count` to see whether every selected
        item was really covered.
        """
        return sum(1 for item in self._items() if item.source_revision_checked)

    @property
    def source_revisions_unchecked_ids(self) -> tuple[str, ...]:
        """Selected memory ids with no verdict, in field order."""
        return tuple(
            _receipt_memory_id(item.receipt)
            for item in self._items()
            if not item.source_revision_checked
        )


def _receipt_memory_id(receipt: MemoryReceipt) -> str:
    # A receipt without ``memory_id`` always carries its ``memory``.
    if receipt.memory_id is None and receipt.memory is not None:
        return receipt.memory.id
    return receipt.memory_id or ""

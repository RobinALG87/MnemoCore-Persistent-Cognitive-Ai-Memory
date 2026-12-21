"""Read-only observation of derived-memory inputs: the public result shape.

``observe_memory_inputs()`` answers, for each requested memory id in one exact
scope and one SQLite read snapshot, whether the memory and the transitive
sources it was derived from are still valid, traceable and sufficiently
checked. The result keeps dimensions that a single flag would conflate:

- ``record_status`` is the subject's own state; ancestors never mask it.
- ``origin_matches_current`` compares *revision identity only*: the immutable
  source ids the memory was derived from against their current supersession
  heads (``True`` / ``False`` / ``None`` when unresolved). A known mismatch is
  ``False`` even when coverage is incomplete.
- ``eligibility_changed_since_derivation`` tracks quarantine, restore and
  forget events on those sources, read from the hash-chained audit journal.
  Identity and eligibility history are independent.
- ``revalidated`` is the native, unchanged ``source_revisions()`` verdict;
  ``review_current`` is the strict reading (live review, complete lineage and
  no eligibility change on the subject or its sources after the review).
- ``lineage_complete``, ``required_count``, ``checked_count`` and
  ``unchecked_ids`` describe ancestor coverage of one record. Record coverage
  of a batch is reported separately on :class:`MemoryInputObservations`.

Nothing here grants trust or makes an authorization decision: an observation
is evidence for a consumer's own policy. ``unknown`` never means valid.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from .errors import ValidationError

OBSERVATION_SCHEMA = "mnemocore.memory-input-observation/1"

#: Closed status vocabulary, highest severity first.
OBSERVATION_STATUSES = frozenset(
    {
        "quarantined",
        "inactive",
        "revoked",
        "conflict",
        "unknown",
        "revalidated",
        "stale",
        "current",
    }
)

#: Closed, stable reason-code vocabulary. Codes never carry free text.
REASON_CODES = frozenset(
    {
        "RECORD_UNAVAILABLE",
        "RECORD_QUARANTINED",
        "RECORD_INACTIVE",
        "RECORD_ELIGIBILITY_CHANGED",
        "SOURCE_REVISED",
        "SOURCE_QUARANTINED",
        "SOURCE_REVOKED",
        "SOURCE_CONFLICTED",
        "SOURCE_MISSING",
        "SOURCE_REVISION_AMBIGUOUS",
        "SOURCE_ELIGIBILITY_CHANGED",
        "ELIGIBILITY_HISTORY_UNKNOWN",
        "LINEAGE_DEPTH_EXCEEDED",
        "LINEAGE_CYCLE",
        "REVIEW_NOT_CURRENT",
        "REVIEW_PREDATES_ELIGIBILITY_CHANGE",
        "ANCESTOR_NOT_CURRENT",
    }
)

#: Quarantine reasons are exposed only as one of these codes. Any other stored
#: (free-text) reason reads as ``unspecified``; the text stays in the store.
QUARANTINE_REASON_CODES = frozenset(
    {
        "withdrawn",
        "disputed",
        "incorrect",
        "expired",
        "unsafe",
        "security",
        "privacy",
        "unspecified",
    }
)


def quarantine_reason_code(reason: Any) -> str:
    """Map a stored quarantine reason onto :data:`QUARANTINE_REASON_CODES`."""
    if isinstance(reason, str):
        code = reason.strip().casefold()
        if code in QUARANTINE_REASON_CODES:
            return code
    return "unspecified"


def _require_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValidationError(f"{name} must be a non-empty string")
    return value


def _optional_str(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    return _require_str(value, name)


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationError(f"{name} must be a boolean")
    return value


def _optional_bool(value: Any, name: str) -> Optional[bool]:
    if value is None:
        return None
    return _require_bool(value, name)


def _require_count(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValidationError(f"{name} must be a non-negative integer")
    return value


def _optional_count(value: Any, name: str) -> Optional[int]:
    if value is None:
        return None
    return _require_count(value, name)


def _id_tuple(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise ValidationError(f"{name} must be a sequence of ids")
    try:
        items = tuple(value)
    except TypeError as error:
        raise ValidationError(f"{name} must be a sequence of ids") from error
    for item in items:
        _require_str(item, name)
    if len(set(items)) != len(items):
        raise ValidationError(f"{name} must not contain duplicates")
    return items


@dataclass(frozen=True, slots=True)
class SourceObservation:
    """What one snapshot saw of one transitive source of a derived memory.

    ``source_id`` is the exact (immutable) revision the memory was derived
    from; ``current_revision_id`` is the head of its supersession chain now,
    or ``None`` when the source has no row in the scope or its chain is forked
    or cyclic. ``revision_matches`` compares the two (``None`` = unresolved).
    ``eligibility_generation`` counts quarantine / restore / forget journal
    entries of the current revision since it was minted (``None`` when the
    journal cannot establish that, e.g. after a bundle import).
    ``checked`` is True when the source was conclusively observed, including a
    known negative result.
    """

    source_id: str
    depth: int
    present: bool = False
    status: Optional[str] = None
    current_revision_id: Optional[str] = None
    current_revision_status: Optional[str] = None
    revision_matches: Optional[bool] = None
    eligibility_generation: Optional[int] = None
    eligibility_changed_since_derivation: Optional[bool] = None
    quarantine_reason: Optional[str] = None
    checked: bool = False
    prior_quarantine_reason: Optional[str] = None

    def __post_init__(self) -> None:
        _require_str(self.source_id, "source_id")
        if (
            not isinstance(self.depth, int)
            or isinstance(self.depth, bool)
            or self.depth < 1
        ):
            raise ValidationError("depth must be a positive integer")
        _require_bool(self.present, "present")
        _optional_str(self.status, "status")
        _optional_str(self.current_revision_id, "current_revision_id")
        _optional_str(self.current_revision_status, "current_revision_status")
        _optional_bool(self.revision_matches, "revision_matches")
        _optional_count(self.eligibility_generation, "eligibility_generation")
        _optional_bool(
            self.eligibility_changed_since_derivation,
            "eligibility_changed_since_derivation",
        )
        if (
            self.quarantine_reason is not None
            and self.quarantine_reason not in QUARANTINE_REASON_CODES
        ):
            raise ValidationError("quarantine_reason must be an allowlisted code")
        if (
            self.prior_quarantine_reason is not None
            and self.prior_quarantine_reason not in QUARANTINE_REASON_CODES
        ):
            raise ValidationError("prior_quarantine_reason must be an allowlisted code")
        _require_bool(self.checked, "checked")
        if self.checked and (not self.present or self.current_revision_id is None):
            raise ValidationError("a checked source needs a resolved current revision")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "depth": self.depth,
            "present": self.present,
            "status": self.status,
            "current_revision_id": self.current_revision_id,
            "current_revision_status": self.current_revision_status,
            "revision_matches": self.revision_matches,
            "eligibility_generation": self.eligibility_generation,
            "eligibility_changed_since_derivation": (
                self.eligibility_changed_since_derivation
            ),
            "quarantine_reason": self.quarantine_reason,
            "prior_quarantine_reason": self.prior_quarantine_reason,
            "checked": self.checked,
        }


@dataclass(frozen=True, slots=True)
class MemoryInputObservation:
    """One scoped, read-only observation of one requested memory id.

    The defaults describe an unavailable result (see :meth:`unavailable`):
    nothing about a record that is absent from this exact scope is disclosed,
    whether it never existed, was erased or lives in another scope.
    See ``docs/MEMORY_INPUT_OBSERVATION.md`` for every field.
    """

    memory_id: str
    available: bool = False
    status: str = "unknown"
    record_status: Optional[str] = None
    current_revision_id: Optional[str] = None
    derived: Optional[bool] = None
    origin_matches_current: Optional[bool] = None
    eligibility_changed_since_derivation: Optional[bool] = None
    source_revised_since_derivation: Optional[bool] = None
    stale_source_ids: tuple[str, ...] = ()
    unavailable_source_ids: tuple[str, ...] = ()
    revalidated: bool = False
    review_recorded: bool = False
    review_ref: Optional[str] = None
    review_current: bool = False
    eligibility_changed_since_review: Optional[bool] = None
    eligibility_generation: Optional[int] = None
    lineage_complete: bool = False
    required_count: Optional[int] = None
    checked_count: int = 0
    unchecked_ids: tuple[str, ...] = ()
    changed_ids: tuple[str, ...] = ()
    quarantined_ids: tuple[str, ...] = ()
    revoked_ids: tuple[str, ...] = ()
    conflicted_ids: tuple[str, ...] = ()
    truncated_at_ids: tuple[str, ...] = ()
    cycle_detected: bool = False
    quarantine_reason: Optional[str] = None
    origin_ref: Optional[str] = None
    dependency_revision: Optional[str] = None
    reason_codes: tuple[str, ...] = ()
    sources: tuple[SourceObservation, ...] = ()
    prior_quarantine_reason: Optional[str] = None
    unreviewed_ancestor_ids: tuple[str, ...] = ()

    @classmethod
    def unavailable(cls, memory_id: str) -> "MemoryInputObservation":
        """The opaque result for an id with no row in the observed scope."""
        return cls(memory_id=memory_id, reason_codes=("RECORD_UNAVAILABLE",))

    def __post_init__(self) -> None:
        _require_str(self.memory_id, "memory_id")
        _require_bool(self.available, "available")
        if self.status not in OBSERVATION_STATUSES:
            raise ValidationError(
                f"status must be one of {sorted(OBSERVATION_STATUSES)}"
            )
        for name in ("record_status", "current_revision_id", "review_ref"):
            _optional_str(getattr(self, name), name)
        for name in ("origin_ref", "dependency_revision"):
            _optional_str(getattr(self, name), name)
        for name in (
            "derived",
            "origin_matches_current",
            "eligibility_changed_since_derivation",
            "source_revised_since_derivation",
            "eligibility_changed_since_review",
        ):
            _optional_bool(getattr(self, name), name)
        for name in (
            "revalidated",
            "review_recorded",
            "review_current",
            "lineage_complete",
            "cycle_detected",
        ):
            _require_bool(getattr(self, name), name)
        _optional_count(self.eligibility_generation, "eligibility_generation")
        _optional_count(self.required_count, "required_count")
        _require_count(self.checked_count, "checked_count")
        if self.required_count is not None and self.checked_count > self.required_count:
            raise ValidationError("checked_count cannot exceed required_count")
        for name in (
            "stale_source_ids",
            "unavailable_source_ids",
            "unchecked_ids",
            "changed_ids",
            "quarantined_ids",
            "revoked_ids",
            "conflicted_ids",
            "truncated_at_ids",
            "unreviewed_ancestor_ids",
        ):
            object.__setattr__(self, name, _id_tuple(getattr(self, name), name))
        codes = tuple(sorted(set(_id_tuple(self.reason_codes, "reason_codes"))))
        unknown = set(codes) - REASON_CODES
        if unknown:
            raise ValidationError(f"unknown reason codes: {sorted(unknown)}")
        object.__setattr__(self, "reason_codes", codes)
        if (
            self.quarantine_reason is not None
            and self.quarantine_reason not in QUARANTINE_REASON_CODES
        ):
            raise ValidationError("quarantine_reason must be an allowlisted code")
        if (
            self.prior_quarantine_reason is not None
            and self.prior_quarantine_reason not in QUARANTINE_REASON_CODES
        ):
            raise ValidationError("prior_quarantine_reason must be an allowlisted code")
        sources = tuple(self.sources)
        if any(not isinstance(item, SourceObservation) for item in sources):
            raise ValidationError("sources must contain SourceObservation items")
        object.__setattr__(self, "sources", sources)
        if self.review_current and not self.revalidated:
            raise ValidationError("review_current requires revalidated")
        if self.revalidated and not self.review_recorded:
            raise ValidationError("revalidated requires review_recorded")
        if self.revalidated and self.source_revised_since_derivation:
            raise ValidationError("a revalidated memory cannot also be source-revised")
        if not self.available and (
            self.status != "unknown" or sources or self.record_status is not None
        ):
            raise ValidationError("an unavailable observation must stay opaque")

    def to_dict(self) -> dict[str, Any]:
        """Return the stable JSON-ready projection (see ``OBSERVATION_SCHEMA``)."""
        return {
            "memory_id": self.memory_id,
            "available": self.available,
            "status": self.status,
            "record_status": self.record_status,
            "current_revision_id": self.current_revision_id,
            "derived": self.derived,
            "origin_matches_current": self.origin_matches_current,
            "eligibility_changed_since_derivation": (
                self.eligibility_changed_since_derivation
            ),
            "source_revised_since_derivation": self.source_revised_since_derivation,
            "stale_source_ids": list(self.stale_source_ids),
            "unavailable_source_ids": list(self.unavailable_source_ids),
            "revalidated": self.revalidated,
            "review_recorded": self.review_recorded,
            "review_ref": self.review_ref,
            "review_current": self.review_current,
            "eligibility_changed_since_review": self.eligibility_changed_since_review,
            "eligibility_generation": self.eligibility_generation,
            "lineage_complete": self.lineage_complete,
            "required_count": self.required_count,
            "checked_count": self.checked_count,
            "unchecked_ids": list(self.unchecked_ids),
            "changed_ids": list(self.changed_ids),
            "quarantined_ids": list(self.quarantined_ids),
            "revoked_ids": list(self.revoked_ids),
            "conflicted_ids": list(self.conflicted_ids),
            "truncated_at_ids": list(self.truncated_at_ids),
            "cycle_detected": self.cycle_detected,
            "quarantine_reason": self.quarantine_reason,
            "prior_quarantine_reason": self.prior_quarantine_reason,
            "unreviewed_ancestor_ids": list(self.unreviewed_ancestor_ids),
            "origin_ref": self.origin_ref,
            "dependency_revision": self.dependency_revision,
            "reason_codes": list(self.reason_codes),
            "sources": [source.to_dict() for source in self.sources],
        }


@dataclass(frozen=True, slots=True)
class MemoryInputObservations:
    """A batch of observations read from one snapshot of one exact scope.

    ``journal_seq`` is the scope's audit-journal head inside that snapshot: a
    monotonic, hash-chained cursor. Two batches with the same ``journal_seq``
    observed the same committed state of the scope. Observations keep the
    order of the (deduplicated) request.
    """

    journal_seq: int
    max_depth: int
    observations: tuple[MemoryInputObservation, ...]
    schema: str = OBSERVATION_SCHEMA

    def __post_init__(self) -> None:
        _require_count(self.journal_seq, "journal_seq")
        if (
            not isinstance(self.max_depth, int)
            or isinstance(self.max_depth, bool)
            or self.max_depth < 1
        ):
            raise ValidationError("max_depth must be a positive integer")
        if self.schema != OBSERVATION_SCHEMA:
            raise ValidationError(f"schema must be {OBSERVATION_SCHEMA!r}")
        observations = tuple(self.observations)
        if any(not isinstance(item, MemoryInputObservation) for item in observations):
            raise ValidationError("observations must be MemoryInputObservation items")
        _id_tuple((item.memory_id for item in observations), "observations")
        object.__setattr__(self, "observations", observations)

    def __iter__(self) -> Iterator[MemoryInputObservation]:
        return iter(self.observations)

    def __len__(self) -> int:
        return len(self.observations)

    def _by_id(self) -> Mapping[str, MemoryInputObservation]:
        return {item.memory_id: item for item in self.observations}

    def __getitem__(self, memory_id: str) -> MemoryInputObservation:
        return self._by_id()[memory_id]

    def get(self, memory_id: str) -> Optional[MemoryInputObservation]:
        return self._by_id().get(memory_id)

    @property
    def requested_count(self) -> int:
        """Distinct ids requested (and observed, available or not)."""
        return len(self.observations)

    @property
    def available_count(self) -> int:
        return sum(1 for item in self.observations if item.available)

    @property
    def unavailable_ids(self) -> tuple[str, ...]:
        return tuple(item.memory_id for item in self.observations if not item.available)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "journal_seq": self.journal_seq,
            "max_depth": self.max_depth,
            "requested_count": self.requested_count,
            "available_count": self.available_count,
            "unavailable_ids": list(self.unavailable_ids),
            "observations": [item.to_dict() for item in self.observations],
        }


__all__ = [
    "OBSERVATION_SCHEMA",
    "OBSERVATION_STATUSES",
    "QUARANTINE_REASON_CODES",
    "REASON_CODES",
    "MemoryInputObservation",
    "MemoryInputObservations",
    "SourceObservation",
    "quarantine_reason_code",
]

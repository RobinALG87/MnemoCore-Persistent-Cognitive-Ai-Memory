"""Guided, idempotent onboarding for one exact MnemoCore scope.

Onboarding is the first thing an AI assistant does in a new project: it asks a
small number of questions, turns the answers into *pinned core blocks* (always
in context) plus optional seed facts, and verifies the store afterwards.

Design rules:

- **Plan first.** :func:`plan_onboarding` is offline and read-only; it returns the
  exact steps, what would be skipped because it is already true, and warnings.
- **Idempotent.** Re-running onboarding after the blocks match produces no
  writes; every no-op is reported as *skipped* with a reason.
- **Secret-free by construction.** Every free-text answer passes the existing
  admission secret scanner before it can become a step; credentials are refused.
- **Bounded.** Item counts and lengths are capped so a block can never dominate
  the context window.
- **No hidden scope.** The scope always comes from the caller (CLI flags or the
  client), never from the answers file.

Applying is done through two injected callables, so this module stays free of
storage imports and is trivially testable:

    receipt = apply_onboarding(
        plan,
        upsert_block=memory.upsert_block,
        remember=memory.remember,
    )
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from mnemocore.agent_memory.admission import AdmissionConfig, AdmissionFilter

ONBOARDING_SCHEMA_VERSION = 1
MAX_LIST_ITEMS = 24
MAX_ITEM_CHARS = 300
MAX_PROJECT_NAME_CHARS = 120
MAX_SEED_FACTS = 12

KNOWN_KEYS = frozenset(
    {
        "schema_version",
        "project_name",
        "stack",
        "conventions",
        "preferences",
        "seed_facts",
        "read_only_blocks",
    }
)

BLOCK_SPECS: Mapping[str, tuple[str, int]] = {
    "project-profile": (
        "Project name and stack, so every session starts oriented.",
        1200,
    ),
    "engineering-conventions": (
        "Conventions the assistant must follow in this repository.",
        2000,
    ),
    "assistant-preferences": (
        "Tone, language and interaction preferences for this scope.",
        1200,
    ),
}

_WHITESPACE_RE = re.compile(r"\s+")


class OnboardingError(ValueError):
    """Raised when onboarding answers or a plan violate their contract."""


def _normalize(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _secret_filter() -> AdmissionFilter:
    # Only the secret scan is relevant here: onboarding text is short and
    # declarative, so chitchat / stack-trace / code-dump heuristics would only
    # create false positives.
    return AdmissionFilter(
        AdmissionConfig(
            min_length=1,
            reject_chitchat=False,
            reject_stack_traces=False,
            reject_code_dumps=False,
            reject_secrets=True,
        )
    )


@dataclass(frozen=True, slots=True)
class OnboardingAnswers:
    """What an assistant collects before it writes anything."""

    project_name: str
    stack: tuple[str, ...] = ()
    conventions: tuple[str, ...] = ()
    preferences: tuple[str, ...] = ()
    seed_facts: tuple[str, ...] = ()
    read_only_blocks: bool = False
    schema_version: int = ONBOARDING_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.project_name, str):
            raise OnboardingError("project_name must be a string")
        name = _normalize(self.project_name)
        if not name:
            raise OnboardingError("project_name must not be blank")
        if len(name) > MAX_PROJECT_NAME_CHARS:
            raise OnboardingError(
                f"project_name must be at most {MAX_PROJECT_NAME_CHARS} characters"
            )
        object.__setattr__(self, "project_name", name)

        for field_name, limit, maximum_items in (
            ("stack", MAX_ITEM_CHARS, MAX_LIST_ITEMS),
            ("conventions", MAX_ITEM_CHARS, MAX_LIST_ITEMS),
            ("preferences", MAX_ITEM_CHARS, MAX_LIST_ITEMS),
            ("seed_facts", MAX_ITEM_CHARS, MAX_SEED_FACTS),
        ):
            value = getattr(self, field_name)
            if not isinstance(value, tuple):
                raise OnboardingError(f"{field_name} must be a tuple of strings")
            if len(value) > maximum_items:
                raise OnboardingError(
                    f"{field_name} accepts at most {maximum_items} items"
                )
            normalized: list[str] = []
            for item in value:
                if not isinstance(item, str):
                    raise OnboardingError(f"{field_name} items must be strings")
                clean = _normalize(item)
                if not clean:
                    raise OnboardingError(f"{field_name} items must not be blank")
                if len(clean) > limit:
                    raise OnboardingError(
                        f"{field_name} items must be at most {limit} characters"
                    )
                normalized.append(clean)
            object.__setattr__(self, field_name, tuple(normalized))

        if not isinstance(self.read_only_blocks, bool):
            raise OnboardingError("read_only_blocks must be a bool")
        if self.schema_version != ONBOARDING_SCHEMA_VERSION:
            raise OnboardingError(f"schema_version must be {ONBOARDING_SCHEMA_VERSION}")
        self._reject_secrets()

    def _reject_secrets(self) -> None:
        scanner = _secret_filter()
        candidates: list[tuple[str, str]] = [("project_name", self.project_name)]
        for field_name in ("stack", "conventions", "preferences", "seed_facts"):
            for index, item in enumerate(getattr(self, field_name)):
                candidates.append((f"{field_name}[{index}]", item))
        for path, text in candidates:
            decision = scanner.evaluate_content(text)
            if not decision.admitted:
                raise OnboardingError(
                    f"{path} was rejected by the secret scanner ({decision.reason}); "
                    "never store credentials in memory"
                )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> OnboardingAnswers:
        """Strictly parse an answers document (unknown keys are refused)."""
        if not isinstance(payload, Mapping):
            raise OnboardingError("answers must be a JSON object")
        unknown = sorted(set(payload) - KNOWN_KEYS)
        if unknown:
            raise OnboardingError(f"unknown answers keys: {', '.join(unknown)}")
        if "project_name" not in payload:
            raise OnboardingError("answers must include project_name")

        def _tuple_of(name: str) -> tuple[str, ...]:
            raw = payload.get(name, [])
            if not isinstance(raw, (list, tuple)):
                raise OnboardingError(f"{name} must be a list of strings")
            return tuple(str(item) for item in raw)

        read_only = payload.get("read_only_blocks", False)
        if not isinstance(read_only, bool):
            raise OnboardingError("read_only_blocks must be a bool")
        schema_version = payload.get("schema_version", ONBOARDING_SCHEMA_VERSION)
        if not isinstance(schema_version, int) or isinstance(schema_version, bool):
            raise OnboardingError("schema_version must be an integer")
        return cls(
            project_name=str(payload["project_name"]),
            stack=_tuple_of("stack"),
            conventions=_tuple_of("conventions"),
            preferences=_tuple_of("preferences"),
            seed_facts=_tuple_of("seed_facts"),
            read_only_blocks=read_only,
            schema_version=schema_version,
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_name": self.project_name,
            "stack": list(self.stack),
            "conventions": list(self.conventions),
            "preferences": list(self.preferences),
            "seed_facts": list(self.seed_facts),
            "read_only_blocks": self.read_only_blocks,
        }


def render_block_values(answers: OnboardingAnswers) -> dict[str, str]:
    """Render the deterministic block bodies for *answers* (empty lists skip)."""
    values: dict[str, str] = {}
    profile_lines = [f"Project: {answers.project_name}"]
    if answers.stack:
        profile_lines.append("Stack:")
        profile_lines.extend(f"- {item}" for item in answers.stack)
    values["project-profile"] = "\n".join(profile_lines)
    if answers.conventions:
        values["engineering-conventions"] = "\n".join(
            f"- {item}" for item in answers.conventions
        )
    if answers.preferences:
        values["assistant-preferences"] = "\n".join(
            f"- {item}" for item in answers.preferences
        )
    return values


@dataclass(frozen=True, slots=True)
class OnboardingStep:
    """One planned write (or the closing verification)."""

    action: Literal["set_block", "remember"]
    target: str
    payload: Mapping[str, Any]
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "target": self.target,
            "payload": dict(self.payload),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class OnboardingPlan:
    """Offline plan produced by :func:`plan_onboarding`."""

    steps: tuple[OnboardingStep, ...]
    skipped: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...]
    schema_version: int = ONBOARDING_SCHEMA_VERSION

    @property
    def writes(self) -> int:
        return len(self.steps)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "writes": self.writes,
            "steps": [step.as_dict() for step in self.steps],
            "skipped": [
                {"target": target, "reason": reason} for target, reason in self.skipped
            ],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class OnboardingReceipt:
    """Outcome of :func:`apply_onboarding`."""

    applied: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "applied": list(self.applied),
            "applied_count": len(self.applied),
            "skipped": [
                {"target": target, "reason": reason} for target, reason in self.skipped
            ],
        }


def _existing_block_values(
    existing_blocks: Iterable[Any],
) -> dict[str, str]:
    values: dict[str, str] = {}
    for block in existing_blocks:
        label = getattr(block, "label", None)
        value = getattr(block, "value", None)
        if label is None and isinstance(block, Mapping):
            label = block.get("label")
            value = block.get("value")
        if isinstance(label, str) and isinstance(value, str):
            values[label] = _normalize(value)
    return values


def plan_onboarding(
    answers: OnboardingAnswers,
    *,
    existing_blocks: Iterable[Any] = (),
    existing_contents: Iterable[str] = (),
) -> OnboardingPlan:
    """Build the idempotent onboarding plan for *answers*.

    ``existing_blocks`` accepts ``MemoryBlock`` instances or mappings with
    ``label``/``value``; ``existing_contents`` is used to skip seed facts that
    are already remembered verbatim.
    """
    if not isinstance(answers, OnboardingAnswers):
        raise OnboardingError("answers must be OnboardingAnswers")

    current_blocks = _existing_block_values(existing_blocks)
    existing_normalized = {_normalize(text).casefold() for text in existing_contents}
    block_values = render_block_values(answers)
    steps: list[OnboardingStep] = []
    skipped: list[tuple[str, str]] = []
    warnings: list[str] = []

    for label, value in block_values.items():
        description, char_limit = BLOCK_SPECS[label]
        existing = current_blocks.get(label)
        if existing == _normalize(value):
            skipped.append((label, "unchanged"))
            continue
        steps.append(
            OnboardingStep(
                action="set_block",
                target=label,
                payload={
                    "value": value,
                    "description": description,
                    "char_limit": char_limit,
                    "read_only": answers.read_only_blocks,
                },
                reason=(
                    "block is missing" if existing is None else "block content differs"
                ),
            )
        )

    # Partial overwrite warning: an existing read-only block cannot be replaced,
    # so report it instead of letting apply fail halfway.
    for label, _value in block_values.items():
        if label in current_blocks and any(step.target == label for step in steps):
            warnings.append(
                f"block {label!r} exists with different content; onboarding "
                "overwrites it unless the block is read_only"
            )

    seen: set[str] = set()
    for index, fact in enumerate(answers.seed_facts):
        normalized = _normalize(fact)
        key = normalized.casefold()
        if key in seen:
            skipped.append((f"seed_facts[{index}]", "duplicate within answers"))
            continue
        seen.add(key)
        if key in existing_normalized:
            skipped.append((f"seed_facts[{index}]", "already remembered"))
            continue
        steps.append(
            OnboardingStep(
                action="remember",
                target=f"seed_facts[{index}]",
                payload={"content": normalized},
                reason="seed fact is new",
            )
        )

    return OnboardingPlan(
        steps=tuple(steps),
        skipped=tuple(skipped),
        warnings=tuple(warnings),
    )


def apply_onboarding(
    plan: OnboardingPlan,
    *,
    upsert_block: Callable[..., Any],
    remember: Callable[[str], Any],
) -> OnboardingReceipt:
    """Execute *plan* through the injected writers.

    ``upsert_block`` is called as
    ``upsert_block(label, value, description=..., char_limit=..., read_only=...)``;
    ``remember`` receives the seed-fact text. Steps run in plan order, so a
    failure leaves earlier writes in place and the caller can resume.
    """
    if not isinstance(plan, OnboardingPlan):
        raise OnboardingError("plan must be an OnboardingPlan")
    if not callable(upsert_block) or not callable(remember):
        raise OnboardingError("upsert_block and remember must be callable")

    applied: list[str] = []
    for step in plan.steps:
        if step.action == "set_block":
            upsert_block(
                step.target,
                str(step.payload["value"]),
                description=str(step.payload.get("description", "")),
                char_limit=int(step.payload.get("char_limit", 4000)),
                read_only=bool(step.payload.get("read_only", False)),
            )
        elif step.action == "remember":
            remember(str(step.payload["content"]))
        else:  # pragma: no cover - guarded by the Literal type
            raise OnboardingError(f"unknown onboarding action {step.action!r}")
        applied.append(step.target)
    return OnboardingReceipt(applied=tuple(applied), skipped=plan.skipped)


__all__ = [
    "BLOCK_SPECS",
    "KNOWN_KEYS",
    "MAX_ITEM_CHARS",
    "MAX_LIST_ITEMS",
    "MAX_SEED_FACTS",
    "ONBOARDING_SCHEMA_VERSION",
    "OnboardingAnswers",
    "OnboardingError",
    "OnboardingPlan",
    "OnboardingReceipt",
    "OnboardingStep",
    "apply_onboarding",
    "plan_onboarding",
    "render_block_values",
]

"""Reads the arguments of a tool call the way the model meant them.

Models, and the clients between, write numbers and lists as text and send null for
what they leave out. Only the form is read here, by the tool's own schema; what a
value may be is checked afterwards, as before. A text stays exactly as it was sent.
"""

from __future__ import annotations

import difflib
import json
import re
import string
from collections.abc import Collection, Mapping, Sequence
from typing import Any

_INTEGER_RE = re.compile(r"[+-]?[0-9]{1,18}(?:\.0+)?")
_NUMBER_RE = re.compile(r"[+-]?[0-9]{1,18}(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,3})?")
_BOOLEANS = {"true": True, "false": False}
#: Ids of memories and relations. They hold none of the characters below.
ID_ARGUMENTS = frozenset(
    {
        "memory_id",
        "memory_ids",
        "source_id",
        "source_ids",
        "target_id",
        "new_target_id",
        "replacement_id",
        "relation_id",
    }
)
_AROUND_ID = string.whitespace + "\"'`[](){}<>\u2018\u2019\u201c\u201d"
#: A null here is no way to leave the argument out: it would pass for 'online'.
_NULL_IS_A_VALUE = frozenset({("memory_record_outcome", "source")})
#: What models call an argument that has another name here.
_ALSO_CALLED = {
    "id": ("memory_id", "relation_id"),
    "ids": ("memory_ids", "source_ids"),
    "text": ("content", "query"),
    "memory": ("content", "memory_id"),
    "q": ("query",),
    "type": ("kind", "relation_type"),
    "tags": ("keywords",),
    **dict.fromkeys(("top_k", "k", "n", "max_results"), ("limit",)),
}


def _from_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def _read_text(text: str, schema: Mapping[str, Any]) -> Any:
    """Return what *text* stands for if *schema* wants no text, or *text* itself."""
    wanted = schema.get("type")
    bare = text.strip()
    if wanted == "integer" and _INTEGER_RE.fullmatch(bare):
        return int(bare.partition(".")[0])
    if wanted == "number" and _NUMBER_RE.fullmatch(bare):
        return float(bare)
    if wanted == "boolean":
        return _BOOLEANS.get(bare.lower(), text)
    if wanted == "object":
        parsed = _from_json(text)
        return parsed if isinstance(parsed, dict) else text
    if wanted == "array":
        parsed = _from_json(text)
        if isinstance(parsed, list):
            return parsed
        if schema.get("items", {}).get("type") == "string":
            return [text]
    return text


def _read_id(value: Any) -> Any:
    """Return an id without what a model wrote around it. Digits can be a number."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return value.strip(_AROUND_ID) if isinstance(value, str) else value


def _read_kind(value: Any, kinds: Sequence[str]) -> Any:
    """Return the kind that *value* names in any case, one or several of them."""
    if not isinstance(value, str):
        return value
    word = value.strip().lower()
    forms = (word, word.removesuffix("s"), re.sub("ies$", "y", word))
    return next((form for form in forms if form in kinds), value)


def read_arguments(
    tool: str, arguments: Mapping[str, Any], properties: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Return *arguments* in the types that *properties*, from the schema, declares.

    What cannot be read stays as it is, for the check that refuses it. Reading
    twice gives the same as reading once.
    """
    read: dict[str, Any] = {}
    for name, value in arguments.items():
        schema = properties.get(name)
        if schema is None or (tool, name) in _NULL_IS_A_VALUE:
            read[name] = value
            continue
        if value is None:
            continue
        if name in ID_ARGUMENTS and type(value) is int:  # True is no id.
            value = str(value)
        if isinstance(value, str):
            value = _read_text(value, schema)
        elif (
            schema.get("type") == "integer"
            and isinstance(value, float)
            and value.is_integer()
        ):
            value = int(value)
        if name in ID_ARGUMENTS:
            is_list = isinstance(value, list)
            value = [_read_id(item) for item in value] if is_list else _read_id(value)
        elif name == "kind":
            value = _read_kind(value, schema.get("enum", ()))
        read[name] = value
    return read


def _likely(name: str, allowed: Collection[str]) -> str | None:
    """Return the argument that *name* probably stands for."""
    word = name.lower()
    for other in _ALSO_CALLED.get(word, ()):
        if other in allowed:
            return other
    # Comparing takes time that grows with the length of the name.
    close = difflib.get_close_matches(word[:64], allowed, n=1, cutoff=0.7)
    return close[0] if close else None


def unknown_arguments(
    tool: str, unknown: Sequence[str], allowed: Collection[str]
) -> str:
    """Say which names *tool* does not know and which ones it takes."""
    text = f"Unknown argument(s) for {tool}: {', '.join(unknown)}."
    meant = dict.fromkeys(filter(None, (_likely(name, allowed) for name in unknown)))
    if meant:
        text += f" Did you mean {' and '.join(meant)}?"
    takes = ", ".join(allowed) if allowed else "no arguments"
    return f"{text} {tool} takes {takes}."


__all__ = ["ID_ARGUMENTS", "read_arguments", "unknown_arguments"]

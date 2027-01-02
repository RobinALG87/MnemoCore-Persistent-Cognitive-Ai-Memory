"""Memories for a prompt, printed before the model starts.

A coding client runs ``mnemocore recall-hook`` for each prompt and adds what it
prints to the conversation. The search is the one behind ``memory_search``; this
module decides what to search for, when to say nothing, and how the result is
framed. Nobody asked for the text it prints, so it is stricter than the tool:
stored text is made inert, and the whole output stays below what clients accept.
What a client sends and expects back is in :mod:`mnemocore.cli.hook_entry`.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
import sqlite3
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone, tzinfo
from itertools import groupby
from pathlib import Path
from typing import Any
from urllib.parse import quote

from mnemocore._surface import (
    compact_recall_hits,
    fetch_source_revisions,
    serialize_recall_hit,
)
from mnemocore._timezone import zone_label
from mnemocore.agent_memory import MemoryScope
from mnemocore.agent_memory.errors import ValidationError
from mnemocore.agent_memory.recall_keywords import recall_keywords_of
from mnemocore.agent_memory.schema import SCHEMA_VERSION, _is_up_to_date
from mnemocore.agent_memory.sqlite_codecs import _timestamp_from_input
from mnemocore.agent_memory.stopwords import DEFAULT_STOPWORDS, NORDIC_STOPWORDS
from mnemocore.agent_memory.untrusted import escape_tags
from mnemocore.cli.hook_entry import _MAX_EVENT_BYTES as _MAX_EVENT_BYTES
from mnemocore.cli.hook_transcript import (
    FRAME_START,
    HEADING,
    SHARED,
    Shown,
    entries_of,
    words_of,
)
from mnemocore.hybrid.contracts import HybridRecallResult
from mnemocore.hybrid.fts_index import _conservative_plural_variants, is_nordic
from mnemocore.hybrid.later import DEFAULT_LATER_RELATED, split_sentences
from mnemocore.hybrid.multi_query import (
    MAX_REFORMULATIONS,
    MAX_TOTAL_REFORMULATION_CHARS,
)
from mnemocore.hybrid.query_parser import parse_temporal_query
from mnemocore.hybrid.runtime import PlannedRetrievalResponse
from mnemocore.hybrid.snippets import (
    ELLIPSIS,
    _fold,
    _iter_marked_tokens,
    excerpt,
    share_passages,
    telling_words,
)
from mnemocore.mcp.v3_stdio import (
    _SHORT_ID_MIN_LEN,
    _TIMESTAMP_RENDER_KEYS,
    DEFAULT_GUARANTEE_TOP,
    V3StdioMCPServer,
    _adaptive_time_map,
    _format_field,
    _later_payload,
    _local_short_id_map,
    _render_entry_lines,
    inert,
    shown_ids,
)

DEFAULT_OUTPUT_CHARS = 2_500
MIN_OUTPUT_CHARS = 1_000
MAX_OUTPUT_CHARS = 10_000
# A memory that shares one word with the prompt is as a rule about something else.
_MIN_SHARED_WORDS = 2
# Empirical-Bayes surprisal gate (prior corpus size N0 stabilizes small stores).
_EB_PRIOR_DOCS = 50.0
_EB_MIN_EXCESS = 4.5
_EB_MIN_COVERAGE = 0.50
_EB_STRONG_EXCESS = 6.5
_EB_STRONG_COVERAGE = 0.28
# What a sentence that asks nothing must have in common with a memory, and where.
_EB_TOLD_EXCESS = 8.0
_TOLD_PASSAGE_CHARS = 200
# A memory with three of its words and most of what the database knows of them fits
# a sentence that mostly says what to do.
_WIDE_WORDS = 3
_WIDE_MIN_SHARE = 0.7
_WIDE_PASSAGE_CHARS = 300
# A memory that has all of so many asked words answers, however common they are.
_ALL_OF_WORDS = 3
# A word in at most this many memories singles one out.
_RARE_WORD_MAX_DOCS = 3
# A name from code like ``maxRetries`` or ``max_retries``, and in how many memories it
# may stand to be the subject by itself.
_CODE_NAME = re.compile(
    r"\b(?:[a-z][a-z0-9]*(?:[A-Z][a-z0-9]+)+|[A-Za-z]+(?:_[A-Za-z0-9]+)+)\b"
)
_CODE_NAME_MAX_DOCS = 5
# A line with so many of these signs is code and not a sentence.
_CODE_SIGN = re.compile(r"[=\[\]{}();]")
_MIN_CODE_SIGNS = 3
# In this share of its memories the rarest word of a subject stands beside the next.
# One that nearly every memory has is no subject.
_TOPIC_MIN_TOGETHER = 0.5
_TOPIC_MIN_ANCHOR = 1.5
# An unknown word of this length can be the name of what is asked about.
_MIN_NAME_CHARS = 5
# Minimum stem length for stripped English plural variants in the hook gate.
_MIN_PLURAL_VARIANT_CHARS = 4
# Extra multi-query later_related pointers (beyond DEFAULT_LATER_RELATED) stay
# within this share of max_chars so they never starve main passages.
_MAX_EXTRA_LATER_SHARE = 0.15
_MAX_UNMATCHED_CUES = 4
_MAX_CUE_CHARS = 18
# When the prompt-level gate passes, keep top-ranked sibling hits (e.g. HDV
# camelCase/snake_case matches) that reach at least this fraction of top score.
_SIBLING_MAX_RANK = 3
_SIBLING_MIN_SCORE_RATIO = 0.30
# So many newer results on the same subject stay: one may hold the changed value.
_MAX_NEWER_KEPT = 2
# Where no sentence is enough by itself, so much of the prompt is searched at once.
_MAX_WHOLE_PROMPT = 1_000
# What is written between more pasted text than this is not read to the last word.
_MAX_PROSE_CHARS = 20_000
_PART_CHARS = MAX_TOTAL_REFORMULATION_CHARS // MAX_REFORMULATIONS
_MIN_HIT_CHARS = 160
_MIN_STEP = 8
# Lists of sources that take more than this share of the output are left out.
_MAX_DETAILS_SHARE = 1 / 8
_MAX_TRUST_CHARS = 64
_MAX_CAVEATS = 2
_MAX_CAVEAT_CHARS = 120
_MAX_PREVIEW_IDS = 1
_MAX_PREVIEW_ID_CHARS = 64
_WARNING_ID_KEYS = ("stale_source_ids", "unavailable_source_ids")
# SQLite primary result codes that reflect lock/access issues rather than schema state.
_ENV_SQLITE_CODES = frozenset(
    {3, 5, 6, 8, 14}
)  # PERM, BUSY, LOCKED, READONLY, CANTOPEN
# Extended SQLITE_IOERR_SHM* codes (read-only/inaccessible WAL shared memory).
_SHM_IOERR_SQLITE_CODES = frozenset({4618, 4874, 5130, 5386})
_ENV_SQLITE_TERMS = (
    "locked",
    "busy",
    "readonly",
    "read-only",
    "permission",
    "unable to open",
)
# Clients mark pasted text and open files with tags that nobody asks about.
_PROMPT_TAG = re.compile(r"</?[a-z][\w-]*(?:\s[^<>]*)?>", re.IGNORECASE)
_END = "<<<END_UNTRUSTED_STORED_CONTENT>>>"
_REPEATED = "Shown earlier, still stored (memory_get if gone):"


def _is_env_sqlite_error(error: sqlite3.Error) -> bool:
    """Whether *error* says the file could not be inspected, not that it is outdated."""
    code = getattr(error, "sqlite_errorcode", None)
    if isinstance(code, int) and (
        code in _SHM_IOERR_SQLITE_CODES or (code & 0xFF) in _ENV_SQLITE_CODES
    ):
        return True
    message = str(error).lower()
    return any(term in message for term in _ENV_SQLITE_TERMS)


def is_ready(db_path: str | Path) -> bool:
    """Whether *db_path* can be searched as it is, without creating or migrating it."""
    with open(db_path, "rb") as file:
        header = file.read(64)
    if not header.startswith(b"SQLite format 3\0"):
        return False
    version = int.from_bytes(header[60:64], "big")
    try:
        has_wal = os.stat(f"{db_path}-wal").st_size > 0
    except OSError:  # Whoever closes the database last takes the file away.
        has_wal = False
    if not has_wal and version != SCHEMA_VERSION:
        return False
    # SQLite wants a network share as part of the path, not as the host of the URI.
    path = quote(Path(db_path).resolve().as_posix())
    uri = f"file://{'' if path.startswith('/') else '/'}{path}?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=2)) as connection:
            return _is_up_to_date(connection)
    except sqlite3.Error as error:
        if _is_env_sqlite_error(error):  # That says nothing about the database.
            raise
        return False


def _undated(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    parsed = parse_temporal_query(text)
    return parsed.cleaned_query.strip() if parsed.matched_phrases else text


def _is_specific(text: str, *, language: str) -> bool:
    return len(telling_words(text, language=language)) >= _MIN_SHARED_WORDS


def _line(
    entry: Mapping[str, Any],
    *,
    prefix: str = "-",
    id_map: Mapping[str, str] | None = None,
    time_maps: Mapping[str, Mapping[str, str]] | None = None,
) -> str:
    """Render *entry* as compact, inert, tag-escaped text lines."""
    rendered = "\n".join(
        _render_entry_lines(
            prefix,
            entry,
            id_map=id_map,
            time_maps=time_maps,
        )
    )
    return escape_tags(rendered)


def _compact_metadata(value: Any) -> dict[str, Any] | None:
    """Keep provenance trust and capped caveats while eliding verbose metadata."""
    if not isinstance(value, Mapping):
        return None
    provenance = value.get("provenance")
    if not isinstance(provenance, Mapping):
        return None
    kept: dict[str, Any] = {}
    trust = provenance.get("source_trust")
    if isinstance(trust, str) and trust:
        kept["source_trust"] = (
            trust if len(trust) <= _MAX_TRUST_CHARS else trust[:_MAX_TRUST_CHARS]
        )
    caveats = provenance.get("caveats")
    if isinstance(caveats, (list, tuple)) and caveats:
        trimmed: list[str] = []
        for item in caveats[:_MAX_CAVEATS]:
            text = str(item)
            trimmed.append(
                text
                if len(text) <= _MAX_CAVEAT_CHARS
                else text[: _MAX_CAVEAT_CHARS - 1] + "…"
            )
        kept["caveats"] = trimmed
    return {"provenance": kept} if kept else None


def _without_long_lists(entry: Mapping[str, Any], most: float) -> Mapping[str, Any]:
    """Elide verbose lists/dicts when over *most*, preserving trust/warning flags.

    Retains ``metadata.provenance.source_trust``, capped ``caveats``, and a
    capped preview (or count) for non-empty ``stale_source_ids`` and
    ``unavailable_source_ids`` so taint and staleness signals never disappear.
    """
    lists = [key for key, value in entry.items() if isinstance(value, (list, dict))]
    details = {key: entry[key] for key in lists}
    if len(json.dumps(details, ensure_ascii=False)) <= most:
        return entry
    kept: dict[str, Any] = {k: v for k, v in entry.items() if k not in details}
    left_out: list[str] = []
    for key in lists:
        value = details[key]
        if key == "metadata":
            compacted = _compact_metadata(value)
            if compacted is not None:
                kept[key] = compacted
            if compacted != value:
                left_out.append(key)
        elif key in _WARNING_ID_KEYS and isinstance(value, list) and value:
            preview = [
                item
                for item in value[:_MAX_PREVIEW_IDS]
                if isinstance(item, str) and len(item) <= _MAX_PREVIEW_ID_CHARS
            ]
            if preview:
                kept[key] = preview
            if len(preview) != len(value):
                kept[f"{key}_count"] = len(value)
                left_out.append(key)
        else:
            left_out.append(key)
    if left_out:
        kept["left_out"] = left_out
    return kept


def _content_text(entry: Mapping[str, Any]) -> str:
    content = entry.get("content")
    return content if isinstance(content, str) else ""


def _size(text: str) -> int:
    """Return the length of *text* as clients count it: an emoji is two."""
    return len(text) + sum(char > "\uffff" for char in text)


#: What an entry says about itself alone. Anything else can be a mark on all of them.
_OWN_KEYS = frozenset(
    "id kind content content_length score later_than left_out "
    "observed_at valid_from valid_to created_at".split()
)


def _in_common(one: Mapping[str, Any], other: Mapping[str, Any]) -> dict[str, Any]:
    """Return the marks that two entries both have, inside ``metadata`` too."""
    same: dict[str, Any] = {}
    for key, mark in one.items():
        if key in _OWN_KEYS or key not in other:
            continue
        twin = other[key]
        if isinstance(mark, Mapping) and isinstance(twin, Mapping):
            mark = _in_common(mark, twin)
        elif key == "caveats" and isinstance(mark, list) and isinstance(twin, list):
            mark = [caveat for caveat in mark if caveat in twin]
        elif mark != twin:
            continue
        if mark not in ({}, []):
            same[key] = mark
    return same


def _without(entry: Mapping[str, Any], shared: Mapping[str, Any]) -> dict[str, Any]:
    """Return *entry* with only those of its marks that deviate from *shared*."""
    kept = {k: v for k, v in entry.items() if k not in shared or v != shared[k]}
    for key in kept.keys() & shared.keys():
        if isinstance(kept[key], Mapping):
            kept[key] = _without(kept[key], shared[key])
        else:
            kept[key] = [caveat for caveat in kept[key] if caveat not in shared[key]]
    return kept


def _frame_entries(
    hits: Sequence[Mapping[str, Any]],
    later: Sequence[Mapping[str, Any]],
    *,
    id_map: Mapping[str, str],
    extra_notice: str | None = None,
    repeated: Sequence[str] = (),
    time_zone: tzinfo = timezone.utc,
) -> str:
    """Return the whole output. A mark on all of its entries is said once, first."""
    entries = [*hits, *later]
    time_maps = {
        tkey: _adaptive_time_map(entries, tkey, time_zone)
        for tkey in _TIMESTAMP_RENDER_KEYS
    }
    lines: list[str] = [HEADING]
    if time_zone is not timezone.utc and any(time_maps.values()):
        lines = [f"{HEADING} timezone={zone_label(time_zone)}"]
    if extra_notice:
        lines.append(extra_notice)
    lines.append(FRAME_START)
    shared = dict(entries[0]) if len(entries) > 1 else {}
    for entry in entries[1:]:
        shared = _in_common(shared, entry)
    if shared:
        lines.append(_line(shared, prefix=SHARED, id_map=id_map))

    place = {str(hit.get("id")): at for at, hit in enumerate(hits, 1)}
    for at, hit in enumerate(hits, 1):
        lines.append(
            _line(
                _without(hit, shared),
                prefix=f"[{at}]",
                id_map=id_map,
                time_maps=time_maps,
            )
        )
    for at, item in enumerate(later, 1):
        older = item.get("later_than")
        known = place.get(str(older))
        pointer = _without(item, shared)
        if known is not None:
            del pointer["later_than"]
        elif isinstance(older, str):
            pointer["later_than"] = id_map.get(older, older)
        lines.append(
            _line(
                pointer,
                prefix=f"[L{at}]" if known is None else f"[L{at}->{known}]",
                id_map=id_map,
                time_maps=time_maps,
            )
        )
    if repeated:
        ids = " ".join(_format_field("id", id_map.get(i, i)) for i in repeated)
        lines.append(escape_tags(f"{_REPEATED} {ids}"))
    lines.append(_END)
    return "\n".join(lines) + "\n"


def _said_before(
    entry: Mapping[str, Any], seen: Sequence[Shown], id_map: Mapping[str, str]
) -> bool:
    """Whether the session has this memory with all of this text and these marks."""
    full = entry["id"]
    is_cut = id_map.get(full, full) != full
    _, *lines = _line({"content": _content_text(entry)}).split("\n")
    parts = [" ".join(part.split()) for part in "\n".join(lines).split(ELLIPSIS)]
    marks = {k: v for k, v in entry.items() if k not in _OWN_KEYS | {"derived_from"}}
    words = words_of(_line(marks, prefix="", id_map=id_map))
    return any(
        (
            old.id == full
            or (is_cut and len(old.id) >= _SHORT_ID_MIN_LEN and full.startswith(old.id))
        )
        and words <= old.marks
        and all(part in old.text for part in parts)
        for old in seen
    )


def _parse_utc(value: Any, name: str) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        if value.endswith("z"):
            value = f"{value[:-1]}Z"
        return _timestamp_from_input(value, name)
    except ValidationError:
        return None


def _entry_moment(
    entry: Mapping[str, Any],
) -> tuple[datetime, datetime | None] | None:
    observed = _parse_utc(entry.get("observed_at"), "observed_at")
    if observed is None:
        return None
    created = _parse_utc(entry.get("created_at"), "created_at")
    return observed, created


def _is_strictly_older(
    candidate: tuple[datetime, datetime | None] | None,
    other: tuple[datetime, datetime | None] | None,
) -> bool:
    if candidate is None or other is None:
        return False
    cand_obs, cand_created = candidate
    other_obs, other_created = other
    if cand_obs != other_obs:
        return cand_obs < other_obs
    return (
        cand_created is not None
        and other_created is not None
        and cand_created < other_created
    )


def _eligible_repeated(
    hits: Sequence[Mapping[str, Any]],
    later: Sequence[Mapping[str, Any]],
    *,
    id_map: Mapping[str, str],
    seen: Sequence[Shown],
) -> list[str]:
    """Return ids already shown in full that are strictly older than what stays."""
    if not seen:
        return []
    entries = {entry["id"]: entry for entry in (*hits, *later)}
    moments = {i: _entry_moment(entry) for i, entry in entries.items()}
    old = [
        i
        for i, entry in entries.items()
        if moments[i] is not None and _said_before(entry, seen, id_map)
    ]
    while old and (printed := entries.keys() - set(old)):
        kept_old = [
            i
            for i in old
            if all(_is_strictly_older(moments[i], moments[j]) for j in printed)
        ]
        if len(kept_old) == len(old):
            break
        old = kept_old
    return old


def _once_per_session(
    output: str,
    hits: Sequence[Mapping[str, Any]],
    later: Sequence[Mapping[str, Any]],
    *,
    id_map: Mapping[str, str],
    notice: str | None,
    seen: Sequence[Shown],
    time_zone: tzinfo,
    repeated: Sequence[str] = (),
) -> str:
    """Return *output* with the ids only of what the session already has in full.

    What is newer than a memory that is printed now may correct it, so that stays.
    """
    old = _eligible_repeated(hits, later, id_map=id_map, seen=seen)
    if not old:
        return output
    old_set = set(old)
    shorter = _frame_entries(
        [hit for hit in hits if hit["id"] not in old_set],
        [item for item in later if item["id"] not in old_set],
        id_map=id_map,
        extra_notice=notice,
        repeated=[*repeated, *old],
        time_zone=time_zone,
    )
    return min(output, shorter, key=_size)


def _safe_plural_variants(word: str, *, nordic: bool) -> tuple[str, ...]:
    if nordic:
        return ()
    return tuple(
        variant
        for variant in _conservative_plural_variants(word)
        if len(variant) >= _MIN_PLURAL_VARIANT_CHARS
    )


def _cap_later_by_size(
    later: Sequence[Mapping[str, Any]], max_chars: int
) -> list[Mapping[str, Any]]:
    """Keep the first ``DEFAULT_LATER_RELATED`` pointers; allow extras while small."""
    if len(later) <= DEFAULT_LATER_RELATED:
        return list(later)
    cap_chars = int(max_chars * _MAX_EXTRA_LATER_SHARE)
    kept: list[Mapping[str, Any]] = list(later[:DEFAULT_LATER_RELATED])
    used = sum(len(_content_text(item)) + 36 for item in kept)
    for item in later[DEFAULT_LATER_RELATED:]:
        cost = len(_content_text(item)) + 36
        if used + cost <= cap_chars:
            kept.append(item)
            used += cost
    return kept


def _unmatched_clause_notice(
    prompt: str | None,
    rendered_entries: Sequence[Mapping[str, Any]],
    df_map: Mapping[str, int] | None,
    *,
    language: str,
) -> str | None:
    """Signal uncovered questions in a multi-question prompt, never claiming completeness.

    Restricted strictly to prompts with at least two specific ``?``-ending questions
    so pasted multi-line logs or code blocks never trigger a partial-recall line.
    Evaluated against the actually rendered entries after budget trimming.
    """
    if not prompt:
        return None
    cleaned = _PROMPT_TAG.sub(" ", prompt).strip()
    sentences = [text.strip() for text in split_sentences(cleaned) if text.strip()]
    questions = [
        text
        for text in sentences
        if text.endswith("?") and _is_specific(text, language=language)
    ]
    if len(questions) < 2:
        return None
    nordic = is_nordic(language)
    counts = df_map or {}
    rendered_evs = [
        {
            _fold(tok, nordic=nordic)
            for _, _, tok in _iter_marked_tokens(_content_text(entry))
        }
        for entry in rendered_entries
    ]
    unmatched: list[str] = []
    for question in questions:
        q_words = [
            _fold(w, nordic=nordic) for w in telling_words(question, language=language)
        ]
        q_set = set(q_words)
        if len(q_set) < _MIN_SHARED_WORDS:
            continue
        covered = False
        for ev in rendered_evs:
            matched_count = 0
            has_rare = False
            for word in q_set:
                forms = (word, *_safe_plural_variants(word, nordic=nordic))
                if any(form in ev for form in forms):
                    matched_count += 1
                    if 0 < counts.get(word, 0) <= _RARE_WORD_MAX_DOCS:
                        has_rare = True
            if matched_count >= _MIN_SHARED_WORDS or has_rare:
                covered = True
                break
        if not covered:
            ranked = sorted(
                dict.fromkeys(q_words),
                key=lambda w: (counts.get(w, 0) == 0, counts.get(w, 999), -len(w)),
            )
            raw_cue = "/".join(ranked[:2])[:_MAX_CUE_CHARS]
            cue = escape_tags(str(inert(raw_cue))).replace("\n", " ").strip()
            if cue:
                unmatched.append(cue)
    if not unmatched:
        return None
    topics = "; ".join(unmatched[:_MAX_UNMATCHED_CUES])
    return f"No hook hit ({len(unmatched)}/{len(questions)}): {topics}."


def render(
    response: Mapping[str, Any],
    queries: Sequence[str],
    *,
    max_chars: int,
    language: str = "default",
    id_map: Mapping[str, str] | None = None,
    prompt: str | None = None,
    df_map: Mapping[str, int] | None = None,
    seen: Sequence[Shown] = (),
    time_zone: tzinfo = timezone.utc,
) -> str:
    """Return *response* as framed text of at most *max_chars* characters.

    Long memories are cut to the passages that match. The least relevant ones are
    left out when there is not room for a passage of each. Verbose ID lists are
    elided only when keeping them pushes the output past *max_chars*.
    """
    # The best memory is first; its score tells a reader nothing more.
    results = [{k: hit[k] for k in hit if k != "score"} for hit in response["results"]]
    if not results:
        return ""
    later: list[Mapping[str, Any]] = _cap_later_by_size(
        list(response.get("later_related", ())), max_chars
    )
    all_raw = [*results, *later]
    resolved_id_map: Mapping[str, str] = (
        id_map
        if id_map is not None
        else _local_short_id_map(
            [e["id"] for e in all_raw if isinstance(e.get("id"), str)]
        )
    )
    found: list[Mapping[str, Any]] = list(results)
    frame = functools.partial(
        _frame_entries, id_map=resolved_id_map, time_zone=time_zone
    )
    full = frame(results, later)
    early_old: list[str] = []
    early_entries: list[Mapping[str, Any]] = []
    if seen:
        cand_old = _eligible_repeated(results, later, id_map=resolved_id_map, seen=seen)
        if cand_old:
            cand_set = set(cand_old)
            rem_results: list[Mapping[str, Any]] = [
                hit for hit in results if hit["id"] not in cand_set
            ]
            rem_later = [item for item in later if item["id"] not in cand_set]
            if _size(frame(rem_results, rem_later, repeated=cand_old)) < _size(full):
                early_old = cand_old
                early_entries = [entry for entry in all_raw if entry["id"] in cand_set]
                found = rem_results
                later = rem_later
    early_old_set = set(early_old)
    if early_old and not found:
        kept_later = list(later)
        drop_notice = False
        while True:
            notice = (
                None
                if drop_notice
                else _unmatched_clause_notice(
                    prompt,
                    [*early_entries, *kept_later],
                    df_map,
                    language=language,
                )
            )
            output = frame((), kept_later, extra_notice=notice, repeated=early_old)
            if _size(output) <= max_chars:
                return output
            if kept_later:
                kept_later.pop()
            elif notice is not None:
                drop_notice = True
            else:
                return ""
    if _size(frame(found, later, repeated=early_old)) > max_chars:
        overhead = _size(
            frame(
                [{**hit, "content": ""} for hit in found],
                [{**item, "content": ""} for item in later],
                repeated=early_old,
            )
        )
        if overhead + _MIN_HIT_CHARS * len(found) > max_chars:
            most = max_chars * _MAX_DETAILS_SHARE
            found = [_without_long_lists(hit, most) for hit in found]
            later = [_without_long_lists(item, most) for item in later]

    hits: list[Mapping[str, Any]] = []
    bare_hits = [{**hit, "content": ""} for hit in found]
    least = 0
    for idx, hit in enumerate(found, start=1):
        # A text begins on a line of its own, behind two spaces.
        needed = _size(frame(bare_hits[:idx], (), repeated=early_old))
        least += min(len(_content_text(hit)), _MIN_HIT_CHARS) + 3
        if hits and needed + least > max_chars:
            break
        hits.append(hit)

    room = min(max_chars, sum(len(_content_text(hit)) for hit in hits))
    drop_notice = False
    while hits:
        texts = [_content_text(hit) for hit in hits]
        shown = texts
        if sum(map(len, texts)) > room:
            # A weaker memory is shown only where a passage of it is among the best.
            shown = share_passages(
                texts,
                queries,
                room,
                language=language,
                guarantee_top=DEFAULT_GUARANTEE_TOP,
            )
        shortened = [
            (
                hit
                if part == text
                else {**hit, "content": part, "content_length": len(text)}
            )
            for hit, text, part in zip(hits, texts, shown)
            if part or not text
        ]
        kept = {hit.get("id") for hit in shortened} | early_old_set
        kept_later = [item for item in later if item.get("later_than") in kept]
        notice = (
            None
            if drop_notice
            else _unmatched_clause_notice(
                prompt,
                [*early_entries, *shortened, *kept_later],
                df_map,
                language=language,
            )
        )
        output = frame(shortened, kept_later, extra_notice=notice, repeated=early_old)
        size = _size(output)
        if size <= max_chars:
            return _once_per_session(
                output,
                shortened,
                kept_later,
                id_map=resolved_id_map,
                notice=notice,
                seen=seen,
                time_zone=time_zone,
                repeated=early_old,
            )
        # Quotes, line breaks and emoji take more room than the characters counted
        # in the texts, so take away the same share of both.
        bare = _size(
            frame(
                [{**hit, "content": ""} for hit in shortened],
                kept_later,
                extra_notice=notice,
                repeated=early_old,
            )
        )
        share = max(0, max_chars - bare) / max(1, size - bare)
        room = min(int(sum(map(len, shown)) * share), room - _MIN_STEP)
        if room < (_MIN_HIT_CHARS * len(hits) if len(hits) > 1 else _MIN_STEP):
            # The last memory goes only after pointers to newer ones and any notice.
            if len(hits) == 1 and later:
                later.pop()
            elif len(hits) == 1 and notice is not None:
                drop_notice = True
            else:
                hits.pop()
            room = max_chars
    if early_old:
        fallback = frame((), (), repeated=early_old)
        if _size(fallback) <= max_chars:
            return fallback
    return ""


def _eb_surprisal(df: int, n_docs: int) -> float:
    """Empirical-Bayes smoothed self-information in nats."""
    return math.log((n_docs + _EB_PRIOR_DOCS) / (df + 0.5))


def _told(words: Iterable[str], counts: Mapping[str, int], n_docs: int) -> float:
    """Return how much *words* say together: the rarer they are, the more."""
    return sum(_eb_surprisal(counts.get(word, 0), n_docs) for word in words)


def _excess(words: set[str], counts: Mapping[str, int], n_docs: int) -> float:
    """Return what *words* say beyond what chance gives in a database of this size."""
    return _told(words, counts, n_docs) - math.log(1.0 + n_docs / _EB_PRIOR_DOCS)


def _shares_enough(
    shared: set[str], counts: Mapping[str, int], n_docs: int, *, rare: bool
) -> bool:
    """Whether the *shared* of the asked words in *counts* are too many for chance.

    Words that no memory has describe the task, and count only if none of the shared
    ones is *rare*: then the unknown word can be the one asked about.
    """
    if len(shared) < _MIN_SHARED_WORDS:
        return False
    if len(shared) == len(counts) >= _ALL_OF_WORDS:
        return True
    asked = [word for word in counts if counts[word] or word in shared or not rare]
    excess = _excess(shared, counts, n_docs)
    share = _told(shared, counts, n_docs) / _told(asked, counts, n_docs)
    return (excess >= _EB_MIN_EXCESS and share >= _EB_MIN_COVERAGE) or (
        excess >= _EB_STRONG_EXCESS and share >= _EB_STRONG_COVERAGE
    )


def _passes_precision_gate(
    there: set[str],
    asked: set[str],
    counts: Mapping[str, int],
    n_docs: int,
    *,
    nordic: bool = False,
) -> bool:
    """Whether *there* overlaps *asked* specifically enough, also in the singular."""
    shared = asked & there
    rare = any(counts.get(word, 0) <= _RARE_WORD_MAX_DOCS for word in shared)
    of_asked = {word: counts.get(word, 0) for word in asked}
    if _shares_enough(shared, of_asked, n_docs, rare=rare):
        return True
    singular = {
        word: [v for v in _safe_plural_variants(word, nordic=nordic) if v in there]
        for word in asked - there
    }
    for word, variants in singular.items():
        of_asked[word] += sum(counts.get(variant, 0) for variant in variants)
    more = {word for word, variants in singular.items() if variants}
    return bool(more) and _shares_enough(shared | more, of_asked, n_docs, rare=rare)


def _is_about_a_common_subject(
    there: set[str],
    asked: set[str],
    counts: Mapping[str, int],
    n_docs: int,
    *,
    co_count: Callable[[str, str], int],
) -> bool:
    """Whether *there* has all asked words that the store knows, and they belong together.

    In a log about one subject its words are in too many memories to count for much.
    There the rarest of them must mostly stand beside the next one.
    """
    known = {word for word in asked if counts.get(word)}
    if len(known) < _MIN_SHARED_WORDS or not known <= there:
        return False
    rare, common = sorted(known, key=lambda word: (counts[word], word))[:2]
    return (
        _eb_surprisal(counts[rare], n_docs) >= _TOPIC_MIN_ANCHOR
        and co_count(rare, common) >= _TOPIC_MIN_TOGETHER * counts[rare]
    )


def _names_what_is_known(
    there: set[str], asked: set[str], counts: Mapping[str, int], n_docs: int
) -> bool:
    """Whether *there* has three asked words, and most of what the store knows of them.

    "Raise the jam timeout of the conveyor a little" is about the jam timeout, even
    though most of its words are about the task.
    """
    matched = asked & there
    if len(matched) < _WIDE_WORDS or _excess(matched, counts, n_docs) < _EB_MIN_EXCESS:
        return False
    known = [word for word in asked if counts.get(word)]
    return _told(matched, counts, n_docs) >= _WIDE_MIN_SHARE * _told(
        known, counts, n_docs
    )


def _newer_on_the_same_subject(
    hits: Sequence[HybridRecallResult],
    evidence: Sequence[set[str]],
    passing: Sequence[bool],
    asked: set[str],
    counts: Mapping[str, int],
    n_docs: int,
) -> list[int]:
    """Return the newest failing results that may correct one that passes.

    A change is often noted in fewer words than the value it replaces, so on its own
    it fails the gate. Showing only the old value would be worse than showing neither.
    Candidates sharing >=2 prompt words or the anchor's rarest subject word rank ahead
    of single generic-word overlaps so unrelated newer notes cannot crowd out updates.
    """
    moments = [(hit.memory.observed_at, hit.memory.created_at) for hit in hits]
    anchors = [at for at, passed in enumerate(passing) if passed]
    rarest = {
        at: min((counts.get(w, n_docs) for w in evidence[at] & asked), default=n_docs)
        for at in anchors
    }
    ranked: list[tuple[int, tuple[Any, Any], int]] = []
    for idx, moment in enumerate(moments):
        if passing[idx]:
            continue
        best_tier = -1
        for at in anchors:
            shared = evidence[idx] & evidence[at] & asked
            if moment <= moments[at] or not shared:
                continue
            is_specific = len(shared) >= 2 or min(
                counts.get(w, n_docs) for w in shared
            ) <= max(rarest[at], _RARE_WORD_MAX_DOCS)
            carries_value = "\n\n" not in hits[at].memory.content and any(
                any(ch.isdigit() for ch in word)
                for word in (evidence[idx] & evidence[at]) - asked
            )
            best_tier = max(best_tier, 2 if carries_value else int(is_specific))
        if best_tier >= 0:
            ranked.append((best_tier, moment, idx))
    ranked.sort(reverse=True)
    return [idx for _, _, idx in ranked]


_ITEM = re.compile(r"(?:^|\s)\d{1,2}[.)]\s+")
_BULLET = re.compile(r"^\s*[-*•]\s+")
_MAX_ASKS = 8
_ASK_HITS = 3
_FENCE = re.compile(r"\s*(`{3,}|~{3,})([^`]*)$")
#: The time at the start of a log line, and the calls of a traceback.
_STAMPED = re.compile(
    r"\s*(?:\[?\d{4}-\d\d-\d\d[T ]\d\d:|\[?\d\d:\d\d:\d\d|File \"|at [\w$.<>]+\()"
)
_LISTED = re.compile(r"\s*(?:[-*•]|\d{1,2}[.)])\s+\S")
#: A line with more digits and punctuation than this is code or output. Code is
#: mostly indented, but so are the items of a list without bullets.
_MAX_SIGNS = 0.3
_MAX_INDENTED_SIGNS = 0.05
_LINE_CHARS = 200
_NORDIC_ONLY = frozenset(
    _fold(word, nordic=False) for word in NORDIC_STOPWORDS
) - frozenset(_fold(word, nordic=False) for word in DEFAULT_STOPWORDS)


def _pasted(line: str) -> int:
    """Return 2 if *line* looks like code or output, 1 if it may belong to some, or 0."""
    if _STAMPED.match(line):
        return 2
    if _LISTED.match(line) or line.rstrip().endswith("?"):
        return 0
    indented = line.startswith(("    ", "\t"))
    most = _MAX_INDENTED_SIGNS if indented else _MAX_SIGNS
    solid = "".join(line[:_LINE_CHARS].split())
    signs = sum(char.isascii() and not char.isalpha() for char in solid)
    return 2 if signs > most * len(solid) else int(indented)


def _in_code_blocks(lines: Sequence[str]) -> set[int]:
    """Return which *lines* belong to a code block that is closed again."""
    inside: set[int] = set()
    start, fence = 0, ""
    for at, line in enumerate(lines):
        mark = _FENCE.match(line)
        if mark and not fence:
            start, fence = at, mark[1]
        elif mark and mark[1].startswith(fence) and not mark[2].strip():
            inside.update(range(start, at + 1))
            fence = ""
    return inside


def _unwrapped(lines: Sequence[str]) -> str:
    """Return *lines* as text in which a sentence broken to fit a width is whole.

    In such a paragraph no line has room for the first word of the next one.
    """
    width = max(map(len, lines))
    words = [line.split(maxsplit=1)[0] for line in lines]
    if any(len(line) + len(word) < width for line, word in zip(lines, words[1:])):
        return "\n".join(lines)
    return "".join(
        f" {line.lstrip()}" if word[0].islower() else f"\n{line}"
        for word, line in zip(words, lines)
    )[1:]


def _prose(prompt: str) -> str:
    """Return what the user wrote, then the code between fences, without pasted output.

    Code can name what the words only point at: "Is this still right?" A single line
    with many digits can be a sentence, so outside a code block a line is left out
    only beside another one. The message at the end of a traceback reads as a sentence
    and stays.
    """
    lines: list[str] = []
    for line in _PROMPT_TAG.sub(" ", prompt).replace("\r\n", "\n").split("\n"):
        if line.strip():
            lines.append(line)
        elif lines and lines[-1][-1] != "\n":
            lines[-1] += "\n"  # Here ends a paragraph.
    fenced = _in_code_blocks(lines)
    marks = [2 if at in fenced else _pasted(line) for at, line in enumerate(lines)]
    paragraphs: list[list[str]] = [[]]
    for _, group in groupby(zip(marks, lines), key=lambda marked: marked[0] > 0):
        run = list(group)
        if len(run) > 1 and max(run)[0] == 2:
            paragraphs.append([])
            continue
        for _, line in run:
            if _LISTED.match(line):
                paragraphs.append([])
            paragraphs[-1].append(line)
            if line[-1] == "\n":
                paragraphs.append([])
    code = [
        line
        for at, line in enumerate(lines)
        if at in fenced and not (_FENCE.match(line) or _STAMPED.match(line))
    ]
    prose = "\n".join([*(_unwrapped(part) for part in paragraphs if part), *code])
    if len(prose) > _MAX_PROSE_CHARS:
        half = _MAX_PROSE_CHARS // 2
        prose = f"{prose[:half]}\n{prose[-half:]}"
    return prose


def _without_nordic_common(text: str, *, language: str) -> str:
    """Leave out Nordic common words, which the default index keeps and counts.

    Two of them in one sentence show its language; "man" alone can be English.
    """
    common = [
        (start, end)
        for start, end, token in _iter_marked_tokens(text)
        if _fold(token, nordic=False) in _NORDIC_ONLY
    ]
    if is_nordic(language) or len({text[s:e].casefold() for s, e in common}) < 2:
        return text
    ends = [0, *(end for _, end in common)]
    starts = [*(start for start, _ in common), len(text)]
    return " ".join("".join(text[s:e] for s, e in zip(ends, starts)).split())


def _asks(prose: str, *, language: str) -> list[str]:
    """Return every sentence or list item that names something, to search for each.

    Which of them is a question is left open: "Tell me the retry limit." asks as
    much as "What is the retry limit?" does. A question that names too little, like
    "What was it?", goes with the sentence before it. A date counts in a question
    and in a prompt of one sentence; elsewhere it is mostly mentioned in passing.
    """
    found: list[str] = []
    items = [
        [
            part
            for sentence in split_sentences(_BULLET.sub("", item))
            for part in textwrap.wrap(sentence, _PART_CHARS, break_on_hyphens=False)
        ]
        for line in prose.split("\n")
        for item in _ITEM.split(line)
    ]
    alone = sum(map(len, items)) == 1
    for parts in items:
        before = ""
        for part in parts:
            if not (alone or part.endswith("?")):
                part = _undated(part)
            part = _without_nordic_common(part, language=language)
            if (
                0 < len(before) < _PART_CHARS
                and part.endswith("?")
                and not _is_specific(part, language=language)
            ):
                part = f"{before} {part}"
                found = [ask for ask in found if ask != before]
            if part not in found and _is_specific(part, language=language):
                found.append(part)
            before = part
    return found


@dataclass(eq=False)
class _Found:
    """What the search for one *ask* found, and what of it is shown."""

    ask: str
    response: PlannedRetrievalResponse
    kept: list[HybridRecallResult]
    #: How much the best of them says of what is asked.
    strength: float
    #: Words shared with each retained hit, in the same order as kept.
    shared: list[set[str]]
    hits: list[dict[str, Any]] = field(default_factory=list)
    later: list[dict[str, Any]] = field(default_factory=list)


class _Search:
    """An open database, and how many of its memories hold each word of a prompt."""

    def __init__(
        self, server: V3StdioMCPServer, scope: MemoryScope, *, limit: int, language: str
    ) -> None:
        self._memory = server._memory
        self._runtime = server._runtime
        self._model_id = server._model_id
        self._scope = scope
        self._limit = limit
        self._language = language
        self._nordic = is_nordic(language)
        self._hidden: set[str] | None = None
        self._n_docs = 1
        self.counts: dict[str, int] = {}

    async def answers(self, asks: Sequence[str], prose: str) -> list[_Found]:
        """Return what was found for each of *asks*, the best supported one first."""
        if self._model_id:
            self._hidden = await self._memory.hidden_for(self._model_id)
        # This brings the index up to date; before it, no word is counted.
        await self._runtime.active_records_snapshot()
        self._n_docs = max(1, self._runtime.fts_index._doc_count)
        self._count(asks)
        best = sorted(asks, key=self._worth, reverse=True)[:_MAX_ASKS]
        found = [one for ask in asks if ask in best and (one := await self._find(ask))]
        if not found and len(asks) > 1:
            # No sentence is enough by itself; together they may be.
            text = _without_nordic_common(
                _undated(prose[:_MAX_WHOLE_PROMPT]), language=self._language
            )
            found = [whole] if (whole := await self._find(text)) else []
        if self._n_docs > _EB_PRIOR_DOCS and not any(
            self._supported(one) for one in found
        ):
            return []
        return sorted(found, key=lambda one: one.strength, reverse=True)

    def _supported(self, found: _Found) -> bool:
        """Check the strongest evidence before injecting unsolicited context.

        A short clause from a conversation or pasted log can match verbatim
        by chance in a large store. Keep explicit questions, identifiers and
        operator-provided recall keywords as evidence of a specific topic.
        """
        excess = found.strength - math.log1p(self._n_docs / _EB_PRIOR_DOCS)
        if excess >= _EB_TOLD_EXCESS:
            return True
        asked = self._words(found.ask)
        names = _CODE_NAME.findall(found.ask)
        for hit, shared in zip(found.kept, found.shared):
            record = hit.memory
            if any(name in record.content for name in names):
                return True
            keywords = recall_keywords_of(record.metadata)
            if keywords and asked & self._near(" ".join(keywords)):
                return True
            if found.ask.endswith("?") and (
                len(shared) >= _WIDE_WORDS
                or any(
                    0 < self.counts.get(word, 0) <= _RARE_WORD_MAX_DOCS
                    or word.isdecimal()
                    for word in shared
                )
            ):
                return True
        # A recurring topic (e.g. "kiln temperature") is strong evidence
        # even though repetition makes each word look uninformative.
        best = max(
            found.shared, key=lambda words: _told(words, self.counts, self._n_docs)
        )
        return _is_about_a_common_subject(
            best,
            best,
            self.counts,
            self._n_docs,
            co_count=lambda a, b: len(self._runtime.fts_index.documents_with([a], [b])),
        )

    async def add_entries(self, found: _Found, *, alone: bool) -> None:
        """Look for newer values of what is kept, and write all of it out.

        Beside other sentences only the first memories are sure to be shown, so
        only they can have a pointer.
        """
        first = found.kept if alone else found.kept[:_ASK_HITS]
        later = await self._runtime.find_later(
            self._scope,
            found.ask,
            replace(found.response, results=tuple(first)),
            limit=DEFAULT_LATER_RELATED,
            hidden_memory_ids=self._hidden,
        )
        revisions = await fetch_source_revisions(
            self._memory,
            [hit.memory.id for hit in found.kept] + [item.memory.id for item in later],
        )
        for item in later:
            pointer = _later_payload(
                item, revisions.get(item.memory.id), language=self._language
            )
            del pointer["trust"]
            pointer.pop("content_truncated", None)
            found.later.append(pointer)
        found.hits = compact_recall_hits(
            [
                serialize_recall_hit(hit, source_revision=revisions.get(hit.memory.id))
                for hit in found.kept
            ],
            found.later,
        )

    def _words(self, text: str) -> set[str]:
        return {
            _fold(word, nordic=self._nordic)
            for word in telling_words(text, language=self._language)
        }

    def _forms(self, word: str) -> set[str]:
        return {word, *_safe_plural_variants(word, nordic=self._nordic)}

    def _count(self, texts: Sequence[str]) -> None:
        words = {
            form
            for text in texts
            for word in self._words(text)
            for form in self._forms(word)
        }
        if new := sorted(words - self.counts.keys()):
            self.counts.update(self._runtime.fts_index.document_counts(new))

    def _worth(self, ask: str) -> float:
        """Return how much of *ask*, and how rare, the database knows."""
        words = self._words(ask)
        known = [word for word in words if self.counts.get(word)]
        return _told(known, self.counts, self._n_docs) * len(known) / len(words)

    async def _find(self, ask: str) -> _Found | None:
        """Search for *ask*, and keep what has to do with it, if anything does."""
        self._count([ask])
        response = await self._runtime.recall_with_plan(
            self._scope,
            ask,
            limit=self._limit,
            hidden_memory_ids=self._hidden,
            drop_empty_time_window=True,
        )
        kept = self._relevant(response.results, ask)
        if not kept:
            return None
        asked = self._words(ask)
        shared = [asked & self._near(hit.memory.content) for hit in kept]
        strength = max(_told(words, self.counts, self._n_docs) for words in shared)
        return _Found(ask, response, kept, strength, shared)

    def _relevant(
        self, hits: Sequence[HybridRecallResult], ask: str
    ) -> list[HybridRecallResult]:
        asked = self._words(ask)
        keywords = [
            self._near("\n".join(recall_keywords_of(hit.memory.metadata)))
            for hit in hits
        ]
        evidence = [
            self._near(hit.memory.content) | extra for hit, extra in zip(hits, keywords)
        ]
        passing = [
            self._answers(ask, hit.memory.content, words, extra)
            for hit, words, extra in zip(hits, evidence, keywords)
        ]
        # A question with as many unknown words asks about something that is not stored,
        # unless they are short ones such as "fel" and "bero". In code they are only
        # the words around the name.
        unknown = [word for word in asked if not self.counts.get(word)]
        names = sum(len(word) >= _MIN_NAME_CHARS for word in unknown)
        known = len(asked) - len(unknown)
        if not any(passing) and (
            len(_CODE_SIGN.findall(ask)) >= _MIN_CODE_SIGNS
            or (ask.endswith("?") and known + (names < 2) > len(unknown))
        ):
            fts = self._runtime.fts_index
            passing = [
                _is_about_a_common_subject(
                    words,
                    asked,
                    self.counts,
                    self._n_docs,
                    co_count=lambda a, b: len(fts.documents_with([a], [b])),
                )
                for words in evidence
            ]
        if not any(passing):
            return []
        enough = max(hit.score for hit in hits) * _SIBLING_MIN_SCORE_RATIO
        kept = {
            at
            for at, (hit, passed) in enumerate(zip(hits, passing))
            if passed or (at < _SIBLING_MAX_RANK and hit.score >= enough > 0.0)
        }
        newer = _newer_on_the_same_subject(
            hits,
            evidence,
            passing,
            asked,
            self.counts,
            self._n_docs,
        )
        kept.update([at for at in newer if at not in kept][:_MAX_NEWER_KEPT])
        return [hits[at] for at in sorted(kept)]

    def _near(self, content: str, clause: str = "", most: int = 0) -> set[str]:
        """Return the words of *content*, or of the *most* characters around a match."""
        if 0 < most < len(content):
            content = excerpt(content, (clause,), most, language=self._language)
        return {
            _fold(token, nordic=self._nordic)
            for _, _, token in _iter_marked_tokens(content)
        }

    def _answers(
        self, clause: str, content: str, words: set[str], keywords: set[str]
    ) -> bool:
        """Whether a memory says enough of what *clause* names to be worth showing.

        A sentence that asks nothing ("Please fix the indentation in this file.")
        needs rarer words in common, and in one place of a long memory.
        """
        asked = self._words(clause)
        if len(asked) < _MIN_SHARED_WORDS or not asked & words:
            return False
        for name in _CODE_NAME.findall(clause):
            parts = self._words(name)
            if (
                name in content
                and parts
                and parts <= words
                and min(self.counts.get(part, 0) for part in parts)
                <= _CODE_NAME_MAX_DOCS
            ):
                return True

        def passes(there: set[str]) -> bool:
            return _passes_precision_gate(
                there, asked, self.counts, self._n_docs, nordic=self._nordic
            )

        if passes(words):
            if clause.endswith("?"):
                return True
            there = self._near(content, clause, _TOLD_PASSAGE_CHARS) | keywords
            shared = asked & there
            if passes(there) and (
                shared == asked
                or _excess(shared, self.counts, self._n_docs) >= _EB_TOLD_EXCESS
            ):
                return True
        return all(
            _names_what_is_known(there, asked, self.counts, self._n_docs)
            for there in (
                words,
                self._near(content, clause, _WIDE_PASSAGE_CHARS) | keywords,
            )
        )


def _in_turn(
    found: Sequence[_Found],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the memories of all asks as one list, and the pointers to newer ones.

    An ask that is twice as well supported as another gets twice as many places.
    """
    turns = sorted(
        (
            (one.strength / (step + 1), entry)
            for one in found
            for step, entry in enumerate(one.hits)
        ),
        key=lambda turn: turn[0],
        reverse=True,
    )
    hits: dict[str, dict[str, Any]] = {}
    for _, entry in turns:
        hits.setdefault(entry["id"], entry)
    later: dict[str, dict[str, Any]] = {}
    for item in (item for one in found for item in one.later):
        if item["id"] not in hits:
            later.setdefault(item["id"], item)
    return list(hits.values()), list(later.values())


async def recall_for_prompt(
    db_path: str | Path,
    scope: MemoryScope,
    prompt: str,
    *,
    limit: int = 10,
    max_chars: int = DEFAULT_OUTPUT_CHARS,
    language: str = "default",
    model_id: str | None = None,
    time_zone: tzinfo | None = None,
    already_shown: Sequence[str] = (),
) -> str:
    """Return framed memories for *prompt*, or "" when none has to do with it.

    *already_shown* holds what this function returned earlier in the same session, as
    far as the model still has it. A memory that stands there with the same text and
    marks is named by its id only.

    Days begin at midnight in *time_zone*, and dates are shown in it; UTC unless given.

    The database is neither created nor upgraded: ``FileNotFoundError`` if there is
    none, ``ValueError`` if it is not a current one.
    """
    if not 1 <= limit <= 100:
        raise ValueError("'limit' must be an integer between 1 and 100")
    if not is_ready(db_path):
        raise ValueError(f"{db_path} is not a current MnemoCore database")
    prose = _prose(prompt)
    asks = _asks(prose, language=language)
    if not asks:
        return ""
    server = await V3StdioMCPServer.open(
        db_path,
        scope=scope,
        model_id=model_id,
        language=language,
        time_zone=time_zone,
    )
    try:
        search = _Search(server, scope, limit=limit, language=language)
        found = await search.answers(asks, prose)
        if not found:
            return ""
        for one in found:
            await search.add_entries(one, alone=len(found) == 1)
        hits, later = _in_turn(found)
        if limit < min(_MAX_ASKS, len(asks)):
            hits = hits[:limit]
        id_map = await server._memory.unique_short_ids(shown_ids([*hits, *later]))
    finally:
        await server.close()
    return render(
        {"results": hits, "later_related": later},
        [one.ask for one in found],
        max_chars=max_chars,
        language=language,
        id_map=id_map,
        prompt=prose,
        df_map=search.counts,
        seen=tuple(entries_of(already_shown)),
        time_zone=time_zone or timezone.utc,
    )

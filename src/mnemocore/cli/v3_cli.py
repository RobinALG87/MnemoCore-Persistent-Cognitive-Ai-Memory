"""Lightweight pure-stdlib CLI for MnemoCore v3 AgentMemory and stdio MCP."""

from __future__ import annotations

import argparse
import asyncio
import difflib
import hashlib
import json
import os
import sqlite3
import stat
import sys
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any, BinaryIO, NoReturn, TextIO

from mnemocore._paths import (
    DB_PATH_ENV,
    DEFAULT_DB_PATH,
    db_path_source,
    prepare_default_folder,
    resolve_db_path,
)
from mnemocore._surface import (
    DEFAULT_MAX_LINEAGE_DEPTH,
    DEFAULT_SESSION_BRIEF_MAX_CHARS,
    MAX_LINEAGE_DEPTH,
    MAX_OBSERVATION_IDS,
    MAX_SESSION_BRIEF_MAX_CHARS,
    MIN_SESSION_BRIEF_MAX_CHARS,
    TIME_WINDOW_DROPPED,
    build_context_config,
    collect_active_downstream_sync,
    collect_revision_chain_sync,
    collect_stats_sync,
    compile_context,
    downstream_notice_fields,
    export_jsonl_records_sync,
    fetch_source_revisions_sync,
    find_possible_earlier,
    list_all_sync,
    replace_with_stored,
    run_sync,
    serialize_block,
    serialize_history_entry,
    serialize_recall_hit,
    serialize_record,
    serialize_scope,
    serialize_source_revision,
    supersede_memory,
    validate_identifier_text,
    validate_max_lineage_depth,
    validate_observation_ids,
)
from mnemocore._timezone import add_timezone_option, resolve_timezone
from mnemocore._version import __version__
from mnemocore.agent_memory import (
    AgentMemoryError,
    BundleError,
    MemoryConflictError,
    MemoryKind,
    MemoryNotFoundError,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SourceTrust,
    SyncAgentMemory,
)
from mnemocore.agent_memory.context import (
    REVIEW_STALE_MARKER,
    neutralize_source_revised_marker,
    source_revision_marker,
)
from mnemocore.agent_memory.erasure import _component as _erasure_component
from mnemocore.agent_memory.models import SourceRevision
from mnemocore.agent_memory.portable import restrict_bundle_file_permissions
from mnemocore.agent_memory.recall_keywords import (
    RECALL_KEYWORDS_KEY,
    normalize_recall_keywords,
)
from mnemocore.agent_memory.untrusted import _is_invisible_or_control
from mnemocore.cli import (
    adopt,
    doctor,
    hook_entry,
    hook_transcript,
    plain_errors,
    recall_hook,
    repair,
    session_brief,
    suggest_update,
)
from mnemocore.cli.memory_ids import resolve_ids
from mnemocore.cli.setup_client import CLIENTS, setup
from mnemocore.hybrid import DecayConfig, SyncHybridMemoryRuntime
from mnemocore.hybrid.fts_index import SEARCH_LANGUAGES
from mnemocore.hybrid.semantic import add_semantic_options, local_search_options
from mnemocore.mcp import v3_stdio

_MAX_IMPORT_BUNDLE_BYTES = 100 * 1024 * 1024
_MAX_ONBOARD_ANSWERS_BYTES = 256 * 1024
_MAX_LIMIT = 1000
_MAX_HOOK_LIMIT = 100


def _read_bounded_answers_text(answers_arg: str) -> str:
    if answers_arg == "-":
        # Read bytes where possible: text-mode stdin translates CRLF to LF, so a
        # character cap can let through roughly twice the documented byte cap.
        # Streams without a byte buffer (e.g. io.StringIO in embedders/tests)
        # still get the same byte-accurate check after encoding.
        buffer = getattr(sys.stdin, "buffer", None)
        if buffer is not None:
            raw_bytes = buffer.read(_MAX_ONBOARD_ANSWERS_BYTES + 1)
        else:
            raw_bytes = sys.stdin.read(_MAX_ONBOARD_ANSWERS_BYTES + 1).encode("utf-8")
        if len(raw_bytes) > _MAX_ONBOARD_ANSWERS_BYTES:
            raise ValueError(
                f"--answers stdin exceeds maximum size of {_MAX_ONBOARD_ANSWERS_BYTES} bytes"
            )
        try:
            return raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(f"--answers stdin must be valid UTF-8: {error}") from error
    path = Path(answers_arg)
    try:
        lstat_res = path.lstat()
    except OSError as error:
        raise FileNotFoundError(f"--answers file not found: {answers_arg}") from error
    if stat.S_ISLNK(lstat_res.st_mode):
        raise ValueError(f"--answers path must not be a symlink: {answers_arg}")
    if not stat.S_ISREG(lstat_res.st_mode):
        raise ValueError(f"--answers path must be a regular file: {answers_arg}")
    if lstat_res.st_size > _MAX_ONBOARD_ANSWERS_BYTES:
        raise ValueError(
            f"--answers file exceeds maximum size of {_MAX_ONBOARD_ANSWERS_BYTES} bytes"
        )
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{answers_arg} must be valid UTF-8: {error}") from error


def _read_existing_scope_state_readonly(
    db_path: str, scope: MemoryScope, *, candidate_budget: int = 5_000
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Inspect existing blocks & memories strictly read-only without creating/migrating."""
    path = Path(db_path)
    if not path.exists():
        return [], [], []
    resolved = path.resolve()
    uri = f"{resolved.as_uri()}?mode=ro"
    blocks: list[dict[str, Any]] = []
    active_contents: list[str] = []
    quarantined_contents: list[str] = []
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=10)) as conn:
            conn.row_factory = sqlite3.Row
            tables = {
                str(row[0])
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            if "memory_blocks" in tables:
                if "memory_block_owners" in tables:
                    block_rows = conn.execute(
                        """
                        SELECT b.label, b.value, b.read_only, o.owner_agent_id
                        FROM memory_blocks AS b
                        LEFT JOIN memory_block_owners AS o
                          ON o.scope_key = b.scope_key AND o.label = b.label
                        WHERE b.scope_key = ?
                        """,
                        (scope.scope_key,),
                    ).fetchall()
                else:
                    block_rows = conn.execute(
                        """
                        SELECT label, value, read_only, NULL AS owner_agent_id
                        FROM memory_blocks
                        WHERE scope_key = ?
                        """,
                        (scope.scope_key,),
                    ).fetchall()
                for row in block_rows:
                    blocks.append(
                        {
                            "label": row["label"],
                            "value": row["value"],
                            "read_only": bool(row["read_only"]),
                            "owner_agent_id": row["owner_agent_id"],
                        }
                    )
            if "memories" in tables:
                for row in conn.execute(
                    """
                    SELECT content FROM memories
                    WHERE scope_key = ? AND status = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (scope.scope_key, MemoryStatus.ACTIVE.value, candidate_budget),
                ).fetchall():
                    active_contents.append(str(row["content"]))
                for row in conn.execute(
                    """
                    SELECT content FROM memories
                    WHERE scope_key = ? AND status = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (scope.scope_key, MemoryStatus.QUARANTINED.value, candidate_budget),
                ).fetchall():
                    quarantined_contents.append(str(row["content"]))
    except sqlite3.Error as error:
        raise AgentMemoryError(
            f"failed to inspect existing database read-only: {error}"
        ) from error
    return blocks, active_contents, quarantined_contents


def _add_common_options(
    parser: argparse.ArgumentParser, *, suppress_defaults: bool = False
) -> None:
    default_val = argparse.SUPPRESS if suppress_defaults else None
    parser.add_argument(
        "--db",
        default=default_val,
        help=(
            "Path to local SQLite memory database "
            f"(default: ${DB_PATH_ENV} or {DEFAULT_DB_PATH})."
        ),
    )
    parser.add_argument(
        "--tenant", default=default_val, help="Exact tenant scope ID (default: local)."
    )
    parser.add_argument(
        "--user", default=default_val, help="Exact user scope ID (default: default)."
    )
    parser.add_argument(
        "--agent", default=default_val, help="Exact agent scope ID (default: default)."
    )
    parser.add_argument(
        "--workspace",
        default=default_val,
        help=(
            "Optional project/workspace scope ID "
            "(or 'auto' to derive a stable ID from git common dir)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=default_val,
        help="Emit machine-readable JSON output.",
    )


def _add_language_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--language",
        default="default",
        choices=SEARCH_LANGUAGES,
        help=(
            "Search profile. 'nordic' (or 'sv'/'no') links Swedish and Norwegian "
            "word forms (default: default)."
        ),
    )


# Every command stands in exactly one group of ``mnemocore --help``.
_COMMAND_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Start here", ("remember", "recall", "list", "get", "setup", "mcp", "doctor")),
    (
        "Correct and remove",
        (
            "supersede",
            "suggest-update",
            "forget",
            "quarantine",
            "restore",
            "revalidate",
            "erase",
        ),
    ),
    ("Look back", ("history", "relation", "trace-downstream", "observe-inputs")),
    (
        "For coding clients",
        ("recall-hook", "session-brief", "onboard", "blocks", "compile-context"),
    ),
    (
        "Operate",
        (
            "stats",
            "verify",
            "repair",
            "manifest",
            "export",
            "import",
            "adopt",
            "dream",
        ),
    ),
)
_ROOT_EXAMPLES = """\
examples:
  mnemocore remember "The API listens on port 8100."
  mnemocore recall "which port does the API use?"
  mnemocore setup claude-code

Run 'mnemocore <command> --help' for the options of one command."""


class _Parser(argparse.ArgumentParser):
    """Options in full only: ``export --all`` must not mean ``--allow-secrets``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)


class _InsteadOfContent(argparse.Action):
    """An option that makes the positional ``content`` unnecessary.

    Up to Python 3.11 a positional with ``nargs="?"`` is lost when it follows an
    option, so the content is required until this option is read.
    """

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        for action in parser._actions:
            if action.dest == "content":
                action.nargs, action.required = "?", False


class _RootParser(_Parser):
    """The top level: commands in groups, and a hint for a misspelled one."""

    def format_help(self) -> str:
        (commands,) = (
            action
            for action in self._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        helps = {entry.dest: entry for entry in commands._choices_actions}
        formatter = self._get_formatter()
        formatter.add_usage(self.usage, self._actions, [])
        formatter.add_text(self.description)
        for title, names in _COMMAND_GROUPS:
            formatter.start_section(title)
            formatter.add_arguments([helps[name] for name in names])
            formatter.end_section()
        formatter.start_section("options")
        formatter.add_arguments([a for a in self._actions if a is not commands])
        formatter.end_section()
        return formatter.format_help() + "\n" + _ROOT_EXAMPLES + "\n"

    def error(self, message: str) -> NoReturn:
        if "invalid choice: " in message and "<command>" in message:
            typed = message.split("invalid choice: ", 1)[1].split("'")[1]
            known = {name: name for _, names in _COMMAND_GROUPS for name in names}
            known.update(_COMMAND_HINTS)
            near = difflib.get_close_matches(typed.lower(), known, n=1)
            hint = f" Did you mean '{known[near[0]]}'?" if near else ""
            message = f"'{typed}' is not a command.{hint} See 'mnemocore --help'."
        super().error(message)


# What other memory tools and the MCP tools call the same thing.
_COMMAND_HINTS = {
    "add": "remember",
    "delete": "forget",
    "find": "recall",
    "query": "recall",
    "save": "remember",
    "search": "recall",
    "serve": "mcp",
    "show": "get",
    "update": "supersede",
}


def build_parser() -> argparse.ArgumentParser:
    root = _RootParser(
        prog="mnemocore",
        description=(
            "Long-term memory for AI agents in one local SQLite file. "
            "No account, no daemon, no network."
        ),
    )
    root.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    _add_common_options(root)

    subparsers = root.add_subparsers(
        dest="command",
        required=True,
        metavar="<command>",
        parser_class=_Parser,
    )

    p_remember = subparsers.add_parser("remember", help="Save a memory.")
    _add_common_options(p_remember, suppress_defaults=True)
    p_remember.add_argument("content", help="Memory content text.")
    p_remember.add_argument(
        "--kind",
        default="observation",
        choices=[k.value for k in MemoryKind],
        help="Memory kind (default: observation).",
    )
    p_remember.add_argument(
        "--confidence",
        type=float,
        default=1.0,
        help="Confidence score in [0.0, 1.0] (default: 1.0).",
    )
    p_remember.add_argument(
        "--metadata",
        default=None,
        help="Optional JSON object string for memory metadata.",
    )
    p_remember.add_argument(
        "--idempotency-key",
        default=None,
        help="Optional idempotency key for deduplicating writes.",
    )
    p_remember.add_argument(
        "--source",
        action="append",
        dest="sources",
        default=None,
        help=(
            "Optional active source memory ID this memory derives from "
            "(repeatable; routes through remember_derived)."
        ),
    )
    p_remember.add_argument(
        "--keyword",
        action="append",
        dest="keywords",
        default=None,
        help="Optional recall keyword or phrase (repeatable).",
    )

    for name, what in (("--valid-from", "starts"), ("--valid-to", "stops")):
        p_remember.add_argument(
            name,
            default=None,
            help=f"Optional ISO-8601 time at which the statement {what} being true.",
        )

    p_suggest = subparsers.add_parser(
        "suggest-update",
        help="Show which memory a correction would replace; changes nothing.",
    )
    _add_common_options(p_suggest, suppress_defaults=True)
    p_suggest.add_argument("content", help="Proposed statement or short correction.")
    p_suggest.add_argument(
        "--previous-id",
        help="Exact ID of the current memory. Supply this for short or ambiguous replies.",
    )

    p_supersede = subparsers.add_parser(
        "supersede",
        help="Replace a memory with a new value (all kinds except episode); the old one stays in its history.",
    )
    _add_common_options(p_supersede, suppress_defaults=True)
    p_supersede.add_argument("memory_id", help="ID of the active memory to replace.")
    p_supersede.add_argument("content", help="The complete new statement.")
    p_supersede.add_argument(
        "--replacement-id",
        action=_InsteadOfContent,
        default=None,
        help=(
            "Instead of content: ID of an active memory of the same kind that holds "
            "the new statement already. It is merged, so that one copy is left."
        ),
    )
    p_supersede.add_argument(
        "--effective-at",
        default=None,
        help="ISO-8601 time at which the new value took effect (default: now).",
    )
    p_supersede.add_argument("--reason", default=None, help="Optional reason.")
    p_supersede.add_argument(
        "--confidence",
        type=float,
        default=1.0,
        help="Confidence score in [0.0, 1.0] (default: 1.0).",
    )
    p_supersede.add_argument(
        "--metadata",
        default=None,
        help="Optional JSON object string for memory metadata.",
    )
    p_supersede.add_argument(
        "--idempotency-key",
        default=None,
        help="Optional idempotency key for deduplicating writes.",
    )

    p_get = subparsers.add_parser("get", help="Show one memory.")
    _add_common_options(p_get, suppress_defaults=True)
    p_get.add_argument("memory_id", help="Memory record ID.")

    p_forget = subparsers.add_parser(
        "forget",
        help="Hide a memory from searches; its text stays in the database.",
    )
    _add_common_options(p_forget, suppress_defaults=True)
    p_forget.add_argument("memory_id", help="Memory record ID to forget.")
    p_forget.add_argument("--reason", default=None, help="Optional reason.")

    p_erase = subparsers.add_parser(
        "erase",
        help="Delete memories for good, text included; only shows what it would do until --yes.",
    )
    _add_common_options(p_erase, suppress_defaults=True)
    p_erase.add_argument(
        "memory_ids",
        nargs="+",
        metavar="MEMORY_ID",
        help="One or more memory record IDs to physically erase.",
    )
    p_erase.add_argument(
        "--cascade",
        action="store_true",
        help="Also erase memories linked by supersession or derivation.",
    )
    p_erase.add_argument(
        "--erase-blocks",
        action="store_true",
        help="Also remove this scope's pinned memory blocks.",
    )
    p_erase.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be erased without modifying the database (default).",
    )
    p_erase.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Confirm physical erasure (irreversible).",
    )

    p_recall = subparsers.add_parser("recall", help="Search the memories.")
    _add_common_options(p_recall, suppress_defaults=True)
    p_recall.add_argument("query", help="Search query text.")
    _add_language_option(p_recall)
    add_timezone_option(p_recall)
    add_semantic_options(p_recall)
    p_recall.add_argument(
        "--limit", type=int, default=10, help="Maximum hits to return (default: 10)."
    )
    p_recall.add_argument(
        "--kind",
        default=None,
        choices=[k.value for k in MemoryKind],
        help="Optional memory kind filter.",
    )
    p_recall.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MAX_LINEAGE_DEPTH,
        help=(
            f"Maximum derivation lineage depth for revision verdicts "
            f"(1..{MAX_LINEAGE_DEPTH}, default: {DEFAULT_MAX_LINEAGE_DEPTH})."
        ),
    )

    p_hook = subparsers.add_parser(
        "recall-hook",
        help=(
            "Print the memories that answer a prompt, for a coding client's "
            "UserPromptSubmit hook (event as JSON on stdin)."
        ),
    )
    _add_common_options(p_hook, suppress_defaults=True)
    _add_language_option(p_hook)
    add_timezone_option(p_hook)
    p_hook.add_argument(
        "--limit",
        type=int,
        default=10,
        help=f"Maximum memories (1..{_MAX_HOOK_LIMIT}, default: 10).",
    )
    p_hook.add_argument(
        "--max-chars",
        type=int,
        default=recall_hook.DEFAULT_OUTPUT_CHARS,
        help=(
            "Maximum characters of the whole output "
            f"({recall_hook.MIN_OUTPUT_CHARS}..{recall_hook.MAX_OUTPUT_CHARS}, "
            f"default: {recall_hook.DEFAULT_OUTPUT_CHARS})."
        ),
    )
    p_hook.add_argument(
        "--model",
        default=None,
        help="Optional caller model ID; records hidden for it are excluded.",
    )
    p_hook.add_argument(
        "--no-session-filter",
        action="store_true",
        help="Print a memory again even if this session already has it.",
    )

    p_history = subparsers.add_parser(
        "history",
        help="Show what happened to a memory, and its earlier and later values.",
    )
    _add_common_options(p_history, suppress_defaults=True)
    p_history.add_argument("memory_id", help="Memory record ID.")
    p_history.add_argument(
        "--no-chain",
        action="store_true",
        help="Omit walked supersession revision chain content.",
    )

    p_list = subparsers.add_parser("list", help="List the memories.")
    _add_common_options(p_list, suppress_defaults=True)
    p_list.add_argument(
        "--status",
        default=MemoryStatus.ACTIVE.value,
        choices=[s.value for s in MemoryStatus],
        help="Filter by memory status (default: active).",
    )
    p_list.add_argument(
        "--kind",
        default=None,
        choices=[k.value for k in MemoryKind],
        help="Optional memory kind filter.",
    )
    p_list.add_argument(
        "--limit",
        type=int,
        default=50,
        help=f"Maximum records to return (1..{_MAX_LIMIT}, default: 50).",
    )
    p_list.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Pagination offset (default: 0).",
    )
    p_list.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MAX_LINEAGE_DEPTH,
        help=(
            f"Maximum derivation lineage depth for revision verdicts "
            f"(1..{MAX_LINEAGE_DEPTH}, default: {DEFAULT_MAX_LINEAGE_DEPTH})."
        ),
    )

    p_brief = subparsers.add_parser(
        "session-brief",
        help=(
            "Print a compact, byte-stable SessionStart brief of pinned blocks "
            "and standing rules (strictly read-only)."
        ),
    )
    _add_common_options(p_brief, suppress_defaults=True)
    p_brief.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_SESSION_BRIEF_MAX_CHARS,
        help=(
            "Maximum characters of the brief "
            f"({MIN_SESSION_BRIEF_MAX_CHARS}..{MAX_SESSION_BRIEF_MAX_CHARS}, "
            f"default: {DEFAULT_SESSION_BRIEF_MAX_CHARS})."
        ),
    )
    p_brief.add_argument(
        "--include-all",
        action="store_true",
        help=(
            "Include all active records that fit within --max-chars "
            "(default: pinned blocks and standing rules only for prompt-cache stability)."
        ),
    )
    p_brief.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MAX_LINEAGE_DEPTH,
        help=(
            f"Maximum derivation lineage depth for revision verdicts "
            f"(1..{MAX_LINEAGE_DEPTH}, default: {DEFAULT_MAX_LINEAGE_DEPTH})."
        ),
    )

    p_doctor = subparsers.add_parser(
        "doctor",
        help="Check the installation and the database; changes nothing.",
    )
    _add_common_options(p_doctor, suppress_defaults=True)
    p_doctor.add_argument(
        "--deep",
        action="store_true",
        help="Inspect index coverage and suggest reviews of stale, duplicate or conflicting memories without changing them.",
    )
    p_doctor.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 when any warning (including empty scope) is reported.",
    )

    p_stats = subparsers.add_parser(
        "stats", help="Count the memories by status and kind."
    )
    _add_common_options(p_stats, suppress_defaults=True)

    p_setup = subparsers.add_parser(
        "setup",
        help="Print the lines that connect a coding client; changes nothing.",
    )
    _add_common_options(p_setup, suppress_defaults=True)
    p_setup.add_argument(
        "client",
        nargs="?",
        choices=CLIENTS,
        help="The client to connect (default: all of them).",
    )

    p_mcp = subparsers.add_parser(
        "mcp",
        help="Run the MCP server that a coding client starts (stdio).",
        description=(
            "Run the zero-daemon v3 stdio MCP server. Scope and --db options are "
            "shared with the other commands; every other option is forwarded "
            "unchanged to the stdio server's own parser:"
        ),
        epilog=v3_stdio.build_parser().format_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_common_options(p_mcp, suppress_defaults=True)

    p_verify = subparsers.add_parser(
        "verify", help="Check the memories against their audit journal."
    )
    _add_common_options(p_verify, suppress_defaults=True)

    p_repair = subparsers.add_parser(
        "repair",
        help="Build a damaged search index again from the memories.",
    )
    _add_common_options(p_repair, suppress_defaults=True)
    p_repair.add_argument(
        "--dry-run",
        action="store_true",
        help="Say what is wrong and try the repair on a copy in memory only.",
    )
    p_repair.add_argument(
        "--keep-copy",
        action="store_true",
        help="Leave the copy of the database that is made before the repair.",
    )

    p_manifest = subparsers.add_parser(
        "manifest", help="Emit the content-free self-hashing store manifest."
    )
    _add_common_options(p_manifest, suppress_defaults=True)

    p_dream = subparsers.add_parser(
        "dream",
        help="Plan a bounded, offline memory-dreaming pass (no model calls).",
    )
    _add_common_options(p_dream, suppress_defaults=True)
    p_dream.add_argument(
        "--similarity",
        type=float,
        default=None,
        help=(
            "Clustering threshold in (0, 1]: both BinaryHDV similarity and "
            "content-token Jaccard must reach it (default: 0.70 or MNEMOCORE_DREAM_SIMILARITY)."
        ),
    )
    p_dream.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Clusters per dream batch, recorded in the plan (default: 16 or MNEMOCORE_DREAM_BATCH_SIZE).",
    )
    p_dream.add_argument(
        "--max-clusters",
        type=int,
        default=None,
        help="Maximum consolidated clusters per plan (default: 200 or MNEMOCORE_DREAM_MAX_CLUSTERS).",
    )
    p_dream.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="Budget ceiling for one dream run in USD (default: 0.05 or MNEMOCORE_DREAM_MAX_USD).",
    )
    p_dream.add_argument(
        "--model",
        default=None,
        help="Model profile used for cost estimation (default: gpt-4.1-nano or MNEMOCORE_DREAM_MODEL).",
    )
    p_dream.add_argument(
        "--include-superseded",
        action="store_true",
        default=None,
        help="Include SUPERSEDED records as consolidation candidates.",
    )

    p_onboard = subparsers.add_parser(
        "onboard",
        help="Plan or apply guided scope onboarding (dry-run by default).",
    )
    _add_common_options(p_onboard, suppress_defaults=True)
    p_onboard.add_argument(
        "--answers",
        required=True,
        help="Path to a JSON answers document, or '-' to read it from stdin.",
    )
    p_onboard.add_argument(
        "--apply",
        action="store_true",
        help="Write the planned pinned blocks and seed facts (default: plan only).",
    )

    p_export = subparsers.add_parser(
        "export",
        help="Export a portable hash-verified memory bundle or JSONL memory records.",
    )
    _add_common_options(p_export, suppress_defaults=True)
    p_export.add_argument(
        "--format",
        default="json",
        choices=("json", "jsonl"),
        help=(
            "Export format: 'json' portable bundle (default) or "
            "'jsonl' newline-delimited memory records."
        ),
    )
    p_export.add_argument(
        "--output",
        default=None,
        help="Optional output file path (prints to stdout when omitted).",
    )
    p_export.add_argument(
        "--no-blocks",
        action="store_true",
        help="Exclude pinned memory blocks from the exported JSON bundle.",
    )
    p_export.add_argument(
        "--no-utility",
        action="store_true",
        help="Exclude utility ledger statistics from the exported JSON bundle.",
    )
    p_export.add_argument(
        "--allow-secrets",
        action="store_true",
        help="Allow exporting memories flagged by secret detection (disabled by default).",
    )
    p_export.add_argument(
        "--signing-key-env",
        default=None,
        help=(
            "Environment variable name containing the HMAC-SHA256 bundle signing key "
            "(--format json only)."
        ),
    )

    p_import = subparsers.add_parser(
        "import", help="Verify and import a portable memory bundle into the scope."
    )
    _add_common_options(p_import, suppress_defaults=True)
    p_import.add_argument("bundle_path", help="Path to portable bundle JSON file.")
    p_import.add_argument(
        "--trust-ledger",
        action="store_true",
        help="Import utility ledger statistics from the bundle (disabled by default).",
    )
    p_import.add_argument(
        "--allow-secrets",
        action="store_true",
        help="Import text that looks like a secret (pair of export --allow-secrets).",
    )
    p_import.add_argument(
        "--allow-rescope",
        action="store_true",
        help="Allow importing a bundle whose recorded scope differs from target scope.",
    )
    p_import.add_argument(
        "--signing-key-env",
        default=None,
        help="Environment variable name containing the HMAC-SHA256 bundle verification key.",
    )

    p_adopt = subparsers.add_parser(
        "adopt",
        help="Copy an older database file into the one in use; the old file stays.",
    )
    _add_common_options(p_adopt, suppress_defaults=True)
    p_adopt.add_argument("old_db", metavar="OLD.db", help="Database file to copy.")
    p_adopt.add_argument(
        "--merge",
        action="store_true",
        help=(
            "When the database in use already has memories, import the active "
            "memories of this scope (without their earlier values)."
        ),
    )
    p_adopt.add_argument(
        "--allow-secrets",
        action="store_true",
        help="With --merge, also import text that looks like a secret.",
    )

    p_blocks = subparsers.add_parser(
        "blocks", help="Manage pinned core memory blocks in the bound scope."
    )
    _add_common_options(p_blocks, suppress_defaults=True)
    blocks_sub = p_blocks.add_subparsers(dest="blocks_command", required=True)

    p_blocks_list = blocks_sub.add_parser("list", help="List pinned memory blocks.")
    _add_common_options(p_blocks_list, suppress_defaults=True)

    p_blocks_set = blocks_sub.add_parser(
        "set", help="Create or replace a pinned block."
    )
    _add_common_options(p_blocks_set, suppress_defaults=True)
    p_blocks_set.add_argument("label", help="Block label.")
    p_blocks_set.add_argument("value", help="Block text value.")
    p_blocks_set.add_argument("--description", default="", help="Optional description.")
    p_blocks_set.add_argument(
        "--char-limit",
        type=int,
        default=4000,
        help="Maximum block characters (default: 4000).",
    )
    p_blocks_set.add_argument(
        "--read-only",
        action="store_true",
        help="Mark block read-only (immutable directive).",
    )

    p_blocks_append = blocks_sub.add_parser(
        "append", help="Append text to an existing mutable pinned block."
    )
    _add_common_options(p_blocks_append, suppress_defaults=True)
    p_blocks_append.add_argument("label", help="Block label.")
    p_blocks_append.add_argument("text", help="Text to append.")
    p_blocks_append.add_argument(
        "--expected-version",
        type=int,
        default=None,
        help="Optional CAS expected version.",
    )

    p_compile = subparsers.add_parser(
        "compile-context",
        help="Compile a prompt-cache-stable context from blocks, active records, and optional query.",
    )
    _add_common_options(p_compile, suppress_defaults=True)
    _add_language_option(p_compile)
    add_timezone_option(p_compile)
    p_compile.add_argument(
        "--query",
        default=None,
        help="Optional query for dynamic tail recall.",
    )
    p_compile.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum dynamic tail hits when --query is set (default: 10).",
    )
    p_compile.add_argument(
        "--model",
        default=None,
        help="Optional caller model ID; records hidden for it are excluded.",
    )
    p_compile.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MAX_LINEAGE_DEPTH,
        help=(
            f"Maximum derivation lineage depth for revision verdicts "
            f"(1..{MAX_LINEAGE_DEPTH}, default: {DEFAULT_MAX_LINEAGE_DEPTH})."
        ),
    )
    for _flag, _label in (
        ("max-pinned-bytes", "UTF-8 bytes for pinned core blocks"),
        ("max-pinned-lines", "lines for pinned core blocks"),
        ("observation-token-budget", "token budget for the observation prefix"),
        ("tail-token-budget", "token budget for the dynamic tail"),
    ):
        p_compile.add_argument(
            f"--{_flag}",
            type=int,
            default=None,
            help=f"Maximum {_label} (default: library default).",
        )

    p_quarantine = subparsers.add_parser(
        "quarantine",
        help="Quarantine an active memory record from default recall, export, and review.",
    )
    _add_common_options(p_quarantine, suppress_defaults=True)
    p_quarantine.add_argument("memory_id", help="Memory record ID to quarantine.")
    p_quarantine.add_argument(
        "--reason", required=True, help="Required quarantine reason."
    )

    p_restore = subparsers.add_parser(
        "restore", help="Restore a quarantined memory record back to active status."
    )
    _add_common_options(p_restore, suppress_defaults=True)
    p_restore.add_argument("memory_id", help="Memory record ID to restore.")
    p_restore.add_argument(
        "--reason", default=None, help="Optional restoration reason."
    )

    p_revalidate = subparsers.add_parser(
        "revalidate",
        help="Re-affirm a derived memory against the current revisions of its sources.",
    )
    _add_common_options(p_revalidate, suppress_defaults=True)
    p_revalidate.add_argument("memory_id", help="Derived memory record ID.")
    p_revalidate.add_argument(
        "--reason", default=None, help="Optional revalidation reason."
    )
    p_revalidate.add_argument(
        "--actor", default=None, help="Optional identifier of who revalidated."
    )
    p_revalidate.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MAX_LINEAGE_DEPTH,
        help=(
            f"Maximum derivation lineage depth (1..{MAX_LINEAGE_DEPTH}, "
            f"default: {DEFAULT_MAX_LINEAGE_DEPTH})."
        ),
    )

    p_trace = subparsers.add_parser(
        "trace-downstream",
        help="Trace all memories transitively derived from a root memory ID.",
    )
    _add_common_options(p_trace, suppress_defaults=True)
    p_trace.add_argument("memory_id", help="Root memory record ID.")

    p_observe = subparsers.add_parser(
        "observe-inputs",
        help="Read-only observation of derived-memory inputs and lineage coverage.",
    )
    _add_common_options(p_observe, suppress_defaults=True)
    p_observe.add_argument(
        "memory_ids",
        nargs="+",
        metavar="MEMORY_ID",
        help=f"One or more memory record IDs (at most {MAX_OBSERVATION_IDS} distinct).",
    )
    p_observe.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MAX_LINEAGE_DEPTH,
        help=(
            f"Maximum derivation lineage depth (1..{MAX_LINEAGE_DEPTH}, "
            f"default: {DEFAULT_MAX_LINEAGE_DEPTH})."
        ),
    )

    p_relation = subparsers.add_parser(
        "relation",
        help="Manage bitemporal relations between memories in the bound scope.",
    )
    _add_common_options(p_relation, suppress_defaults=True)
    rel_sub = p_relation.add_subparsers(dest="relation_command", required=True)

    p_rel_add = rel_sub.add_parser(
        "add", help="Idempotently add a bitemporal relation."
    )
    _add_common_options(p_rel_add, suppress_defaults=True)
    p_rel_add.add_argument("source_id", help="Source memory record ID.")
    p_rel_add.add_argument("target_id", help="Target memory record ID.")
    p_rel_add.add_argument("relation_type", help="Relation type label.")
    p_rel_add.add_argument("--valid-from", default=None, help="ISO-8601 valid_from.")
    p_rel_add.add_argument("--valid-to", default=None, help="ISO-8601 valid_to.")
    p_rel_add.add_argument(
        "--confidence", type=float, default=1.0, help="Confidence in [0, 1]."
    )

    p_rel_inv = rel_sub.add_parser(
        "invalidate", help="Close an active relation at effective_at."
    )
    _add_common_options(p_rel_inv, suppress_defaults=True)
    p_rel_inv.add_argument("relation_id", help="Relation ID to invalidate.")
    p_rel_inv.add_argument(
        "--effective-at", required=True, help="ISO-8601 invalidation timestamp."
    )
    p_rel_inv.add_argument(
        "--reason", default=None, help="Optional invalidation reason."
    )

    p_rel_sup = rel_sub.add_parser(
        "supersede", help="Atomically supersede a relation at effective_at."
    )
    _add_common_options(p_rel_sup, suppress_defaults=True)
    p_rel_sup.add_argument("relation_id", help="Relation ID to supersede.")
    p_rel_sup.add_argument(
        "--new-target", required=True, help="Replacement target memory ID."
    )
    p_rel_sup.add_argument(
        "--effective-at", required=True, help="ISO-8601 boundary timestamp."
    )
    p_rel_sup.add_argument(
        "--relation-type", default=None, help="Optional replacement relation type."
    )
    p_rel_sup.add_argument(
        "--confidence", type=float, default=1.0, help="Confidence in [0, 1]."
    )

    p_rel_tl = rel_sub.add_parser(
        "timeline", help="Query paginated bitemporal relation timeline."
    )
    _add_common_options(p_rel_tl, suppress_defaults=True)
    p_rel_tl.add_argument(
        "--memory-id", default=None, help="Optional memory ID filter."
    )
    p_rel_tl.add_argument(
        "--relation-type", default=None, help="Optional relation type filter."
    )
    p_rel_tl.add_argument(
        "--valid-at", default=None, help="Optional ISO-8601 point-in-time filter."
    )
    p_rel_tl.add_argument(
        "--limit", type=int, default=50, help="Maximum relations to return."
    )
    p_rel_tl.add_argument("--offset", type=int, default=0, help="Pagination offset.")

    return root


# Integrity commands must never create a database: on a mistyped or moved path
# they would otherwise report a freshly created empty file as a valid chain
# ("Chain valid=True entries=0") and exit 0.
# These never create a database: on a mistyped path the answer would be an empty
# bundle or "not found", which looks like a result.
_EXISTING_DB_REQUIRED_COMMANDS = frozenset(
    {
        "erase",
        "export",
        "forget",
        "get",
        "history",
        "list",
        "manifest",
        "observe-inputs",
        "quarantine",
        "relation",
        "repair",
        "restore",
        "revalidate",
        "suggest-update",
        "supersede",
        "trace-downstream",
        "verify",
    }
)
_HOOK_COMMAND = hook_entry.RECALL_HOOK
_BRIEF_COMMAND = hook_entry.SESSION_BRIEF
# These say nothing of an old database: a hook has nobody to tell, and the others
# are about it.
_NO_OLD_DB_NOTE_COMMANDS = frozenset({_HOOK_COMMAND, _BRIEF_COMMAND, "adopt", "doctor"})
# These answer as from an empty store on first use, say so on stderr, and create
# nothing. "list" does so only at the default place: see _resolve_common.
_EMPTY_DB_NOTICE_COMMANDS = frozenset(
    {"compile-context", "dream", "list", "recall", "stats"}
)


_SAVE_FIRST = "Save a first memory with 'mnemocore remember \"TEXT\"'."


def _names_the_hook(words: Sequence[str]) -> bool:
    """Whether *words* were meant to run a hook command, misspelled or in one piece."""
    tokens = {token.lower() for word in words for token in word.split()}
    return (
        any("hook" in token or "brief" in token for token in tokens)
        or bool(difflib.get_close_matches(_HOOK_COMMAND, tokens, cutoff=0.8))
        or bool(difflib.get_close_matches(_BRIEF_COMMAND, tokens, cutoff=0.8))
    )


def _use_client_utf8(stream: Any) -> None:
    """Write what a hook's client reads: UTF-8, and one character for a line break."""
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace", newline="\n")


def _use_utf8(stream: Any) -> None:
    """Write UTF-8 to pipes and files, as documented.

    Windows picks the ANSI code page for a redirected stream, which cannot encode
    an emoji or an arrow. A user's own PYTHONIOENCODING is respected.
    """
    if os.environ.get("PYTHONIOENCODING"):
        return
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors=stream.errors)


def _parse_metadata_option(raw: str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"--metadata is not valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError("--metadata must be a JSON object")
    return parsed


def _resolve_common(
    args: argparse.Namespace, err: TextIO
) -> tuple[str, MemoryScope, bool]:
    db_path, note = resolve_db_path(args.db)
    if note and args.command not in _NO_OLD_DB_NOTE_COMMANDS:
        err.write(note + "\n")
    if db_path == ":memory:":
        raise ValueError(
            "--db ':memory:' is not supported; provide a persistent SQLite file path"
        )
    if Path(db_path).is_dir():
        raise ValueError(
            f"--db path points to a directory, expected a SQLite database file: {db_path}"
        )
    needs_database = args.command in _EXISTING_DB_REQUIRED_COMMANDS or (
        args.command == "blocks" and args.blocks_command != "set"
    )
    if needs_database and not Path(db_path).exists():
        source = db_path_source(args.db)
        if source != "default":
            raise ValueError(
                f"the database file that {source} names does not exist: {db_path} "
                f"('{args.command}' never creates one; check the path)"
            )
        if args.command != "list":
            raise ValueError(f"there is no database at {db_path} yet. {_SAVE_FIRST}")
    tenant = args.tenant if args.tenant is not None else "local"
    user = args.user if args.user is not None else "default"
    agent = args.agent if args.agent is not None else "default"
    workspace = args.workspace
    if workspace == "auto":
        workspace = doctor.resolve_auto_workspace()
    as_json = bool(args.json) if args.json is not None else False
    scope = MemoryScope(
        tenant_id=tenant,
        user_id=user,
        agent_id=agent,
        project_id=workspace,
    )
    return db_path, scope, as_json


def _read_signing_key_from_env(env_var: str | None) -> str | None:
    if env_var is None:
        return None
    val = os.environ.get(env_var)
    if not val:
        raise ValueError(
            f"Signing key environment variable {env_var!r} is unset or empty"
        )
    return val


def _open_to_save(db_path: str, scope: MemoryScope, err: TextIO) -> SyncAgentMemory:
    """Open the database for a command that creates it when it is missing."""
    missing = not Path(db_path).exists()
    prepare_default_folder(db_path)
    memory = SyncAgentMemory.open(db_path, scope=scope)
    if missing:
        err.write(f"Note: created the database {db_path}.\n")
    return memory


def _write_restricted_text(path: Path, content: str) -> None:
    """Atomically write *content* as UTF-8, restricted to the current user.

    Uses ``0600`` on POSIX and a current-user-only ACL on Windows (fails closed
    with :class:`BundleError` if the ACL cannot be applied).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    encoded = content.encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        # Create the file empty and restrict it before any content is written,
        # so bundle bytes never sit under inherited (broader) Windows ACEs.
        os.close(os.open(tmp_path, flags, 0o600))
        restrict_bundle_file_permissions(tmp_path)
        fd = os.open(tmp_path, os.O_WRONLY | getattr(os, "O_BINARY", 0))
        try:
            view = memoryview(encoded)
            written = 0
            while written < len(encoded):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        # The ACL / mode travels with the file on rename within a directory.
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _terminal_safe(line: str) -> str:
    """Strip invisible/control characters before writing a line to a terminal.

    Stored content and pinned block values are untrusted by contract
    (``agent_memory.untrusted``); without this guard a hostile write can plant
    ANSI/OSC escape sequences (screen clearing, window-title spoofing, OSC 52
    clipboard writes) that would execute in the operator's terminal on the next
    ``recall``/``remember``/``blocks list``. Unicode ``Zl``/``Zp`` line and
    paragraph separators (``U+2028``, ``U+2029``) are normalized to ``\\n``.
    ``--json`` output is unaffected because ``json.dumps`` already escapes
    control characters.
    """
    # Without the NFKC step of strip_invisible, which would show another file name.
    cleaned = "".join(
        character
        for character in line
        if not _is_invisible_or_control(character, preserve_newlines=True)
    )
    return cleaned.replace("\u2028", "\n").replace("\u2029", "\n")


def _marked_content(content: str, revision: SourceRevision | None = None) -> str:
    """Render stored *content* for the terminal, marked when its sources moved on.

    Marker-like stored text is neutralized first, so only the prefix added
    here for a revised or review-stale *revision* can ever read as a marker.
    """
    safe = neutralize_source_revised_marker(content)
    if revision is not None:
        marker = source_revision_marker(
            revision.unavailable_source_ids,
            source_revised=revision.source_revised_since_derivation,
            eligibility_changed_since_review=revision.eligibility_changed_since_review,
        )
        if marker:
            return f"{marker} {safe}"
    return safe


def _possible_earlier(
    memory: SyncAgentMemory, record: MemoryRecord, args: argparse.Namespace
) -> dict[str, Any] | None:
    """Name the older value that *record*, just saved, may replace."""
    try:
        earlier = run_sync(memory, lambda client: find_possible_earlier(client, record))
        if earlier is None:
            return None
        short = memory.unique_short_ids([earlier.id, record.id])
    except Exception:
        # The memory is stored. A failed lookup only means that there is no hint.
        return None
    command = (
        f"supersede {short[earlier.id]} --replacement-id {short[record.id]}"
        if earlier.kind is record.kind
        else f"forget {short[earlier.id]}"
    )
    return {
        "possible_earlier": v3_stdio.describe_earlier(earlier, earlier.id),
        "next": (
            f"If the new memory replaces it, run 'mnemocore {command}'"
            f"{plain_errors.same_options(args)}. If both hold, do nothing."
        ),
    }


def _format_jsonl_records(records: Sequence[Mapping[str, Any]]) -> str:
    """Serialize exported memory records as deterministic UTF-8 JSONL."""
    return "".join(
        json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        .replace("\u0085", "\\u0085")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
        + "\n"
        for record in records
    )


def _emit(
    out: TextIO, payload: Any, *, as_json: bool, text_lines: Sequence[str]
) -> None:
    if as_json:
        out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    else:
        for line in text_lines:
            out.write(_terminal_safe(line) + "\n")
    out.flush()


def _no_database_note(db_path: str, source: str) -> str:
    if source == "default":
        return (
            f"Note: no database at {db_path} yet, so there are no memories. "
            f"{_SAVE_FIRST}\n"
        )
    return (
        f"Note: no database at {db_path}, which {source} names, so there are no "
        "memories. Check the path.\n"
    )


def _first_screen() -> str:
    """Return what ``mnemocore`` alone prints."""
    db_path, note = resolve_db_path(None)
    there = "" if Path(db_path).exists() else " (made when the first memory is saved)"
    return f"""\
MnemoCore {__version__}: long-term memory for AI agents in one local file.
Database: {db_path}{there}

  mnemocore remember "The API listens on port 8100."   save a memory
  mnemocore recall "which port does the API use?"      find it again
  mnemocore setup                                      connect Claude Code, Codex, Cursor or Gemini CLI
  mnemocore doctor                                     check that everything works
  mnemocore --help                                     all commands
{note + chr(10) if note else ""}"""


def _parse_arguments(
    parser: argparse.ArgumentParser, words: list[str]
) -> tuple[argparse.Namespace, list[str]]:
    try:
        args, forwarded = parser.parse_known_args(words)
        if forwarded and args.command != "mcp":
            parser.error(f"unrecognized arguments: {' '.join(forwarded)}")
    except SystemExit as stop:
        # A client takes 2 from a hook as "reject what the user wrote".
        if stop.code == 2 and _names_the_hook(words):
            raise SystemExit(1) from None
        raise
    return args, forwarded


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    mcp_stdin: BinaryIO | None = None,
    mcp_stdout: BinaryIO | None = None,
    stdin: BinaryIO | None = None,
) -> int:
    if stdout is None:
        _use_utf8(sys.stdout)
    if stderr is None:
        _use_utf8(sys.stderr)
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr

    empty: tempfile.TemporaryDirectory[str] | None = None
    parser = build_parser()
    words = list(argv) if argv is not None else sys.argv[1:]
    if not words:
        try:
            out.write(_first_screen())
        except ValueError as exc:  # There is no home folder for the default.
            err.write(f"Error: {exc}\n")
            return 1
        return 0
    args, forwarded_args = _parse_arguments(parser, words)

    db_path = ""
    try:
        db_path, scope, as_json = _resolve_common(args, err)
        if args.command in _EMPTY_DB_NOTICE_COMMANDS and not Path(db_path).exists():
            err.write(_no_database_note(db_path, db_path_source(args.db)))
            err.flush()
            empty = tempfile.TemporaryDirectory(
                prefix="mnemocore-", ignore_cleanup_errors=True
            )
            db_path = os.path.join(empty.name, "memory.db")
        else:
            resolve_ids(args, db_path, scope)

        if args.command == "mcp":
            mcp_argv = [
                f"--db={db_path}",
                f"--tenant={scope.tenant_id}",
                f"--user={scope.user_id}",
                f"--agent={scope.agent_id}",
            ]
            if scope.project_id is not None:
                mcp_argv.append(f"--workspace={scope.project_id}")
            mcp_argv.extend(forwarded_args)
            if mcp_stdin is None and sys.stdin and sys.stdin.isatty():
                err.write(
                    "The MCP server waits for a client on stdin; Ctrl+C stops it. "
                    "'mnemocore setup' shows how to connect a client.\n"
                )
                err.flush()
            return int(v3_stdio.main(mcp_argv, stdin=mcp_stdin, stdout=mcp_stdout))

        if args.command == "remember":
            metadata = _parse_metadata_option(args.metadata)
            if args.keywords:
                normalized_kw = list(normalize_recall_keywords(args.keywords))
                if normalized_kw:
                    metadata = dict(metadata) if metadata is not None else {}
                    if RECALL_KEYWORDS_KEY in metadata:
                        raise ValueError(
                            f"pass either --keyword or metadata[{RECALL_KEYWORDS_KEY!r}], not both"
                        )
                    metadata[RECALL_KEYWORDS_KEY] = normalized_kw
            source_ids: list[str] | None = None
            if args.sources:
                source_ids = validate_observation_ids(args.sources, "--source")
                if not source_ids:
                    raise ValueError("--source must name at least one memory ID")
                if args.valid_from is not None or args.valid_to is not None:
                    raise ValueError(
                        "--valid-from and --valid-to cannot be combined with --source"
                    )
            with _open_to_save(db_path, scope, err) as memory:
                if source_ids is not None:
                    record = memory.remember_derived(
                        args.content,
                        source_memory_ids=source_ids,
                        kind=MemoryKind(args.kind),
                        requested_trust=SourceTrust.EXTERNAL_UNTRUSTED,
                        metadata=metadata,
                        confidence=args.confidence,
                        idempotency_key=args.idempotency_key,
                    )
                else:
                    record = memory.remember(
                        args.content,
                        kind=MemoryKind(args.kind),
                        metadata=metadata,
                        confidence=args.confidence,
                        idempotency_key=args.idempotency_key,
                        valid_from=args.valid_from,
                        valid_to=args.valid_to,
                    )
                earlier = _possible_earlier(memory, record, args)
            payload = serialize_record(record)
            lines = [
                f"Remembered {record.id} [{record.kind.value}] (status={record.status.value}): "
                + _marked_content(record.content)
            ]
            if earlier is not None:
                payload.update(earlier)
                older = earlier["possible_earlier"]
                lines += [
                    f"Possible earlier value {older['id']} ({older['date']}): "
                    + _marked_content(older["content"]),
                    earlier["next"],
                ]
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "suggest-update":
            proposal = suggest_update.preview(
                db_path, scope, args.content, previous_id=args.previous_id
            )
            _emit(
                out,
                proposal,
                as_json=as_json,
                text_lines=suggest_update.format_preview(proposal),
            )
            return 0

        if args.command == "supersede":
            metadata = _parse_metadata_option(args.metadata)
            if args.replacement_id is not None and (
                args.content is not None
                or metadata is not None
                or args.confidence != 1.0
            ):
                raise ValueError(
                    "--replacement-id cannot be combined with a content, "
                    "--metadata or --confidence"
                )
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                record = run_sync(
                    memory,
                    lambda client: (
                        supersede_memory(
                            client,
                            args.memory_id,
                            args.content,
                            effective_at=args.effective_at,
                            reason=args.reason,
                            metadata=metadata,
                            confidence=args.confidence,
                            idempotency_key=args.idempotency_key,
                        )
                        if args.replacement_id is None
                        else replace_with_stored(
                            client,
                            args.memory_id,
                            args.replacement_id,
                            effective_at=args.effective_at,
                            reason=args.reason,
                            idempotency_key=args.idempotency_key,
                        )
                    ),
                )
                downstream = collect_active_downstream_sync(
                    memory,
                    args.memory_id,
                    replaced_by=record.id,
                    merged_id=args.replacement_id,
                )
            notice = downstream_notice_fields(downstream)
            lines = [
                f"Superseded {args.memory_id} -> {record.id}: "
                + _marked_content(record.content)
            ]
            if notice:
                lines.append(
                    f"Warning: {notice['affected_downstream_total']} active derived "
                    f"memory record(s) depend on {args.memory_id} or an earlier value: "
                    + ", ".join(notice["affected_downstream_ids"])
                    + " (inspect or run 'mnemocore revalidate <id>')."
                )
            _emit(
                out,
                {**serialize_record(record), "superseded_id": args.memory_id, **notice},
                as_json=as_json,
                text_lines=lines,
            )
            return 0

        if args.command == "get":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                record = memory.get(args.memory_id)
                revision = fetch_source_revisions_sync(memory, [record.id]).get(
                    record.id
                )
            _emit(
                out,
                serialize_record(record, source_revision=revision),
                as_json=as_json,
                text_lines=[
                    f"{record.id} [{record.kind.value}] (status={record.status.value}): "
                    + _marked_content(record.content, revision)
                ],
            )
            return 0

        if args.command == "forget":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                record = memory.forget(args.memory_id, reason=args.reason)
                downstream = collect_active_downstream_sync(memory, args.memory_id)
            notice = downstream_notice_fields(downstream)
            lines = [
                f"Forgot {record.id} (status={record.status.value}): hidden from recall; "
                f"text remains in SQLite. Run 'mnemocore erase {record.id}' to physically erase it."
            ]
            if notice:
                lines.append(
                    f"Warning: {notice['affected_downstream_total']} active derived "
                    f"memory record(s) depend on {args.memory_id} or an earlier value: "
                    + ", ".join(notice["affected_downstream_ids"])
                    + " (inspect or run 'mnemocore revalidate <id>')."
                )
            _emit(
                out,
                {**serialize_record(record), **notice},
                as_json=as_json,
                text_lines=lines,
            )
            return 0

        if args.command == "erase":
            if args.dry_run and args.yes:
                raise ValueError("pass either --dry-run or --yes, not both")
            requested_ids = tuple(dict.fromkeys(mid.strip() for mid in args.memory_ids))
            if not requested_ids or any(not mid for mid in requested_ids):
                raise ValueError("MEMORY_ID values must be non-empty strings")
            if not args.yes:
                uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
                with closing(sqlite3.connect(uri, uri=True, timeout=10)) as conn:
                    placeholders = ",".join("?" for _ in requested_ids)
                    owned = {
                        str(row[0])
                        for row in conn.execute(
                            f"SELECT id FROM memories WHERE scope_key = ? AND id IN ({placeholders})",
                            (scope.scope_key, *requested_ids),
                        ).fetchall()
                    }
                    if owned != set(requested_ids):
                        raise MemoryNotFoundError(
                            "One or more memories were not found in this scope"
                        )
                    connected = _erasure_component(conn, scope.scope_key, owned)
                    if connected != owned and not args.cascade:
                        raise MemoryConflictError(
                            "Erasure would leave dependent memories "
                            "(supersession or derived); pass --cascade"
                        )
                    targets = tuple(sorted(connected if args.cascade else owned))
                    blocks_count = 0
                    if args.erase_blocks:
                        has_blocks = conn.execute(
                            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memory_blocks'"
                        ).fetchone()
                        if has_blocks is not None:
                            row = conn.execute(
                                "SELECT COUNT(*) FROM memory_blocks WHERE scope_key = ?",
                                (scope.scope_key,),
                            ).fetchone()
                            blocks_count = int(row[0]) if row is not None else 0
                payload = {
                    "dry_run": True,
                    "scope_key": scope.scope_key,
                    "requested_ids": list(requested_ids),
                    "memory_ids": list(targets),
                    "would_erase_count": len(targets),
                    "erased_count": 0,
                    "cascade": bool(args.cascade),
                    "erase_blocks": bool(args.erase_blocks),
                    "blocks_count": blocks_count,
                }
                lines = [
                    f"Dry-run: would physically erase {len(targets)} memory record(s): "
                    + ", ".join(targets),
                ]
                if args.erase_blocks:
                    lines.append(f"Would also erase {blocks_count} pinned block(s).")
                lines.append(
                    "Nothing was erased. Re-run with --yes to physically erase."
                )
                _emit(out, payload, as_json=as_json, text_lines=lines)
                return 0
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                erasure_receipt = memory.erase(
                    requested_ids,
                    cascade=bool(args.cascade),
                    erase_blocks=bool(args.erase_blocks),
                )
            payload = {
                **asdict(erasure_receipt),
                "erased_at": (
                    erasure_receipt.erased_at.isoformat()
                    if erasure_receipt.erased_at is not None
                    else None
                ),
                "dry_run": False,
            }
            lines = [
                f"Erased {erasure_receipt.erased_count} memory record(s) (retained={erasure_receipt.retained_count}): "
                + ", ".join(erasure_receipt.memory_ids)
            ]
            copies = repair.copies_left(Path(db_path))
            if copies:
                payload["copies_left"] = copies
                lines.append(
                    "Copies from an earlier repair still hold all text, so delete "
                    "them too: " + ", ".join(copies)
                )
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "recall":
            if not 1 <= args.limit <= _MAX_LIMIT:
                raise ValueError(f"--limit must be between 1 and {_MAX_LIMIT}")
            max_depth = validate_max_lineage_depth(args.max_depth, "--max-depth")
            embedder, weight = local_search_options(args)
            with (
                SyncAgentMemory.open(db_path, scope=scope) as memory,
                SyncHybridMemoryRuntime(
                    memory,
                    scope=scope,
                    decay=DecayConfig.kind_aware(),
                    language=args.language,
                    time_zone=resolve_timezone(args.timezone),
                    embedder=embedder,
                    semantic_weight=weight,
                ) as runtime,
            ):
                kind_filter = MemoryKind(args.kind) if args.kind is not None else None
                response = runtime.recall_with_plan(
                    scope,
                    args.query,
                    limit=args.limit,
                    kind=kind_filter,
                    drop_empty_time_window=True,
                )
                hits = response.results
                revisions = fetch_source_revisions_sync(
                    memory,
                    [hit.memory.id for hit in hits],
                    max_depth=max_depth,
                )
            payload = {
                "scope": serialize_scope(scope),
                "count": len(hits),
                **({"weak_match": True} if response.weak_match else {}),
                **(
                    {"time_window_dropped": True}
                    if response.time_window_dropped
                    else {}
                ),
                "results": [
                    serialize_recall_hit(
                        hit, source_revision=revisions.get(hit.memory.id)
                    )
                    for hit in hits
                ],
            }
            lines = (
                [
                    f"{hit.memory.id} [{hit.memory.kind.value}] score={hit.score:.3f}: "
                    + _marked_content(hit.memory.content, revisions.get(hit.memory.id))
                    for hit in hits
                ]
                if hits
                else ["No matching memories found."]
            )
            if response.weak_match and not as_json:
                err.write(
                    "Note: weak match. Check the source or try different wording.\n"
                )
            if response.time_window_dropped and not as_json:
                err.write(f"Note: {TIME_WINDOW_DROPPED}.\n")
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == _HOOK_COMMAND:
            if not 1 <= args.limit <= _MAX_HOOK_LIMIT:
                raise ValueError(f"--limit must be between 1 and {_MAX_HOOK_LIMIT}")
            low, high = recall_hook.MIN_OUTPUT_CHARS, recall_hook.MAX_OUTPUT_CHARS
            if not low <= args.max_chars <= high:
                raise ValueError(f"--max-chars must be between {low} and {high}")
            source = stdin if stdin is not None else sys.stdin.buffer
            event, prompt, transcript = hook_entry.read_event(
                source.read(hook_entry._MAX_EVENT_BYTES + 1)
            )
            if not Path(db_path).is_file():
                err.write(hook_entry.missing_note(db_path, "recall"))
                out.write(hook_entry.as_reply(event, ""))
                return 0
            try:
                ready = recall_hook.is_ready(db_path)
            except sqlite3.OperationalError as exc:
                err.write(f"Error: cannot read {db_path} read-only: {exc}\n")
                err.flush()
                return 1
            if not ready:
                raise ValueError(
                    f"{db_path} is not a current MnemoCore database, and a hook leaves "
                    "it as it is. `mnemocore stats` upgrades one of an older version."
                )
            if stdout is None:
                _use_client_utf8(out)
            found = asyncio.run(
                recall_hook.recall_for_prompt(
                    db_path,
                    scope,
                    prompt,
                    limit=args.limit,
                    max_chars=args.max_chars,
                    language=args.language,
                    model_id=args.model,
                    time_zone=resolve_timezone(args.timezone),
                    already_shown=(
                        ()
                        if args.no_session_filter
                        else hook_transcript.printed_earlier(transcript)
                    ),
                )
            )
            out.write(hook_entry.as_reply(event, found))
            out.flush()
            return 0

        if args.command == "history":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                entries = memory.history(args.memory_id)
                chain = (
                    []
                    if args.no_chain
                    else collect_revision_chain_sync(memory, args.memory_id)
                )
            history_payload: dict[str, Any] = {
                "memory_id": args.memory_id,
                "count": len(entries),
                "history": [serialize_history_entry(entry) for entry in entries],
            }
            if not args.no_chain:
                history_payload["revision_chain"] = chain
            lines = [
                f"{entry.created_at.isoformat()} {entry.action.value} -> {entry.status.value} ({entry.id})"
                for entry in entries
            ]
            if chain:
                lines.append("Revision chain (newest first):")
                for node in chain:
                    body = (
                        "[redacted]"
                        if node["redacted"] or node["content"] is None
                        else _marked_content(str(node["content"]))
                    )
                    marker = "*" if node["requested"] else " "
                    lines.append(f"  {marker} {node['id']} [{node['status']}]: {body}")
                    if "older_omitted" in node:
                        lines.append(
                            f"    ... {node['older_omitted']} "
                            f"version{'s' * (node['older_omitted'] > 1)} left out"
                        )
            _emit(out, history_payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "list":
            if not 1 <= args.limit <= _MAX_LIMIT:
                raise ValueError(f"--limit must be between 1 and {_MAX_LIMIT}")
            if args.offset < 0:
                raise ValueError("--offset must be a non-negative integer")
            max_depth = validate_max_lineage_depth(args.max_depth, "--max-depth")
            status_filter = MemoryStatus(args.status)
            kind_filter = MemoryKind(args.kind) if args.kind is not None else None
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                listed_records = memory.list(
                    kind=kind_filter,
                    status=status_filter,
                    limit=args.limit,
                    offset=args.offset,
                )
                revisions = (
                    fetch_source_revisions_sync(
                        memory,
                        [rec.id for rec in listed_records],
                        max_depth=max_depth,
                    )
                    if status_filter is MemoryStatus.ACTIVE and listed_records
                    else {}
                )
            list_payload = {
                "scope": serialize_scope(scope),
                "status": status_filter.value,
                "count": len(listed_records),
                "results": [
                    serialize_record(rec, source_revision=revisions.get(rec.id))
                    for rec in listed_records
                ],
            }
            lines = (
                [
                    f"{rec.id} [{rec.kind.value}] ({rec.status.value} "
                    f"{rec.observed_at.date().isoformat()}): "
                    + _marked_content(rec.content, revisions.get(rec.id))
                    for rec in listed_records
                ]
                if listed_records
                else [f"No {status_filter.value} memories found."]
            )
            _emit(out, list_payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == _BRIEF_COMMAND:
            if (
                not MIN_SESSION_BRIEF_MAX_CHARS
                <= args.max_chars
                <= MAX_SESSION_BRIEF_MAX_CHARS
            ):
                raise ValueError(
                    f"--max-chars must be between {MIN_SESSION_BRIEF_MAX_CHARS} "
                    f"and {MAX_SESSION_BRIEF_MAX_CHARS}"
                )
            max_depth = validate_max_lineage_depth(args.max_depth, "--max-depth")
            if not Path(db_path).is_file():
                if as_json:
                    _emit(
                        out,
                        {
                            "text": "",
                            "mode": "all" if args.include_all else "rules_and_blocks",
                            "complete": False,
                            "blocks_included": 0,
                            "records_included": 0,
                            "chars": 0,
                        },
                        as_json=True,
                        text_lines=[],
                    )
                else:
                    err.write(hook_entry.missing_note(db_path, "brief"))
                    err.flush()
                return 0
            try:
                ready = session_brief.is_ready_readonly(db_path)
            except sqlite3.OperationalError as exc:
                err.write(f"Error: cannot read {db_path} read-only: {exc}\n")
                err.flush()
                return 1
            if not ready:
                raise ValueError(
                    f"{db_path} is not a current MnemoCore database, and session-brief "
                    "leaves it untouched. `mnemocore stats` upgrades an older database."
                )
            brief = session_brief.generate_session_brief_readonly(
                db_path,
                scope,
                max_chars=args.max_chars,
                include_all=bool(args.include_all),
                max_depth=max_depth,
            )
            if as_json:
                _emit(out, brief, as_json=True, text_lines=[])
            else:
                if stdout is None:
                    _use_client_utf8(out)
                if brief["text"]:
                    out.write(brief["text"])
                    out.flush()
                else:
                    err.write(
                        "Note: no pinned blocks or matching memories in this scope.\n"
                    )
                    err.flush()
            return 0

        if args.command == "adopt":
            adopted = adopt.adopt(
                args.old_db,
                db_path,
                scope,
                merge=args.merge,
                allow_secrets=args.allow_secrets,
            )
            _emit(
                out, adopted, as_json=as_json, text_lines=adopt.format_report(adopted)
            )
            return 0

        if args.command == "doctor":
            doctor_report = doctor.run_doctor(
                db_path, scope, deep=args.deep, db_source=db_path_source(args.db)
            )
            lines = [
                f"Healthy: {doctor_report['healthy']}",
                f"Python: {doctor_report['python_version']} (ok={doctor_report['python_ok']}) | "
                f"SQLite: {doctor_report['sqlite_version']} (fts5={doctor_report['fts5_available']})",
                f"Database: {doctor_report['db_path']} (exists={doctor_report['db_exists']}, "
                f"size={doctor_report['db_size_bytes']}B, wal={doctor_report['wal_size_bytes']}B, "
                f"schema={doctor_report['schema_version']}/{doctor_report['expected_schema_version']})",
                *doctor.format_database_choice(doctor_report),
                f"Scope: tenant={scope.tenant_id} user={scope.user_id} "
                f"agent={scope.agent_id} workspace={scope.project_id or '-'}",
                f"Records in scope: {doctor_report['bound_scope_total']} | "
                f"pinned blocks: {doctor_report['blocks_count']} | "
                f"newest observed_at: {doctor_report['newest_observed_at'] or '-'}",
                f"Integrity: chain_valid={doctor_report['chain_valid']} "
                f"(entries={doctor_report['chain_entries']}) | "
                f"commitments_valid={doctor_report['commitments_valid']} "
                f"(checked={doctor_report['commitments_checked']}, "
                f"mismatched={doctor_report['commitments_mismatched']})",
            ]
            if doctor_report["fresh_install"]:
                # There is no database to report on: keep what comes before it.
                lines = [*lines[:2], f"Database: {db_path}"]
                lines += doctor.format_database_choice(doctor_report)
                lines.append(f"{_SAVE_FIRST} 'mnemocore setup' connects a client.")
            if doctor_report["db_error"]:
                lines.append(f"Database error: {doctor_report['db_error']}")
            if doctor_report["index_repairable"]:
                fault = (
                    doctor_report["db_damage"] or "active memories are missing in it"
                )
                lines.append(
                    f"The search index is damaged: {fault}. The "
                    "memories of this scope are intact: 'mnemocore repair'"
                    f"{plain_errors.same_options(args)} builds the index again."
                )
            elif doctor_report["db_damage"]:
                lines.append(
                    f"The database file is damaged: {doctor_report['db_damage']}. "
                    + repair.RESTORE
                )
            elif doctor_report["db_unreadable"]:
                lines.append(
                    "The file is damaged, or it is not a database. " + repair.RESTORE
                )
            if doctor_report["chain_error"]:
                lines.append(f"Chain error: {doctor_report['chain_error']}")
            if "scope_empty_other_scopes_present" in doctor_report["warnings"]:
                lines.append(
                    f"Warning: 0 records in this scope, but {doctor_report['other_scopes_total']} "
                    f"record(s) exist in {doctor_report['other_scopes_count']} other scope(s) in this DB "
                    "(check --tenant/--user/--agent/--workspace)."
                )
            elif doctor_report["warnings"] and (
                args.strict or not doctor_report["fresh_install"]
            ):
                lines.append("Warnings: " + ", ".join(doctor_report["warnings"]))
            if args.deep:
                lines.extend(doctor.format_deep_report(doctor_report))
            _emit(out, doctor_report, as_json=as_json, text_lines=lines)
            ok = bool(doctor_report["healthy"]) and (
                not args.strict or not doctor_report["warnings"]
            )
            return 0 if ok else 1

        if args.command == "setup":
            entry, lines = setup(
                args, db_path, scope, named=db_path_source(args.db) != "default"
            )
            if as_json:
                _emit(out, entry, as_json=True, text_lines=[])
            else:
                # To be pasted, so without the filter for stored text: it drops
                # characters that a path can have, such as half of an emoji.
                out.write("\n".join(lines) + "\n")
            return 0

        if args.command == "stats":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                payload = collect_stats_sync(memory, scope)
            lines = [
                f"Scope: tenant={scope.tenant_id} user={scope.user_id} "
                f"agent={scope.agent_id} workspace={scope.project_id or '-'}",
                f"Total records: {payload['total']}",
                "By status: "
                + ", ".join(f"{k}={v}" for k, v in payload["by_status"].items()),
            ]
            if payload["active_by_kind"]:
                lines.append(
                    "Active by kind: "
                    + ", ".join(
                        f"{k}={v}" for k, v in sorted(payload["active_by_kind"].items())
                    )
                )
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "dream":
            from mnemocore.hybrid.dream import DreamBudget, DreamSettings, plan_dream
            from mnemocore.hybrid.dream_providers import (
                DreamProviderError,
                resolve_model,
            )

            settings = DreamSettings.from_env()
            similarity = (
                args.similarity
                if args.similarity is not None
                else settings.similarity_threshold
            )
            batch_size = (
                args.batch_size if args.batch_size is not None else settings.batch_size
            )
            max_clusters = (
                args.max_clusters
                if args.max_clusters is not None
                else settings.max_clusters
            )
            include_superseded = (
                bool(args.include_superseded)
                if args.include_superseded is not None
                else settings.include_superseded
            )
            model_name = (
                args.model
                if args.model is not None
                else (settings.model or "gpt-4.1-nano")
            )
            max_usd = (
                args.max_usd if args.max_usd is not None else settings.budget.max_usd
            )

            try:
                model_profile = resolve_model(model_name)
            except DreamProviderError as error:
                raise ValueError(str(error)) from error
            # Validates --max-usd while preserving env-configured token/call ceilings.
            budget = DreamBudget(
                max_input_tokens=settings.budget.max_input_tokens,
                max_output_tokens=settings.budget.max_output_tokens,
                max_usd=max_usd,
                max_calls=settings.budget.max_calls,
            )

            candidate_budget = 5_000
            records: list[Any] = []
            statuses = (
                (MemoryStatus.ACTIVE, MemoryStatus.SUPERSEDED)
                if include_superseded
                else (MemoryStatus.ACTIVE,)
            )
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                for status in statuses:
                    if len(records) >= candidate_budget:
                        break
                    records.extend(
                        list_all_sync(
                            memory,
                            status=status,
                            max_records=candidate_budget - len(records),
                            page_size=500,
                        )
                    )

            plan = plan_dream(
                records,
                similarity_threshold=similarity,
                batch_size=batch_size,
                max_clusters=max_clusters,
                include_superseded=include_superseded,
                model=model_profile,
                max_records=candidate_budget,
            )
            payload = plan.as_dict()
            estimated_usd = plan.estimated_usd or 0.0
            # within_budget must reflect every ceiling run_dream enforces, not
            # only USD: the output-token reservation usually binds first.
            limits = {
                "usd": estimated_usd <= budget.max_usd,
                "input_tokens": plan.estimated_input_tokens <= budget.max_input_tokens,
                "output_tokens": plan.estimated_output_tokens
                <= budget.max_output_tokens,
                "calls": len(plan.clusters) <= budget.max_calls,
            }
            payload["budget"] = {
                "max_usd": budget.max_usd,
                "max_input_tokens": budget.max_input_tokens,
                "max_output_tokens": budget.max_output_tokens,
                "max_calls": budget.max_calls,
                "within_limits": limits,
                "within_budget": all(limits.values()),
            }
            payload["dreaming"] = {
                "enabled": settings.enabled,
                "provider": settings.provider,
                "note": (
                    "model-backed dreaming is enabled"
                    if settings.enabled
                    else "disabled; planning is offline and read-only"
                ),
            }
            lines = [
                f"Scope: tenant={scope.tenant_id} user={scope.user_id} "
                f"agent={scope.agent_id} workspace={scope.project_id or '-'}",
                f"Records considered: {plan.considered_records} "
                f"(exact duplicates collapsed: {plan.skipped_exact_duplicates})",
                f"Consolidatable clusters: {len(plan.clusters)} "
                f"| conflicts held back: {len(plan.conflicts)}",
                f"Model: {plan.model_name} | estimated tokens in/out: "
                f"{plan.estimated_input_tokens}/{plan.estimated_output_tokens} "
                f"| estimated cost: ${estimated_usd:.4f} "
                f"(budget ${budget.max_usd:.2f})",
                "Within budget: "
                + (
                    "yes"
                    if all(limits.values())
                    else "no (exceeds: "
                    + ", ".join(name for name, ok in limits.items() if not ok)
                    + ")"
                ),
                "Planning only: no model calls were made and nothing was written.",
                (
                    f"Dreaming: enabled (provider={settings.provider})"
                    if settings.enabled
                    else "Dreaming: disabled (planning is offline and read-only; "
                    "set MNEMOCORE_DREAM=1 to opt in)"
                ),
            ]
            for conflict in plan.conflicts[:5]:
                lines.append(
                    f"  conflict {conflict.cluster_id} ({conflict.kind.value}): "
                    f"{_marked_content(conflict.reason)} across {len(conflict.member_ids)} records"
                )
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "onboard":
            from mnemocore.onboarding import (
                ONBOARDING_SCHEMA_VERSION,
                OnboardingAnswers,
                OnboardingReceipt,
                apply_onboarding,
                plan_onboarding,
            )

            raw_answers = _read_bounded_answers_text(args.answers)
            try:
                parsed_answers = json.loads(raw_answers)
            except (json.JSONDecodeError, RecursionError) as error:
                raise AgentMemoryError(
                    f"--answers is not valid JSON: {error}"
                ) from error
            answers = OnboardingAnswers.from_mapping(parsed_answers)

            receipt: OnboardingReceipt | None = None
            verification: Any = None
            commitments: Any = None
            candidate_budget = 5_000

            if not args.apply:
                existing_blocks, existing_contents, quarantined_contents = (
                    _read_existing_scope_state_readonly(
                        db_path, scope, candidate_budget=candidate_budget
                    )
                )
                onboarding_plan = plan_onboarding(
                    answers,
                    existing_blocks=existing_blocks,
                    existing_contents=existing_contents,
                    quarantined_contents=quarantined_contents,
                    caller_agent_id=scope.agent_id,
                )
            else:
                with _open_to_save(db_path, scope, err) as memory:
                    existing_blocks_live = memory.list_blocks()
                    existing_contents = []
                    quarantined_contents = []
                    for status_filter, bucket in (
                        (MemoryStatus.ACTIVE, existing_contents),
                        (MemoryStatus.QUARANTINED, quarantined_contents),
                    ):
                        bucket.extend(
                            record.content
                            for record in list_all_sync(
                                memory,
                                status=status_filter,
                                max_records=candidate_budget,
                                page_size=500,
                            )
                        )
                    onboarding_plan = plan_onboarding(
                        answers,
                        existing_blocks=existing_blocks_live,
                        existing_contents=existing_contents,
                        quarantined_contents=quarantined_contents,
                        caller_agent_id=scope.agent_id,
                    )
                    if onboarding_plan.steps:

                        def _remember_seed_fact(text: str) -> Any:
                            digest = hashlib.sha256(
                                text.casefold().encode("utf-8")
                            ).hexdigest()[:24]
                            return memory.remember(
                                text,
                                kind=MemoryKind.FACT,
                                metadata={
                                    "source": "onboarding",
                                    "schema_version": ONBOARDING_SCHEMA_VERSION,
                                },
                                idempotency_key=f"onboard:v{ONBOARDING_SCHEMA_VERSION}:{digest}",
                            )

                        receipt = apply_onboarding(
                            onboarding_plan,
                            upsert_block=lambda label, value, **kwargs: (
                                memory.upsert_block(
                                    label,
                                    value,
                                    caller_agent_id=scope.agent_id,
                                    **kwargs,
                                )
                            ),
                            remember=_remember_seed_fact,
                        )
                        verification = memory.verify_chain()
                        commitments = memory.verify_commitments()

            payload = {
                "scope": serialize_scope(scope),
                "answers": answers.to_mapping(),
                "applied": bool(args.apply),
                "plan": onboarding_plan.as_dict(),
                "receipt": None if receipt is None else receipt.as_dict(),
                "verification": (
                    None
                    if verification is None
                    else {
                        "valid": verification.valid,
                        "entry_count": verification.entry_count,
                        "head_hash": verification.head_hash,
                    }
                ),
                "commitments": (None if commitments is None else asdict(commitments)),
            }
            lines = [
                f"Scope: tenant={scope.tenant_id} user={scope.user_id} "
                f"agent={scope.agent_id} workspace={scope.project_id or '-'}",
                f"Planned writes: {onboarding_plan.writes} | "
                f"skipped: {len(onboarding_plan.skipped)}",
            ]
            for step in onboarding_plan.steps:
                lines.append(f"  {step.action} {step.target}: {step.reason}")
            for target, reason in onboarding_plan.skipped:
                lines.append(f"  skip {target}: {reason}")
            for warning in onboarding_plan.warnings:
                lines.append(f"  warning: {warning}")
            if not args.apply:
                lines.append(
                    "Dry-run: nothing was written. Re-run with --apply after review."
                )
            else:
                lines.append(
                    f"Applied {0 if receipt is None else len(receipt.applied)} write(s)."
                )
                if verification is not None:
                    lines.append(
                        f"Chain valid={verification.valid} "
                        f"entries={verification.entry_count}"
                    )
                if commitments is not None:
                    lines.append(
                        f"Commitments valid={commitments.valid} "
                        f"checked={commitments.checked_count}"
                    )
            _emit(out, payload, as_json=as_json, text_lines=lines)
            if verification is not None and (
                not verification.valid
                or (commitments is not None and not commitments.valid)
            ):
                return 1
            return 0

        if args.command == "verify":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                verification = memory.verify_chain()
                commitments = memory.verify_commitments()
            payload = {
                "chain": asdict(verification),
                "commitments": asdict(commitments),
            }
            lines = [
                f"Chain valid={verification.valid} entries={verification.entry_count} "
                f"head_seq={verification.head_seq} head_hash={verification.head_hash}"
            ]
            if verification.error:
                lines.append(
                    f"Error: {verification.error} (seq={verification.broken_seq})"
                )
            lines.append(
                f"Commitments valid={commitments.valid} "
                f"checked={commitments.checked_count} "
                f"mismatched={len(commitments.mismatched_ids)} "
                f"missing={len(commitments.missing_ids)} "
                f"unanchored={len(commitments.unanchored_ids)} "
                f"blocks_checked={commitments.block_checked_count} "
                f"blocks_mismatched={len(commitments.block_mismatched_labels)}"
            )
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0 if verification.valid and commitments.valid else 1

        if args.command == "repair":
            repaired = repair.repair(
                db_path, dry_run=args.dry_run, keep_copy=args.keep_copy
            )
            _emit(
                out,
                repaired,
                as_json=as_json,
                text_lines=repair.format_report(repaired),
            )
            return 0

        if args.command == "manifest":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                manifest_obj = memory.manifest()
            payload = manifest_obj.to_dict()
            lines = [
                f"Manifest format={manifest_obj.format} schema={manifest_obj.schema_version} "
                f"journal_valid={manifest_obj.journal_valid} hash={manifest_obj.manifest_hash}"
            ]
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "export":
            if args.format == "jsonl":
                if args.signing_key_env is not None:
                    raise ValueError(
                        "--signing-key-env is not supported with --format jsonl "
                        "(JSONL exports are unsigned)"
                    )
                with SyncAgentMemory.open(db_path, scope=scope) as memory:
                    records = export_jsonl_records_sync(
                        memory,
                        allow_secrets=args.allow_secrets,
                    )
                jsonl_text = _format_jsonl_records(records)
                if args.output is not None:
                    _write_restricted_text(Path(args.output), jsonl_text)
                    summary = {
                        "output": str(args.output),
                        "format": "jsonl",
                        "memories": len(records),
                    }
                    _emit(
                        out,
                        summary,
                        as_json=as_json,
                        text_lines=[
                            f"Exported {summary['memories']} memories to {args.output} "
                            "(format=jsonl)"
                        ],
                    )
                else:
                    if jsonl_text:
                        out.write(jsonl_text)
                    out.flush()
                return 0

            signing_key = _read_signing_key_from_env(args.signing_key_env)
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                bundle = memory.export_bundle(
                    include_blocks=not args.no_blocks,
                    include_utility=not args.no_utility,
                    allow_secrets=bool(args.allow_secrets),
                    signing_key=signing_key,
                )
            if args.output is not None:
                _write_restricted_text(
                    Path(args.output),
                    json.dumps(bundle, ensure_ascii=False, indent=2) + "\n",
                )
                summary = {
                    "output": str(args.output),
                    "format": bundle["format"],
                    "body_sha256": bundle["body_sha256"],
                    "signed": "hmac_sha256" in bundle,
                    "memories": len(bundle["body"]["memories"]),
                    "blocks": len(bundle["body"]["blocks"]),
                }
                _emit(
                    out,
                    summary,
                    as_json=as_json,
                    text_lines=[
                        f"Exported {summary['memories']} memories and {summary['blocks']} blocks "
                        f"to {args.output} (sha256={summary['body_sha256']})"
                    ],
                )
            else:
                out.write(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n")
                out.flush()
            return 0

        if args.command == "import":
            signing_key = _read_signing_key_from_env(args.signing_key_env)
            bundle_path = Path(args.bundle_path)
            st = bundle_path.stat()
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Bundle path is not a regular file: {bundle_path}")
            if st.st_size > _MAX_IMPORT_BUNDLE_BYTES:
                raise ValueError(
                    f"Bundle file exceeds maximum size of {_MAX_IMPORT_BUNDLE_BYTES} bytes"
                )
            try:
                raw_bundle = json.loads(bundle_path.read_text(encoding="utf-8-sig"))
            except ValueError as error:  # Also when it is not UTF-8.
                raise ValueError(f"{bundle_path} is not valid JSON: {error}") from error
            with _open_to_save(db_path, scope, err) as memory:
                report = memory.import_bundle(
                    raw_bundle,
                    trust_ledger=bool(args.trust_ledger),
                    allow_rescope=bool(args.allow_rescope),
                    allow_secrets=bool(args.allow_secrets),
                    signing_key=signing_key,
                )
            payload = asdict(report)
            lines = [
                f"Imported={report.imported} skipped_existing={report.skipped_existing} "
                f"skipped_erased={report.skipped_erased} "
                f"blocks_imported={report.blocks_imported} sha256={report.body_sha256}"
            ]
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "blocks":
            with _open_to_save(db_path, scope, err) as memory:
                if args.blocks_command == "list":
                    blocks = memory.list_blocks()
                    payload = {
                        "scope": serialize_scope(scope),
                        "count": len(blocks),
                        "blocks": [serialize_block(b) for b in blocks],
                    }
                    lines = (
                        [
                            f"{b.label} (v{b.version}, read_only={b.read_only}): "
                            + _marked_content(b.value)
                            for b in blocks
                        ]
                        if blocks
                        else ["No pinned blocks found."]
                    )
                    _emit(out, payload, as_json=as_json, text_lines=lines)
                    return 0
                if args.blocks_command == "set":
                    block = memory.upsert_block(
                        args.label,
                        args.value,
                        description=args.description,
                        char_limit=args.char_limit,
                        read_only=bool(args.read_only),
                        caller_agent_id=scope.agent_id,
                    )
                    payload = serialize_block(block)
                    _emit(
                        out,
                        payload,
                        as_json=as_json,
                        text_lines=[
                            f"Set block {block.label!r} v{block.version} (read_only={block.read_only})"
                        ],
                    )
                    return 0
                if args.blocks_command == "append":
                    block = memory.append_block(
                        args.label,
                        args.text,
                        expected_version=args.expected_version,
                        caller_agent_id=scope.agent_id,
                    )
                    payload = serialize_block(block)
                    _emit(
                        out,
                        payload,
                        as_json=as_json,
                        text_lines=[
                            f"Appended block {block.label!r} -> v{block.version}"
                        ],
                    )
                    return 0

        if args.command == "compile-context":
            if not 1 <= args.limit <= _MAX_LIMIT:
                raise ValueError(f"--limit must be between 1 and {_MAX_LIMIT}")
            max_depth = validate_max_lineage_depth(args.max_depth, "--max-depth")
            model_id = (
                None
                if args.model is None
                else validate_identifier_text(args.model, "--model")
            )
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                compiled = run_sync(
                    memory,
                    lambda client: compile_context(
                        client,
                        scope,
                        config=build_context_config(
                            {
                                key: getattr(args, key)
                                for key in (
                                    "max_pinned_bytes",
                                    "max_pinned_lines",
                                    "observation_token_budget",
                                    "tail_token_budget",
                                )
                                if getattr(args, key) is not None
                            }
                        ),
                        query=args.query,
                        limit=args.limit,
                        model_id=model_id,
                        max_depth=max_depth,
                        language=args.language,
                        time_zone=resolve_timezone(args.timezone),
                    ),
                )
            _emit(
                out,
                compiled.to_dict(),
                as_json=as_json,
                text_lines=[compiled.full_prompt] if compiled.full_prompt else [],
            )
            return 0

        if args.command == "quarantine":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                record = memory.quarantine(args.memory_id, reason=args.reason)
                downstream = collect_active_downstream_sync(memory, args.memory_id)
            notice = downstream_notice_fields(downstream)
            lines = [f"Quarantined {record.id} (status={record.status.value})"]
            if notice:
                lines.append(
                    f"Warning: {notice['affected_downstream_total']} active derived "
                    f"memory record(s) depend on {args.memory_id} or an earlier value: "
                    + ", ".join(notice["affected_downstream_ids"])
                    + " (inspect or run 'mnemocore revalidate <id>')."
                )
            _emit(
                out,
                {**serialize_record(record), **notice},
                as_json=as_json,
                text_lines=lines,
            )
            return 0

        if args.command == "restore":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                record = memory.restore(args.memory_id, reason=args.reason)
            _emit(
                out,
                serialize_record(record),
                as_json=as_json,
                text_lines=[f"Restored {record.id} (status={record.status.value})"],
            )
            return 0

        if args.command == "revalidate":
            if args.reason is not None and not args.reason.strip():
                raise ValueError("--reason must be a non-empty string when provided")
            max_depth = validate_max_lineage_depth(args.max_depth, "--max-depth")
            actor = (
                ""
                if args.actor is None
                else validate_identifier_text(args.actor, "--actor")
            )
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                if max_depth == DEFAULT_MAX_LINEAGE_DEPTH:
                    revision = memory.revalidate(
                        args.memory_id, reason=args.reason or "", actor=actor
                    )
                else:
                    revision = memory.revalidate(
                        args.memory_id,
                        reason=args.reason or "",
                        actor=actor,
                        max_depth=max_depth,
                    )
            line = f"Revalidated {revision.memory_id}"
            if revision.eligibility_changed_since_review:
                line = f"{line} {REVIEW_STALE_MARKER}"
            _emit(
                out,
                serialize_source_revision(revision),
                as_json=as_json,
                text_lines=[line],
            )
            return 0

        if args.command == "trace-downstream":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                blast = memory.trace_downstream(args.memory_id)
            affected_desc = (
                ", ".join(blast.affected_ids) if blast.affected_ids else "none"
            )
            _emit(
                out,
                blast.to_dict(),
                as_json=as_json,
                text_lines=[
                    f"Downstream from {blast.root_id}: {len(blast.affected_ids)} affected ({affected_desc})"
                ],
            )
            return 0

        if args.command == "observe-inputs":
            memory_ids = validate_observation_ids(args.memory_ids, "memory_ids")
            max_depth = validate_max_lineage_depth(args.max_depth, "--max-depth")
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                batch = memory.observe_memory_inputs(memory_ids, max_depth=max_depth)
            lines = [
                f"Schema: {batch.schema} journal_seq={batch.journal_seq} "
                f"max_depth={batch.max_depth} requested={batch.requested_count} "
                f"available={batch.available_count}"
            ]
            for obs in batch:
                reasons = ",".join(obs.reason_codes) if obs.reason_codes else "none"
                required = (
                    str(obs.required_count) if obs.required_count is not None else "?"
                )
                extra = ""
                if obs.prior_quarantine_reason is not None:
                    extra += f" prior_quarantine_reason={obs.prior_quarantine_reason}"
                if obs.unreviewed_ancestor_ids:
                    extra += " unreviewed_ancestors=" + ",".join(
                        obs.unreviewed_ancestor_ids
                    )
                lines.append(
                    f"{obs.memory_id}: available={obs.available} status={obs.status} "
                    f"record_status={obs.record_status or '-'} "
                    f"review_current={obs.review_current} "
                    f"revalidated={obs.revalidated} "
                    f"lineage_complete={obs.lineage_complete} "
                    f"checked={obs.checked_count}/{required} reasons={reasons}{extra}"
                )
            _emit(out, batch.to_dict(), as_json=as_json, text_lines=lines)
            return 0

        if args.command == "relation":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                if args.relation_command == "add":
                    rel = memory.add_relation(
                        args.source_id,
                        args.target_id,
                        args.relation_type,
                        valid_from=args.valid_from,
                        valid_to=args.valid_to,
                        confidence=args.confidence,
                    )
                    _emit(
                        out,
                        rel.to_dict(),
                        as_json=as_json,
                        text_lines=[
                            f"Relation {rel.id}: {rel.source_id} -[{rel.relation_type}]-> {rel.target_id}"
                        ],
                    )
                    return 0
                if args.relation_command == "invalidate":
                    rel = memory.invalidate_relation(
                        args.relation_id,
                        effective_at=args.effective_at,
                        reason=args.reason,
                    )
                    _emit(
                        out,
                        rel.to_dict(),
                        as_json=as_json,
                        text_lines=[f"Invalidated relation {rel.id} at {rel.valid_to}"],
                    )
                    return 0
                if args.relation_command == "supersede":
                    prev_rel, curr_rel = memory.supersede_relation(
                        args.relation_id,
                        new_target_id=args.new_target,
                        effective_at=args.effective_at,
                        relation_type=args.relation_type,
                        confidence=args.confidence,
                    )
                    _emit(
                        out,
                        {"previous": prev_rel.to_dict(), "current": curr_rel.to_dict()},
                        as_json=as_json,
                        text_lines=[
                            f"Superseded {prev_rel.id} -> {curr_rel.id} ({curr_rel.target_id})"
                        ],
                    )
                    return 0
                if args.relation_command == "timeline":
                    rels = memory.relation_timeline(
                        memory_id=args.memory_id,
                        relation_type=args.relation_type,
                        valid_at=args.valid_at,
                        limit=args.limit,
                        offset=args.offset,
                    )
                    _emit(
                        out,
                        {
                            "scope_key": scope.scope_key,
                            "count": len(rels),
                            "relations": [r.to_dict() for r in rels],
                        },
                        as_json=as_json,
                        text_lines=[
                            f"{r.id}: {r.source_id} -[{r.relation_type}]-> {r.target_id} [{r.valid_from}, {r.valid_to})"
                            for r in rels
                        ]
                        or ["No relations found."],
                    )
                    return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (
        AgentMemoryError,
        BundleError,
        FileNotFoundError,
        OSError,
        OverflowError,
        RecursionError,
        ValueError,
        json.JSONDecodeError,
        sqlite3.Error,
    ) as exc:
        told = plain_errors.explain(exc, db_path=db_path, args=args, parser=parser)
        err.write(_terminal_safe(f"Error: {told}") + "\n")
        err.flush()
        return 1
    finally:
        if empty is not None:
            empty.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())

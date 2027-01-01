"""Bitemporal FTS recall and HDV reranking helpers for SQLite."""

from __future__ import annotations

import math
import re
import sqlite3
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

from .errors import StorageError, ValidationError
from .fingerprint import fingerprint_similarity
from .models import (
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    RecallResult,
    utc_now,
)
from .recall_keywords import RECALL_KEYWORDS_KEY
from .sqlite_codecs import (
    _row_to_lifecycle_record,
    _row_to_record,
)
from .sqlite_explain import (
    _legacy_compatible_timestamp_sql,
    _load_evidence_lineages,
    _timeline_validity_value_sql,
)
from .sqlite_writes import _SELECT_WITH_PRIOR_INTERVAL, _connection_scope
from .stopwords import DEFAULT_STOPWORDS
from .timeline import snapshot_timeline_query

_MAX_QUERY_LENGTH = 100_000
_MAX_FTS_TOKENS = 64
_MAX_KEYWORD_SCAN_TERMS = 16
_MIN_PREFIX_TERM_LENGTH = 4
_ID_CHUNK_SIZE = 500
_MATCH_WINDOW_FACTOR = 4
_MAX_CANDIDATES = 1_000_000
_MAX_CJK_SCAN_TERMS = 32
#: A run of Japanese or Chinese, which has no spaces between its words.
CJK_RE = re.compile(
    "[\u3005-\u3007\u3041-\u3096\u309d-\u309f\u30a1-\u30fa\u30fc-\u30ff"
    "\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f"
    "\U00020000-\U0003ffff]+"
)
# The same characters, roughly, for SQLite to pass over other texts quickly.
_CJK_GLOB = "*[\u3005-\u30ff\u31f0-\u31ff\u3400-\u9fff\uf900-\ufaff\uff66-\uff9f\U00020000-\U0003ffff]*"


def _tie_order(table: str) -> str:
    """Keep lexical cutoffs reproducible even across freshly assigned UUIDs."""
    observed = _legacy_compatible_timestamp_sql(f"{table}.observed_at")
    return f"{observed} DESC, {table}.content ASC, {table}.id ASC"


def _fts_match_query(query: str) -> str:
    if not isinstance(query, str):
        raise ValidationError("query must be a string")
    if len(query) > _MAX_QUERY_LENGTH:
        raise ValidationError(f"query must be at most {_MAX_QUERY_LENGTH} characters")
    if not query.isascii():
        # Compose macOS NFD marks so \w+ does not split inside words like "Göteborg".
        query = unicodedata.normalize("NFC", query)
    # The index holds "straße", which casefold() turns into "strasse".
    lowered, folded = query.lower(), query.casefold()
    tokens = re.findall(r"\w+", folded if lowered == folded else f"{lowered} {folded}")
    if not tokens:
        raise ValidationError("query must contain at least one searchable word")
    informative = [token for token in tokens if token not in DEFAULT_STOPWORDS]
    unique_tokens = list(dict.fromkeys(informative or tokens))[:_MAX_FTS_TOKENS]
    return " OR ".join(f'"{token}"' for token in unique_tokens)


def _candidate_match_query(
    terms: Sequence[str],
    prefixes: Sequence[str] = (),
    phrases: Sequence[str] = (),
) -> str:
    """Build a recall-oriented FTS5 expression: exact words plus word beginnings.

    ``invoices`` becomes ``"invoices" OR "invoice"*`` so candidates include close
    word forms. The exact word stays its own term, so BM25 weighs it by its own
    rarity: ``port`` is not crowded out by hundreds of ``portfolio``. *prefixes*
    replaces the beginnings derived here. The words of each of *phrases* must
    stand side by side. Ranking is left to the caller.
    """
    if not prefixes:
        prefixes = [
            term[:-1] if term.endswith("s") and not term.endswith("ss") else term
            for term in terms
            if len(term) >= _MIN_PREFIX_TERM_LENGTH
        ]
    parts = [f'"{term}"' for term in terms] + [f'"{prefix}"*' for prefix in prefixes]
    parts += [f'"{phrase}"' for phrase in phrases]
    return " OR ".join(dict.fromkeys(parts))


def _ranked_content_ids(
    connection: sqlite3.Connection,
    match: str,
    filters: str,
    filter_values: Sequence[Any],
    limit: int,
) -> list[str]:
    """Return the *limit* best matches that pass *filters*, best first."""
    # Rank inside the FTS table and look up only the best matches there: common
    # words match thousands of rows, and each lookup reads a full row.
    window = limit * _MATCH_WINDOW_FACTOR
    ranked = connection.execute(
        "SELECT memory_id, rank FROM memory_fts WHERE memory_fts MATCH ? "
        "ORDER BY rank LIMIT ?",
        (match, window + 1),
    ).fetchall()
    edge = ranked[window]["rank"] if len(ranked) > window else math.inf
    # More rows may tie with the one after the window, so those wait for the join.
    whole = [row for row in ranked if row["rank"] < edge]
    passing: list[str] = []
    start = 0
    while start < len(whole):
        end = min(start + _ID_CHUNK_SIZE, len(whole))
        # Equal matches are ordered together, so a chunk never parts them.
        while start < end < len(whole) and whole[end - 1]["rank"] == whole[end]["rank"]:
            end -= 1
        if end == start:
            break
        scores = {row["memory_id"]: row["rank"] for row in whole[start:end]}
        placeholders = ", ".join("?" for _ in scores)
        # SQLite orders ties without sending potentially long texts to Python.
        chunk = [
            row["id"]
            for row in connection.execute(
                f"SELECT m.id FROM memories AS m "
                f"WHERE {filters} AND m.id IN ({placeholders}) "
                f"ORDER BY {_tie_order('m')}",
                (*filter_values, *scores),
            )
        ]
        passing.extend(sorted(chunk, key=scores.__getitem__))
        if len(passing) >= limit:
            return passing[:limit]
        start = end
    else:
        if edge == math.inf:
            return passing
    # A tie, or other scopes, statuses or kinds, filled the window. First only the
    # rows up to the edge are joined: a common word matches thousands beyond it.
    # CROSS JOIN pins the join order: the FTS match drives, never a scan.
    for bound in dict.fromkeys((edge, math.inf)):
        passing = [
            row["id"]
            for row in connection.execute(
                f"""
                SELECT m.id FROM memory_fts CROSS JOIN memories AS m
                    ON m.id = memory_fts.memory_id
                WHERE memory_fts MATCH ? AND rank <= ? AND {filters}
                ORDER BY rank ASC, {_tie_order("m")} LIMIT ?
                """,
                (match, bound, *filter_values, limit),
            )
        ]
        if len(passing) == limit:
            break
    return passing


def _ids_by_words_held(
    connection: sqlite3.Connection,
    column: str,
    words: Sequence[str],
    gate: str,
    gate_values: Sequence[Any],
    filters: str,
    filter_values: Sequence[Any],
    limit: int,
) -> list[str]:
    """Return the ids of rows whose *column* holds most of *words*, best first.

    Reads every row that passes *filters*, so *gate* must be cheap to check.
    """
    held = " + ".join(f"(instr(m.{column}, ?) > 0)" for _ in words)
    return [
        row["id"]
        for row in connection.execute(
            f"""
            SELECT id FROM (
                SELECT m.id, m.observed_at, m.content,
                       CASE WHEN {gate} THEN {held} ELSE 0 END AS hits
                FROM memories AS m WHERE {filters}
            ) AS matches
            WHERE hits > 0
            ORDER BY hits DESC, {_tie_order("matches")} LIMIT ?
            """,
            (*gate_values, *words, *filter_values, limit),
        )
    ]


_HAS_KEYWORDS_SQL = "instr(m.metadata_json, ?) > 0"
_KEYWORDS_JSON_KEY = f'"{RECALL_KEYWORDS_KEY}"'


def _recall_keyword_ids(
    path: Path, scope: MemoryScope, status: MemoryStatus, *, limit: int
) -> list[str]:
    """Return up to *limit* ids of the records with write-time recall keywords."""
    try:
        with _connection_scope(path) as connection:
            rows = connection.execute(
                "SELECT m.id FROM memories AS m WHERE m.scope_key = ? "
                f"AND m.status = ? AND {_HAS_KEYWORDS_SQL} LIMIT ?",
                (scope.scope_key, status.value, _KEYWORDS_JSON_KEY, limit),
            ).fetchall()
    except sqlite3.Error as error:
        raise StorageError(f"Failed to search memories in {path}: {error}") from error
    return [row[0] for row in rows]


def _lexical_candidates(
    path: Path,
    scope: MemoryScope,
    terms: Sequence[str],
    *,
    status: MemoryStatus,
    kind: Optional[MemoryKind],
    limit: int,
    prefixes: Sequence[str] = (),
    keyword_ids: Optional[Sequence[str]] = None,
) -> list[MemoryRecord]:
    """Return up to *limit* records per channel matching *terms*, scope-wide.

    Searches the whole exact scope through the canonical FTS table, plus two
    things that table does not index: write-time recall keywords, and words inside
    a run of Japanese or Chinese. Used to find records that a bounded in-memory
    candidate pool left out. A term of several words is a phrase. *keyword_ids*
    are the only records with recall keywords, when the caller knows them.
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValidationError("limit must be a positive integer")
    limit = min(limit, _MAX_CANDIDATES)
    unique_terms, beginnings = (
        [
            word
            for word in dict.fromkeys(words)
            if isinstance(word, str) and re.fullmatch(r"\w+", word)
        ][:_MAX_FTS_TOKENS]
        for words in (terms, prefixes)
    )
    phrases = [
        term
        for term in dict.fromkeys(terms)
        if isinstance(term, str) and re.fullmatch(r"\w+(?: \w+)+", term)
    ][:_MAX_FTS_TOKENS]
    if not unique_terms:
        return []
    # The unary plus keeps the planner on the primary key when ids are given. With
    # the (scope_key, status) index it reads every row of the scope instead.
    filters = "+m.scope_key = ? AND +m.status = ?"
    filter_values: list[Any] = [scope.scope_key, status.value]
    if kind is not None:
        filters += " AND +m.kind = ?"
        filter_values.append(kind.value)
    select = (
        _SELECT_WITH_PRIOR_INTERVAL
        if status is MemoryStatus.SUPERSEDED
        else "SELECT m.* FROM memories AS m"
    )
    keyword_terms = (beginnings or unique_terms)[:_MAX_KEYWORD_SCAN_TERMS]
    cjk_terms = [term for term in unique_terms if CJK_RE.fullmatch(term)]
    every_row = filters.replace("+m.", "m.")
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            content_ids = _ranked_content_ids(
                connection,
                _candidate_match_query(unique_terms, beginnings, phrases),
                filters,
                filter_values,
                limit,
            )
            cjk_ids = (
                _ids_by_words_held(
                    connection,
                    "content",
                    cjk_terms[:_MAX_CJK_SCAN_TERMS],
                    "m.content GLOB ?",
                    [_CJK_GLOB],
                    every_row,
                    filter_values,
                    limit,
                )
                if cjk_terms
                else []
            )
            keyword_rows = every_row
            if keyword_ids is not None:
                marks = ", ".join("?" for _ in keyword_ids)
                keyword_rows = f"{filters} AND m.id IN ({marks})"
            keyword_hits = _ids_by_words_held(
                connection,
                "metadata_json",
                keyword_terms,
                _HAS_KEYWORDS_SQL,
                [_KEYWORDS_JSON_KEY],
                keyword_rows,
                [*filter_values, *(keyword_ids or ())],
                limit,
            )
            ids = list(dict.fromkeys((*content_ids, *cjk_ids, *keyword_hits)))
            rows: list[sqlite3.Row] = []
            for start in range(0, len(ids), _ID_CHUNK_SIZE):
                chunk = ids[start : start + _ID_CHUNK_SIZE]
                placeholders = ", ".join("?" for _ in chunk)
                rows.extend(
                    connection.execute(
                        f"{select} WHERE {filters} AND m.id IN ({placeholders})",
                        (*filter_values, *chunk),
                    ).fetchall()
                )
    except sqlite3.Error as error:
        raise StorageError(f"Failed to search memories in {path}: {error}") from error
    order = {memory_id: index for index, memory_id in enumerate(ids)}
    records = {row["id"]: _row_to_record(path, row) for row in rows}
    return sorted(records.values(), key=lambda record: order[record.id])


def _get_search_scope_keys(scope: MemoryScope, *, include_ancestors: bool) -> list[str]:
    """Return the scope_key(s) to search.

    When include_ancestors=True we also include the parent project-level key
    (same tenant/user/agent/project but no session). This lets sessions
    naturally see reusable project preferences, hard failures, and procedures
    while keeping writes scope-exact.
    """
    keys = [scope.scope_key]
    if include_ancestors and scope.session_id is not None:
        parent = MemoryScope(
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            agent_id=scope.agent_id,
            project_id=scope.project_id,
            session_id=None,
        )
        parent_key = parent.scope_key
        if parent_key not in keys:
            keys.append(parent_key)
    return keys


def _normalize_memory_kinds(kinds: Sequence[MemoryKind]) -> list[MemoryKind]:
    normalized_kinds: list[MemoryKind] = []
    try:
        for kind in kinds:
            normalized_kind = MemoryKind(kind)
            if normalized_kind not in normalized_kinds:
                normalized_kinds.append(normalized_kind)
    except (TypeError, ValueError) as error:
        raise ValidationError(
            "kinds must contain only valid MemoryKind values"
        ) from error
    return normalized_kinds


def _unique_recall_rows(rows: list[sqlite3.Row], limit: int) -> list[sqlite3.Row]:
    selected: list[sqlite3.Row] = []
    seen_memory_ids: set[str] = set()
    for row in rows:
        if row["id"] in seen_memory_ids:
            continue
        seen_memory_ids.add(row["id"])
        selected.append(row)
        if len(selected) == limit:
            break
    return selected


def _recall_evidence_ids_for_scopes(
    path: Path,
    rows: list[sqlite3.Row],
    known_at: str,
    *,
    connection: sqlite3.Connection | None = None,
    prefetched_records_out: dict[str, MemoryRecord] | None = None,
) -> dict[str, tuple[str, ...]]:
    if not rows:
        return {}
    roots_by_scope: dict[MemoryScope, dict[str, str]] = {}
    prefetched_by_scope: dict[MemoryScope, dict[str, MemoryRecord]] = {}
    for row in rows:
        record = _row_to_record(path, row)
        row_scope = record.scope
        roots_by_scope.setdefault(row_scope, {})[row["id"]] = row["lifecycle_event_id"]
        prefetched_by_scope.setdefault(row_scope, {})[row["id"]] = record
        if prefetched_records_out is not None:
            prefetched_records_out[row["id"]] = record
    evidence_ids: dict[str, tuple[str, ...]] = {}

    def _run_on_conn(conn: sqlite3.Connection) -> None:
        conn.row_factory = sqlite3.Row
        for row_scope, root_event_ids in roots_by_scope.items():
            lineages = _load_evidence_lineages(
                conn,
                path,
                row_scope,
                root_event_ids,
                known_at,
                prefetched_memories=prefetched_by_scope[row_scope],
            )
            evidence_ids.update(
                (memory_id, lineage.event_ids)
                for memory_id, lineage in lineages.items()
            )

    try:
        if connection is not None:
            _run_on_conn(connection)
        else:
            with _connection_scope(path) as owned_conn:
                _run_on_conn(owned_conn)
    except sqlite3.Error as error:
        raise StorageError(
            f"Failed to load recall evidence from {path}: {error}"
        ) from error
    return evidence_ids


def _row_bm25_raw(row: Any) -> float | None:
    try:
        val = row["bm25_raw"]
    except (KeyError, IndexError):
        return None
    return None if val is None else float(val)


def _compute_hdv_fusion(hdv_sim: float, bm25_raw: float | None) -> float:
    if bm25_raw is None:
        return float(hdv_sim)
    abs_bm25 = max(0.0, -bm25_raw)
    bm25_contrib = abs_bm25 / (1.0 + abs_bm25)
    return 0.5 * float(hdv_sim) + 0.5 * bm25_contrib


def _rows_to_recall_results(
    path: Path,
    rows: list[sqlite3.Row],
    evidence_ids: Mapping[str, tuple[str, ...]],
    limit: int,
    *,
    query: Optional[str] = None,
    use_hdv_rerank: bool = False,
    fingerprint_fn: Optional[Callable[[str, str], float]] = None,
    row_to_record_fn: Optional[Callable[[Path, sqlite3.Row], Any]] = None,
    precomputed_hdv: Mapping[str, tuple[float, float]] | None = None,
    hdv_failed: bool = False,
    prefetched_records: Mapping[str, MemoryRecord] | None = None,
) -> list[RecallResult]:
    """Convert candidate rows (post providers/rerank) to RecallResults.

    Enriches score_components with bm25 + optional hdv/fusion signals for explainability.
    Rank/reciprocal is based on final ordering of provided rows (supports HDV rerank).
    """
    scorer = fingerprint_similarity if fingerprint_fn is None else fingerprint_fn
    use_default_to_record = row_to_record_fn is None
    to_record = (
        _row_to_lifecycle_record if row_to_record_fn is None else row_to_record_fn
    )
    results: list[RecallResult] = []
    for row in rows:
        rank = len(results) + 1
        reciprocal_rank = 1.0 / rank
        bm25_raw = float(row["bm25_raw"])
        score_components: dict[str, Any] = {
            "bm25_rank": reciprocal_rank,
            "bm25_raw": bm25_raw,
        }
        reason = "Matched lexical terms in the authorized scope"
        if use_hdv_rerank and query:
            if hdv_failed:
                score_components["hdv_error"] = True
                reason = (
                    "Matched lexical terms in the authorized scope "
                    "(HDV rerank failed; fell back to lexical order)"
                )
            elif precomputed_hdv is not None and row["id"] in precomputed_hdv:
                hdv_sim, fusion = precomputed_hdv[row["id"]]
                score_components["hdv"] = float(hdv_sim)
                score_components["fusion"] = float(fusion)
                reason = (
                    f"Lexical match + HDV rerank fusion (bm25_raw={bm25_raw:.4f}, "
                    f"hdv={hdv_sim:.4f}, fusion={fusion:.4f})"
                )
            else:
                try:
                    hdv_sim = float(scorer(query, str(row["content"] or "")))
                    fusion = _compute_hdv_fusion(hdv_sim, bm25_raw)
                    score_components["hdv"] = hdv_sim
                    score_components["fusion"] = fusion
                    reason = (
                        f"Lexical match + HDV rerank fusion (bm25_raw={bm25_raw:.4f}, "
                        f"hdv={hdv_sim:.4f}, fusion={fusion:.4f})"
                    )
                except Exception:
                    # Surface HDV degradation visibly instead of silent lexical fallback.
                    score_components["hdv_error"] = True
                    reason = (
                        "Matched lexical terms in the authorized scope "
                        "(HDV rerank failed; fell back to lexical order)"
                    )
        base_rec = (
            prefetched_records.get(row["id"])
            if (use_default_to_record and prefetched_records is not None)
            else None
        )
        memory_obj = (
            _row_to_lifecycle_record(path, row, base_record=base_rec)
            if base_rec is not None
            else to_record(path, row)
        )
        results.append(
            RecallResult(
                memory=memory_obj,
                score=reciprocal_rank,
                score_components=score_components,
                reason=reason,
                evidence_ids=evidence_ids[row["id"]],
            )
        )
    return results


def _fts_candidate_provider(
    path: Path,
    scope: MemoryScope,
    match_query: str,
    normalized_kinds: list[MemoryKind],
    valid_timestamp: str,
    known_timestamp: str,
    fetch_limit: int,
    *,
    search_scope_keys: list[str] | None = None,
    connection: sqlite3.Connection | None = None,
) -> list[sqlite3.Row]:
    """Clear FTS candidate provider (starting point for hybrid candidate collection).

    Enforces active status and temporal validity (as_of).
    When search_scope_keys is provided (for include_ancestors), searches across
    them (exact session + project level etc.). Otherwise uses the given scope.
    Returns overfetched rows ordered by bm25.
    """
    scope_keys = search_scope_keys or [scope.scope_key]
    scope_ph = ", ".join("?" for _ in scope_keys)

    known_from_sql = _legacy_compatible_timestamp_sql("lifecycle.known_from")
    known_to_sql = _legacy_compatible_timestamp_sql("lifecycle.known_to")
    validity_from_value_sql = _timeline_validity_value_sql("valid_from")
    validity_to_value_sql = _timeline_validity_value_sql("valid_to")
    valid_from_sql = _legacy_compatible_timestamp_sql(validity_from_value_sql)
    valid_to_sql = _legacy_compatible_timestamp_sql(validity_to_value_sql)
    kind_clause = ""
    kind_params: list[Any] = []
    if normalized_kinds:
        kind_ph = ", ".join("?" for _ in normalized_kinds)
        kind_clause = f" AND memories.kind IN ({kind_ph})"
        kind_params = [kind.value for kind in normalized_kinds]

    # CROSS JOIN pins the join order: the FTS match drives, never a scan.
    ordered_sql = f"""
        SELECT memories.id AS memory_id, rank AS bm25_raw
        FROM memory_fts CROSS JOIN memories ON memories.id = memory_fts.memory_id
        WHERE memory_fts MATCH ? AND rank <= ?
          AND +memories.scope_key IN ({scope_ph}){kind_clause}
        ORDER BY rank ASC, {_tie_order("memories")} LIMIT ?
    """

    def _hydrate(
        conn: sqlite3.Connection, ranked: Sequence[sqlite3.Row]
    ) -> list[sqlite3.Row]:
        """Read the rows of *ranked* that pass every filter, best first."""
        hydrated: list[sqlite3.Row] = []
        # Each VALUES pair binds 2 parameters; stay well below SQLite's 999 cap.
        pair_chunk_size = 400
        for start in range(0, len(ranked), pair_chunk_size):
            chunk = ranked[start : start + pair_chunk_size]
            values_ph = ", ".join("(?, ?)" for _ in chunk)
            pair_params: list[Any] = []
            for item in chunk:
                pair_params.append(item["memory_id"])
                pair_params.append(item["bm25_raw"])
            stage2_sql = f"""
                WITH ranked(memory_id, bm25_raw) AS (VALUES {values_ph})
                SELECT memories.*, ranked.bm25_raw AS bm25_raw,
                       {_legacy_compatible_timestamp_sql("memories.observed_at")} AS observed_sort,
                       lifecycle.status AS lifecycle_status,
                       {validity_from_value_sql} AS lifecycle_valid_from,
                       {validity_to_value_sql} AS lifecycle_valid_to,
                       lifecycle.event_id AS lifecycle_event_id
                FROM ranked
                JOIN memories ON memories.id = ranked.memory_id
                JOIN memory_lifecycle AS lifecycle
                  ON lifecycle.memory_id = memories.id
                 AND lifecycle.scope_key = memories.scope_key
                WHERE +memories.scope_key IN ({scope_ph})
                  AND lifecycle.status IN (?, ?)
                  AND {known_from_sql} <= ?
                  AND (lifecycle.known_to IS NULL OR {known_to_sql} > ?)
                  AND ({validity_from_value_sql} IS NULL OR {valid_from_sql} <= ?)
                  AND ({validity_to_value_sql} IS NULL OR {valid_to_sql} > ?)
                  {kind_clause}
            """
            hydrated.extend(
                conn.execute(
                    stage2_sql,
                    (
                        *pair_params,
                        *scope_keys,
                        MemoryStatus.ACTIVE.value,
                        MemoryStatus.SUPERSEDED.value,
                        known_timestamp,
                        known_timestamp,
                        valid_timestamp,
                        valid_timestamp,
                        *kind_params,
                    ),
                ).fetchall()
            )
        # Stable sorts across all chunks, matching the tie order of the join.
        hydrated.sort(key=lambda r: (r["content"], r["id"]))
        hydrated.sort(key=lambda r: r["observed_sort"], reverse=True)
        hydrated.sort(key=lambda r: r["bm25_raw"])
        return hydrated

    def _run_provider(conn: sqlite3.Connection) -> list[sqlite3.Row]:
        conn.row_factory = sqlite3.Row
        # Rank inside FTS5 via `ORDER BY rank` first (without fetching content rows
        # or joining all matches), then read only the top window by primary key.
        window = fetch_limit * _MATCH_WINDOW_FACTOR
        ranked = conn.execute(
            "SELECT memory_id, rank AS bm25_raw "
            "FROM memory_fts WHERE memory_fts MATCH ? "
            "ORDER BY rank LIMIT ?",
            (match_query, window),
        ).fetchall()
        rows = _hydrate(conn, ranked)
        if len(ranked) < window:
            return rows[:fetch_limit]
        cutoff = float(ranked[-1]["bm25_raw"])
        if sum(1 for row in rows if float(row["bm25_raw"]) < cutoff) >= fetch_limit:
            return rows[:fetch_limit]
        # Ties or other scopes filled the window. Let SQLite order the ids alone:
        # a full row of every look-alike is far more to read and sort.
        bound, wanted = cutoff, window
        while True:
            ranked = conn.execute(
                ordered_sql, (match_query, bound, *scope_keys, *kind_params, wanted)
            ).fetchall()
            rows = _hydrate(conn, ranked)
            if len(rows) >= fetch_limit:
                return rows[:fetch_limit]
            if len(ranked) == wanted:
                wanted *= _MATCH_WINDOW_FACTOR
            elif bound < math.inf:
                bound = math.inf
            else:
                return rows

    try:
        if connection is not None:
            rows = _run_provider(connection)
        else:
            with _connection_scope(path) as owned_conn:
                rows = _run_provider(owned_conn)
    except sqlite3.Error as error:
        raise StorageError(f"Failed to recall memories from {path}: {error}") from error
    return rows


def _apply_hdv_rerank(
    query: str,
    rows: list[sqlite3.Row],
    *,
    fingerprint_fn: Optional[Callable[[str, str], float]] = None,
    scores_out: dict[str, tuple[float, float]] | None = None,
) -> list[sqlite3.Row]:
    """HDV rerank signal using AgentMemory's local deterministic fingerprint.

    Computes HDV similarity and BM25+HDV fusion once per candidate and sorts
    candidates by the exact fusion score. Falls back to original FTS order
    unchanged if fingerprinting fails.
    """
    if not rows or not query:
        return rows
    scorer = fingerprint_similarity if fingerprint_fn is None else fingerprint_fn
    try:
        scored: list[tuple[float, sqlite3.Row]] = []
        computed: dict[str, tuple[float, float]] = {}
        for row in rows:
            hdv_sim = float(scorer(query, str(row["content"] or "")))
            fusion = _compute_hdv_fusion(hdv_sim, _row_bm25_raw(row))
            computed[str(row["id"])] = (hdv_sim, fusion)
            scored.append((fusion, row))
        scored.sort(key=lambda t: t[0], reverse=True)
        if scores_out is not None:
            scores_out.update(computed)
        return [r for _, r in scored]
    except Exception:
        if scores_out is not None:
            scores_out.clear()
        return rows  # zero breakage: keep original FTS candidate order


def _recall(
    path: Path,
    scope: MemoryScope,
    query: str,
    *,
    kinds: Sequence[MemoryKind],
    limit: int,
    as_of: Optional[str],
    valid_at: Optional[str] = None,
    known_at: Optional[str] = None,
    use_hdv_rerank: bool = False,
    include_ancestors: bool = False,
) -> list[RecallResult]:
    """Recall refactored with explicit candidate providers + optional signals.

    - Starts with fts_provider (lexical).
    - Optional HDV rerank on candidates (use_hdv_rerank test hook).
    - include_ancestors: when True, also search parent scopes (e.g. project level from a session).
      Results carry their original scope so provenance is clear.
    - score_components always enriched when signals active.
    """
    match_query = _fts_match_query(query)
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1000:
        raise ValidationError("limit must be between 1 and 1000")
    normalized_kinds = _normalize_memory_kinds(kinds)

    valid_timestamp, known_timestamp = snapshot_timeline_query(
        as_of=as_of,
        valid_at=valid_at,
        known_at=known_at,
        now=utc_now(),
    )

    overfetch = limit * 3
    search_keys = _get_search_scope_keys(scope, include_ancestors=include_ancestors)
    precomputed_hdv: dict[str, tuple[float, float]] = {}
    hdv_failed = False

    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("BEGIN")
            try:
                fts_rows = _fts_candidate_provider(
                    path,
                    scope,
                    match_query,
                    normalized_kinds,
                    valid_timestamp,
                    known_timestamp,
                    overfetch,
                    search_scope_keys=search_keys,
                    connection=connection,
                )
                candidate_rows: list[sqlite3.Row] = list(fts_rows)

                if use_hdv_rerank and candidate_rows:
                    candidate_rows = _apply_hdv_rerank(
                        query,
                        candidate_rows,
                        scores_out=precomputed_hdv,
                    )
                    if not precomputed_hdv:
                        hdv_failed = True

                selected_rows = _unique_recall_rows(candidate_rows, limit)
                prefetched_records: dict[str, MemoryRecord] = {}
                evidence_ids = _recall_evidence_ids_for_scopes(
                    path,
                    selected_rows,
                    known_timestamp,
                    connection=connection,
                    prefetched_records_out=prefetched_records,
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
    except sqlite3.Error as error:
        raise StorageError(f"Failed to recall memories from {path}: {error}") from error

    return _rows_to_recall_results(
        path,
        selected_rows,
        evidence_ids,
        limit,
        query=query,
        use_hdv_rerank=use_hdv_rerank,
        precomputed_hdv=precomputed_hdv if precomputed_hdv else None,
        hdv_failed=hdv_failed,
        prefetched_records=prefetched_records,
    )

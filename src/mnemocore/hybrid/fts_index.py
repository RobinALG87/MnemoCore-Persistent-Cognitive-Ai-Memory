"""Rebuildable exact-scope SQLite FTS5 BM25 index with pure-Python fallback.

All state stored in this index is an ephemeral projection derived solely from
canonical ``AgentMemory`` records and can be rebuilt deterministically at any
time.  When the host SQLite build does not include the FTS5 extension (or when
``use_fts5=False`` is requested), the index transparently falls back to an
in-memory Okapi BM25 scorer with the same exact-scope isolation. Scores are not
identical across the two backends: the IDF formula differs from FTS5's
``bm25()``, the fallback removes stopwords, and FTS5's ``unicode61`` tokenizer
folds diacritics while the fallback only casefolds.
"""

from __future__ import annotations

import math
import os
import re
import sqlite3
import threading
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mnemocore.agent_memory import MemoryRecord, MemoryScope
from mnemocore.agent_memory.recall_keywords import recall_keywords_of
from mnemocore.agent_memory.stopwords import DEFAULT_STOPWORDS, NORDIC_STOPWORDS
from mnemocore.agent_memory.untrusted import normalize_text

from .contracts import ExactScopeError
from .eligibility import dedupe_latest_revisions, is_retrievable

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_MAX_QUERY_TERMS = 64
_FTS5_COLLAPSED_THRESHOLD = 1e-4
_FTS5_COLLAPSED_FLOOR = 0.25
# BM25 column weight of write-time recall keywords relative to the content
# column (1.0). Keywords bridge vocabulary gaps but are a weaker signal than
# the text itself, so a content match always outranks an equal keyword match.
KEYWORD_COLUMN_WEIGHT = 0.5
_CREATE_FTS_MEMORIES = """
    CREATE VIRTUAL TABLE IF NOT EXISTS fts_memories
    USING fts5(
        memory_id UNINDEXED,
        content,
        keywords,
        observed UNINDEXED,
        created UNINDEXED,
        tokenize='unicode61'
    )
"""
_CREATE_FTS_MEMORIES_NO_DIACRITIC_FOLD = """
    CREATE VIRTUAL TABLE IF NOT EXISTS fts_memories
    USING fts5(
        memory_id UNINDEXED,
        content,
        keywords,
        observed UNINDEXED,
        created UNINDEXED,
        tokenize='unicode61 remove_diacritics 0'
    )
"""
_INSERT_FTS_MEMORY = (
    "INSERT INTO fts_memories (memory_id, content, keywords, observed, created) "
    "VALUES (?, ?, ?, ?, ?)"
)
#: Search profiles. ``sv``, ``no`` and ``nordic`` are the same profile, and so are
#: ``en`` and ``default``.
SEARCH_LANGUAGES = ("default", "en", "nordic", "no", "sv")
_NORDIC_LANGUAGES = frozenset({"nordic", "sv", "no"})
#: Raise when Nordic words are split or stemmed in another way, so saved indexes
#: are built again. Indexes from before this number existed count as 0.
_NORDIC_STEMMER_VERSION = 4


# Words whose final -er belongs to the word itself. Without this list "filter" and
# "filt" (blanket) or "bruker" (user) and "bruk" (use) would share a stem.
_ER_WORDS = (
    "adapter bruker center charter cluster container december docker fönster "
    "filter folder header kalender kammer kluster lager leder master "
    "mönster mønster november nummer oktober offer order papper parameter parser "
    "register router semester senter september server siffer teater vinter worker"
)
# Words that end like an inflected form but are not one.
_NORDIC_KEEP = frozenset({"altar", "data", "metadata", "radar", "sonar"})
_NORDIC_VOWELS = frozenset("aeiouyåäöæø")
# Longest first. Each entry is (ending, what to put back).
_NORDIC_ENDINGS = (
    ("ades", ""),
    ("aren", ""),
    ("arna", ""),
    ("eren", ""),
    ("erna", ""),
    ("erne", ""),
    ("orna", ""),
    ("ade", ""),
    ("ane", ""),
    ("are", ""),
    ("eln", "el"),
    ("ena", ""),
    ("ene", ""),
    ("ere", ""),
    ("ern", "er"),
    ("orn", "or"),
    ("an", ""),
    ("ar", ""),
    ("en", ""),
    ("er", ""),
    ("et", ""),
    ("or", ""),
    ("a", ""),
    ("e", ""),
)
_NORDIC_GENITIVE_RE = re.compile(r"(?:[ae]n|et|[aeo]rna|ena|erne|ene)s$")
# dator, faktor, motor, sensor: -or is part of the word, unlike veckor.
_NORDIC_OR_WORD_RE = re.compile(r"(?:(?<!^g)(?<!^sk)ator|itor|ktor|ntor|otor|nsor)$")
_DOUBLED_BEFORE_LR_RE = re.compile(r"([^\W\d_])\1(?=[lr]$)")


def _nordic_er_forms() -> dict[str, str]:
    forms: dict[str, str] = {}
    for word in _ER_WORDS.split():
        # server/servrar, nummer/numret: the e disappears in some forms.
        short = word[:-2] + "r"
        root = _DOUBLED_BEFORE_LR_RE.sub(r"\1", short)
        for ending in ("", "n", "en", "et", "s", "ns", "e", "ne", "a", "na"):
            forms[word + ending] = root
        for stem in (short, root):
            for ending in ("ar", "arna", "e", "en", "ena", "ene", "er", "et"):
                forms[stem + ending] = root
    return forms


_NORDIC_ER_FORMS = _nordic_er_forms()


def _strip_nordic_ending(word: str) -> str:
    if _NORDIC_OR_WORD_RE.search(word):
        return word
    for ending, rest in _NORDIC_ENDINGS:
        if not word.endswith(ending):
            continue
        stem = word[: -len(ending)] + rest
        if len(stem) >= 3 and not _NORDIC_VOWELS.isdisjoint(stem):
            return stem
    return word


def stem_nordic_token(token: str) -> str:
    """Pure-stdlib Swedish/Norwegian suffix stemmer for nouns and simple verbs.

    Links the regular forms of a word (``möte``, ``mötet``, ``möten``, ``mötena``)
    and keeps every Nordic letter, so ``får``/``far`` and ``møte``/``mote`` stay
    apart. Forms with a vowel change (``bok``/``böcker``) are not linked.
    """
    word = token.casefold()
    if len(word) < 4 or word in _NORDIC_KEEP or not word.isalpha():
        return word
    if len(word) >= 6 and _NORDIC_GENITIVE_RE.search(word):
        word = word[:-1]

    # Nouns in -het and -ning keep that ending: enhet/enheter, bokning/bokningar.
    for ending in ("heterna", "hetene", "heten", "heter", "het"):
        if word.endswith(ending) and len(word) - len(ending) >= 2:
            return word[: -len(ending)] + "het"
    for ending in ("ingarna", "ingene", "ingen", "ingar", "inger", "ing"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[: -len(ending)] + "ing"

    # Twice, because an ending can hide another: paketet > paket, serveren > server.
    stem = word
    for _ in range(2):
        known = _NORDIC_ER_FORMS.get(stem)
        if known is not None:
            return known
        stem = _strip_nordic_ending(stem)

    if stem.endswith("el") and len(stem) >= 5 and stem[-3] not in _NORDIC_VOWELS:
        # nyckel/nycklar, regel/regler
        stem = stem[:-2] + "l"
    stem = _DOUBLED_BEFORE_LR_RE.sub(r"\1", stem)
    if stem != word and len(stem) >= 4:
        if (
            stem[-1] == "r"
            and stem[-2] not in _NORDIC_VOWELS
            and stem[-2] != "r"
            and stem[:-1] not in NORDIC_STOPWORDS
        ):
            # adapter/adaptrar for words outside the list above (never somrar/somre -> "som")
            stem = stem[:-1]
        elif stem[-1] == "n" and stem[-2] in "ktp":
            # vatten/vattnet, tecken/tecknet
            stem = stem[:-1]
    if stem.endswith("mm") and stem[:-1] not in NORDIC_STOPWORDS:
        # program/programmet, rum/rummet (never sommar/sommer -> stopword "som")
        stem = stem[:-1]
    return stem


_FTS5_AVAILABLE: bool | None = None


def is_nordic(language: str) -> bool:
    """Whether *language* names the Swedish and Norwegian search profile."""
    return language in _NORDIC_LANGUAGES


def language_stopwords(language: str) -> frozenset[str]:
    """Return the words that *language* leaves out of a query."""
    if is_nordic(language):
        return DEFAULT_STOPWORDS | NORDIC_STOPWORDS
    return DEFAULT_STOPWORDS


def fts5_available() -> bool:
    """Return True if the linked SQLite library supports FTS5 virtual tables."""
    global _FTS5_AVAILABLE
    if _FTS5_AVAILABLE is None:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(":memory:")
            conn.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(content)")
            _FTS5_AVAILABLE = True
        except sqlite3.OperationalError:
            _FTS5_AVAILABLE = False
        finally:
            if conn is not None:
                conn.close()
    return _FTS5_AVAILABLE


def _tokens(text: str) -> list[str]:
    """Return the lowercased words of *text*.

    ``o`` followed by a separate mark is the letter ``ö``, not the end of a word.
    """
    if not text.isascii():
        text = normalize_text("NFC", text)
    return _TOKEN_RE.findall(text.casefold())


def _tokenize(
    text: str,
    stopwords: frozenset[str],
    *,
    stem_nordic: bool = False,
) -> tuple[str, ...]:
    raw = tuple(_tokens(text))
    if not raw:
        return ()
    filtered = tuple(tok for tok in raw if tok not in stopwords)
    chosen = filtered if filtered else raw
    if stem_nordic:
        return tuple(stem_nordic_token(tok) for tok in chosen)
    return chosen


def _prepare_fts_text(text: str, *, stem_nordic: bool) -> str:
    """Return text prepared for FTS5 indexing.

    For default/English mode, folds ``ß``/``ẞ`` to ``ss`` to match
    :func:`_tokens` (``str.casefold``), since SQLite FTS5 ``unicode61`` does
    not fold sharp S.
    """
    if not text:
        return text
    if not stem_nordic:
        if "ß" in text or "ẞ" in text:
            return text.replace("ß", "ss").replace("ẞ", "ss")
        return text
    tokens = _tokens(text)
    if not tokens:
        return text
    return " ".join(stem_nordic_token(tok) for tok in tokens)


def _keyword_text(record: MemoryRecord) -> str:
    """Indexed keyword text for *record* (empty when it has none or invalid ones)."""
    return " ".join(recall_keywords_of(record.metadata))


_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ONE_MICROSECOND = timedelta(microseconds=1)


def _epoch_microseconds(moment: datetime) -> int:
    """Return exact integer microseconds since UTC epoch without ``.timestamp()``."""
    return (moment - _EPOCH_UTC) // _ONE_MICROSECOND


def _arrival(record: MemoryRecord) -> tuple[int, int]:
    """Return when *record* was observed and created, to put the newest of equals first."""
    return _epoch_microseconds(record.observed_at), _epoch_microseconds(
        record.created_at
    )


def _any_of(words: Sequence[str]) -> str:
    """Return an FTS5 expression for content with one of *words*, all quoted."""
    quoted = " OR ".join('"' + word.replace('"', '""') + '"' for word in words)
    return f"content : ({quoted})"


def _calibrated_scores(magnitudes: list[float], top_score: float) -> list[float]:
    """Scale BM25 magnitudes linearly below the top match.

    ``m / (m + 1)`` saturates: two strong matches with magnitudes 8 and 16 map
    to 0.89 and 0.94, so BM25's ranking signal nearly vanishes once it is
    fused with the other channels.  The top match keeps its calibrated score
    (abstention thresholds see the same value as before); every other match
    gets ``top_score * m / m_top``, which preserves BM25's relative distances.
    """
    top_magnitude = magnitudes[0] if magnitudes else 0.0
    if top_magnitude <= 0.0:
        return [top_score for _ in magnitudes]
    return [top_score * (magnitude / top_magnitude) for magnitude in magnitudes]


def _normalize_bm25(positive_bm25: float) -> float:
    """Map a non-negative BM25 magnitude monotonically into ``[0.0, 1.0)``."""
    if positive_bm25 <= 0.0:
        return 0.0
    return positive_bm25 / (positive_bm25 + 1.0)


@dataclass(frozen=True, slots=True)
class FTSMatch:
    """One ranked match returned by :class:`ScopedFTSIndex`."""

    memory_id: str
    bm25_raw: float
    score: float
    rank: int

    def __post_init__(self) -> None:
        if not self.memory_id:
            raise ValueError("memory_id must be non-empty")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be between 0 and 1")
        if self.rank < 1:
            raise ValueError("rank must be >= 1")


class ScopedFTSIndex:
    """Rebuildable, exact-scope SQLite FTS5 BM25 index (with BM25 fallback).

    Parameters
    ----------
    scope:
        Mandatory :class:`MemoryScope`.  Every indexed record and every query
        must match this exact scope; foreign scopes raise
        :class:`ExactScopeError`.
    db_path:
        SQLite path for the ephemeral projection (defaults to ``":memory:"``).
    use_fts5:
        ``None`` (default) auto-detects SQLite FTS5 support; ``False`` forces
        the pure-Python Okapi BM25 fallback; ``True`` uses FTS5 if available
        and falls back cleanly if unavailable.
    stopwords:
        Optional custom stop-word set (defaults to :data:`DEFAULT_STOPWORDS`).
    language:
        ``"nordic"`` (or ``"sv"``/``"no"``) links Swedish and Norwegian word
        forms, keeps ``å``, ``ä``, ``ö``, ``æ`` and ``ø`` distinct from ``a``
        and ``o``, and drops Nordic stop-words. The choice only affects this
        index, never what is stored.
    """

    def __init__(
        self,
        scope: MemoryScope,
        *,
        db_path: str | Path = ":memory:",
        use_fts5: bool | None = None,
        stopwords: frozenset[str] | None = None,
        language: str = "default",
    ) -> None:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if not isinstance(language, str) or language not in SEARCH_LANGUAGES:
            raise ValueError(
                f"unsupported language {language!r}; expected one of "
                f"{sorted(SEARCH_LANGUAGES)}"
            )
        self._scope = scope
        self._language = language
        self._nordic = is_nordic(language)
        self._stopwords = (
            language_stopwords(language) if stopwords is None else stopwords
        )
        want_fts5 = (
            fts5_available() if use_fts5 is None else (use_fts5 and fts5_available())
        )
        self._use_fts5 = want_fts5
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        # Fallback in-memory corpus: memory_id -> weighted term frequency
        # (content tokens count 1, keyword tokens KEYWORD_COLUMN_WEIGHT).
        self._fallback_docs: dict[str, dict[str, float]] = {}
        self._fallback_arrival: dict[str, tuple[int, int]] = {}
        self._fallback_lengths: dict[str, float] = {}
        self._doc_count = 0

        if self._use_fts5:
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            try:
                self._init_schema()
            except Exception:
                self.close()
                raise

    @property
    def scope(self) -> MemoryScope:
        return self._scope

    @property
    def language(self) -> str:
        return self._language

    @property
    def stopwords(self) -> frozenset[str]:
        return self._stopwords

    @property
    def backend(self) -> str:
        """Return ``'fts5'`` when using SQLite FTS5 or ``'bm25_fallback'``."""
        return "fts5" if self._use_fts5 else "bm25_fallback"

    @property
    def document_count(self) -> int:
        with self._lock:
            return self._doc_count

    def _require_open_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("ScopedFTSIndex is closed")
        return self._conn

    def _init_schema(self) -> None:
        conn = self._require_open_conn()
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fts_meta (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    scope_key TEXT NOT NULL
                )
                """)
            meta_row = conn.execute(
                "SELECT scope_key FROM fts_meta WHERE id = 1"
            ).fetchone()
            if meta_row is None:
                conn.execute(
                    "INSERT INTO fts_meta (id, scope_key) VALUES (1, ?)",
                    (self._scope.scope_key,),
                )
            elif str(meta_row[0]) != self._scope.scope_key:
                raise ExactScopeError(
                    "persistent FTS5 index belongs to a different scope"
                )

            conn.execute("""
                CREATE TABLE IF NOT EXISTS fts_docs (
                    memory_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    fts_rowid INTEGER
                )
                """)
            cols = {
                str(row[1])
                for row in conn.execute("PRAGMA table_info(fts_docs)").fetchall()
            }
            if "fts_rowid" not in cols:
                conn.execute("ALTER TABLE fts_docs ADD COLUMN fts_rowid INTEGER")

            existing = conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'fts_memories'"
            ).fetchone()
            create_sql = (
                _CREATE_FTS_MEMORIES_NO_DIACRITIC_FOLD
                if self._nordic
                else _CREATE_FTS_MEMORIES
            )
            existing_sql = str(existing[0]) if existing is not None else ""
            # A saved index holds stems, so other rules make it unsearchable.
            stored_stemmer = int(conn.execute("PRAGMA user_version").fetchone()[0])
            needs_rebuild = existing is not None and (
                "observed" not in existing_sql
                or (self._nordic and "remove_diacritics 0" not in existing_sql)
                or (not self._nordic and "remove_diacritics 0" in existing_sql)
                or (self._nordic and stored_stemmer != _NORDIC_STEMMER_VERSION)
            )
            if needs_rebuild:
                self._migrate_keyword_column(
                    conn, create_sql=create_sql, stem_nordic=self._nordic
                )
            else:
                conn.execute(create_sql)
            if self._nordic:
                conn.execute(f"PRAGMA user_version = {_NORDIC_STEMMER_VERSION}")
            count_row = conn.execute("SELECT COUNT(*) FROM fts_docs").fetchone()
            self._doc_count = int(count_row[0]) if count_row is not None else 0

    @staticmethod
    def _migrate_keyword_column(
        conn: sqlite3.Connection,
        *,
        create_sql: str = _CREATE_FTS_MEMORIES,
        stem_nordic: bool = False,
    ) -> None:
        """Recreate a legacy or mismatched-tokenizer ``fts_memories`` atomically.

        Runs in one explicit transaction (SQLite DDL is transactional), so a
        crash leaves either the old layout, which is migrated again on the next
        open, or the complete new one; never an empty index with stale rowids.
        Keywords return on the owner's next ``rebuild()``/``upsert()``.
        """
        if conn.in_transaction:
            conn.commit()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DROP TABLE fts_memories")
            conn.execute(create_sql)
            for memory_id, content in conn.execute(
                "SELECT memory_id, content FROM fts_docs ORDER BY memory_id"
            ).fetchall():
                cur = conn.execute(
                    "INSERT INTO fts_memories (memory_id, content, keywords) "
                    "VALUES (?, ?, '')",
                    (
                        memory_id,
                        _prepare_fts_text(str(content), stem_nordic=stem_nordic),
                    ),
                )
                conn.execute(
                    "UPDATE fts_docs SET fts_rowid = ? WHERE memory_id = ?",
                    (cur.lastrowid, memory_id),
                )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    def _check_scope(self, scope: MemoryScope) -> None:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if scope != self._scope:
            raise ExactScopeError("scope does not match the ScopedFTSIndex scope")

    def _check_record(self, record: MemoryRecord) -> None:
        if not isinstance(record, MemoryRecord):
            raise TypeError("record must be a MemoryRecord")
        if record.scope != self._scope:
            raise ExactScopeError(
                "record scope does not match the ScopedFTSIndex scope"
            )

    def rebuild(
        self, records: Iterable[MemoryRecord], *, historical: bool = False
    ) -> int:
        """Replace all indexed entries from canonical exact-scope *records*.

        Duplicate record IDs are deduplicated deterministically by keeping the
        latest record for each ID.
        """
        validated: list[MemoryRecord] = []
        for record in records:
            self._check_record(record)
            validated.append(record)
        deduped = dedupe_latest_revisions(validated)
        materialized = tuple(
            r for r in deduped.values() if is_retrievable(r, historical=historical)
        )

        with self._lock:
            if self._use_fts5:
                conn = self._require_open_conn()
                with conn:
                    conn.execute("DELETE FROM fts_docs")
                    conn.execute("DELETE FROM fts_memories")
                    doc_rows: list[tuple[str, str, int | None]] = []
                    for record in materialized:
                        indexed_content = _prepare_fts_text(
                            record.content, stem_nordic=self._nordic
                        )
                        indexed_keywords = _prepare_fts_text(
                            _keyword_text(record), stem_nordic=self._nordic
                        )
                        cur = conn.execute(
                            _INSERT_FTS_MEMORY,
                            (
                                record.id,
                                indexed_content,
                                indexed_keywords,
                                *_arrival(record),
                            ),
                        )
                        doc_rows.append((record.id, record.content, cur.lastrowid))
                    conn.executemany(
                        "INSERT INTO fts_docs (memory_id, content, fts_rowid) VALUES (?, ?, ?)",
                        doc_rows,
                    )
            else:
                self._fallback_docs.clear()
                self._fallback_arrival.clear()
                self._fallback_lengths.clear()
                for record in materialized:
                    self._index_fallback(record)

            self._doc_count = len(materialized)
            return self._doc_count

    def upsert(self, record: MemoryRecord, *, historical: bool = False) -> None:
        """Insert or replace one canonical record in the index."""
        self._check_record(record)
        if not is_retrievable(record, historical=historical):
            self.delete(record.id)
            return
        with self._lock:
            if self._use_fts5:
                conn = self._require_open_conn()
                existed = False
                with conn:
                    existing_row = conn.execute(
                        "SELECT fts_rowid FROM fts_docs WHERE memory_id = ?",
                        (record.id,),
                    ).fetchone()
                    existed = existing_row is not None
                    if existed:
                        old_rowid = existing_row[0]
                        if old_rowid is not None:
                            conn.execute(
                                "DELETE FROM fts_memories WHERE rowid = ?",
                                (int(old_rowid),),
                            )
                        else:
                            conn.execute(
                                "DELETE FROM fts_memories WHERE memory_id = ?",
                                (record.id,),
                            )
                    indexed_content = _prepare_fts_text(
                        record.content, stem_nordic=self._nordic
                    )
                    indexed_keywords = _prepare_fts_text(
                        _keyword_text(record), stem_nordic=self._nordic
                    )
                    cur = conn.execute(
                        _INSERT_FTS_MEMORY,
                        (
                            record.id,
                            indexed_content,
                            indexed_keywords,
                            *_arrival(record),
                        ),
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO fts_docs (memory_id, content, fts_rowid) VALUES (?, ?, ?)",
                        (record.id, record.content, cur.lastrowid),
                    )
                if not existed:
                    self._doc_count += 1
            else:
                if record.id not in self._fallback_docs:
                    self._doc_count += 1
                self._index_fallback(record)

    def _index_fallback(self, record: MemoryRecord) -> None:
        """Index content tokens at weight 1 and keyword tokens at the keyword weight."""
        content_tokens = _tokenize(
            record.content, self._stopwords, stem_nordic=self._nordic
        )
        weights: dict[str, float] = {
            token: float(count) for token, count in Counter(content_tokens).items()
        }
        length = float(len(content_tokens))
        keyword_text = _keyword_text(record)
        if keyword_text:
            keyword_tokens = _tokenize(
                keyword_text, self._stopwords, stem_nordic=self._nordic
            )
            for token in keyword_tokens:
                weights[token] = weights.get(token, 0.0) + KEYWORD_COLUMN_WEIGHT
            length += KEYWORD_COLUMN_WEIGHT * len(keyword_tokens)
        self._fallback_docs[record.id] = weights
        self._fallback_arrival[record.id] = _arrival(record)
        self._fallback_lengths[record.id] = length

    def delete(self, memory_id: str) -> None:
        """Remove a memory ID from the projection if present."""
        if not isinstance(memory_id, str) or not memory_id:
            raise ValueError("memory_id must be a non-empty string")
        with self._lock:
            if self._use_fts5:
                conn = self._require_open_conn()
                deleted = False
                with conn:
                    existing_row = conn.execute(
                        "SELECT fts_rowid FROM fts_docs WHERE memory_id = ?",
                        (memory_id,),
                    ).fetchone()
                    if existing_row is not None:
                        conn.execute(
                            "DELETE FROM fts_docs WHERE memory_id = ?", (memory_id,)
                        )
                        old_rowid = existing_row[0]
                        if old_rowid is not None:
                            conn.execute(
                                "DELETE FROM fts_memories WHERE rowid = ?",
                                (int(old_rowid),),
                            )
                        else:
                            conn.execute(
                                "DELETE FROM fts_memories WHERE memory_id = ?",
                                (memory_id,),
                            )
                        deleted = True
                if deleted:
                    self._doc_count = max(0, self._doc_count - 1)
            else:
                if memory_id in self._fallback_docs:
                    del self._fallback_docs[memory_id]
                    del self._fallback_arrival[memory_id]
                    del self._fallback_lengths[memory_id]
                    self._doc_count = max(0, self._doc_count - 1)

    def informative_terms(self, query: str) -> tuple[str, ...]:
        """Return the unique non-stopword terms of *query* as this index stores them.

        Unlike :meth:`search`, a query made only of stop-words yields nothing.
        """
        terms = (
            stem_nordic_token(token) if self._nordic else token
            for token in _tokens(query)
            if token not in self._stopwords
        )
        return tuple(dict.fromkeys(terms))[:_MAX_QUERY_TERMS]

    def lookup_words(self, query: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return ``(words, beginnings)`` for searching text that is not stemmed.

        *words* are the informative query words as written. *beginnings* are what
        every form of a word shares: ``nycklar`` gives ``nyck``, which also begins
        ``nyckel``. They are empty unless this is a Nordic index, and never made
        from a word with a digit, where ``7`` would match every ``7000``.
        """
        words = [
            token
            for token in dict.fromkeys(_tokens(query))
            if token not in self._stopwords
        ][:_MAX_QUERY_TERMS]
        beginnings: dict[str, None] = {}
        for token in words if self._nordic else ():
            if not token.isalpha():
                continue
            stem = stem_nordic_token(token)
            shared = os.path.commonprefix((token, stem))
            if len(stem) >= 4 and stem[-1] in "lr" and stem[-2] not in _NORDIC_VOWELS:
                shared = shared[: len(stem) - 1]
            beginnings[shared if len(shared) >= 2 else token] = None
        return tuple(words), tuple(beginnings)

    def words(self, text: str) -> tuple[str, ...]:
        """Return every word of *text* in order, in the form this index compares.

        A stop-word becomes an empty string, so that distances stay true.
        """
        return tuple(
            ""
            if token in self._stopwords
            else stem_nordic_token(token)
            if self._nordic
            else token
            for token in _tokens(text)
        )

    def document_counts(self, words: Sequence[str]) -> dict[str, int]:
        """Return in how many records each of *words* occurs."""
        with self._lock:
            if not self._use_fts5:
                return {
                    word: sum(1 for doc in self._fallback_docs.values() if word in doc)
                    for word in words
                }
            conn = self._require_open_conn()
            sql = "SELECT COUNT(*) FROM fts_memories WHERE fts_memories MATCH ?"
            return {
                word: int(conn.execute(sql, (_any_of([word]),)).fetchone()[0])
                for word in words
            }

    def documents_with(self, first: Sequence[str], second: Sequence[str]) -> set[str]:
        """Return the ids of records with a word of *first* and one of *second*."""
        if not first or not second:
            return set()
        with self._lock:
            if not self._use_fts5:
                return {
                    key
                    for key, doc in self._fallback_docs.items()
                    if any(w in doc for w in first) and any(w in doc for w in second)
                }
            rows = self._require_open_conn().execute(
                "SELECT memory_id FROM fts_memories WHERE fts_memories MATCH ?",
                (f"{_any_of(first)} AND {_any_of(second)}",),
            )
            return {str(row[0]) for row in rows}

    @contextmanager
    def overlay(self, records: Iterable[MemoryRecord]) -> Iterator[None]:
        """Index *records* for the duration of the block, then restore the index.

        Lets one query rank records outside the warm index with the same BM25
        statistics as the rest, without the result of any later query depending
        on what was asked before. Holds the index lock for the whole block.
        """
        materialized = tuple(records)
        for record in materialized:
            self._check_record(record)
        with self._lock:
            before = self._doc_count
            if not self._use_fts5:
                docs, lengths = dict(self._fallback_docs), dict(self._fallback_lengths)
                arrival = dict(self._fallback_arrival)
                try:
                    for record in materialized:
                        self._index_fallback(record)
                    self._doc_count = len(self._fallback_docs)
                    yield
                finally:
                    self._fallback_docs, self._fallback_lengths = docs, lengths
                    self._fallback_arrival = arrival
                    self._doc_count = before
                return
            conn = self._require_open_conn()
            conn.execute("BEGIN")
            try:
                for record in materialized:
                    conn.execute(
                        _INSERT_FTS_MEMORY,
                        (
                            record.id,
                            _prepare_fts_text(record.content, stem_nordic=self._nordic),
                            _prepare_fts_text(
                                _keyword_text(record), stem_nordic=self._nordic
                            ),
                            *_arrival(record),
                        ),
                    )
                self._doc_count = before + len(materialized)
                yield
            finally:
                conn.rollback()
                self._doc_count = before

    def has_search_words(self, text: str) -> bool:
        """Return whether *text* holds a word that a search looks for."""
        tokens = _tokens(text)
        return any(token not in self.stopwords for token in tokens)

    def search(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 20,
    ) -> tuple[FTSMatch, ...]:
        """Return up to *limit* BM25-ranked matches for *query* in *scope*."""
        self._check_scope(scope)
        if not isinstance(query, str) or not query.strip():
            return ()
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")

        query_tokens = _tokenize(query, self._stopwords, stem_nordic=self._nordic)
        if not query_tokens:
            return ()

        with self._lock:
            if self._doc_count == 0:
                return ()
            if self._use_fts5:
                return self._search_fts5(query_tokens, limit)
            return self._search_fallback(query_tokens, limit)

    def _search_fts5(
        self, query_tokens: tuple[str, ...], limit: int
    ) -> tuple[FTSMatch, ...]:
        conn = self._require_open_conn()
        # Quote every token so FTS5 operators / punctuation never break syntax,
        # and bound unique query terms to prevent query-explosion DoS.
        unique_terms = list(dict.fromkeys(query_tokens))[:_MAX_QUERY_TERMS]
        fts_expr = " OR ".join(
            f'"{term.replace(chr(34), chr(34) * 2)}"' for term in unique_terms
        )
        rows = conn.execute(
            """
            SELECT memory_id, bm25(fts_memories, 0.0, 1.0, ?) AS rank_score
            FROM fts_memories
            WHERE fts_memories MATCH ?
            ORDER BY rank_score ASC, observed DESC, created DESC, memory_id ASC
            LIMIT ?
            """,
            (KEYWORD_COLUMN_WEIGHT, fts_expr, limit),
        ).fetchall()

        matches: list[FTSMatch] = []
        n_terms = max(1, len(unique_terms))
        for idx, (memory_id, raw_bm25) in enumerate(rows, start=1):
            # SQLite FTS5 bm25() returns negative values (more negative = better).
            # When df >= N/2 (or in a 1-document corpus), FTS5 clamps IDF to ~1e-6
            # so raw magnitudes collapse near zero. Scale collapsed magnitudes by
            # the estimated matched-term fraction onto a consistent positive floor
            # so common domain terms do not vanish to ~1e-6 while weak partial
            # overlaps on long multi-term queries are not artificially inflated.
            magnitude = max(0.0, -float(raw_bm25))
            if magnitude < _FTS5_COLLAPSED_THRESHOLD:
                if magnitude > 0.0:
                    est_ratio = min(1.0, magnitude / (1e-6 * n_terms))
                else:
                    est_ratio = 1.0 / n_terms
                norm = max(
                    _normalize_bm25(magnitude),
                    _FTS5_COLLAPSED_FLOOR * (est_ratio**3),
                )
            else:
                norm = _normalize_bm25(magnitude)
            matches.append(
                FTSMatch(
                    memory_id=str(memory_id),
                    bm25_raw=float(raw_bm25),
                    score=norm,
                    rank=idx,
                )
            )
        if matches and -matches[0].bm25_raw >= _FTS5_COLLAPSED_THRESHOLD:
            # Collapsed-IDF scoring (every match below the threshold) keeps its
            # floor logic; otherwise rank by calibrated linear BM25.
            magnitudes = [max(0.0, -match.bm25_raw) for match in matches]
            scaled = _calibrated_scores(magnitudes, matches[0].score)
            matches = [
                replace(match, score=score) for match, score in zip(matches, scaled)
            ]
        return tuple(matches)

    def _search_fallback(
        self, query_tokens: tuple[str, ...], limit: int
    ) -> tuple[FTSMatch, ...]:
        """Pure-Python Okapi BM25 (k1=1.5, b=0.75) fallback."""
        k1 = 1.5
        b = 0.75
        n_docs = len(self._fallback_docs)
        if n_docs == 0:
            return ()
        avg_dl = sum(self._fallback_lengths.values()) / n_docs
        if avg_dl <= 0.0:
            return ()

        unique_terms = tuple(dict.fromkeys(query_tokens))[:_MAX_QUERY_TERMS]
        df: dict[str, int] = {
            term: sum(
                1 for counts in self._fallback_docs.values() if counts.get(term, 0) > 0
            )
            for term in unique_terms
        }

        scored: list[tuple[float, str]] = []
        for memory_id, counts in self._fallback_docs.items():
            dl = self._fallback_lengths[memory_id]
            bm25_val = 0.0
            matched_any = False
            for term in unique_terms:
                tf = counts.get(term, 0)
                if tf <= 0:
                    continue
                matched_any = True
                # Standard Robertson-Sparck Jones IDF with +1 smoothing so
                # single-document and universal terms stay strictly positive.
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                bm25_val += idf * (tf * (k1 + 1.0)) / denom
            if matched_any:
                scored.append((bm25_val, memory_id))

        scored.sort(key=lambda item: item[1])
        scored.sort(
            key=lambda item: (item[0], self._fallback_arrival[item[1]]), reverse=True
        )
        top_hits = scored[:limit]
        scaled = _calibrated_scores(
            [bm25_val for bm25_val, _ in top_hits],
            _normalize_bm25(top_hits[0][0]) if top_hits else 0.0,
        )
        return tuple(
            FTSMatch(
                memory_id=memory_id,
                bm25_raw=-bm25_val,
                score=score,
                rank=idx,
            )
            for idx, ((bm25_val, memory_id), score) in enumerate(
                zip(top_hits, scaled), start=1
            )
        )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> ScopedFTSIndex:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

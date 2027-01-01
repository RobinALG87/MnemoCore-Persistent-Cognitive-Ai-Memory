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
from collections.abc import Callable, Iterable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mnemocore.agent_memory import MemoryRecord, MemoryScope
from mnemocore.agent_memory.recall_keywords import recall_keywords_of
from mnemocore.agent_memory.sqlite_recall import CJK_RE
from mnemocore.agent_memory.stopwords import DEFAULT_STOPWORDS, NORDIC_STOPWORDS
from mnemocore.agent_memory.untrusted import normalize_text

from .contracts import ExactScopeError
from .eligibility import dedupe_latest_revisions, is_retrievable

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_MAX_QUERY_TERMS = 64
_CJK = CJK_RE.pattern.removesuffix("+")
# Between "src/a.py" and the Japanese or Chinese word written right next to it.
_GLUED_RE = re.compile(
    rf"(?<={_CJK})(?=[^\W_])(?!{_CJK})|(?<=[^\W_])(?<!{_CJK})(?={_CJK})"
)
_CJK_PARTS_RE = re.compile(f"{CJK_RE.pattern}|(?:(?!{CJK_RE.pattern}).)+")
# A name written together: a path, file name, identifier, version or id. It starts
# where a word does: trying each letter of a long word would take quadratic time.
_JOINED_RE = re.compile(r"(?<![^\W_])[^\W_]+(?:[_./\\:@-]+[^\W_]+)+", re.UNICODE)
# "well-known" and "e.g" are joined as well, but they are ordinary words.
_ORDINARY_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)+|[^\W\d_](?:\.[^\W\d_])+")
_MAX_COMPOUNDS = 8
_FTS5_COLLAPSED_THRESHOLD = 1e-4
_FTS5_COLLAPSED_FLOOR = 0.25
# BM25 column weight of write-time recall keywords relative to the content
# column (1.0). Keywords bridge vocabulary gaps but are a weaker signal than
# the text itself, so a content match always outranks an equal keyword match.
KEYWORD_COLUMN_WEIGHT = 0.5
# Weight and candidate cap for the query-side singular/plural supplement
# (non-Nordic English queries only; Nordic queries already use stem_nordic_token).
PLURAL_VARIANT_WEIGHT = 0.75
_PLURAL_VARIANT_LIMIT = 80
_CREATE_SAVED_FTS = """
    CREATE VIRTUAL TABLE IF NOT EXISTS fts_memories
    USING fts5(
        memory_id UNINDEXED,
        content,
        keywords,
        observed UNINDEXED,
        created UNINDEXED,
        tokenize='{tokenizer}'
    )
"""
#: Search profiles. ``sv``, ``no`` and ``nordic`` are the same profile, and so are
#: ``en`` and ``default``.
SEARCH_LANGUAGES = ("default", "en", "nordic", "no", "sv")
_NORDIC_LANGUAGES = frozenset({"nordic", "sv", "no"})
#: Raise when words are split or stemmed in another way, so saved indexes are
#: built again. Indexes from before this number existed count as 0.
_INDEX_TEXT_VERSION = 5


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
_CONTENTLESS_DELETE_AVAILABLE: bool | None = None


def _contentless_delete_available() -> bool:
    """Return True if the linked SQLite FTS5 supports ``contentless_delete=1``."""
    global _CONTENTLESS_DELETE_AVAILABLE
    if _CONTENTLESS_DELETE_AVAILABLE is None:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(":memory:")
            conn.execute(
                "CREATE VIRTUAL TABLE _fts5_cd_probe USING fts5("
                "content, content='', contentless_delete=1)"
            )
            _CONTENTLESS_DELETE_AVAILABLE = True
        except sqlite3.OperationalError:
            _CONTENTLESS_DELETE_AVAILABLE = False
        finally:
            if conn is not None:
                conn.close()
    return _CONTENTLESS_DELETE_AVAILABLE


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


def _pairs(run: re.Match[str]) -> str:
    """Write a run of Japanese or Chinese as overlapping pairs of characters.

    These languages put no space between words, so a whole run is one long word
    that a search finds only when it repeats the run exactly.
    """
    text = run.group()
    last = max(1, len(text) - 1)
    return f" {' '.join(text[i : i + 2] for i in range(last))} "


def _tokens(text: str) -> list[str]:
    """Return the lowercased words of *text*, Japanese and Chinese as pairs.

    ``o`` followed by a separate mark is the letter ``ö``, not the end of a word.
    """
    if not text.isascii():
        text = CJK_RE.sub(_pairs, normalize_text("NFC", text))
    return _TOKEN_RE.findall(text.casefold())


def _token_starts(text: str) -> list[int]:
    """Return where each word of :func:`_tokens` starts in the composed *text*."""
    if text.isascii():
        return [word.start() for word in _TOKEN_RE.finditer(text)]
    starts: list[int] = []
    for word in _TOKEN_RE.finditer(text):
        at = word.start()
        for part in _CJK_PARTS_RE.findall(word.group()):
            step = 1 if CJK_RE.match(part) else 0  # Each pair starts one further.
            starts.extend(at + step * i for i in range(len(_tokens(part))))
            at += len(part)
    return starts


def _compounds(text: str, stopwords: frozenset[str]) -> dict[tuple[str, ...], str]:
    """Return the words of each name in *text* that is written together, and the name.

    ``src/billing.py`` gives ``src billing py`` and ``billing py``. A memory about
    that file has these words side by side, one about billing does not.
    """
    if not text.isascii():
        text = _GLUED_RE.sub(" ", normalize_text("NFC", text))
    names: dict[tuple[str, ...], str] = {}
    for match in _JOINED_RE.finditer(text):
        name = match.group()
        for part in (name, *re.split(r"[/\\]+", name)):
            words = tuple(_tokens(part))
            if (
                1 < len(words) <= _MAX_QUERY_TERMS
                and not _ORDINARY_RE.fullmatch(part)
                and not stopwords.issuperset(words)
            ):
                names.setdefault(words, part)
                if len(names) == _MAX_COMPOUNDS:
                    return names
    return names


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

    For default/English mode, composes marks, folds ``ß``/``ẞ`` to ``ss`` and
    splits Japanese and Chinese to match :func:`_tokens`, since SQLite FTS5
    ``unicode61`` does none of it.
    """
    if not text:
        return text
    if not stem_nordic:
        if text.isascii():
            return text
        text = normalize_text("NFC", text).replace("ß", "ss").replace("ẞ", "ss")
        return CJK_RE.sub(_pairs, text)
    tokens = _tokens(text)
    if not tokens:
        return text
    return " ".join(stem_nordic_token(tok) for tok in tokens)


def _keyword_text(record: MemoryRecord) -> str:
    """Indexed keyword text for *record* (empty when it has none or invalid ones)."""
    return " ".join(recall_keywords_of(record.metadata)) if record.metadata else ""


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


def _conservative_plural_variants(term: str) -> tuple[str, ...]:
    """Return conservative regular English singular/plural forms of *term*.

    Skips short words (``len < 4``) and non-alphabetic tokens (code identifiers,
    numbers, hyphenated tokens) so technical terms are never mangled. Guards
    ``-ies``/``-ses``/``-sses``/``-zes`` endings to avoid common English and
    technical false friends (``cases``/``cas``, ``tries``/``trie``,
    ``passes``/``passe``, ``clauses``/``claus``, ``sizes``/``siz``) while
    retaining regular forms such as ``databases``, ``caches``, ``movies``,
    ``classes``, ``statuses``, ``buses``, and ``boxes``.
    """
    if len(term) < 4 or not term.isalpha():
        return (term,)
    out = [term]
    if term.endswith("ies") and len(term) >= 5:
        out.append(term[:-3] + "y")
        if len(term) >= 6:
            out.append(term[:-1])
    elif term.endswith("sses") and len(term) >= 6:
        out.append(term[:-2])
    elif term.endswith("ses") and len(term) >= 5:
        if (
            (term.endswith("uses") and len(term) >= 6 and not term.endswith("auses"))
            or (term.endswith(("iases", "ises")) and len(term) >= 6)
            or term in ("buses", "gases")
        ):
            out += [term[:-2], term[:-1]]
        else:
            out.append(term[:-1])
    elif term.endswith(("xes", "zes", "ches", "shes")) and len(term) >= 5:
        if term.endswith("zes") and len(term) == 5:
            out.append(term[:-1])
        else:
            out += [term[:-2], term[:-1]]
    elif (
        term.endswith("s") and not term.endswith(("ss", "us", "is")) and len(term) >= 4
    ):
        out.append(term[:-1])
    else:
        if term.endswith("y") and len(term) >= 4 and term[-2] not in "aeiou":
            out.append(term[:-1] + "ies")
        elif term.endswith(("s", "x", "z", "ch", "sh")):
            out.append(term + "es")
        else:
            out.append(term + "s")
    return tuple(dict.fromkeys(out))


def _plural_variant_groups(
    unique_terms: Sequence[str],
) -> tuple[dict[str, tuple[str, ...]], list[str]]:
    """Map each exact query term to novel non-stopword plural variants."""
    q_set = frozenset(unique_terms)
    exact_to_vars: dict[str, tuple[str, ...]] = {}
    var_terms: list[str] = []
    for term in unique_terms:
        only = tuple(
            v
            for v in _conservative_plural_variants(term)
            if v != term and v not in q_set and v not in DEFAULT_STOPWORDS
        )
        if only:
            exact_to_vars[term] = only
            var_terms.extend(only)
    return exact_to_vars, list(dict.fromkeys(var_terms))[:_MAX_QUERY_TERMS]


def _novel_variant_fraction(
    doc_tokens: AbstractSet[str],
    exact_to_vars: dict[str, tuple[str, ...]],
) -> float:
    """Return fraction of matched plural variants whose exact form is absent in *doc_tokens*."""
    new_v = 0
    tot_v = 0
    for exact_t, variants in exact_to_vars.items():
        if any(v in doc_tokens for v in variants):
            tot_v += 1
            if exact_t not in doc_tokens:
                new_v += 1
    if new_v == 0 or tot_v == 0:
        return 0.0
    return new_v / tot_v


def _quoted(terms: Iterable[str]) -> str:
    """Return an FTS5 expression for any of *terms*, none of them read as syntax."""
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


def _any_of(words: Sequence[str]) -> str:
    """Return an FTS5 expression for content with one of *words*."""
    return f"content : ({_quoted(words)})"


def _calibrated_scores(magnitudes: Sequence[float]) -> list[float]:
    """Scale BM25 magnitudes linearly below the top match.

    ``m / (m + 1)`` saturates: two strong matches with magnitudes 8 and 16 map
    to 0.89 and 0.94, so BM25's ranking signal nearly vanishes once it is
    fused with the other channels.  The top match keeps its calibrated score
    (abstention thresholds see the same value as before); every other match
    gets ``top_score * m / m_top``, which preserves BM25's relative distances.
    """
    top = magnitudes[0] if magnitudes else 0.0
    if top <= 0.0:
        return [0.0 for _ in magnitudes]
    return [_normalize_bm25(top) * (magnitude / top) for magnitude in magnitudes]


def _normalize_bm25(positive_bm25: float) -> float:
    """Map a non-negative BM25 magnitude monotonically into ``[0.0, 1.0)``."""
    if positive_bm25 <= 0.0:
        return 0.0
    return positive_bm25 / (positive_bm25 + 1.0)


def _collapsed_score(magnitude: float, terms: int) -> float:
    """Score a match on words that most records hold, which BM25 puts near zero."""
    share = magnitude / (1e-6 * terms) if magnitude > 0.0 else 1.0 / terms
    return max(_normalize_bm25(magnitude), _FTS5_COLLAPSED_FLOOR * min(1.0, share) ** 3)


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


def _as_matches(
    ranked: Sequence[tuple[str, float]], scores: Sequence[float]
) -> tuple[FTSMatch, ...]:
    """Number the ``(memory_id, bm25_raw)`` of *ranked* from the best one."""
    return tuple(
        FTSMatch(memory_id=memory_id, bm25_raw=raw, score=score, rank=rank)
        for rank, ((memory_id, raw), score) in enumerate(zip(ranked, scores), start=1)
    )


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
        contentless: bool = False,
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
        self._tokenizer = f"unicode61{' remove_diacritics 0' if self._nordic else ''}"
        self._use_fts5 = use_fts5 is not False and fts5_available()
        self._is_memory = str(db_path) == ":memory:"
        self._use_contentless = (
            bool(contentless)
            and self._use_fts5
            and self._is_memory
            and _contentless_delete_available()
        )
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        # Ephemeral :memory: FTS5 metadata maps (skips fts_docs table + row reads).
        self._rowid_meta: dict[int, tuple[str, int, int]] = {}
        self._id_to_rowid: dict[str, int] = {}
        self._mem_content: dict[str, str] = {}
        self._next_rowid: int = 1
        # Fallback in-memory corpus: memory_id -> weighted term frequency
        # (content tokens count 1, keyword tokens KEYWORD_COLUMN_WEIGHT).
        self._fallback_docs: dict[str, dict[str, float]] = {}
        self._fallback_arrival: dict[str, tuple[int, int, str, str]] = {}
        self._fallback_lengths: dict[str, float] = {}
        self._doc_count = 0

        if self._use_fts5:
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            try:
                if self._is_memory:
                    self._init_memory_schema()
                else:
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

    def _init_memory_schema(self) -> None:
        conn = self._require_open_conn()
        storage = "content='', contentless_delete=1, " if self._use_contentless else ""
        with conn:
            conn.execute(
                "CREATE VIRTUAL TABLE fts_memories USING fts5("
                f"content, keywords, {storage}tokenize='{self._tokenizer}')"
            )
            conn.execute(
                "INSERT INTO fts_memories(fts_memories, rank) "
                f"VALUES('rank', 'bm25(1.0, {KEYWORD_COLUMN_WEIGHT})')"
            )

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
            # A saved index holds split and stemmed words, so other rules make
            # it unsearchable.
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if existing is None:
                conn.execute(_CREATE_SAVED_FTS.format(tokenizer=self._tokenizer))
            elif (
                version != _INDEX_TEXT_VERSION
                or f"'{self._tokenizer}'" not in existing[0]
            ):
                self._build_saved_index_again(conn)
            if version != _INDEX_TEXT_VERSION:
                conn.execute(f"PRAGMA user_version = {_INDEX_TEXT_VERSION}")
            count_row = conn.execute("SELECT COUNT(*) FROM fts_docs").fetchone()
            self._doc_count = int(count_row[0]) if count_row is not None else 0

    def _build_saved_index_again(self, conn: sqlite3.Connection) -> None:
        """Write the words of a saved index anew, by the rules of this version.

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
            conn.execute(_CREATE_SAVED_FTS.format(tokenizer=self._tokenizer))
            for memory_id, content in conn.execute(
                "SELECT memory_id, content FROM fts_docs ORDER BY memory_id"
            ).fetchall():
                cur = conn.execute(
                    "INSERT INTO fts_memories (memory_id, content, keywords) "
                    "VALUES (?, ?, '')",
                    (memory_id, _prepare_fts_text(content, stem_nordic=self._nordic)),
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
        validated = list(records)
        for record in validated:
            self._check_record(record)
        kept = [
            record
            for record in dedupe_latest_revisions(validated).values()
            if is_retrievable(record, historical=historical)
        ]
        with self._lock:
            if not self._use_fts5:
                self._fallback_docs.clear()
                self._fallback_arrival.clear()
                self._fallback_lengths.clear()
                for record in kept:
                    self._index_fallback(record)
                self._doc_count = len(kept)
                return self._doc_count
            conn = self._require_open_conn()
            with conn:
                if not self._is_memory:
                    conn.execute("DELETE FROM fts_docs")
                    conn.execute("DELETE FROM fts_memories")
                elif self._next_rowid > 1:
                    conn.execute("DROP TABLE fts_memories")
                    self._init_memory_schema()
                    self._rowid_meta, self._id_to_rowid, self._mem_content = {}, {}, {}
                    self._next_rowid = 1
                for record in kept:
                    self._add(conn, record)
            self._id_to_rowid = {
                memory_id: rowid for rowid, (memory_id, *_) in self._rowid_meta.items()
            }
            self._doc_count = len(kept)
            return self._doc_count

    def _add(self, conn: sqlite3.Connection, record: MemoryRecord) -> None:
        """Write one record, which the index does not hold, to SQLite."""
        content = _prepare_fts_text(record.content, stem_nordic=self._nordic)
        keywords = _prepare_fts_text(_keyword_text(record), stem_nordic=self._nordic)
        if self._is_memory:
            conn.execute(
                "INSERT INTO fts_memories (rowid, content, keywords) VALUES (?, ?, ?)",
                (self._next_rowid, content, keywords),
            )
            self._rowid_meta[self._next_rowid] = (record.id, *_arrival(record))
            self._mem_content[record.id] = record.content
            self._next_rowid += 1
            return
        cur = conn.execute(
            "INSERT INTO fts_memories (memory_id, content, keywords, observed, created) "
            "VALUES (?, ?, ?, ?, ?)",
            (record.id, content, keywords, *_arrival(record)),
        )
        conn.execute(
            "INSERT OR REPLACE INTO fts_docs (memory_id, content, fts_rowid) "
            "VALUES (?, ?, ?)",
            (record.id, record.content, cur.lastrowid),
        )

    def _drop(self, conn: sqlite3.Connection, memory_id: str) -> bool:
        """Take one record out of SQLite, and return whether it was there."""
        if self._is_memory:
            rowid = self._id_to_rowid.pop(memory_id, None)
            if rowid is None:
                return False
            conn.execute("DELETE FROM fts_memories WHERE rowid = ?", (rowid,))
            del self._rowid_meta[rowid], self._mem_content[memory_id]
            return True
        row = conn.execute(
            "SELECT fts_rowid FROM fts_docs WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if row is None:
            return False
        conn.execute("DELETE FROM fts_memories WHERE rowid = ?", row)
        conn.execute("DELETE FROM fts_docs WHERE memory_id = ?", (memory_id,))
        return True

    def upsert(self, record: MemoryRecord, *, historical: bool = False) -> None:
        """Insert or replace one canonical record in the index."""
        self._check_record(record)
        if not is_retrievable(record, historical=historical):
            self.delete(record.id)
            return
        with self._lock:
            if self._use_fts5:
                conn = self._require_open_conn()
                with conn:
                    known = self._drop(conn, record.id)
                    self._add(conn, record)
                if self._is_memory:
                    self._id_to_rowid[record.id] = self._next_rowid - 1
            else:
                known = record.id in self._fallback_docs
                self._index_fallback(record)
            self._doc_count += not known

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
        self._fallback_arrival[record.id] = (
            *_arrival(record),
            record.content,
            keyword_text,
        )
        self._fallback_lengths[record.id] = length

    def delete(self, memory_id: str) -> None:
        """Remove a memory ID from the projection if present."""
        if not isinstance(memory_id, str) or not memory_id:
            raise ValueError("memory_id must be a non-empty string")
        with self._lock:
            if self._use_fts5:
                conn = self._require_open_conn()
                with conn:
                    known = self._drop(conn, memory_id)
            else:
                known = self._fallback_docs.pop(memory_id, None) is not None
                self._fallback_arrival.pop(memory_id, None)
                self._fallback_lengths.pop(memory_id, None)
            self._doc_count -= known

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

    def lookup_phrases(self, query: str) -> tuple[str, ...]:
        """Return the names in *query* as words in a row, for the same search."""
        return tuple(" ".join(words) for words in _compounds(query, self._stopwords))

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
            column = "rowid" if self._is_memory else "memory_id"
            rows = self._require_open_conn().execute(
                f"SELECT {column} FROM fts_memories WHERE fts_memories MATCH ?",
                (f"{_any_of(first)} AND {_any_of(second)}",),
            )
            if self._is_memory:
                return {self._rowid_meta[rowid][0] for (rowid,) in rows}
            return {memory_id for (memory_id,) in rows}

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
            first = self._next_rowid
            hidden = {
                record.id: self._mem_content[record.id]
                for record in materialized
                if record.id in self._mem_content
            }
            conn.execute("BEGIN")
            try:
                for record in materialized:
                    self._add(conn, record)
                self._doc_count = before + len(materialized)
                yield
            finally:
                conn.rollback()
                for rowid in range(first, self._next_rowid):
                    self._mem_content.pop(self._rowid_meta.pop(rowid)[0], None)
                self._mem_content.update(hidden)
                self._next_rowid = first
                self._doc_count = before

    def has_search_words(self, text: str) -> bool:
        """Return whether *text* holds a word that a search looks for."""
        return any(token not in self._stopwords for token in _tokens(text))

    def search(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 20,
        token_sets: Callable[[str], AbstractSet[str] | None] | None = None,
    ) -> tuple[FTSMatch, ...]:
        """Return up to *limit* BM25-ranked matches for *query* in *scope*.

        When *token_sets* is supplied (mapping ``memory_id`` to its cached
        lowercased token set), the non-Nordic singular/plural query supplement
        reuses those sets without reading document text back from SQLite.
        """
        self._check_scope(scope)
        if not isinstance(query, str) or not query.strip():
            return ()
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")

        query_tokens = _tokenize(query, self._stopwords, stem_nordic=self._nordic)
        if not query_tokens:
            return ()
        phrases = [
            " ".join(map(stem_nordic_token, words) if self._nordic else words)
            for words in _compounds(query, self._stopwords)
        ]

        with self._lock:
            if self._doc_count == 0:
                return ()
            if self._use_fts5:
                return self._search_fts5(
                    query_tokens, phrases, limit, token_sets=token_sets
                )
            return self._search_fallback(query_tokens, phrases, limit)

    def _resolve_doc_tokens_for_variants(
        self,
        conn: sqlite3.Connection,
        memory_ids: Sequence[str],
        token_sets: Callable[[str], AbstractSet[str] | None] | None,
    ) -> dict[str, AbstractSet[str]]:
        resolved: dict[str, AbstractSet[str]] = {}
        missing: list[str] = []
        for memory_id in memory_ids:
            known = token_sets(memory_id) if token_sets is not None else None
            if known is None:
                missing.append(memory_id)
            else:
                resolved[memory_id] = known
        contents = self._mem_content
        if missing and not self._is_memory:
            marks = ",".join("?" * len(missing))
            contents = dict(
                conn.execute(
                    f"SELECT memory_id, content FROM fts_docs WHERE memory_id IN ({marks})",
                    missing,
                )
            )
        for memory_id in missing:
            if memory_id in contents:
                resolved[memory_id] = frozenset(_tokens(contents[memory_id]))
        return resolved

    def _query_fts5_ranked(
        self, conn: sqlite3.Connection, fts_expr: str, limit: int
    ) -> list[tuple[str, float, int, int]]:
        """Run one FTS5 BM25 query returning ``(memory_id, bm25_raw, obs, crt)``."""
        if not self._is_memory:
            raw_rows = conn.execute(
                """
                SELECT memory_id, bm25(fts_memories, 0.0, 1.0, ?) AS rank_score,
                       observed, created
                FROM fts_memories
                WHERE fts_memories MATCH ?
                ORDER BY rank_score ASC, observed DESC, created DESC, content ASC, memory_id ASC
                LIMIT ?
                """,
                (KEYWORD_COLUMN_WEIGHT, fts_expr, limit),
            ).fetchall()
            return [
                (str(mid), float(score), int(obs or 0), int(crt or 0))
                for mid, score, obs, crt in raw_rows
            ]

        # Fast :memory: path: use FTS5's built-in `rank` ordering without
        # reading content rows, then apply exact tie-breaks in Python.
        window = limit + 32
        raw = conn.execute(
            "SELECT rowid, rank FROM fts_memories "
            "WHERE fts_memories MATCH ? ORDER BY rank LIMIT ?",
            (fts_expr, window),
        ).fetchall()
        if not raw:
            return []
        if len(raw) == window and raw[limit - 1][1] == raw[-1][1]:
            # Exact boundary tie expansion: fetch every row tied at cutoff rank.
            cutoff = raw[limit - 1][1]
            raw = conn.execute(
                "SELECT rowid, rank FROM fts_memories "
                "WHERE fts_memories MATCH ? AND rank <= ? ORDER BY rank",
                (fts_expr, cutoff),
            ).fetchall()
        meta = self._rowid_meta
        enriched = [
            (float(rval), -meta[int(rid)][1], -meta[int(rid)][2], meta[int(rid)][0])
            for rid, rval in raw
        ]
        enriched.sort(key=lambda hit: (*hit[:3], self._mem_content[hit[3]], hit[3]))
        return [
            (mid, rval, -neg_obs, -neg_crt)
            for rval, neg_obs, neg_crt, mid in enriched[:limit]
        ]

    def _search_fts5(
        self,
        query_tokens: tuple[str, ...],
        phrases: Sequence[str],
        limit: int,
        *,
        token_sets: Callable[[str], AbstractSet[str] | None] | None = None,
    ) -> tuple[FTSMatch, ...]:
        conn = self._require_open_conn()
        # Bound the query terms to prevent query-explosion DoS.
        unique_terms = list(dict.fromkeys(query_tokens))[:_MAX_QUERY_TERMS]
        rows = self._query_fts5_ranked(conn, _quoted((*unique_terms, *phrases)), limit)

        var_rows: list[tuple[str, float, int, int]] = []
        exact_to_vars, var_terms = self._plural_variants(unique_terms)
        if var_terms:
            var_rows = self._query_fts5_ranked(
                conn, _quoted(var_terms), min(limit, _PLURAL_VARIANT_LIMIT)
            )

        ranked = [(memory_id, raw) for memory_id, raw, *_ in rows]
        if var_rows:
            arrivals = {row[0]: row[2:] for row in (*rows, *var_rows)}
            magnitudes = {memory_id: max(0.0, -raw) for memory_id, raw in ranked}
            doc_tokens = self._resolve_doc_tokens_for_variants(
                conn, [row[0] for row in var_rows], token_sets
            )
            for memory_id, raw, *_ in var_rows:
                novel = _novel_variant_fraction(
                    doc_tokens.get(memory_id, frozenset()), exact_to_vars
                )
                if raw < 0.0 < novel:
                    magnitudes[memory_id] = (
                        magnitudes.get(memory_id, 0.0)
                        + PLURAL_VARIANT_WEIGHT * -raw * novel
                    )

            def order(memory_id: str) -> tuple[float, int, int, str, str]:
                observed, created = arrivals[memory_id]
                content = self._mem_content.get(memory_id, "")
                return -magnitudes[memory_id], -observed, -created, content, memory_id

            best = sorted(magnitudes, key=order)[:limit]
            ranked = [(memory_id, -magnitudes[memory_id]) for memory_id in best]
        if not ranked:
            return ()
        found = [max(0.0, -raw) for _, raw in ranked]
        if found[0] >= _FTS5_COLLAPSED_THRESHOLD:
            return _as_matches(ranked, _calibrated_scores(found))
        terms = len(unique_terms)
        return _as_matches(ranked, [_collapsed_score(m, terms) for m in found])

    def _plural_variants(
        self, terms: Sequence[str]
    ) -> tuple[dict[str, tuple[str, ...]], list[str]]:
        """Return the other number of English *terms*; Nordic stems have none."""
        return ({}, []) if self._nordic else _plural_variant_groups(terms)

    def _fallback_phrase_counts(
        self, phrase: str, query_tokens: AbstractSet[str]
    ) -> dict[str, float]:
        """Return how often each record has the words of *phrase* in a row."""
        # Stop-words are not counted in a record, so only the rest can rule it out.
        needed = query_tokens & frozenset(phrase.split())
        # Two spaces between words, so that neighbours never share one.
        wanted = f" {phrase.replace(' ', '  ')} "
        counts: dict[str, float] = {}
        for memory_id, weights in self._fallback_docs.items():
            if not all(word in weights for word in needed):
                continue
            *_, content, keywords = self._fallback_arrival[memory_id]
            total = 0.0
            for text, weight in ((content, 1.0), (keywords, KEYWORD_COLUMN_WEIGHT)):
                words = _tokens(text)
                if self._nordic:
                    words = [stem_nordic_token(word) for word in words]
                total += weight * f" {'  '.join(words)} ".count(wanted)
            if total:
                counts[memory_id] = total
        return counts

    def _search_fallback(
        self, query_tokens: tuple[str, ...], phrases: Sequence[str], limit: int
    ) -> tuple[FTSMatch, ...]:
        """Pure-Python Okapi BM25 (k1=1.5, b=0.75) fallback."""
        n_docs = len(self._fallback_docs)
        avg_dl = sum(self._fallback_lengths.values()) / n_docs
        if avg_dl <= 0.0:
            return ()

        unique_terms = tuple(dict.fromkeys(query_tokens))[:_MAX_QUERY_TERMS]
        exact_to_vars, var_terms = self._plural_variants(unique_terms)
        found_in = {
            term: sum(term in counts for counts in self._fallback_docs.values())
            for term in (*unique_terms, *var_terms)
        }
        phrase_counts = [
            self._fallback_phrase_counts(phrase, frozenset(query_tokens))
            for phrase in phrases
        ]

        def bm25(met: Iterable[tuple[float, int]], length: float) -> float:
            """Sum over *met*: how often a term is in a record, and in how many."""
            k1, b = 1.5, 0.75
            total = 0.0
            for tf, records in met:
                # Standard Robertson-Sparck Jones IDF with +1 smoothing so
                # single-document and universal terms stay strictly positive.
                idf = math.log(1.0 + (n_docs - records + 0.5) / (records + 0.5))
                denom = tf + k1 * (1.0 - b + b * (length / avg_dl))
                total += idf * (tf * (k1 + 1.0)) / denom
            return total

        scored: list[tuple[str, float]] = []
        for memory_id, counts in self._fallback_docs.items():
            length = self._fallback_lengths[memory_id]
            met = [(counts[t], found_in[t]) for t in unique_terms if t in counts]
            met += [(f[memory_id], len(f)) for f in phrase_counts if memory_id in f]
            score = bm25(met, length)
            variants = [(counts[t], found_in[t]) for t in var_terms if t in counts]
            if variants:
                score += (
                    PLURAL_VARIANT_WEIGHT
                    * bm25(variants, length)
                    * _novel_variant_fraction(counts.keys(), exact_to_vars)
                )
            if score > 0.0:
                scored.append((memory_id, -score))

        def rank(item: tuple[str, float]) -> tuple[float, int, int, str, str]:
            memory_id, raw = item
            observed, created, content, _ = self._fallback_arrival[memory_id]
            return raw, -observed, -created, content, memory_id

        scored.sort(key=rank)
        top = scored[:limit]
        return _as_matches(top, _calibrated_scores([-raw for _, raw in top]))

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            self._rowid_meta.clear()
            self._id_to_rowid.clear()
            self._mem_content.clear()

    def __enter__(self) -> ScopedFTSIndex:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

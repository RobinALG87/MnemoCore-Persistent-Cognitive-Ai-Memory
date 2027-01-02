"""Names that are written together, and text without spaces between its words.

Both are searched in three places: the in-memory FTS5 index, the index in plain
Python for a SQLite without FTS5, and the store's own table for the memories that a
large scope leaves outside the in-memory index.
"""

from __future__ import annotations

import sqlite3
import time
import unicodedata
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryWrite,
    SyncAgentMemory,
    sqlite_recall,
)
from mnemocore.hybrid import ScopedFTSIndex, SyncHybridMemoryRuntime
from mnemocore.hybrid.fts_index import _MAX_COMPOUNDS, _compounds, _tokens
from mnemocore.hybrid.snippets import (
    _iter_marked_tokens,
    excerpt,
    focus_passages,
    share_passages,
)

SCOPE = MemoryScope(user_id="u", agent_id="a")
START = datetime(2026, 1, 1, tzinfo=timezone.utc)
BUDGET = 4

Search = Callable[..., list[str]]


def _record(number: int, content: str) -> MemoryRecord:
    when = START + timedelta(hours=number)
    return MemoryRecord(
        id=f"m{number:03}",
        scope=SCOPE,
        content=content,
        kind=MemoryKind.FACT,
        created_at=when,
        updated_at=when,
        valid_from=when,
    )


def _in_memory(use_fts5: bool) -> Search:
    def search(contents: list[str], query: str, language: str = "default") -> list[str]:
        records = [_record(number, text) for number, text in enumerate(contents)]
        with ScopedFTSIndex(SCOPE, use_fts5=use_fts5, language=language) as index:
            index.rebuild(records)
            return [
                contents[int(match.memory_id[1:])]
                for match in index.search(SCOPE, query, limit=len(contents))
            ]

    return search


@pytest.fixture(params=["fts5", "plain python", "stored"])
def search(request: pytest.FixtureRequest, tmp_path: Path) -> Search:
    """Search *contents* in one of the three places, best match first."""
    if request.param != "stored":
        return _in_memory(request.param == "fts5")

    def stored(contents: list[str], query: str, language: str = "default") -> list[str]:
        filler = [f"Routine entry number {number}." for number in range(BUDGET)]
        db = tmp_path / "memory.db"
        with SyncAgentMemory.open(db, scope=SCOPE) as memory:
            for texts in (contents, filler):  # The newest ones are the filler.
                memory.remember_many(
                    [
                        MemoryWrite(content=text, kind=MemoryKind.FACT, confidence=1.0)
                        for text in texts
                    ]
                )
        with SyncHybridMemoryRuntime.open(
            db, scope=SCOPE, candidate_budget=BUDGET, language=language
        ) as runtime:
            hits = runtime.recall(SCOPE, query, limit=len(contents))
            assert runtime.last_retrieval_observability.pool_truncated
        return [hit.memory.content for hit in hits if hit.memory.content in contents]

    return stored


# --- Names written together --------------------------------------------------

ABOUT_BILLING = "Changed the retry in src/billing.py to five attempts."
# Each holds the words of the name more often than the memory about the file.
NEAR_MISSES = [
    "Billing runs in py 3.12, billing likes py, and src holds no billing of py.",
    "The src of billing is billing in py, said the billing team about py and src.",
]


@pytest.mark.parametrize(
    "name", ["src/billing.py", "billing.py", "src\\billing.py", "Billing.PY"]
)
def test_a_file_name_finds_the_memory_that_has_it(search: Search, name: str) -> None:
    found = search([ABOUT_BILLING, *NEAR_MISSES], f"what did we change in {name}?")

    assert found[0] == ABOUT_BILLING


@pytest.mark.parametrize(
    ("right", "wrong", "query"),
    [
        ("Pinned to 3.11.4 for now.", "Of 4 runs, 11 took 3.", "why 3.11.4"),
        ("max_retry_count is 7.", "Count 7: max one retry, max.", "max_retry_count"),
        ("Ticket ABC-1234 is closed.", "1234 rows in table ABC.", "what is ABC-1234"),
        ("Ask ops@example for it.", "Example of ops, ops.", "who is ops@example"),
    ],
)
def test_other_names_are_looked_for_as_written(
    search: Search, right: str, wrong: str, query: str
) -> None:
    assert search([right, wrong], query)[0] == right


def test_a_name_still_finds_memories_that_have_only_its_words(search: Search) -> None:
    assert search(["The billing job is written in Python."], "src/billing.py")


def test_a_name_works_in_the_nordic_profile(search: Search) -> None:
    right = "Ändrade fakturor_utskick.py så att den väntar."
    wrong = "Fakturor: utskick av fakturor, utskicken görs i py."

    assert search([right, wrong], "fakturor_utskick.py", "nordic")[0] == right


@pytest.mark.parametrize(
    "query", ["src/billing.pyの変更は?", "请问src/billing.py改了什么？"]
)
def test_a_name_is_found_in_a_question_without_spaces(
    search: Search, query: str
) -> None:
    assert search([ABOUT_BILLING, *NEAR_MISSES], query)[0] == ABOUT_BILLING


@pytest.mark.parametrize("language", ["default", "nordic"])
@pytest.mark.parametrize(
    ("name", "its_words"),
    [
        (
            "src/billing.py",
            "The src tree holds billing. Some py of billing is in src. ",
        ),
        ("max_retry_count", "The max count of a retry is a retry count with a max. "),
        ("ops@example", "The example of ops is an ops example. "),
        ("3.11.4", "Of 3 cars, 11 had 4 doors and 3 had 11 seats. 4 more came. "),
        ("src/请求.py", "The src has 请求 in py. Most py of 请求 is src. "),
    ],
)
def test_the_passage_shows_where_the_name_stands(
    name: str, its_words: str, language: str
) -> None:
    filler = "The nightly job copies the files and writes one line to the log. "
    around = its_words * 6 + filler * 6
    for written in (f"In {name.upper()} we set", f"在{name}里 we set"):
        text = f"{around}{written} KEY77 on friday. {around}"
        query = f"what did we change in {name}?"
        other = filler * 30
        spans, _ = focus_passages(text, query, 600, language=language)
        for shown in (
            excerpt(text, [query], 300, language=language),
            share_passages([text, other], [query], 900, language=language)[0],
            " ".join(text[start:end] for start, end in spans),
        ):
            assert "KEY77" in shown


def _names(text: str) -> list[str]:
    return [" ".join(words) for words in _compounds(text, frozenset({"the", "of"}))]


def test_a_path_is_looked_for_whole_and_by_its_parts() -> None:
    assert _names("see src/app/pay_core.py") == ["src app pay core py", "pay core py"]
    assert _names("C:\\repo\\a_b.txt") == ["c repo a b txt", "a b txt"]


@pytest.mark.parametrize(
    "text", ["a well-known, state-of-the-art way", "e.g. this", "of_the", "plain words"]
)
def test_ordinary_words_are_no_names(text: str) -> None:
    assert _names(text) == []


def test_few_names_are_looked_for_and_none_of_endless_length() -> None:
    many = " ".join(f"file_{number}.py" for number in range(50))
    assert len(_names(many)) == _MAX_COMPOUNDS
    assert _names("x".join("_" * 200) + " a_1") == ["a 1"]
    assert _names("_".join(f"w{number}" for number in range(65))) == []


@pytest.mark.parametrize("letter", ["a", "漢"])
def test_an_endless_word_takes_no_time(letter: str) -> None:
    """A pasted blob has no breaks: each letter was tried as the start of a name."""
    begin = time.perf_counter()
    assert _names(letter * 20_000 + " src/a.py") == ["src a py", "a py"]
    assert time.perf_counter() - begin < 2  # It took 20 seconds.


def test_a_name_cannot_carry_search_syntax(search: Search) -> None:
    hostile = 'a_b" OR "secret" NEAR(x y) *_^'

    assert search(["The secret is 12."], hostile) in ([], ["The secret is 12."])


# --- Japanese and Chinese ----------------------------------------------------

TOKYO = "東京のサーバーはポート9443を使います。"
BACKUP = "数据库每天凌晨三点备份。"
OTHERS = [
    "朝食にパンを食べました。",
    "天气很好我们去公园。",
    "The kiln fires at 1040 C.",
]


@pytest.mark.parametrize(
    ("query", "answer"),
    [
        ("サーバーのポート番号は?", TOKYO),
        ("東京", TOKYO),
        ("数据库什么时候备份", BACKUP),
        ("备份时间", BACKUP),
    ],
)
@pytest.mark.parametrize("language", ["default", "nordic"])
def test_a_word_inside_a_run_is_found(
    search: Search, query: str, answer: str, language: str
) -> None:
    found = search([TOKYO, BACKUP, *OTHERS], query, language)

    assert found[0] == answer


@pytest.mark.parametrize("use_fts5", [True, False])
@pytest.mark.parametrize("language", ["default", "nordic"])
@pytest.mark.parametrize(
    ("written", "asked"),
    [
        # "ガ" as "カ" and a separate mark, as macOS writes it in file names.
        (unicodedata.normalize("NFD", "ガギグの話"), "ガギグ"),
        # Two characters that exist twice, and one that is their normal form.
        ("\uf900\uf901の文書", "\uf900\uf901"),
        ("\uf900\uf901の文書", "\u8c48\u66f4"),
    ],
)
def test_the_same_characters_written_in_another_way_are_found(
    written: str, asked: str, language: str, use_fts5: bool
) -> None:
    assert _in_memory(use_fts5)([written, *OTHERS], asked, language) == [written]


@pytest.mark.parametrize("text", ["佐々木さんの内線", "人々", "〇一二", "〆切は金曜"])
def test_the_index_and_the_passages_have_the_same_pairs(text: str) -> None:
    assert [token for _, _, token in _iter_marked_tokens(text)] == _tokens(text)


MIXED = "サーバーtokyo01のバックアップ"


def test_a_word_next_to_another_script_is_found(search: Search) -> None:
    assert search([MIXED, *OTHERS], "バックアップ")[0] == MIXED


@pytest.mark.parametrize("use_fts5", [True, False])
def test_a_latin_word_inside_a_run_is_found_in_memory(use_fts5: bool) -> None:
    """The store's own table holds the run as one word, so there it is not."""
    assert _in_memory(use_fts5)([MIXED, *OTHERS], "tokyo01")[0] == MIXED


def test_the_stored_lookup_reads_only_the_scope_and_what_is_active(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    other = MemoryScope(user_id="someone", agent_id="else")
    with SyncAgentMemory.open(db, scope=other) as memory:
        memory.remember("東京の秘密のサーバー")
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        gone = memory.remember("東京の古いサーバー")
        kept = memory.remember("東京の新しいサーバー")
        memory.forget(gone.id)
        memory.remember_many(
            [
                MemoryWrite(content=f"Entry {n}.", kind=MemoryKind.FACT, confidence=1.0)
                for n in range(BUDGET)
            ]
        )
    with SyncHybridMemoryRuntime.open(
        db, scope=SCOPE, candidate_budget=BUDGET
    ) as runtime:
        found = [hit.memory.id for hit in runtime.recall(SCOPE, "東京のサーバー")]
    assert found == [kept.id]


def test_a_long_run_is_looked_for_with_a_bounded_number_of_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[int] = []
    real = sqlite_recall._ids_by_words_held

    def counted(connection, column, words, *rest):  # type: ignore[no-untyped-def]
        asked.append(len(words))
        return real(connection, column, words, *rest)

    monkeypatch.setattr(sqlite_recall, "_ids_by_words_held", counted)
    db = tmp_path / "memory.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        wanted = memory.remember("一丁七万丈三上下不与丐丑")
        for number in range(BUDGET):
            memory.remember(f"Entry {number}.")
    query = "一丁七万丈三上下不与丐丑" + "".join(chr(0x5000 + n) for n in range(300))
    with SyncHybridMemoryRuntime.open(
        db, scope=SCOPE, candidate_budget=BUDGET
    ) as runtime:
        found = [hit.memory.id for hit in runtime.recall(SCOPE, query)]
    assert found == [wanted.id]
    assert max(asked) <= sqlite_recall._MAX_CJK_SCAN_TERMS


def test_text_in_other_languages_never_scans_for_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    columns: list[str] = []
    real = sqlite_recall._ids_by_words_held

    def noted(connection, column, *rest):  # type: ignore[no-untyped-def]
        columns.append(column)
        return real(connection, column, *rest)

    monkeypatch.setattr(sqlite_recall, "_ids_by_words_held", noted)
    with SyncHybridMemoryRuntime.open(
        tmp_path / "memory.db", scope=SCOPE, candidate_budget=1
    ) as runtime:
        for text in ("The kiln fires at 1040 C.", "Ugnen är varm.", "Entry."):
            runtime._memory.remember(text)
        runtime.recall(SCOPE, "kiln ugnen")
    assert "content" not in columns


def test_the_stored_table_keeps_its_contents(tmp_path: Path) -> None:
    """8.4.0 opens the same file, and its own searches read this table."""
    db = tmp_path / "memory.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember(TOKYO)
        memory.remember(ABOUT_BILLING)
    connection = sqlite3.connect(db)
    try:
        stored = {
            row[0] for row in connection.execute("SELECT content FROM memory_fts")
        }
    finally:
        connection.close()
    assert stored == {TOKYO, ABOUT_BILLING}


@pytest.mark.parametrize("language", ["default", "nordic"])
def test_a_saved_index_from_before_is_built_again(
    tmp_path: Path, language: str
) -> None:
    path = tmp_path / "index.db"
    record = _record(1, TOKYO)
    with ScopedFTSIndex(SCOPE, db_path=path, use_fts5=True, language=language) as index:
        index.rebuild([record])
    with sqlite3.connect(path) as connection:
        # What an index of 8.4.0 looks like: whole runs, and its older number.
        connection.execute("PRAGMA user_version = 4")
        connection.execute("DELETE FROM fts_memories")
        connection.execute(
            "INSERT INTO fts_memories(memory_id, content, keywords) VALUES (?, ?, '')",
            (record.id, TOKYO),
        )
    connection.close()

    with ScopedFTSIndex(SCOPE, db_path=path, use_fts5=True, language=language) as index:
        assert [match.memory_id for match in index.search(SCOPE, "サーバー")] == [
            record.id
        ]


@pytest.mark.parametrize("language", ["default", "nordic"])
def test_an_open_saved_index_is_not_written_to(tmp_path: Path, language: str) -> None:
    """It can lie in a folder without write access, or be in use elsewhere."""
    path = tmp_path / "index.db"
    record = _record(1, ABOUT_BILLING)
    with ScopedFTSIndex(SCOPE, db_path=path, use_fts5=True, language=language) as index:
        index.rebuild([record])
    with closing(sqlite3.connect(path, isolation_level=None)) as busy:
        busy.execute("BEGIN IMMEDIATE")
        with ScopedFTSIndex(
            SCOPE, db_path=path, use_fts5=True, language=language
        ) as index:
            assert len(index.search(SCOPE, "billing.py")) == 1

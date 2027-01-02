"""Deep doctor reports only in-scope review metadata, never edits."""

from __future__ import annotations

import io
import json
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import pytest

from mnemocore.agent_memory import MemoryKind, MemoryScope, SyncAgentMemory
from mnemocore.agent_memory.models import utc_now
from mnemocore.cli import doctor, memory_care
from mnemocore.cli.v3_cli import main

SCOPE = MemoryScope(user_id="default", agent_id="default")


def test_doctor_survives_wal_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "store.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        mem.remember("A committed observation")

    # Model the last writer closing immediately after the first WAL stat.
    wal = Path(f"{db}-wal")
    original_stat = Path.stat
    snapshot = db.stat()
    reads = 0

    def stat_once(path: Path, **kwargs):
        nonlocal reads
        if path == wal:
            reads += 1
            if reads > 1:
                raise FileNotFoundError(wal)
            return snapshot
        return original_stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_once)
    report = doctor.run_doctor(db, SCOPE, deep=True)
    assert report["healthy"] and report["bound_scope_total"] == 1
    assert report["wal_exists"] and report["wal_size_bytes"] == snapshot.st_size


def test_deep_review_is_scoped_read_only_and_content_free(tmp_path: Path) -> None:
    db = tmp_path / "store.db"
    text = "PrivateWidget primary region is us-east-1"
    foreign = MemoryScope(user_id="different-user", agent_id="default")
    with SyncAgentMemory.open(db, scope=foreign) as mem:
        other = mem.remember(text, kind=MemoryKind.FACT)
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        first = mem.remember(text, kind=MemoryKind.FACT)
        second = mem.remember(
            "PrivateWidget primary region is eu-west-2", kind=MemoryKind.FACT
        )
        a = mem.remember("Separate note", metadata={"secret": "private-value"})
        b = mem.remember("separate   NOTE")
        hidden = mem.remember(text, kind=MemoryKind.FACT)
        mem.quarantine(hidden.id, reason="internal")
        expired = mem.remember(
            text,
            kind=MemoryKind.FACT,
            valid_to=(utc_now() - timedelta(days=1)).isoformat(),
        )
        future = mem.remember(
            text,
            kind=MemoryKind.FACT,
            valid_from=(utc_now() + timedelta(days=1)).isoformat(),
        )

    before = db.read_bytes()
    assert "deep" not in doctor.run_doctor(db, SCOPE)
    report = doctor.run_doctor(db, SCOPE, deep=True)
    assert db.read_bytes() == before
    assert report["healthy"] and report["warnings"] == ["memory_review_suggested"]
    care = report["deep"]
    assert care["requires_approval"] is True
    assert care["active_indexed"] == 6 and care["current_records"] == 4
    assert care["potential_contradictions"] == care["duplicate_groups"] == 1
    findings = {s["reason"]: set(s["memory_ids"]) for s in care["suggestions"]}
    assert findings == {
        "different_value": {first.id, second.id},
        "same_kind_and_normalized_text": {a.id, b.id},
    }
    rendered = json.dumps(report) + "\n".join(doctor.format_deep_report(report))
    for token in (
        "PrivateWidget",
        "private-value",
        "different-user",
        "Separate note",
        other.id,
        hidden.id,
        expired.id,
        future.id,
    ):
        assert token not in rendered


def test_deep_review_finds_each_step_of_a_changed_value_and_a_negation(
    tmp_path: Path,
) -> None:
    db = tmp_path / "steps.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        ports = [
            mem.remember(
                f"The api port of Zephyr is {port}.",
                kind=MemoryKind.FACT,
                observed_at=(utc_now() - timedelta(days=9 - step)).isoformat(),
            ).id
            for step, port in enumerate((8080, 9443, 9443, 7000))
        ]
        yes, no = [
            mem.remember(
                f"Orion feature flags are {state} in production", kind=MemoryKind.FACT
            ).id
            for state in ("enabled", "not enabled")
        ]

    care = doctor.run_doctor(db, SCOPE, deep=True)["deep"]

    found = {
        (s["reason"], frozenset(s["memory_ids"]))
        for s in care["suggestions"]
        if s["action"] == "review_contradiction"
    }
    assert found == {
        ("different_value", frozenset({ports[3], ports[2]})),
        ("different_value", frozenset({ports[1], ports[0]})),
        ("polarity_inversion", frozenset({yes, no})),
    }


def test_revalidation_is_manual_and_unavailable_sources_stay_hidden(
    tmp_path: Path,
) -> None:
    db = tmp_path / "care.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        src = mem.remember("Original")
        summary = mem.remember_derived("Summary", source_memory_ids=[src.id])
        mem.supersede(src.id, "Revision", effective_at=utc_now().isoformat())
        limited = mem.remember("Private source")
        derived = mem.remember_derived("Other summary", source_memory_ids=[limited.id])
        mem.quarantine(limited.id, reason="internal")

    care = doctor.run_doctor(db, SCOPE, deep=True)["deep"]
    assert care["stale_derived"] == 2
    assert {s["action"]: s["memory_ids"] for s in care["suggestions"]} == {
        "review_for_revalidation": [summary.id],
        "review_sources": [derived.id],
    }
    assert limited.id not in json.dumps(care)
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        mem.revalidate(summary.id)
        mem.quarantine(summary.id, reason="out for review")
        mem.restore(summary.id)
    care = doctor.run_doctor(db, SCOPE, deep=True)["deep"]
    assert care["stale_derived"] == 1
    assert care["eligibility_changed_since_review"] == 1


def test_deep_scan_failure_does_not_expose_read_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "failure.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        mem.remember("Secret text")

    def broken_scan(*args: object) -> None:
        raise sqlite3.DatabaseError("Quoted Secret text")

    monkeypatch.setattr(memory_care, "scan_memory_care", broken_scan)
    assert doctor.run_doctor(db, SCOPE)["healthy"]
    report = doctor.run_doctor(db, SCOPE, deep=True)
    assert report["deep"] is None and not report["healthy"]
    assert "deep_scan_failed" in report["warnings"]
    assert "Secret text" not in json.dumps(report)


def test_deep_scan_uses_the_same_snapshot_as_doctor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "snapshot.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        mem.remember("Repeated")
        scan = memory_care.scan_memory_care

        def intervene(conn: sqlite3.Connection, path: Path, scope: MemoryScope) -> dict:
            assert conn.in_transaction
            mem.remember("Repeated")
            return scan(conn, path, scope)

        monkeypatch.setattr(memory_care, "scan_memory_care", intervene)
        report = doctor.run_doctor(db, SCOPE, deep=True)
        assert report["bound_scope_total"] == report["deep"]["current_records"] == 1
        assert report["deep"]["duplicate_groups"] == 0
    assert doctor.run_doctor(db, SCOPE)["bound_scope_total"] == 2


def test_fts_coverage_and_cli_strict_mode(tmp_path: Path) -> None:
    db = tmp_path / "index.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        rec = mem.remember("Unfindable probe")
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("DELETE FROM memory_fts WHERE memory_id = ?", (rec.id,))
        conn.commit()
    before = db.read_bytes()
    for output_json in (True, False):
        out = io.StringIO()
        args = ["--db", str(db), "doctor", "--deep", "--strict"]
        rc = main(args + (["--json"] if output_json else []), stdout=out)
        assert rc == 1
        result = out.getvalue()
        assert "Unfindable" not in result and rec.id in result
        if output_json:
            report = json.loads(result)
            assert report["deep"]["active_indexed"] == 0
            assert report["deep"]["active_missing_from_index"] == 1
            assert "fts_coverage_incomplete" in report["warnings"]
        else:
            assert "FTS coverage: 0/1" in result
    assert db.read_bytes() == before


def test_deep_scan_bounds_examples_and_comparisons(tmp_path: Path) -> None:
    db = tmp_path / "many.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        for i in range(70):
            mem.remember(f"Repeated {i % 7}", kind=MemoryKind.FACT)
        mem.remember("x" * 2500, kind=MemoryKind.FACT)
    care = doctor.run_doctor(db, SCOPE, deep=True)["deep"]
    assert care["contradiction_records_eligible"] == 70
    assert care["contradiction_records_checked"] == 64
    assert care["contradiction_records_too_long"] == 1
    assert care["duplicate_groups"] == 7
    assert len(care["suggestions"]) == 5
    assert care["suggestions_omitted"] == 2
    assert all(s["ids_omitted"] == 2 for s in care["suggestions"])


def test_deep_scan_skips_missing_and_untrusted_databases(tmp_path: Path) -> None:
    db = tmp_path / "missing.db"
    assert doctor.run_doctor(db, SCOPE, deep=True)["deep"] is None
    assert not db.exists()
    with SyncAgentMemory.open(db, scope=SCOPE) as mem:
        mem.remember("Original")
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE memories SET content = 'Tampered'")
        conn.commit()
    report = doctor.run_doctor(db, SCOPE, deep=True)
    assert report["deep"] is None
    assert not report["healthy"]
    assert "Tampered" not in json.dumps(report)


def test_deep_scan_skips_fts_scan_on_empty_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "empty_scope.db"
    foreign = MemoryScope(user_id="foreign-user", agent_id="default")
    with SyncAgentMemory.open(db, scope=foreign) as mem:
        mem.remember("Foreign record only")

    def fail_if_called(*args: object, **kwargs: object) -> set[str]:
        raise AssertionError("_indexed_ids must not scan FTS for an empty scope")

    monkeypatch.setattr(memory_care, "_indexed_ids", fail_if_called)
    report = doctor.run_doctor(db, SCOPE, deep=True)
    assert report["healthy"]
    assert report["deep"]["active_indexed"] == 0
    assert report["deep"]["active_missing_from_index"] == 0
    assert report["deep"]["current_records"] == 0

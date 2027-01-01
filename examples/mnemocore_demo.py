"""Python 3.10+ with SQLite FTS5, preferably in a fresh virtual environment.

    python -m pip install mnemocore==8.4.0
    python mnemocore_demo.py

A staging endpoint changes, then rolls back. Can we tell which checklist
was built before the rollback, even when both checklists say the same thing?
Only a temporary SQLite database is used. No agent or API key needed.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

from mnemocore import MemoryKind, MemoryScope, SyncAgentMemory


def checklist(memory, source):
    return memory.remember_derived(
        "Smoke test: check staging on port 8080.",
        source_memory_ids=(source.id,),
        kind=MemoryKind.FACT,
    )


def main():
    scope = MemoryScope(user_id="local", agent_id="demo")
    with TemporaryDirectory() as folder:
        db = Path(folder) / "demo.db"
        with SyncAgentMemory.open(db, scope=scope) as memory:
            original = memory.remember(
                "Staging uses port 8080.", kind=MemoryKind.FACT,
                valid_from="2025-01-01T09:00:00Z",
            )
            before = checklist(memory, original)
            changed = memory.supersede(
                original.id, "Staging uses port 9090.", effective_at="2025-01-01T10:00:00Z"
            )
            rollback = memory.supersede(
                changed.id, original.content, effective_at="2025-01-01T11:00:00Z"
            )
            after = checklist(memory, rollback)
            for record in (original, changed, rollback):
                print(record.content)

        # A fresh session reads the same file and checks the recorded source links.
        with SyncAgentMemory.open(db, scope=scope) as memory:
            revisions = memory.source_revisions([before.id, after.id])
            print("\nIdentical text:", before.content == after.content)
            print(before.content)
            print("\nHas the source been revised since this checklist was written?")
            for label, note in (("Before rollback", before), ("After rollback", after)):
                print(label, revisions[note.id].source_revised_since_derivation)
            assert before.content == after.content
            assert revisions[before.id].source_revised_since_derivation
            assert not revisions[after.id].source_revised_since_derivation


if __name__ == "__main__":
    main()

"""Exercise an 8.4.0 -> candidate -> 8.4.0 -> candidate round trip on a disposable DB."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def _step(root: Path, version: str, db: Path, phase: str) -> None:
    # Each worker runs with -I -S. Only the selected package and stdlib exist.
    sys.path.insert(0, str(root))
    import mnemocore
    from mnemocore import MemoryKind, MemoryScope, MemoryStatus, SyncAgentMemory
    from mnemocore.agent_memory.schema import SCHEMA_VERSION

    if mnemocore.__version__ != version or SCHEMA_VERSION != 3:
        raise RuntimeError(f"{phase}: unexpected package or schema version")
    scope = MemoryScope(user_id="lts", agent_id="test")
    other = MemoryScope(user_id="other", agent_id="test")
    original = "Orchid release color is blue."
    updated = "Orchid release color is green."
    foreign = "Orchid release color is yellow."
    with SyncAgentMemory.open(db, scope=other) as memory:
        if phase == "seed":
            memory.remember(foreign, kind=MemoryKind.FACT)
        if [row.content for row in memory.list()] != [foreign]:
            raise RuntimeError(f"{phase}: second scope changed")
    with SyncAgentMemory.open(db, scope=scope) as memory:
        if phase == "seed":
            memory.remember(original, kind=MemoryKind.FACT)
        hits = memory.recall("Orchid release color")
        expected = original if phase in ("seed", "upgrade") else updated
        if [hit.memory.content for hit in hits] != [expected]:
            raise RuntimeError(f"{phase}: scoped recall changed")
        if phase == "upgrade":
            memory.supersede(
                hits[0].memory.id,
                updated,
                effective_at=datetime.now(timezone.utc).isoformat(),
            )
        if phase in ("rollback", "reopen"):
            history = memory.list(status=MemoryStatus.SUPERSEDED)
            if [row.content for row in history] != [original]:
                raise RuntimeError(f"{phase}: lost superseded record")
        if phase == "rollback":
            memory.remember("Rollback observation")
        if phase == "reopen":
            if {row.content for row in memory.list()} != {
                updated,
                "Rollback observation",
            }:
                raise RuntimeError("Lost a write made after rollback")
        if not memory.verify_chain().valid or not memory.verify_commitments().valid:
            raise RuntimeError(f"{phase}: invalid audit chain or content commitments")
    print(f"{phase}: MnemoCore {version} OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="8.4.0 src directory")
    parser.add_argument("candidate", type=Path, help="unpacked wheel directory")
    parser.add_argument("version", help="expected candidate version")
    args = parser.parse_args()
    if not args.version.startswith(("8.5.", "9.")):
        parser.error("Expected an 8.5.x or 9.x candidate")
    with tempfile.TemporaryDirectory(prefix="mnemocore-lts-") as directory:
        db = Path(directory) / "compat.db"
        for phase, root, version in (
            ("seed", args.baseline, "8.4.0"),
            ("upgrade", args.candidate, args.version),
            ("rollback", args.baseline, "8.4.0"),
            ("reopen", args.candidate, args.version),
        ):
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    __file__,
                    "--step",
                    str(root.resolve()),
                    version,
                    str(db),
                    phase,
                ],
                check=True,
                timeout=60,
            )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--step"]:
        _step(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), sys.argv[5])
    else:
        main()

"""Governance contract for ``mnemocore.experimental`` (P0-3 wire-or-remove).

Every name exported from ``mnemocore.experimental.__all__`` must belong to
exactly one declared experimental group with an explicit owner, decision
(``wire``, ``park``, or ``remove``), test evidence paths that exist in the
repository, and matching documentation in ``docs/FEATURES.md``.
"""

from __future__ import annotations

from pathlib import Path

import mnemocore.experimental as experimental

ROOT = Path(__file__).resolve().parents[2]
VALID_DECISIONS = frozenset({"wire", "park", "remove"})


def test_every_experimental_export_has_group_owner_decision_and_tests() -> None:
    decisions = getattr(experimental, "EXPERIMENTAL_GROUP_DECISIONS", None)
    assert isinstance(decisions, tuple) and len(decisions) >= 6, (
        "mnemocore.experimental.EXPERIMENTAL_GROUP_DECISIONS must declare all groups"
    )

    covered: list[str] = []
    seen_groups: set[str] = set()
    for entry in decisions:
        assert entry.group and entry.group not in seen_groups
        seen_groups.add(entry.group)
        assert entry.owner.strip()
        assert entry.decision in VALID_DECISIONS, (entry.group, entry.decision)
        assert entry.status.strip()
        assert entry.exit_criteria.strip()
        assert entry.names
        assert entry.test_evidence
        for rel_path in entry.test_evidence:
            assert (ROOT / rel_path).is_file(), f"Missing test evidence: {rel_path}"
        covered.extend(entry.names)

    # Exact bijection with mnemocore.experimental.__all__ (no unowned names, no duplicates).
    assert len(covered) == len(set(covered)), (
        "Duplicate name across experimental groups"
    )
    assert set(covered) == set(experimental.__all__)


def test_features_doc_records_every_experimental_group_decision() -> None:
    features = (ROOT / "docs/FEATURES.md").read_text(encoding="utf-8")
    decisions = experimental.EXPERIMENTAL_GROUP_DECISIONS
    assert "Decision matrix" in features or "decision matrix" in features.lower()
    for entry in decisions:
        assert entry.group in features, (
            f"Missing group in docs/FEATURES.md: {entry.group}"
        )
        assert f"`{entry.decision}`" in features, (
            f"Missing decision badge `{entry.decision}` in docs/FEATURES.md"
        )

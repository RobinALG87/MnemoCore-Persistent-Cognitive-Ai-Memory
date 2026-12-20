#!/usr/bin/env python3
"""Pure-stdlib AST mutation testing runner for MnemoCore core security modules.

Applies targeted operator/boolean mutations inside an isolated temporary overlay
prepended to ``PYTHONPATH`` (never modifying the working tree) and runs the
matching targeted pytest suite for each mutant.

Usage:
    PYTHONPATH=src python scripts/ops/mutation_check.py \
        --out mutation_report.json
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = ROOT / "src"

DEFAULT_TARGETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "mnemocore/agent_memory/untrusted.py",
        (
            "tests/agent_memory/test_cognitive_security_audit.py",
            "tests/test_security_and_core_properties.py",
        ),
    ),
    (
        "mnemocore/hybrid/eligibility.py",
        (
            "tests/hybrid/test_latest_revision_everywhere.py",
            "tests/test_security_and_core_properties.py",
        ),
    ),
    (
        "mnemocore/agent_memory/recall_keywords.py",
        ("tests/hybrid/test_recall_keywords.py",),
    ),
)

_CMP_SWAP: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}


@dataclass(frozen=True)
class MutantResult:
    module: str
    mutant_id: str
    lineno: int
    kind: str
    killed: bool
    returncode: int


def _collect_mutation_sites(tree: ast.AST) -> list[tuple[int, str, int]]:
    """Return deterministic (node_index, kind, lineno) sites in *tree*."""
    sites: list[tuple[int, str, int]] = []
    for idx, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op_type = type(node.ops[0])
            if op_type in _CMP_SWAP:
                sites.append(
                    (idx, f"cmp:{op_type.__name__}", getattr(node, "lineno", 0))
                )
        elif isinstance(node, ast.BoolOp):
            op_type = type(node.op)
            if op_type in (ast.And, ast.Or):
                sites.append(
                    (idx, f"bool:{op_type.__name__}", getattr(node, "lineno", 0))
                )
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            sites.append((idx, f"const:{node.value}", getattr(node, "lineno", 0)))
    return sites


def _apply_mutation(tree: ast.AST, target_idx: int) -> ast.AST:
    mutated = copy.deepcopy(tree)
    for idx, node in enumerate(ast.walk(mutated)):
        if idx != target_idx:
            continue
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            swap = _CMP_SWAP.get(type(node.ops[0]))
            if swap is not None:
                node.ops[0] = swap()
        elif isinstance(node, ast.BoolOp):
            node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            node.value = not node.value
        break
    ast.fix_missing_locations(mutated)
    return mutated


def _run_pytest_with_overlay(
    overlay_dir: Path,
    tests: tuple[str, ...],
    basetemp: Path,
) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{overlay_dir}{os.pathsep}{SRC_ROOT}"
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        *tests,
        "-x",
        "-q",
        "--tb=no",
        "-p",
        "no:cacheprovider",
        f"--basetemp={basetemp}",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=90,
        check=False,
    )
    return proc.returncode


def run_mutation_suite(max_per_module: int = 25) -> dict[str, Any]:
    results: list[MutantResult] = []
    with tempfile.TemporaryDirectory(prefix="mnemocore_mut_") as tmp_str:
        tmp_root = Path(tmp_str)
        overlay = tmp_root / "overlay"
        shutil.copytree(SRC_ROOT / "mnemocore", overlay / "mnemocore")

        for rel_mod, tests in DEFAULT_TARGETS:
            src_file = SRC_ROOT / rel_mod
            dst_file = overlay / rel_mod
            original_text = src_file.read_text(encoding="utf-8")
            tree = ast.parse(original_text, filename=str(src_file))
            sites = _collect_mutation_sites(tree)
            if len(sites) > max_per_module:
                step = max(1, len(sites) // max_per_module)
                sites = sites[::step][:max_per_module]

            # Sanity-check unmutated baseline passes before running mutants.
            base_rc = _run_pytest_with_overlay(
                overlay, tests, tmp_root / f"bt_base_{Path(rel_mod).stem}"
            )
            if base_rc != 0:
                raise RuntimeError(
                    f"Unmutated baseline failed for {rel_mod} (rc={base_rc})"
                )

            for m_num, (node_idx, kind, lineno) in enumerate(sites, start=1):
                mutated_tree = _apply_mutation(tree, node_idx)
                mutated_src = ast.unparse(mutated_tree) + "\n"
                dst_file.write_text(mutated_src, encoding="utf-8")
                bt = tmp_root / f"bt_{Path(rel_mod).stem}_{m_num}"
                try:
                    rc = _run_pytest_with_overlay(overlay, tests, bt)
                except subprocess.TimeoutExpired:
                    rc = 124
                finally:
                    dst_file.write_text(original_text, encoding="utf-8")
                    shutil.rmtree(bt, ignore_errors=True)
                results.append(
                    MutantResult(
                        module=rel_mod,
                        mutant_id=f"{Path(rel_mod).stem}#{m_num}",
                        lineno=lineno,
                        kind=kind,
                        killed=rc != 0,
                        returncode=rc,
                    )
                )

    total = len(results)
    killed = sum(1 for r in results if r.killed)
    survived = [asdict(r) for r in results if not r.killed]
    by_mod: dict[str, dict[str, Any]] = {}
    for rel_mod, _ in DEFAULT_TARGETS:
        mod_res = [r for r in results if r.module == rel_mod]
        mod_killed = sum(1 for r in mod_res if r.killed)
        by_mod[rel_mod] = {
            "total": len(mod_res),
            "killed": mod_killed,
            "survived": len(mod_res) - mod_killed,
            "kill_rate_pct": round(100.0 * mod_killed / max(1, len(mod_res)), 2),
        }

    return {
        "total_mutants": total,
        "killed": killed,
        "survived_count": total - killed,
        "kill_rate_pct": round(100.0 * killed / max(1, total), 2),
        "by_module": by_mod,
        "survived": survived,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-per-module", type=int, default=20)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    report = run_mutation_suite(max_per_module=args.max_per_module)
    payload = json.dumps(report, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

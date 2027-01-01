"""The packages import a module when a name of it is used, and change nothing else."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGES = ("mnemocore", "mnemocore.agent_memory", "mnemocore.hybrid")
SRC = Path(__file__).resolve().parents[1] / "src"


def _declared(package: str) -> dict[str, tuple[str, str]]:
    """Return what the type checker sees: each name, its module, and its name there."""
    source = SRC.joinpath(*package.split("."), "__init__.py").read_text("utf-8")
    (block,) = (
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
    )
    found = {}
    for node in block.body:
        assert isinstance(node, ast.ImportFrom)
        module = "." * node.level + (node.module or "")
        home = importlib.util.resolve_name(module, package)
        for alias in node.names:
            found[alias.asname or alias.name] = (home, alias.name)
    return found


@pytest.mark.parametrize("package", PACKAGES)
def test_a_name_is_what_the_type_checker_sees(package: str) -> None:
    module, declared = importlib.import_module(package), _declared(package)
    assert set(module.__all__) <= set(declared) | set(vars(module))
    for name, (home, original) in declared.items():
        if name in module.__all__:
            there = getattr(importlib.import_module(home), original)
            assert getattr(module, name) is there, name
    assert set(module.__all__) <= set(dir(module))


@pytest.mark.parametrize("package", PACKAGES)
def test_an_unknown_name_is_the_usual_error(package: str) -> None:
    module = importlib.import_module(package)
    message = f"module '{package}' has no attribute 'no_such_name'"
    with pytest.raises(AttributeError, match=message):
        module.no_such_name  # noqa: B018
    with pytest.raises(ImportError, match="cannot import name 'no_such_name'"):
        exec(f"from {package} import no_such_name", {})
    assert not hasattr(module, "__path_hooks__")


def _fresh(code: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(SRC)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.mark.parametrize("package", PACKAGES)
def test_a_star_import_brings_every_public_name(package: str) -> None:
    missing = _fresh(
        f"from {package} import *\nimport {package} as package\n"
        "print([name for name in package.__all__ if name not in globals()])"
    )
    assert missing == "[]"


@pytest.mark.parametrize("package", PACKAGES)
def test_a_module_is_reached_through_its_package(package: str) -> None:
    child = {"mnemocore": "agent_memory", "mnemocore.agent_memory": "models"}.get(
        package, "runtime"
    )
    assert _fresh(f"import {package}\nprint({package}.{child}.__name__)") == (
        f"{package}.{child}"
    )


def test_the_import_alone_loads_no_engine() -> None:
    loaded = _fresh(
        "import mnemocore, mnemocore.agent_memory, mnemocore.hybrid, sys\n"
        "print('sqlite3' in sys.modules, 'asyncio' in sys.modules)"
    )
    assert loaded == "False False"


def test_an_object_can_be_sent_to_a_fresh_process() -> None:
    from mnemocore import MemoryScope

    scope = MemoryScope(user_id="a", agent_id="c", project_id="b")
    data = pickle.dumps(scope)
    assert pickle.loads(data) == scope
    assert _fresh(f"import pickle\nprint(pickle.loads({data!r}).project_id)") == "b"

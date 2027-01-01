"""Public names of a package that are imported when somebody asks for them."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Any

_MISSING = object()


def lazy_names(
    package: str, modules: Sequence[str], names: Sequence[str]
) -> Callable[[str], Any]:
    """Return the ``__getattr__`` (PEP 562) of *package*.

    A prompt hook runs for every prompt and mostly has nothing to say, so importing
    one small module must not load the rest of its package. *modules* are searched
    in order for a name in *names*: those that most callers need come first.
    """

    def __getattr__(name: str) -> Any:
        if name in modules:
            return import_module(f"{package}.{name}")
        if name in names:
            for module in modules:
                value = getattr(import_module(f"{package}.{module}"), name, _MISSING)
                if value is not _MISSING:
                    setattr(sys.modules[package], name, value)
                    return value
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    return __getattr__

import sys
from pathlib import Path

import pytest

# Ensure local src/ package imports work without editable install.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _dates_in_utc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Count days in UTC, so that no test depends on the zone of the computer."""
    monkeypatch.setenv("MNEMOCORE_TIMEZONE", "UTC")

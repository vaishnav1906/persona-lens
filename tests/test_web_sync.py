"""The in-browser app (docs/app) runs copies of the source files. Fail if they drift.  Fix: python scripts/build_web.py"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_web import DEST, FILES  # noqa: E402


@pytest.mark.parametrize("src, name", FILES.items())
def test_web_copy_matches_source(src, name):
    assert (DEST / name).read_bytes() == (ROOT / src).read_bytes(), f"run python scripts/build_web.py ({name})"


def test_app_runs_without_scipy_or_sklearn():
    """The browser build only installs numpy, pandas and plotly."""
    for name in FILES:
        if name.endswith(".py"):
            text = (ROOT / name).read_text(encoding="utf-8")
            assert "scipy" not in text and "sklearn" not in text, name

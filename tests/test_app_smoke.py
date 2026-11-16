"""Run the whole Streamlit app headlessly, so syntax and runtime errors in app.py fail the test suite."""
from pathlib import Path

import pytest

testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_on_the_sample_without_errors():
    at = testing.AppTest.from_file(APP, default_timeout=240).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert len(at.tabs) == 5
    html = " ".join(m.value for m in at.markdown)
    assert "pcard" in html and "rfmgrid" in html and "What stands out" in html

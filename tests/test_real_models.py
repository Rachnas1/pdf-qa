"""Slow test with the real models. Run with: RUN_MODELS=1 python -m pytest -s"""
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("RUN_MODELS"), reason="downloads the AI models")


def test_app_answers_with_a_page_citation():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=900).run()
    app.text_input[0].set_value("How long can I keep a book?").run()
    assert not app.exception and not app.error
    print("\nAnswer:", app.text[0].value)
    assert "Page 2" in app.markdown[1].value

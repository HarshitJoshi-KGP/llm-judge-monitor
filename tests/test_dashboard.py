from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard/app.py")


def test_every_page_works_without_a_separate_server(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception and not at.error, page

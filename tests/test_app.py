"""Phase 7: every Streamlit page renders without exceptions (headless AppTest)."""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))

PAGES = ["Home.py", "pages/1_Scouting.py", "pages/2_PreMatch.py", "pages/3_InMatch.py",
         "pages/4_PostMatch.py", "pages/5_Season.py"]


def _run(page: str) -> AppTest:
    at = AppTest.from_file(str(APP / page), default_timeout=300)
    at.run()
    return at


def _ok(at: AppTest):
    assert not at.exception, "\n".join(e.message for e in at.exception)
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    _ok(_run(page))


def test_prematch_xi_button():
    at = _run("pages/2_PreMatch.py")
    at.button(key="pm_go").click().run()
    _ok(at)
    assert any("Recommended XI" in md.value for md in at.markdown)


def test_scouting_filters():
    at = _run("pages/1_Scouting.py")
    at.slider(key="sc_seasons").set_value((2020, 2022)).run()
    at.multiselect(key="sc_phases").set_value(["Death"]).run()
    at.checkbox(key="sc_active").check().run()
    _ok(at)
    at.radio(key="sc_view").set_value("Bowling").run()
    _ok(at)


def test_inmatch_live_flow():
    at = _run("pages/3_InMatch.py")
    at.radio(key="im_mode").set_value("Live input").run()
    _ok(at)
    for runs in (1, 4, 0, 6, 0, 1, 2):
        at.radio[[r.label for r in at.radio].index("Runs off bat")].set_value(runs)
        [b for b in at.button if "Add ball" in str(b.label)][0].click()
        at.run()
        _ok(at)
    assert len(at.session_state["live"]) == 7


def test_season_cutoff():
    at = _run("pages/5_Season.py")
    at.select_slider[0].set_value(at.select_slider[0].options[30]).run()
    _ok(at)

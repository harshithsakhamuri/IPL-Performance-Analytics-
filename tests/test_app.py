"""Every Streamlit page renders without exceptions (headless AppTest), plus key interactions."""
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


def _xi_first(at: AppTest) -> str:
    md = [x.value for x in at.markdown if "Recommended XI" in x.value][0]
    return md.split("1. ", 1)[1].split("<", 1)[0]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    _ok(_run(page))


def test_prematch_xi_follows_selected_team():
    at = _run("pages/2_PreMatch.py")
    _ok(at)
    rr_squad = at.text_area[0].value
    rr_first = _xi_first(at)
    at.selectbox(key="pm_a").set_value("CSK").run()
    _ok(at)
    assert at.text_area[0].value != rr_squad            # squad reloads for the new team
    csk_players = set(at.text_area[0].value.splitlines())
    assert _xi_first(at) in csk_players and _xi_first(at) != rr_first
    at.selectbox(key="pm_venue").set_value("All venues").run()
    _ok(at)


def test_scouting_filters_and_select_all():
    at = _run("pages/1_Scouting.py")
    at.slider(key="sc_seasons").set_value((2020, 2022)).run()
    at.multiselect(key="sc_phases").set_value(["Death"]).run()
    at.toggle(key="sc_active").set_value(True).run()
    _ok(at)
    at.toggle(key="sc_teams_all").set_value(False).run()   # switch off "All teams" -> pick some
    at.multiselect(key="sc_teams").set_value(["CSK", "MI"]).run()
    _ok(at)
    at.segmented_control(key="sc_view").set_value("Bowling").run()
    _ok(at)


def test_inmatch_live_flow():
    at = _run("pages/3_InMatch.py")
    at.segmented_control(key="im_mode").set_value("Live scoring").run()
    _ok(at)
    for runs in (1, 4, 0, 6, 0, 1, 2):
        [x for x in at.segmented_control if x.label == "Runs off the bat"][0].set_value(runs)
        [b for b in at.button if "Add ball" in str(b.label)][0].click()
        at.run()
        _ok(at)
    assert len(at.session_state["live"][1]) == 7
    # over 2 in progress: the bowler select offers the current bowler first
    assert "continues" in [x for x in at.selectbox if x.label.startswith("Bowler")][0].label


def test_season_cutoff_and_all_teams():
    at = _run("pages/5_Season.py")
    cut = at.select_slider(key="se_cut_2022")
    cut.set_value(cut.options[30]).run()
    _ok(at)
    at.segmented_control(key="se_team").set_value("All teams").run()
    _ok(at)

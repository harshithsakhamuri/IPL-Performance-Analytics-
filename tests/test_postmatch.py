"""Phase 6: post-match feedback and season tracker."""
import pandas as pd
import pytest

from src.engine.review import review_bowling, review_toss, review_xi, turning_points
from src.engine.season import player_form, player_season_summary, points_progression, simulate_playoffs
from src.stats.scorecard import match_ratings, scorecard


@pytest.fixture(scope="session")
def t():
    from src.data.store import load_tables
    return load_tables()


@pytest.fixture(scope="session")
def models():
    from src.models.train import load_models
    return load_models()


def test_final_scorecard(t):
    sc = scorecard(t, 1312200)
    rr, gt = sc["innings"]
    assert (rr["team"], rr["runs"], rr["wkts"]) == ("Rajasthan Royals", 130, 9)
    assert (gt["team"], gt["runs"], gt["wkts"], gt["overs"]) == ("Gujarat Titans", 133, 3, "18.1")
    bat = rr["batting"].set_index("batter")
    assert bat.loc["JC Buttler", ["runs", "balls"]].tolist() == [39, 35]
    assert bat.loc["JC Buttler", "dismissal"] == "c WP Saha b HH Pandya"
    assert rr["batting"].runs.sum() + rr["extras"]["total"] == 130
    bowl = rr["bowling"].set_index("bowler")
    assert bowl.loc["HH Pandya", ["O", "R", "W"]].tolist() == ["4", 17, 3]
    assert gt["bowling"].set_index("bowler").loc["TA Boult", "M"] == 1
    assert len(rr["fow"]) == 9 and rr["fow"].score.is_monotonic_increasing
    assert rr["did_not_bat"] == ["YS Chahal"]
    assert sc["manhattan"].groupby("innings").runs.sum().tolist() == [130, 133]


def test_ratings(t):
    r = match_ratings(t["balls"][t["balls"].match_id == 1312200]).set_index("player")
    assert r.rating.between(0, 10).all()
    assert r.index[0] == "HH Pandya"  # 34 runs + 3/17
    assert r.loc["HH Pandya", "wkts"] == 3


def test_turning_points(t, models):
    wp, tp = turning_points(t, models, 1312200)
    assert wp.p_bat_first.between(0, 1).all()
    assert wp.p_bat_first.iloc[-1] == 0.0  # batting-first side lost
    assert len(tp) == 5 and tp.abs_swing.is_monotonic_decreasing


def test_decision_review(t):
    tr = review_toss(t["matches"], 1312200)
    assert tr["decision"] == "bat" and tr["recommended"] in ("bat", "field")
    rb = review_bowling(t, 1312200)
    assert len(rb) == 20 + 19  # 20 overs + 18.1 overs
    assert rb.actual_rank.notna().all()
    x = review_xi(t, 1312200, "GT")
    assert len(x["recommended"]) == 11 and 0 <= x["overlap"] <= 11


def test_season(t, models):
    pp = points_progression(t["matches"], 2022)
    final = pp.groupby("fid").cum_pts.max()
    assert final["GT"] == 20 and final["MI"] == 8
    f = player_form(t["balls"], t["match_players"], 2022, "RR")
    s = player_season_summary(f).set_index("player")
    assert s.loc["JC Buttler", "runs"] > 600
    sim = simulate_playoffs(models["prematch"], t["matches"], t["innings"], 2022, "2022-05-01", n_sims=2000)
    assert sim.p_top4.sum() == pytest.approx(4.0)
    assert sim.p_top2.sum() == pytest.approx(2.0)
    assert sim.set_index("fid").loc["MI", "p_top4"] == 0.0  # 2 pts from 9, cannot reach the top 4
    # after the league stage the simulation is deterministic and matches the table
    end = simulate_playoffs(models["prematch"], t["matches"], t["innings"], 2022, "2022-05-23", n_sims=500)
    assert set(end[end.p_top4 == 1.0].fid) == {"GT", "RR", "LSG", "RCB"}

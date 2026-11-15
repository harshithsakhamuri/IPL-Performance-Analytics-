"""Phase 2: stats engine."""
import pandas as pd
import pytest

from src.stats.batting import batting_stats
from src.stats.bowling import bowling_stats
from src.stats.explorer import LEADERBOARDS, leaderboard, player_profile, radar_percentiles, scouting_table
from src.stats.fielding import fielding_stats
from src.stats.filters import Filters, filter_balls
from src.stats.matchups import lookup, matchup_grid
from src.stats.team import head_to_head, innings_summary, likely_xi, points_table, team_phase_profile
from src.stats.venue import par_curve, toss_recommendation, venue_summary


@pytest.fixture(scope="session")
def t():
    from src.data.store import load_tables
    return load_tables()


@pytest.fixture(scope="session")
def bat(t):
    return batting_stats(t["balls"]).set_index("player")


@pytest.fixture(scope="session")
def bowl(t):
    return bowling_stats(t["balls"]).set_index("player")


def test_known_career_totals(bat, bowl):
    # Official IPL career figures to end of 2022 season
    assert bat.loc["V Kohli", "runs"] == 6624
    assert bat.loc["MS Dhoni", "runs"] == 4978
    assert bowl.loc["JJ Bumrah", "wkts"] == 145
    assert bowl.loc["YS Chahal", "wkts"] == 166
    assert bowl.loc["DJ Bravo", "wkts"] == 183


def test_batting_totals_consistent(t, bat):
    b = t["balls"]
    assert bat["runs"].sum() == b.batsman_run.sum()
    assert bat["balls"].sum() == b.ball_faced.sum()
    assert (bat["outs"] <= bat["inns"]).all()
    assert bat["s100"].sum() > 0 and (bat["hs"] >= 100).sum() == (bat["s100"] > 0).sum()


def test_bowling_totals_consistent(t, bowl):
    b = t["balls"]
    assert bowl["wkts"].sum() == b.bowler_wicket.sum()
    assert bowl["runs"].sum() == b.bowler_runs.sum()
    assert bowl.loc["JJ Bumrah", ["wkt_caught", "wkt_caught_and_bowled", "wkt_bowled", "wkt_lbw", "wkt_stumped",
                                  "wkt_hit_wicket", "wkt_other"]].sum() == 145


def test_fielding_consistent(t):
    fs = fielding_stats(t["balls"]).set_index("player")
    b = t["balls"]
    assert fs["catches"].sum() == b.kind.isin(["caught", "caught and bowled"]).sum()
    assert fs["stumpings"].sum() == (b.kind == "stumped").sum()
    assert fs.loc["MS Dhoni", "stumpings"] > 30


def test_final_buttler_via_stats(t):
    s = batting_stats(filter_balls(t["balls"], Filters(match_ids=(1312200,)))).set_index("player")
    assert s.loc["JC Buttler", "runs"] == 39 and s.loc["JC Buttler", "balls"] == 35
    w = bowling_stats(filter_balls(t["balls"], Filters(match_ids=(1312200,)), "bowl")).set_index("player")
    assert w.loc["HH Pandya", "wkts"] == 3


def test_filters(t):
    b = t["balls"]
    pp = filter_balls(b, Filters(phases=("Powerplay",)))
    assert set(pp.phase) == {"Powerplay"}
    chase_bat = filter_balls(b, Filters(batting_order="chase"), "bat")
    chase_bowl = filter_balls(b, Filters(batting_order="chase"), "bowl")
    assert set(chase_bat.innings) == {2} and set(chase_bowl.innings) == {1}
    csk = filter_balls(b, Filters(teams=("CSK",)), "bowl")
    assert set(csk.bowling_fid) == {"CSK"}
    s = filter_balls(b, Filters(seasons=(2020, 2021)))
    assert set(s.season) == {2020, 2021}


def test_scouting_table(t):
    df = scouting_table(t, Filters(seasons=(2022, 2022)), min_balls_faced=100)
    assert (df.bat_balls >= 100).all()
    assert df.player.is_unique
    act = scouting_table(t, active_only=True)
    assert (act.last_season == 2022).all()
    bowlers = scouting_table(t, roles=["bowler"])
    assert bowlers.roles.str.contains("bowler").all()


def test_leaderboards_run(t):
    for name in LEADERBOARDS:
        lb = leaderboard(t, name)
        assert len(lb) > 0, name


def test_profile_and_radar(t):
    p = player_profile(t, "V Kohli")
    assert p.bat_by_season.runs.sum() == 6624
    df = scouting_table(t)
    rp = radar_percentiles(df, ["V Kohli", "RG Sharma"], {"bat_sr": True, "bat_dot_pct": False}, "bat_balls", 300)
    assert rp.percentile.between(0, 100).all()


def test_matchups(t):
    r = lookup(t["pairs"], "V Kohli", "JJ Bumrah")
    assert r["balls"] > 0
    g = matchup_grid(t["pairs"], ["V Kohli", "Unknown X"], ["JJ Bumrah", "SP Narine"])
    assert len(g) == 4
    assert g.loc[g.batter == "Unknown X", "balls"].eq(0).all()
    assert set(g.flag) <= {"", "batter strong", "bowler strong", "small sample"}


def test_team_and_venue(t):
    s, ms = head_to_head(t["matches"], "CSK", "MI")
    assert s["matches"] == len(ms) and s["CSK_wins"] + s["MI_wins"] == s["results"]
    inn = t["innings"]
    assert len(inn) == t["balls"].groupby(["match_id", "innings"]).ngroups
    v = venue_summary(inn, t["matches"], t["balls"], "Wankhede Stadium")
    assert 140 < v["avg_first_innings"] < 190 and v["n_first_innings"] > 50
    rec = toss_recommendation(t["matches"], "Wankhede Stadium", before="2022-01-01")
    assert rec["recommendation"] in ("bat", "field") and rec["n_venue_all"] > 0
    pc = par_curve(t["balls"], "Wankhede Stadium")
    assert pc["median"].is_monotonic_increasing
    prof = team_phase_profile(t["balls"], "CSK")
    assert list(prof.phase) == ["Powerplay", "Middle", "Death"]
    freq, xi = likely_xi(t["match_players"], "GT", last_n=5)
    assert len(xi) == 11


def test_points_table_2022(t):
    pt = points_table(t["matches"], t["innings"], 2022)
    top = pt.set_index("fid")
    assert pt.iloc[0].fid == "GT" and top.loc["GT", "Pts"] == 20
    assert top.loc["GT", "P"] == 14
    assert abs(top.loc["GT", "NRR"] - 0.316) < 0.001
    # official 2022 NRRs
    for fid, nrr in {"RR": 0.298, "LSG": 0.251, "RCB": -0.253, "DC": 0.204}.items():
        assert abs(top.loc[fid, "NRR"] - nrr) < 0.001, fid
    assert pt.P.sum() == 140


def test_innings_summary_rules(t):
    inn = t["innings"].set_index(["match_id", "innings"])
    assert inn.legal_balls.max() == 120                       # 7th balls do not count toward overs
    assert inn.loc[(1312200, 2), "legal_balls"] == 109        # 18.1 overs
    rh = t["balls"][t["balls"].kind == "retired hurt"][["match_id", "innings"]].drop_duplicates()
    for r in rh.itertuples():
        real = t["balls"][(t["balls"].match_id == r.match_id) & (t["balls"].innings == r.innings)].team_wicket.sum()
        assert inn.loc[(r.match_id, r.innings), "wkts"] == real


def test_bowling_figures_rules(t):
    b = t["balls"]
    w = bowling_stats(b[b.match_id == 392198]).set_index("player")  # A Mishra bowled a 7-ball over
    assert w.loc["A Mishra", "balls"] == 24 and w.loc["A Mishra", "overs"] == 4.0
    allw = bowling_stats(b).set_index("player")
    assert (allw.hauls_3w + allw.hauls_4w + allw.hauls_5w).sum() > 0
    assert allw.loc["AS Joseph", "hauls_5w"] >= 1     # 6/12 in 2019

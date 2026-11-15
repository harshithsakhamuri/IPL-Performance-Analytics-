"""Phases 3 and 5: XI recommender and in-match engines."""
import pandas as pd
import pytest

from src.engine.xi_recommender import XIConfig, recommend_xi, team_season_squad


@pytest.fixture(scope="session")
def t():
    from src.data.store import load_tables
    return load_tables()


@pytest.fixture(scope="session")
def rr_squad(t):
    return team_season_squad(t["match_players"], "RR", 2022)


def test_xi_constraints(t, rr_squad):
    r = recommend_xi(t, rr_squad, "GT", "Narendra Modi Stadium, Ahmedabad", as_of="2022-05-29")
    assert len(r.xi) == 11 and r.xi.player.is_unique
    assert r.xi.is_keeper.sum() >= 1
    assert r.xi.bowling_option.sum() >= 5
    assert (r.xi.batting_role == "opener").sum() >= 2
    assert r.constraints.ok.all()
    assert r.xi.reason.str.len().gt(10).all()
    assert len(r.bench) == len(rr_squad) - 11
    assert len(r.opponent_xi) == 11


def test_xi_uses_only_prior_data(t, rr_squad):
    """A recommendation made before the Final must not change if the Final's balls are removed."""
    a = recommend_xi(t, rr_squad, "GT", "Narendra Modi Stadium, Ahmedabad", as_of="2022-05-29")
    from src.stats.impact import revalue
    from src.stats.matchups import pair_stats
    t2 = dict(t)
    # a consistent dataset that simply ends before the Final
    t2["balls"] = revalue(t["balls"][t["balls"].match_id != 1312200])
    t2["pairs"] = pair_stats(t2["balls"])
    t2["match_players"] = t["match_players"][t["match_players"].match_id != 1312200]
    b = recommend_xi(t2, rr_squad, "GT", "Narendra Modi Stadium, Ahmedabad", as_of="2022-05-29")
    assert a.xi.player.tolist() == b.xi.player.tolist()
    assert a.xi.total.round(6).tolist() == b.xi.total.round(6).tolist()


def test_xi_overseas_limit(t, rr_squad):
    overseas = ["JC Buttler", "SO Hetmyer", "TA Boult", "OC McCoy", "NM Coulter-Nile", "HE van der Dussen",
                "DJ Mitchell", "JDS Neesham"]
    info = pd.DataFrame({"player": rr_squad,
                         "nationality": ["Overseas" if p in overseas else "India" for p in rr_squad]})
    info["is_overseas"] = info.nationality.ne("India")
    t2 = dict(t)
    t2["player_info"] = info
    r = recommend_xi(t2, rr_squad, "GT", "Narendra Modi Stadium, Ahmedabad", as_of="2022-05-29")
    assert r.xi.is_overseas.sum() <= 4
    assert "overseas" in set(r.constraints.constraint)


def test_xi_unknown_player_and_keeper_override(t):
    squad = ["V Kohli", "F du Plessis", "GJ Maxwell", "RM Patidar", "Shahbaz Ahmed", "HV Patel", "Mohammed Siraj",
             "JR Hazlewood", "PWH de Silva", "Harshal Patel", "New Keeper", "SS Prabhudessai", "Akash Deep"]
    r = recommend_xi(t, squad, "MI", "M Chinnaswamy Stadium", as_of="2022-06-01",
                     overrides={"New Keeper": {"is_keeper": True, "batting_position": 6}})
    assert len(r.xi) == 11
    assert r.xi.is_keeper.sum() >= 1
    assert any("No IPL history" in w for w in r.warnings)


def test_xi_small_squad_warns(t):
    r = recommend_xi(t, ["V Kohli", "JJ Bumrah", "MS Dhoni"], cfg=XIConfig())
    assert len(r.xi) == 3
    assert any("only 3" in w for w in r.warnings)


# --------------------------------------------------------------------------
# Phase 5: in-match engines
# --------------------------------------------------------------------------
from src.engine.alerts import match_alerts  # noqa: E402
from src.engine.batting_order import aggression, suggest_batters  # noqa: E402
from src.engine.bowler_suggest import suggest_bowlers  # noqa: E402
from src.engine.match_state import eligible_bowlers, innings_state, make_delivery  # noqa: E402


@pytest.fixture(scope="session")
def final(t):
    b = t["balls"]
    f = b[b.match_id == 1312200]
    return f[f.innings == 1], f[f.innings == 2]


def test_innings_state_matches_scorecard(final):
    i1, i2 = final
    s1 = innings_state(i1)
    assert (s1.runs, s1.wkts, s1.legal_balls) == (130, 9, 120)
    assert sum(s1.bowler_overs.values()) == 20 and max(s1.bowler_overs.values()) <= 4
    s2 = innings_state(i2, 2, s1.runs + 1)
    assert (s2.runs, s2.wkts) == (133, 3) and s2.is_complete
    assert s2.batter_runs["Shubman Gill"] == 45


def test_strike_rotation_live():
    d = [make_delivery(0, "A", "B", "X", 1), make_delivery(0, "B", "A", "X", 0),
         make_delivery(0, "B", "A", "X", 0, "wides", 2)]          # wide + 1 run -> they crossed
    s = innings_state(d)
    assert s.striker == "A" and s.non_striker == "B"
    d += [make_delivery(0, "A", "B", "X", 4), make_delivery(0, "A", "B", "X", 0),
          make_delivery(0, "A", "B", "X", 0), make_delivery(0, "A", "B", "X", 1)]  # 6th legal ball, single
    s = innings_state(d)
    assert s.legal_balls == 6 and s.over_complete and s.next_over == 1
    assert s.striker == "B" or s.striker == "A"
    # single on last ball -> B on strike... then end-of-over swap -> A on strike
    assert s.striker == "A" and s.last_over_bowler == "X"
    assert eligible_bowlers(s, ["X", "Y"]) == ["Y"]


def test_wicket_and_bowler_credit():
    d = [make_delivery(0, "A", "B", "X", 0, is_wicket=True, kind="bowled"),
         make_delivery(0, "C", "B", "X", 0, is_wicket=True, player_out="B", kind="run out")]
    s = innings_state(d)
    assert s.wkts == 2 and s.bowler_wkts["X"] == 1
    assert s.striker == "C" and s.non_striker is None


def test_bowler_suggestion_rules(t, final):
    i1, i2 = final
    hist = t["balls"][t["balls"].date < "2022-05-29"]
    from src.stats.matchups import pair_stats
    pairs = pair_stats(hist)
    m = t["matches"].set_index("match_id").loc[1312200]
    rr = list(m.team1_players) if m.team1 == "Rajasthan Royals" else list(m.team2_players)
    s = innings_state(i2[i2.over < 10], 2, 131)
    sug = suggest_bowlers(hist, pairs, s, rr, top=0)
    assert s.last_over_bowler not in set(sug.bowler)
    assert all(s.bowler_overs.get(b, 0) < 4 for b in sug.bowler)
    top3 = suggest_bowlers(hist, pairs, s, rr, top=3)
    assert len(top3) == 3 and not top3.part_timer.any()
    assert top3.reason_text.str.len().gt(0).all()
    # a bowler who has bowled 4 overs is never eligible
    s1 = innings_state(i1)
    four = [b for b, o in s1.bowler_overs.items() if o >= 4]
    assert not set(four) & set(eligible_bowlers(s1, list(s1.bowler_overs)))


def test_batting_order(t, final):
    hist = t["balls"][t["balls"].date < "2022-05-29"]
    from src.stats.matchups import pair_stats
    pairs = pair_stats(hist)
    r = suggest_batters(hist, pairs, ["DA Miller", "Yash Dayal", "R Tewatia"], 16, 24, 5, ["TA Boult"])
    assert r.batter.iloc[0] == "DA Miller" and r.batter.iloc[-1] == "Yash Dayal"
    assert aggression(12, 6) > aggression(90, 9)


def test_alerts():
    dots = [make_delivery(0, "A", "B", "X", 0) for _ in range(6)]
    a = match_alerts(dots)
    assert any(x["type"] == "dots" for x in a)
    w = [make_delivery(0, "A", "B", "X", 0, is_wicket=True, kind="bowled"),
         make_delivery(0, "C", "B", "X", 1), make_delivery(0, "B", "C", "X", 0, is_wicket=True, kind="lbw")]
    assert any(x["type"] == "collapse" for x in match_alerts(w))
    p = [make_delivery(o, "A", "B", "X", 6) for o in range(8)] + [make_delivery(8, "A", "B", "X", 4)]
    assert any(x["type"] == "partnership" and "50-run" in x["message"] for x in match_alerts(p))
    assert any(x["type"] == "milestone" for x in match_alerts(p))
    # RRR rising: 80 singles, then 12 dot balls late in a chase (need 61 off 40 -> 61 off 28)
    slow = [make_delivery(i // 6, "A", "B", "X", 1) for i in range(80)] + \
           [make_delivery(13 + i // 6, "A", "B", "X", 0) for i in range(12)]
    assert any(x["type"] == "rrr" for x in match_alerts(slow, target=141))
    # ...but not early in a chase, where 12 dots only lift the rate by ~1
    early = [make_delivery(i // 6, "A", "B", "X", 0) for i in range(14)]
    assert not any(x["type"] == "rrr" for x in match_alerts(early, target=180))


# --------------------------------------------------------------------------
# Laws of cricket in the live engine
# --------------------------------------------------------------------------
from src.engine.match_state import (available_batters, max_overs_per_bowler, phase_name,  # noqa: E402
                                    valid_dismissals)


def _over(o, bowler, n=6, batter="A", non="B"):
    return [make_delivery(o, batter, non, bowler, 0) for _ in range(n)]


def test_no_part_of_consecutive_overs():
    # X starts over 1, gets injured after 2 balls, Y finishes it: neither may bowl over 2
    d = _over(0, "X", 2) + _over(0, "Y", 4)
    s = innings_state(d)
    assert s.over_complete and s.last_over_bowlers == {"X", "Y"}
    assert eligible_bowlers(s, ["X", "Y", "Z"]) == ["Z"]
    # mid-over: options for the *following* over exclude everyone bowling the current one
    s2 = innings_state(_over(0, "Z") + _over(1, "X", 3))
    assert not s2.over_complete and eligible_bowlers(s2, ["X", "Y", "Z"]) == ["Y", "Z"]  # Z bowled over 1, not over 2


def test_over_limit_one_fifth():
    assert max_overs_per_bowler(20) == 4 and max_overs_per_bowler(12) == 3 and max_overs_per_bowler(7) == 2
    d = []
    for o in range(0, 8, 2):
        d += _over(o, "X") + _over(o + 1, "Y")
    s = innings_state(d)
    assert s.bowler_overs["X"] == 4 and "X" not in eligible_bowlers(s, ["X", "Z"])
    s12 = innings_state(d[:36], total_overs=12)  # 3 overs each in a 12-over game
    assert s12.bowler_overs["X"] == 3 and "X" not in eligible_bowlers(s12, ["X", "Z"])
    assert s12.max_balls == 72


def test_reduced_over_phases():
    assert [phase_name(o) for o in (0, 5, 6, 14, 15, 19)] == ["Powerplay"] * 2 + ["Middle"] * 2 + ["Death"] * 2
    assert phase_name(2, 10) == "Powerplay" and phase_name(3, 10) == "Middle" and phase_name(8, 10) == "Death"


def test_free_hit_rules():
    s = innings_state([make_delivery(0, "A", "B", "X", 0, "noballs", 1)])
    assert s.free_hit and s.legal_balls == 0
    assert valid_dismissals(None, free_hit=True) == ["run out", "retired hurt", "retired out", "obstructing the field"]
    # free hit carries over a wide, ends after a legal delivery
    s = innings_state([make_delivery(0, "A", "B", "X", 0, "noballs", 1), make_delivery(0, "A", "B", "X", 0, "wides", 1)])
    assert s.free_hit
    s = innings_state([make_delivery(0, "A", "B", "X", 0, "noballs", 1), make_delivery(0, "A", "B", "X", 2)])
    assert not s.free_hit
    assert "stumped" in valid_dismissals("wides") and "caught" not in valid_dismissals("wides")
    assert "bowled" not in valid_dismissals("noballs") and "run out" in valid_dismissals("noballs")


def test_noball_and_wide_accounting():
    nb = make_delivery(0, "A", "B", "X", 4, "noballs", 1)
    assert nb["total_run"] == 5 and nb["bowler_runs"] == 5 and nb["ball_faced"] and not nb["legal_ball"]
    nbb = make_delivery(0, "A", "B", "X", 0, "noballs", 3)   # no-ball + 2 byes
    assert nbb["bowler_runs"] == 1 and nbb["total_run"] == 3
    wd = make_delivery(0, "A", "B", "X", 3, "wides", 5)      # bat runs impossible off a wide
    assert wd["batsman_run"] == 0 and wd["bowler_runs"] == 5 and not wd["ball_faced"]
    # strike: a single off a no-ball crosses; a wide to the boundary (5 wd) does not
    assert innings_state([make_delivery(0, "A", "B", "X", 1, "noballs", 1)]).striker == "B"
    assert innings_state([make_delivery(0, "A", "B", "X", 0, "wides", 5)]).striker == "A"
    assert innings_state([make_delivery(0, "A", "B", "X", 0, "wides", 2)]).striker == "B"


def test_caught_new_batter_on_strike():
    d = [make_delivery(0, "A", "B", "X", 0, is_wicket=True, kind="caught")]
    s = innings_state(d)
    assert s.striker is None and s.non_striker == "B"          # incoming batter faces
    # caught on the last ball of the over: the over ends, so the new batter is at the non-striker's end
    d = _over(0, "X", 5) + [make_delivery(0, "A", "B", "X", 0, is_wicket=True, kind="caught")]
    s = innings_state(d)
    assert s.striker == "B" and s.non_striker is None


def test_retired_hurt_can_resume():
    d = [make_delivery(0, "A", "B", "X", 0, is_wicket=True, kind="retired hurt")]
    s = innings_state(d)
    assert s.wkts == 0 and "A" in s.retired and "A" not in s.out
    assert "A" in available_batters(s, ["A", "B", "C"]) and "C" in available_batters(s, ["A", "B", "C"])
    s = innings_state(d + [make_delivery(0, "C", "B", "X", 1), make_delivery(0, "B", "C", "X", 0, is_wicket=True,
                                                                               kind="bowled"),
                           make_delivery(0, "A", "C", "X", 0)])
    assert "A" not in s.retired and s.wkts == 1


def test_seven_ball_over_from_data(t):
    b = t["balls"]
    inn = b[(b.match_id == 392198) & (b.innings == 2)]
    s = innings_state(inn[inn.over <= 10], 2)
    assert s.bowler_overs["A Mishra"] <= 4
    assert s.legal_balls == 66  # 11 overs, the umpire's 7th ball not counted


def test_xi_empty_squad(t):
    r = recommend_xi(t, [], "GT", None, "2022-03-01")
    assert r.xi.empty and r.warnings

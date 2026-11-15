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

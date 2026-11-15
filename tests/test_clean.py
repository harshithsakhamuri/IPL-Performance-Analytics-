"""Phase 1: cleaning pipeline tests."""
import re

import pandas as pd
import pytest

from src.data import mappings as M
from src.data.clean import season_to_year
from src.data.load import cricsheet_match_to_rows


# --------------------------------------------------------------------------
# Required: 2022 Final
# --------------------------------------------------------------------------
def test_2022_final_scores(tables):
    b = tables["balls"]
    f = b[b.match_id == 1312200]
    card = f.groupby("batting_team").agg(runs=("total_run", "sum"), wkts=("is_wicket", "sum"))
    assert card.loc["Rajasthan Royals"].tolist() == [130, 9]
    assert card.loc["Gujarat Titans"].tolist() == [133, 3]


def test_2022_final_buttler(tables):
    b = tables["balls"]
    jb = b[(b.match_id == 1312200) & (b.batter == "JC Buttler")]
    assert jb.batsman_run.sum() == 39
    assert jb.ball_faced.sum() == 35


# --------------------------------------------------------------------------
# Required: legal-ball limits
# --------------------------------------------------------------------------
def test_innings_at_most_120_legal_balls(tables):
    b = tables["balls"]
    counted = b[b.legal_ball & ~b.excess_ball]
    assert counted.groupby(["match_id", "innings"]).size().max() <= 120


def test_bowler_at_most_4_overs(tables):
    b = tables["balls"]
    counted = b[b.legal_ball & ~b.excess_ball]
    assert counted.groupby(["match_id", "bowler"]).size().max() <= 24


def test_excess_balls_are_only_umpire_miscounts(tables):
    """The raw data has 15 real 7-ball overs; each has exactly one flagged ball."""
    b = tables["balls"]
    ex = b[b.excess_ball]
    assert len(ex) == 15
    assert ex.groupby(["match_id", "innings", "over"]).size().eq(1).all()
    legal_per_over = b[b.legal_ball].groupby(["match_id", "innings", "over"]).size()
    assert legal_per_over.max() == 7
    assert (legal_per_over == 7).sum() == 15


# --------------------------------------------------------------------------
# Required: no unmapped duplicates
# --------------------------------------------------------------------------
def _norm(name: str) -> str:
    core = name.split(",")[0].lower()
    core = re.sub(r"[^a-z0-9 ]", " ", core)
    stop = {"stadium", "the", "dr", "cricket", "ground"}
    return " ".join(w for w in core.split() if w not in stop)


def test_every_raw_venue_is_mapped(raw):
    m, _ = raw
    assert set(m.Venue) <= set(M.VENUE_MAP)


def test_canonical_venues_have_no_lookalike_duplicates():
    canon = sorted(set(M.VENUE_MAP.values()))
    normed = [_norm(v) for v in canon]
    assert len(set(normed)) == len(canon), "two canonical venues normalise to the same name"


def test_lookalike_raw_venues_map_to_same_ground():
    groups: dict[str, set[str]] = {}
    for rawname, canon in M.VENUE_MAP.items():
        groups.setdefault(_norm(rawname), set()).add(canon)
    bad = {k: v for k, v in groups.items() if len(v) > 1}
    assert not bad


def test_venue_count_and_cities(tables):
    m = tables["matches"]
    assert m.venue.nunique() == 33
    assert set(m.venue) <= set(M.VENUE_CITY)
    assert m.city.notna().all()
    assert "Bangalore" not in set(m.city)


def test_every_raw_team_is_mapped(raw):
    m, b = raw
    names = set(m.Team1) | set(m.Team2) | set(b.BattingTeam)
    assert names <= set(M.TEAM_TO_FRANCHISE)


def test_franchise_renames(tables):
    m = tables["matches"]
    fid = dict(zip(m.team1, m.team1_fid)) | dict(zip(m.team2, m.team2_fid))
    assert fid["Delhi Daredevils"] == fid["Delhi Capitals"] == "DC"
    assert fid["Kings XI Punjab"] == fid["Punjab Kings"] == "PBKS"
    assert fid["Rising Pune Supergiants"] == fid["Rising Pune Supergiant"] == "RPS"
    assert len(set(m.team1_fid) | set(m.team2_fid)) == 15
    # display names are preserved
    assert "Delhi Daredevils" in set(m.team1) | set(m.team2)
    defunct = set(m.loc[m.team1_defunct, "team1_fid"]) | set(m.loc[m.team2_defunct, "team2_fid"])
    assert defunct == {"DCG", "KTK", "PWI", "GL", "RPS"}


# --------------------------------------------------------------------------
# Other cleaning rules
# --------------------------------------------------------------------------
@pytest.mark.parametrize("raw_s,year", [("2007/08", 2008), ("2009/10", 2010), ("2020/21", 2020),
                                        ("2009", 2009), ("2022", 2022), (2015, 2015)])
def test_season_to_year(raw_s, year):
    assert season_to_year(raw_s) == year


def test_seasons(tables):
    assert sorted(tables["matches"].season.unique()) == list(range(2008, 2023))


def test_super_overs_split(tables):
    b, so, m = tables["balls"], tables["super_overs"], tables["matches"]
    assert b.innings.max() == 2
    assert so.innings.min() == 3
    assert so.match_id.nunique() == 14
    assert set(so.match_id) == set(m.loc[m.is_super_over, "match_id"])


def test_match_flags(tables):
    m = tables["matches"]
    assert m.is_no_result.sum() == 4
    assert m.has_result.sum() == 946
    assert m.is_dl.sum() == 19
    assert m.loc[m.match_number == "Final", "match_stage"].eq("Playoff").all()
    assert m.match_stage.value_counts()["Playoff"] == 58


def test_bowler_runs(tables):
    b = tables["balls"]
    not_charged = b.extra_type.isin(["byes", "legbyes", "penalty"]).fillna(False)
    assert (b.bowler_runs[not_charged] == b.batsman_run[not_charged]).all()
    wides = b.extra_type.eq("wides").fillna(False)
    assert (b.bowler_runs[wides] == b.total_run[wides]).all()
    # no-ball: penalty (1) + runs off the bat; byes / leg-byes run off a no-ball are not the bowler's
    nb = b.extra_type.eq("noballs").fillna(False)
    assert (b.bowler_runs[nb] == b.batsman_run[nb] + 1).all()
    assert (b.noball_byes[nb] == b.extras_run[nb] - 1).all()
    assert b.noball_byes[nb].gt(0).sum() == 16
    plain = b.extra_type.isna()
    assert (b.bowler_runs[plain] == b.total_run[plain]).all()


def test_ball_flags(tables):
    b = tables["balls"]
    wides = b.extra_type.eq("wides").fillna(False)
    noballs = b.extra_type.eq("noballs").fillna(False)
    assert not b.legal_ball[wides | noballs].any()
    assert not b.ball_faced[wides].any()
    assert b.ball_faced[noballs].all()
    assert not b.bowler_wicket[b.kind.eq("run out").fillna(False)].any()
    assert b.bowler_wicket[b.kind.eq("bowled").fillna(False)].all()
    assert not (b.is_four & b.non_boundary.eq(1)).any()
    assert set(b.phase.unique()) == {"Powerplay", "Middle", "Death"}
    assert b.loc[b.over == 5, "phase"].eq("Powerplay").all()
    assert b.loc[b.over == 15, "phase"].eq("Death").all()


def test_batting_positions(tables):
    pos = tables["batting_positions"]
    # contiguous 1..n in every innings
    g = pos.groupby(["match_id", "innings"]).batting_position
    assert (g.max() == g.count()).all()
    assert pos.batting_position.max() <= 11
    f = pos[(pos.match_id == 1312200) & (pos.innings == 1)].set_index("player").batting_position
    assert f["YBK Jaiswal"] == 1 and f["JC Buttler"] == 2 and f["SV Samson"] == 3


def test_keepers(tables):
    k, mp = tables["keepers"], tables["match_players"]
    assert {"MS Dhoni", "KD Karthik", "WP Saha"} <= set(k.player)
    # keeper must be in their team's XI, unless flagged as a substitute fielder
    xi = set(zip(mp.match_id, mp.fid, mp.player))
    in_xi = [(r.match_id, r.fid, r.player) in xi for r in k.itertuples()]
    assert (pd.Series(in_xi, index=k.index) == ~k.is_substitute).all()
    assert k.is_substitute.sum() == 1  # AP Tare, MI, 2018


def test_match_players(tables):
    mp = tables["match_players"]
    assert len(mp) == 950 * 22
    assert mp.groupby(["match_id", "fid"]).size().eq(11).all()


def test_parquet_roundtrip(tables, tmp_path):
    from src.data.clean import save_tables
    save_tables(tables, tmp_path)
    m = pd.read_parquet(tmp_path / "matches.parquet")
    assert len(m) == 950
    assert isinstance(list(m.team1_players.iloc[0]), list) and len(m.team1_players.iloc[0]) == 11


# --------------------------------------------------------------------------
# Cricsheet converter (for appending 2023+ data)
# --------------------------------------------------------------------------
def test_cricsheet_conversion():
    data = {
        "info": {
            "city": "Ahmedabad", "dates": ["2023-03-31"], "season": "2023",
            "event": {"name": "Indian Premier League", "match_number": 1},
            "teams": ["Gujarat Titans", "Chennai Super Kings"],
            "venue": "Narendra Modi Stadium, Ahmedabad",
            "toss": {"winner": "Gujarat Titans", "decision": "field"},
            "outcome": {"winner": "Gujarat Titans", "by": {"wickets": 5}},
            "player_of_match": ["Rashid Khan"],
            "players": {"Gujarat Titans": ["A"] * 11, "Chennai Super Kings": ["B"] * 11},
            "officials": {"umpires": ["U1", "U2"]},
        },
        "innings": [{
            "team": "Chennai Super Kings",
            "overs": [{"over": 0, "deliveries": [
                {"batter": "X", "bowler": "Y", "non_striker": "Z",
                 "runs": {"batter": 0, "extras": 1, "total": 1}, "extras": {"wides": 1}},
                {"batter": "X", "bowler": "Y", "non_striker": "Z",
                 "runs": {"batter": 0, "extras": 0, "total": 0},
                 "wickets": [{"player_out": "X", "kind": "caught", "fielders": [{"name": "F"}]}]},
            ]}],
        }],
    }
    mrow, balls = cricsheet_match_to_rows(data, 9999)
    assert mrow["WonBy"] == "Wickets" and mrow["Margin"] == 5 and mrow["SuperOver"] == "N"
    assert mrow["MatchNumber"] == "1"
    assert len(balls) == 2
    assert balls[0]["extra_type"] == "wides" and balls[0]["ballnumber"] == 1
    assert balls[1]["isWicketDelivery"] == 1 and balls[1]["fielders_involved"] == "F"
    assert balls[1]["BattingTeam"] == "Chennai Super Kings"


def test_team_wicket_excludes_retired_hurt(tables):
    b = tables["balls"]
    rh = b.kind.eq("retired hurt").fillna(False)
    assert rh.sum() == 13 and not b.team_wicket[rh].any()
    assert b.team_wicket[b.kind.eq("retired out").fillna(False)].all()


def test_counted_balls(tables):
    b = tables["balls"]
    assert (b.counted_ball == (b.legal_ball & ~b.excess_ball)).all()
    assert b[b.counted_ball].groupby(["match_id", "innings", "over"]).size().max() == 6


def test_reduced_overs_detected(tables):
    m = tables["matches"].set_index("match_id")
    assert m.is_dl.sum() == 19
    assert m.is_reduced.sum() == 28
    assert m.loc[598068, "scheduled_balls_1"] == 48      # 8-over match, 2013
    assert m.loc[336010, "scheduled_balls_1"] == 96      # 16 overs a side, 2008
    assert m.loc[336010, "scheduled_balls_2"] == 96
    assert m.loc[1312200, "scheduled_balls_1"] == 120 and not m.loc[1312200, "is_reduced"]
    assert m.loc[335987, "scheduled_balls_1"] == 120     # 119 balls = umpire miscount, not reduced


def test_inferred_keepers(tables):
    mp = tables["match_players"]
    per_team = mp.groupby(["match_id", "fid"]).kept_wicket.sum()
    assert per_team.max() == 1                   # never two keepers in one XI
    assert per_team.mean() > 0.75                # inferred for most team-matches
    f = mp[mp.match_id == 1312200].set_index("player")
    assert f.loc["SV Samson", "kept_wicket"] and f.loc["WP Saha", "kept_wicket"]

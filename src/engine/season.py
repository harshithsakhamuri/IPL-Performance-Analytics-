"""Season tracker: points progression, player form, Monte Carlo playoff probabilities."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.prematch import elo_ratings, fixture_features
from src.stats.team import points_table, team_results


def league_fixtures(matches: pd.DataFrame, season: int) -> pd.DataFrame:
    return matches[(matches.season == season) & (matches.match_stage == "League")].sort_values(["date", "match_id"])


def points_progression(matches: pd.DataFrame, season: int) -> pd.DataFrame:
    """Cumulative points per team after each of its league games."""
    r = team_results(league_fixtures(matches, season))
    r["pts"] = np.where(r.has_result, 2 * r.won.fillna(0), 1)
    r = r.sort_values(["date", "match_id"])
    r["game"] = r.groupby("fid").cumcount() + 1
    r["cum_pts"] = r.groupby("fid").pts.cumsum()
    return r[["fid", "team", "date", "game", "cum_pts", "won", "opp_fid"]]


def player_form(balls: pd.DataFrame, match_players: pd.DataFrame, season: int, fid: str) -> pd.DataFrame:
    """Per player, per match: runs, wickets and value above par, with season cumulatives."""
    mp = match_players[(match_players.season == season) & (match_players.fid == fid)]
    ids = mp.match_id.unique()
    b = balls[balls.match_id.isin(ids)]
    bat = b[b.batting_fid == fid].groupby(["match_id", "batter"]).agg(runs=("batsman_run", "sum"),
                                                                    balls=("ball_faced", "sum"),
                                                                    bat_value=("bat_value", "sum"))
    bat.index.names = ["match_id", "player"]
    bowl = b[b.bowling_fid == fid].groupby(["match_id", "bowler"]).agg(wkts=("bowler_wicket", "sum"),
                                                                     conceded=("bowler_runs", "sum"),
                                                                     bowled=("counted_ball", "sum"),
                                                                     bowl_value=("bowl_value", "sum"))
    bowl.index.names = ["match_id", "player"]
    f = mp[["match_id", "date", "player", "opp_fid"]].set_index(["match_id", "player"]).join(bat).join(bowl)
    f = f.fillna({"runs": 0, "balls": 0, "bat_value": 0, "wkts": 0, "conceded": 0, "bowled": 0, "bowl_value": 0})
    f["value"] = f.bat_value + f.bowl_value
    f = f.reset_index().sort_values(["player", "date"])
    g = f.groupby("player")
    f["cum_runs"] = g.runs.cumsum()
    f["cum_wkts"] = g.wkts.cumsum()
    f["cum_value"] = g.value.cumsum()
    f["rolling_value_3"] = g.value.transform(lambda s: s.rolling(3, min_periods=1).mean())
    return f


def player_season_summary(form: pd.DataFrame) -> pd.DataFrame:
    g = form.groupby("player")
    s = pd.DataFrame({"matches": g.match_id.nunique(), "runs": g.runs.sum(), "balls": g.balls.sum(),
                      "wkts": g.wkts.sum(), "bowled": g.bowled.sum(), "conceded": g.conceded.sum(),
                      "value": g.value.sum(), "last3_value": g.value.apply(lambda s: s.tail(3).mean())})
    s["sr"] = (100 * s.runs / s.balls.replace(0, np.nan)).round(1)
    s["econ"] = (6 * s.conceded / s.bowled.replace(0, np.nan)).round(2)
    s["trend"] = np.where(s.last3_value > s.value / s.matches + 3, "▲ rising",
                          np.where(s.last3_value < s.value / s.matches - 3, "▼ falling", "● steady"))
    return s.sort_values("value", ascending=False).reset_index()


def simulate_playoffs(model, matches: pd.DataFrame, innings: pd.DataFrame, season: int, upto,
                      n_sims: int = 5000, top_n: int = 4, nrr_noise: float = 0.35, seed: int = 0) -> pd.DataFrame:
    """Monte Carlo over the remaining league fixtures using the pre-match model.

    Fixture probabilities use only results up to `upto` (form is frozen at the cutoff).
    Ties on points are broken by current NRR plus Gaussian noise (std `nrr_noise`).
    """
    upto = pd.Timestamp(upto)
    fx = league_fixtures(matches, season)
    played = fx[fx.date <= upto]
    remaining = fx[fx.date > upto]
    table = points_table(matches, innings, season, upto=upto)
    teams = sorted(set(fx.team1_fid) | set(fx.team2_fid))
    base_pts = table.set_index("fid").Pts.reindex(teams).fillna(0).to_numpy(float)
    nrr = table.set_index("fid").NRR.reindex(teams).fillna(0).to_numpy(float)
    idx = {f: i for i, f in enumerate(teams)}

    hist = matches[matches.date <= upto]
    elo = elo_ratings(hist, upto_season=season)
    probs = []
    for r in remaining.itertuples():
        f = fixture_features(hist, r.team1_fid, r.team2_fid, r.venue, r.date, season, elo)
        probs.append(float(model.predict_proba(pd.DataFrame([f]))[0]))
    probs = np.array(probs)

    rng = np.random.default_rng(seed)
    n_rem = len(remaining)
    pts = np.tile(base_pts, (n_sims, 1))
    if n_rem:
        wins1 = rng.random((n_sims, n_rem)) < probs
        t1 = remaining.team1_fid.map(idx).to_numpy()
        t2 = remaining.team2_fid.map(idx).to_numpy()
        for j in range(n_rem):
            pts[:, t1[j]] += 2 * wins1[:, j]
            pts[:, t2[j]] += 2 * ~wins1[:, j]
    tiebreak = nrr + rng.normal(0, nrr_noise, size=(n_sims, len(teams))) * (n_rem > 0)
    key = pts * 1000 + tiebreak
    order = np.argsort(-key, axis=1)
    rank = np.empty_like(order)
    rank[np.arange(n_sims)[:, None], order] = np.arange(len(teams))
    out = pd.DataFrame({
        "fid": teams, "points_now": base_pts.astype(int), "nrr_now": nrr.round(3),
        "played": table.set_index("fid").P.reindex(teams).fillna(0).astype(int).to_numpy(),
        "expected_points": pts.mean(axis=0).round(1),
        "p_top2": (rank < 2).mean(axis=0), f"p_top{top_n}": (rank < top_n).mean(axis=0),
        "p_first": (rank == 0).mean(axis=0),
    })
    out.attrs["remaining"] = remaining.assign(p_team1=probs)[["date", "team1_fid", "team2_fid", "venue", "p_team1"]]
    out.attrs["played"] = len(played)
    return out.sort_values([f"p_top{top_n}", "expected_points"], ascending=False).reset_index(drop=True)

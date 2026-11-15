"""Scorecards, fall of wickets, Manhattan/worm data and player ratings for a single match."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.clean import batting_positions
from src.data.mappings import NOT_OUT_DISMISSALS
from src.stats._util import div, overs_str


def dismissal_text(kind, bowler, fielders) -> str:
    f = (fielders or "").strip() if isinstance(fielders, str) else ""
    return {
        "caught": f"c {f} b {bowler}", "caught and bowled": f"c & b {bowler}", "bowled": f"b {bowler}",
        "lbw": f"lbw b {bowler}", "stumped": f"st {f} b {bowler}", "run out": f"run out ({f})" if f else "run out",
        "hit wicket": f"hit wicket b {bowler}", "retired hurt": "retired hurt", "retired out": "retired out",
        "obstructing the field": "obstructing the field",
    }.get(kind, str(kind))


def batting_card(inn: pd.DataFrame, xi: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    if inn.empty:
        return pd.DataFrame(), list(xi or [])
    pos = batting_positions(inn)
    g = inn.groupby("batter")
    runs = g.batsman_run.sum()
    balls = g.ball_faced.sum()
    fours = g.is_four.sum()
    sixes = g.is_six.sum()
    w = inn[inn.is_wicket & inn.player_out.notna()]
    how = {r.player_out: dismissal_text(r.kind, r.bowler, r.fielders_involved) for r in w.itertuples()}
    rows = []
    for r in pos.sort_values("batting_position").itertuples():
        p = r.player
        rows.append({"#": r.batting_position, "batter": p, "dismissal": how.get(p, "not out"),
                     "runs": int(runs.get(p, 0)), "balls": int(balls.get(p, 0)), "4s": int(fours.get(p, 0)),
                     "6s": int(sixes.get(p, 0))})
    card = pd.DataFrame(rows)
    card["SR"] = (100 * div(card.runs, card.balls)).round(1)
    dnb = [p for p in (xi or []) if p not in set(pos.player)]
    return card, dnb


def bowling_card(inn: pd.DataFrame) -> pd.DataFrame:
    if inn.empty:
        return pd.DataFrame()
    order = inn.drop_duplicates("bowler").bowler.tolist()
    b = inn.assign(wd=inn.extra_type.eq("wides").fillna(False), nb=inn.extra_type.eq("noballs").fillna(False))
    g = b.groupby("bowler")
    ov = b.groupby(["over", "bowler"]).agg(n=("legal_ball", "sum"), r=("bowler_runs", "sum"))
    maidens = ((ov.n >= 6) & (ov.r == 0)).groupby(level="bowler").sum()
    t = pd.DataFrame({
        "balls": g.legal_ball.sum(), "M": maidens, "R": g.bowler_runs.sum(), "W": g.bowler_wicket.sum(),
        "0s": g.bowler_dot.sum(), "4s": g.is_four.sum(), "6s": g.is_six.sum(), "WD": g.wd.sum(), "NB": g.nb.sum(),
    }).reindex(order).fillna(0).astype(int)
    t.insert(0, "O", [overs_str(x) for x in t.balls])
    t["Econ"] = (div(t.R, t.balls / 6)).round(2)
    return t.drop(columns="balls").rename_axis("bowler").reset_index()


def fall_of_wickets(inn: pd.DataFrame) -> pd.DataFrame:
    d = inn.assign(cum=inn.total_run.cumsum(), legal=inn.legal_ball.astype(int).cumsum())
    w = d[d.is_wicket & ~d.kind.isin(NOT_OUT_DISMISSALS)]
    return pd.DataFrame({"wkt": np.arange(1, len(w) + 1), "score": w.cum.to_numpy(), "player": w.player_out.to_numpy(),
                         "over": [overs_str(x) for x in w.legal]})


def extras_breakdown(inn: pd.DataFrame) -> dict:
    e = inn.groupby(inn.extra_type.fillna("none")).extras_run.sum()
    out = {k: int(e.get(k, 0)) for k in ("byes", "legbyes", "wides", "noballs", "penalty")}
    out["total"] = int(inn.extras_run.sum())
    return out


def manhattan(match_balls: pd.DataFrame) -> pd.DataFrame:
    g = match_balls.groupby(["innings", "batting_team", "over"])
    t = pd.DataFrame({"runs": g.total_run.sum(), "wkts": g.is_wicket.sum()}).reset_index()
    t["over_no"] = t.over + 1
    t["cum_runs"] = t.groupby("innings").runs.cumsum()
    return t


def scorecard(t: dict, match_id: int) -> dict:
    m = t["matches"].set_index("match_id").loc[match_id]
    b = t["balls"][t["balls"].match_id == match_id]
    xi = {m.team1: list(m.team1_players), m.team2: list(m.team2_players)}
    out = {"match": m, "innings": []}
    for i in (1, 2):
        inn = b[b.innings == i]
        if inn.empty:
            continue
        team = inn.batting_team.iloc[0]
        bc, dnb = batting_card(inn, xi.get(team))
        out["innings"].append({
            "innings": i, "team": team, "runs": int(inn.total_run.sum()),
            "wkts": int((inn.is_wicket & ~inn.kind.isin(NOT_OUT_DISMISSALS)).sum()),
            "overs": overs_str(int(inn.legal_ball.sum())), "batting": bc, "did_not_bat": dnb,
            "bowling": bowling_card(inn), "fow": fall_of_wickets(inn), "extras": extras_breakdown(inn),
        })
    out["manhattan"] = manhattan(b)
    return out


def match_ratings(match_balls: pd.DataFrame) -> pd.DataFrame:
    """Each player's runs / SR / economy vs the par for the phases and balls they were involved in.

    Par comes from the season x phase averages (bat_exp / bowl_exp columns). A wicket is worth 10 runs.
    rating = 6 + total_value / 7, clipped to 0..10 (6 = par).
    """
    b = match_balls
    bat = b.groupby(["batter", "batting_team"]).agg(runs=("batsman_run", "sum"), balls=("ball_faced", "sum"),
                                                    exp_runs=("bat_exp", "sum"), bat_value=("bat_value", "sum"),
                                                    out=("batter_out", "sum"))
    bat.index.names = ["player", "team"]
    bowl = b.groupby(["bowler", "bowling_team"]).agg(balls_bowled=("legal_ball", "sum"), conceded=("bowler_runs", "sum"),
                                                     exp_conceded=("bowl_exp", "sum"), wkts=("bowler_wicket", "sum"),
                                                     bowl_value=("bowl_value", "sum"))
    bowl.index.names = ["player", "team"]
    r = bat.join(bowl, how="outer").fillna(0).reset_index()
    r["sr"] = (100 * div(r.runs, r.balls)).round(1)
    r["par_sr"] = (100 * div(r.exp_runs, r.balls)).round(1)
    r["econ"] = div(r.conceded, r.balls_bowled / 6).round(2)
    r["par_econ"] = div(r.exp_conceded, r.balls_bowled / 6).round(2)
    r["runs_vs_par"] = (r.runs - r.exp_runs).round(1)
    r["conceded_vs_par"] = (r.exp_conceded - r.conceded).round(1)
    r["total_value"] = (r.bat_value + r.bowl_value).round(1)
    r["rating"] = np.clip(6 + r.total_value / 7, 0, 10).round(1)
    for c in ("runs", "balls", "balls_bowled", "conceded", "wkts", "out"):
        r[c] = r[c].astype(int)
    return r.sort_values("total_value", ascending=False).reset_index(drop=True)

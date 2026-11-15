"""Expected-value ("par") model per delivery, used for impact scores and ratings.

For every season x phase we compute league averages:
  bat_rpb  = batsman runs per ball faced       bat_opb  = batter dismissals per ball faced
  bowl_rpb = bowler runs per legal ball         bowl_wpb = bowler wickets per legal ball
Each delivery then gets an expected value and a value-above-par:
  bat_value  = runs - expected_runs - WICKET_RUNS * (dismissed - expected_dismissals)
  bowl_value = expected_conceded - conceded + WICKET_RUNS * (wicket - expected_wickets)
Values are in runs; positive is good for the player.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.mappings import NOT_OUT_DISMISSALS

# Run value of a wicket in T20 (marginal runs a dismissal costs the batting side).
WICKET_RUNS = 10.0


def expected_rates(balls: pd.DataFrame, keys=("season", "phase")) -> pd.DataFrame:
    b = balls
    batter_out = b["is_wicket"] & b["player_out"].eq(b["batter"]) & ~b["kind"].isin(NOT_OUT_DISMISSALS)
    g = b.assign(batter_out=batter_out).groupby(list(keys))
    r = pd.DataFrame({
        "faced": g["ball_faced"].sum(),
        "bat_runs": g["batsman_run"].sum(),
        "bat_outs": g["batter_out"].sum(),
        "legal": g["legal_ball"].sum(),
        "bowl_runs": g["bowler_runs"].sum(),
        "bowl_wkts": g["bowler_wicket"].sum(),
    })
    out = pd.DataFrame({
        "bat_rpb": r.bat_runs / r.faced,
        "bat_opb": r.bat_outs / r.faced,
        "bowl_rpb": r.bowl_runs / r.legal,
        "bowl_wpb": r.bowl_wkts / r.legal,
    })
    return out.reset_index()


def add_impact(balls: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Return balls with expected values, value-above-par and win flags added."""
    rates = expected_rates(balls)
    b = balls.merge(rates, on=["season", "phase"], how="left", validate="many_to_one")
    b["batter_out"] = (b["is_wicket"] & b["player_out"].eq(b["batter"])
                       & ~b["kind"].isin(NOT_OUT_DISMISSALS)).astype(bool)
    faced = b["ball_faced"].astype(float)
    legal = b["legal_ball"].astype(float)
    b["bat_exp"] = faced * b["bat_rpb"]
    b["bat_value"] = (b["batsman_run"] - b["bat_exp"]
                      - WICKET_RUNS * (b["batter_out"].astype(float) - faced * b["bat_opb"]))
    b["bowl_exp"] = legal * b["bowl_rpb"]
    b["bowl_value"] = (b["bowl_exp"] - b["bowler_runs"]
                       + WICKET_RUNS * (b["bowler_wicket"].astype(float) - legal * b["bowl_wpb"]))

    res = matches.set_index("match_id")[["winning_team_fid", "has_result", "is_reduced"]]
    w = res.reindex(b["match_id"])
    b["is_reduced"] = w["is_reduced"].to_numpy(dtype=bool)
    has = w["has_result"].to_numpy(dtype=bool)
    b["bat_won"] = np.where(has, (b["batting_fid"].to_numpy() == w["winning_team_fid"].to_numpy()), np.nan)
    b = b.drop(columns=["bat_rpb", "bat_opb", "bowl_rpb", "bowl_wpb"])
    return b


def revalue(balls: pd.DataFrame) -> pd.DataFrame:
    """Recompute bat_value / bowl_value using par rates estimated from `balls` itself.

    Engines that work "as of" a date pass only the deliveries before that date, so the par
    (season x phase averages) never includes the match being analysed or anything after it.
    """
    rates = expected_rates(balls)
    b = balls.drop(columns=[c for c in ("bat_exp", "bat_value", "bowl_exp", "bowl_value") if c in balls])
    r = rates.set_index(["season", "phase"]).reindex(pd.MultiIndex.from_arrays([b["season"], b["phase"]]))
    faced = b["ball_faced"].astype(float).to_numpy()
    legal = b["legal_ball"].astype(float).to_numpy()
    out_ = b["is_wicket"] & b["player_out"].eq(b["batter"]) & ~b["kind"].isin(NOT_OUT_DISMISSALS)
    b = b.copy()
    b["bat_exp"] = faced * r["bat_rpb"].to_numpy()
    b["bat_value"] = (b["batsman_run"].to_numpy() - b["bat_exp"].to_numpy()
                      - WICKET_RUNS * (out_.astype(float).to_numpy() - faced * r["bat_opb"].to_numpy()))
    b["bowl_exp"] = legal * r["bowl_rpb"].to_numpy()
    b["bowl_value"] = (b["bowl_exp"].to_numpy() - b["bowler_runs"].to_numpy()
                       + WICKET_RUNS * (b["bowler_wicket"].astype(float).to_numpy() - legal * r["bowl_wpb"].to_numpy()))
    return b

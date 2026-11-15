"""Batter-vs-bowler matchups."""
from __future__ import annotations

import pandas as pd

from src.stats._util import div
from src.stats.impact import WICKET_RUNS

DEFAULT_MIN_BALLS = 12


def pair_stats(balls: pd.DataFrame) -> pd.DataFrame:
    """Aggregate every (batter, bowler) pair. outs = bowler-credited dismissals of that batter."""
    b = balls.assign(
        pair_out=balls["bowler_wicket"] & balls["player_out"].eq(balls["batter"]),
        boundary=balls["is_four"] | balls["is_six"],
    )
    g = b.groupby(["batter", "bowler"])
    t = pd.DataFrame({
        "balls": g["ball_faced"].sum().astype(int),
        "runs": g["batsman_run"].sum().astype(int),
        "outs": g["pair_out"].sum().astype(int),
        "dots": g["batter_dot"].sum().astype(int),
        "fours": g["is_four"].sum().astype(int),
        "sixes": g["is_six"].sum().astype(int),
        "matches": g["match_id"].nunique(),
    }).reset_index()
    t["sr"] = 100 * div(t["runs"], t["balls"])
    t["dot_pct"] = 100 * div(t["dots"], t["balls"])
    t["balls_per_out"] = div(t["balls"], t["outs"])
    return t


def lookup(pairs: pd.DataFrame, batter: str, bowler: str) -> dict:
    r = pairs[(pairs["batter"] == batter) & (pairs["bowler"] == bowler)]
    if r.empty:
        return {"batter": batter, "bowler": bowler, "balls": 0, "runs": 0, "outs": 0, "dots": 0,
                "fours": 0, "sixes": 0, "matches": 0, "sr": float("nan"), "dot_pct": float("nan"),
                "balls_per_out": float("nan")}
    return r.iloc[0].to_dict()


def batter_baselines(pairs: pd.DataFrame) -> pd.DataFrame:
    """Career runs/ball and bowler-dismissals/ball for each batter (from pair table)."""
    g = pairs.groupby("batter")[["balls", "runs", "outs"]].sum()
    g["rpb"] = div(g["runs"], g["balls"])
    g["opb"] = div(g["outs"], g["balls"])
    return g


def bowler_baselines(pairs: pd.DataFrame) -> pd.DataFrame:
    g = pairs.groupby("bowler")[["balls", "runs", "outs"]].sum()
    g["rpb"] = div(g["runs"], g["balls"])
    g["opb"] = div(g["outs"], g["balls"])
    return g


def matchup_grid(pairs: pd.DataFrame, batters: list[str], bowlers: list[str],
                 min_balls: int = DEFAULT_MIN_BALLS, threshold: float = 0.25) -> pd.DataFrame:
    """Long table of every batter x bowler combination with a strength flag.

    value_per_ball compares the pair to the batter's own career rates:
        (runs - balls*rpb) - WICKET_RUNS*(outs - balls*opb), divided by balls.
    Positive = batter does better than usual against this bowler.
    """
    base = batter_baselines(pairs)
    full = pd.MultiIndex.from_product([batters, bowlers], names=["batter", "bowler"]).to_frame(index=False)
    g = full.merge(pairs, on=["batter", "bowler"], how="left")
    for c in ("balls", "runs", "outs", "dots", "fours", "sixes", "matches"):
        g[c] = g[c].fillna(0).astype(int)
    g["sr"] = 100 * div(g["runs"], g["balls"])
    rpb = g["batter"].map(base["rpb"]).fillna(1.2)
    opb = g["batter"].map(base["opb"]).fillna(0.05)
    g["value_per_ball"] = div((g["runs"] - g["balls"] * rpb) - WICKET_RUNS * (g["outs"] - g["balls"] * opb),
                              g["balls"])
    g["batter_career_sr"] = 100 * rpb
    g["flag"] = ""
    enough = g["balls"] >= min_balls
    g.loc[enough & (g["value_per_ball"] >= threshold), "flag"] = "batter strong"
    g.loc[enough & (g["value_per_ball"] <= -threshold), "flag"] = "bowler strong"
    g.loc[(g["balls"] > 0) & ~enough, "flag"] = "small sample"
    g["small_sample"] = ~enough
    return g


def grid_pivot(grid: pd.DataFrame, value: str = "sr") -> pd.DataFrame:
    return grid.pivot(index="batter", columns="bowler", values=value)

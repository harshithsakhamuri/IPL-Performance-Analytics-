"""Batting statistics (pure functions over the enriched balls table)."""
from __future__ import annotations

import pandas as pd

from src.data.mappings import NOT_OUT_DISMISSALS, PHASES
from src.stats._util import div

KIND_GROUPS = {
    "caught": "caught", "caught and bowled": "caught", "bowled": "bowled", "lbw": "lbw",
    "run out": "run_out", "stumped": "stumped",
}
OUT_KINDS = ["caught", "bowled", "lbw", "run_out", "stumped", "other"]


def dismissals(balls: pd.DataFrame) -> pd.DataFrame:
    """Rows where a batter (striker or non-striker) was dismissed (retired hurt excluded)."""
    w = balls[balls["is_wicket"] & balls["player_out"].notna() & ~balls["kind"].isin(NOT_OUT_DISMISSALS)]
    return w.assign(kind_group=w["kind"].map(KIND_GROUPS).fillna("other"))


def appearances(balls: pd.DataFrame) -> pd.DataFrame:
    """Unique (match, innings, player) where the player came to the crease."""
    a = pd.concat([
        balls[["match_id", "innings", "batter"]].rename(columns={"batter": "player"}),
        balls[["match_id", "innings", "non_striker"]].rename(columns={"non_striker": "player"}),
    ], ignore_index=True)
    return a.drop_duplicates()


def innings_scores(balls: pd.DataFrame) -> pd.DataFrame:
    g = balls.groupby(["match_id", "innings", "batter"])
    return pd.DataFrame({"runs": g["batsman_run"].sum(), "balls": g["ball_faced"].sum()}).reset_index()


def batting_stats(balls: pd.DataFrame) -> pd.DataFrame:
    """One row per batter over the given (already filtered) deliveries."""
    cols = ["player", "inns", "runs", "balls", "outs", "not_outs", "avg", "sr"]
    if balls.empty:
        return pd.DataFrame(columns=cols)
    b = balls
    g = b.groupby("batter")
    t = pd.DataFrame({
        "runs": g["batsman_run"].sum(),
        "balls": g["ball_faced"].sum(),
        "fours": g["is_four"].sum(),
        "sixes": g["is_six"].sum(),
        "dots": g["batter_dot"].sum(),
    })
    if "bat_value" in b:
        t["bat_value"] = g["bat_value"].sum()
    inns = appearances(b).groupby("player").size()
    w = dismissals(b)
    outs = w.groupby("player_out").size()
    idx = t.index.union(inns.index).union(outs.index)
    t = t.reindex(idx).fillna(0)
    t["inns"] = inns.reindex(idx, fill_value=0)
    t["outs"] = outs.reindex(idx, fill_value=0)
    for c in ("runs", "balls", "fours", "sixes", "dots"):
        t[c] = t[c].astype(int)
    t["not_outs"] = t["inns"] - t["outs"]
    t["avg"] = div(t["runs"], t["outs"])
    t["sr"] = 100 * div(t["runs"], t["balls"])
    t["boundary_pct"] = 100 * div(t["fours"] + t["sixes"], t["balls"])
    t["dot_pct"] = 100 * div(t["dots"], t["balls"])
    t["balls_per_dismissal"] = div(t["balls"], t["outs"])

    sc = innings_scores(b).set_index("batter")["runs"]
    sg = sc.groupby(level=0)
    t["hs"] = sg.max().reindex(idx).fillna(0).astype(int)
    t["s30"] = sc.between(30, 49).groupby(level=0).sum().reindex(idx, fill_value=0)
    t["s50"] = sc.between(50, 99).groupby(level=0).sum().reindex(idx, fill_value=0)
    t["s100"] = (sc >= 100).groupby(level=0).sum().reindex(idx, fill_value=0)

    kinds = w.groupby(["player_out", "kind_group"]).size().unstack(fill_value=0)
    for k in OUT_KINDS:
        t[f"out_{k}"] = (kinds[k] if k in kinds else pd.Series(dtype=int)).reindex(idx, fill_value=0)

    ph = b.groupby(["batter", "phase"]).agg(r=("batsman_run", "sum"), n=("ball_faced", "sum"))
    for name, _, _ in PHASES:
        key = name.lower()
        sub = ph.xs(name, level="phase") if name in ph.index.get_level_values("phase") else ph.iloc[0:0]
        t[f"balls_{key}"] = sub["n"].reindex(idx, fill_value=0).astype(int)
        t[f"sr_{key}"] = 100 * div(sub["r"].reindex(idx, fill_value=0), t[f"balls_{key}"])

    if "batter_position" in b:
        pos = b.groupby(["match_id", "innings", "batter"])["batter_position"].first()
        t["usual_position"] = pos.groupby(level="batter").median().reindex(idx)

    if "bat_won" in b:
        for label, val in (("wins", 1.0), ("losses", 0.0)):
            sub = b[b["bat_won"] == val]
            r = sub.groupby("batter")["batsman_run"].sum().reindex(idx, fill_value=0)
            n = sub.groupby("batter")["ball_faced"].sum().reindex(idx, fill_value=0)
            o = dismissals(sub).groupby("player_out").size().reindex(idx, fill_value=0)
            t[f"runs_in_{label}"] = r.astype(int)
            t[f"avg_in_{label}"] = div(r, o)
            t[f"sr_in_{label}"] = 100 * div(r, n)

    if "bat_value" in t:
        t["bat_impact"] = 100 * div(t["bat_value"], t["balls"])  # runs above par per 100 balls
    t.index.name = "player"
    return t.reset_index()


def batting_summary_by(balls: pd.DataFrame, key: str | list[str]) -> pd.DataFrame:
    """Lightweight batting summary grouped by any key(s) (season, venue, bowling_fid...)."""
    keys = [key] if isinstance(key, str) else list(key)
    if balls.empty:
        return pd.DataFrame(columns=keys + ["inns", "runs", "balls", "outs", "avg", "sr"])
    g = balls.groupby(keys)
    t = pd.DataFrame({
        "inns": g.apply(lambda d: d[["match_id", "innings"]].drop_duplicates().shape[0], include_groups=False),
        "runs": g["batsman_run"].sum(),
        "balls": g["ball_faced"].sum(),
        "fours": g["is_four"].sum(),
        "sixes": g["is_six"].sum(),
        "dots": g["batter_dot"].sum(),
    })
    t["outs"] = dismissals(balls).groupby(keys).size().reindex(t.index, fill_value=0)
    t["avg"] = div(t["runs"], t["outs"])
    t["sr"] = 100 * div(t["runs"], t["balls"])
    t["dot_pct"] = 100 * div(t["dots"], t["balls"])
    t["boundary_pct"] = 100 * div(t["fours"] + t["sixes"], t["balls"])
    return t.reset_index()


def player_batting_balls(balls: pd.DataFrame, player: str) -> pd.DataFrame:
    """Deliveries faced by the player plus deliveries on which they were run out as non-striker."""
    return balls[balls["batter"].eq(player) | (balls["player_out"].eq(player) & balls["non_striker"].eq(player))]

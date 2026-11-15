"""Bowling statistics (pure functions over the enriched balls table)."""
from __future__ import annotations

import pandas as pd

from src.data.mappings import PHASES
from src.stats._util import div

WKT_GROUPS = {"caught": "caught", "caught and bowled": "caught_and_bowled", "bowled": "bowled",
              "lbw": "lbw", "stumped": "stumped", "hit wicket": "hit_wicket"}
WKT_KINDS = ["caught", "caught_and_bowled", "bowled", "lbw", "stumped", "hit_wicket"]


def bowling_stats(balls: pd.DataFrame) -> pd.DataFrame:
    """One row per bowler over the given (already filtered) deliveries."""
    if balls.empty:
        return pd.DataFrame(columns=["player", "inns", "balls", "overs", "runs", "wkts", "econ"])
    b = balls.assign(
        boundary=balls["is_four"] | balls["is_six"],
        wide=balls["extra_type"].eq("wides").fillna(False),
        noball=balls["extra_type"].eq("noballs").fillna(False),
    )
    g = b.groupby("bowler")
    t = pd.DataFrame({
        "inns": g["match_id"].nunique(),
        "balls": g["counted_ball"].sum().astype(int),
        "runs": g["bowler_runs"].sum().astype(int),
        "wkts": g["bowler_wicket"].sum().astype(int),
        "dots": g["bowler_dot"].sum().astype(int),
        "boundaries": g["boundary"].sum().astype(int),
        "wides": g["wide"].sum().astype(int),
        "noballs": g["noball"].sum().astype(int),
    })
    if "bowl_value" in b:
        t["bowl_value"] = g["bowl_value"].sum()
    idx = t.index
    overs = t["balls"] / 6
    t["overs"] = (t["balls"] // 6) + (t["balls"] % 6) / 10
    t["econ"] = div(t["runs"], overs)
    t["avg"] = div(t["runs"], t["wkts"])
    t["sr"] = div(t["balls"], t["wkts"])
    t["dot_pct"] = 100 * div(t["dots"], t["balls"])
    t["boundary_pct"] = 100 * div(t["boundaries"], t["balls"])
    t["wides_per_over"] = div(t["wides"], overs)
    t["noballs_per_over"] = div(t["noballs"], overs)

    # Maidens: complete overs (6 legal balls, single bowler) with 0 runs charged
    ov = b.groupby(["match_id", "innings", "over", "bowler"]).agg(n=("counted_ball", "sum"), r=("bowler_runs", "sum"))
    maid = ((ov["n"] >= 6) & (ov["r"] == 0)).groupby(level="bowler").sum()
    t["maidens"] = maid.reindex(idx, fill_value=0).astype(int)

    per_match = b.groupby(["bowler", "match_id"]).agg(w=("bowler_wicket", "sum"), r=("bowler_runs", "sum"))
    t["hauls_3w"] = (per_match["w"] == 3).groupby(level="bowler").sum().reindex(idx, fill_value=0)
    t["hauls_4w"] = (per_match["w"] == 4).groupby(level="bowler").sum().reindex(idx, fill_value=0)
    t["hauls_5w"] = (per_match["w"] >= 5).groupby(level="bowler").sum().reindex(idx, fill_value=0)
    best = per_match.sort_values(["w", "r"], ascending=[False, True]).groupby(level="bowler").head(1)
    best = best.reset_index().set_index("bowler")
    t["best"] = (best["w"].astype(int).astype(str) + "/" + best["r"].astype(int).astype(str)).reindex(idx)

    wk = b[b["bowler_wicket"]]
    kinds = wk.assign(k=wk["kind"].map(WKT_GROUPS).fillna("other")).groupby(["bowler", "k"]).size().unstack(fill_value=0)
    for k in WKT_KINDS + ["other"]:
        t[f"wkt_{k}"] = (kinds[k] if k in kinds else pd.Series(dtype=int)).reindex(idx, fill_value=0)

    ph = b.groupby(["bowler", "phase"]).agg(n=("counted_ball", "sum"), r=("bowler_runs", "sum"), w=("bowler_wicket", "sum"))
    for name, _, _ in PHASES:
        key = name.lower()
        sub = ph.xs(name, level="phase") if name in ph.index.get_level_values("phase") else ph.iloc[0:0]
        n = sub["n"].reindex(idx, fill_value=0).astype(int)
        t[f"balls_{key}"] = n
        t[f"econ_{key}"] = div(sub["r"].reindex(idx, fill_value=0), n / 6)
        t[f"wkts_{key}"] = sub["w"].reindex(idx, fill_value=0).astype(int)

    if "bowl_value" in t:
        t["bowl_impact"] = 100 * div(t["bowl_value"], t["balls"])  # runs saved vs par per 100 balls
    t.index.name = "player"
    return t.reset_index()


def bowling_summary_by(balls: pd.DataFrame, key: str | list[str]) -> pd.DataFrame:
    keys = [key] if isinstance(key, str) else list(key)
    if balls.empty:
        return pd.DataFrame(columns=keys + ["inns", "balls", "runs", "wkts", "econ"])
    g = balls.groupby(keys)
    t = pd.DataFrame({
        "inns": g["match_id"].nunique(),
        "balls": g["counted_ball"].sum().astype(int),
        "runs": g["bowler_runs"].sum().astype(int),
        "wkts": g["bowler_wicket"].sum().astype(int),
        "dots": g["bowler_dot"].sum().astype(int),
    })
    t["econ"] = div(t["runs"], t["balls"] / 6)
    t["avg"] = div(t["runs"], t["wkts"])
    t["sr"] = div(t["balls"], t["wkts"])
    t["dot_pct"] = 100 * div(t["dots"], t["balls"])
    return t.reset_index()

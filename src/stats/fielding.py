"""Fielding statistics: catches, run-outs, stumpings."""
from __future__ import annotations

import pandas as pd


def _split_names(s: pd.Series) -> pd.Series:
    return s.dropna().str.split(",").explode().str.strip()


def fielding_stats(balls: pd.DataFrame) -> pd.DataFrame:
    """Pass deliveries filtered with side='bowl' (the fielding side)."""
    w = balls[balls["is_wicket"]]
    caught = _split_names(w.loc[w["kind"].eq("caught"), "fielders_involved"])
    cab = w.loc[w["kind"].eq("caught and bowled"), "bowler"]
    run_out = _split_names(w.loc[w["kind"].eq("run out"), "fielders_involved"])
    stumped = _split_names(w.loc[w["kind"].eq("stumped"), "fielders_involved"])
    t = pd.DataFrame({
        "catches": pd.concat([caught, cab]).value_counts(),
        "run_outs": run_out.value_counts(),
        "stumpings": stumped.value_counts(),
    }).fillna(0).astype(int)
    t["dismissals"] = t.sum(axis=1)
    t.index.name = "player"
    return t.reset_index()

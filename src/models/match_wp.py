"""Ball-by-ball win probability for a whole match (both innings).

Second innings: the chase model directly.
First innings: project the final score (with its range) and ask the chase model how likely a
chase of that target is from the start: P(bat first wins) = 1 - E[P(chase wins | target)],
averaging over the low / central / high projections (weights 0.25 / 0.5 / 0.25).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import score_proj, win_prob


def _cum(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["cum_runs"] = d.total_run.cumsum()
    d["cum_wkts"] = (d.is_wicket & ~d.kind.isin(["retired hurt"])).cumsum()
    d["cum_legal"] = d.legal_ball.astype(int).cumsum()
    d["match_id"] = d.get("match_id", 0)
    d["last30"] = score_proj.last_n_legal_runs(d.assign(match_id=0))
    return d


def first_innings_wp(models: dict, runs, wkts, balls, last30, venue_avg) -> np.ndarray:
    proj = score_proj.project(models["score_proj"], runs, wkts, balls, last30, venue_avg)
    n = len(proj)
    p = np.zeros(n)
    for col, wt in (("low", 0.25), ("projected", 0.5), ("high", 0.25)):
        tgt = np.round(proj[col].to_numpy()) + 1
        pc = win_prob.chase_win_prob(models["win_prob"], tgt, np.full(n, 120), np.full(n, 10), tgt,
                                     np.full(n, venue_avg) if np.isscalar(venue_avg) else venue_avg)
        p += wt * (1 - pc)
    return p


def match_win_prob(models: dict, inn1: pd.DataFrame, inn2: pd.DataFrame | None, venue_avg: float) -> pd.DataFrame:
    """Return one row per delivery (plus a pre-match row): P(team batting first wins)."""
    rows = []
    # pre-match (start of innings 1)
    p0 = first_innings_wp(models, [0], [0], [0], [0], venue_avg)[0]
    rows.append(pd.DataFrame({"innings": [1], "seq": [0], "over": [0], "label": ["start"], "p_bat_first": [p0],
                              "runs": [0], "wkts": [0], "legal": [0]}))
    if len(inn1):
        a = _cum(inn1)
        p = first_innings_wp(models, a.cum_runs, a.cum_wkts.clip(upper=9), a.cum_legal.clip(upper=119), a.last30,
                             venue_avg)
        done = (a.cum_wkts >= 10) | (a.cum_legal >= 120)
        if done.any():
            tgt = a.cum_runs.to_numpy() + 1
            pc = win_prob.chase_win_prob(models["win_prob"], tgt, np.full(len(a), 120), np.full(len(a), 10), tgt,
                                         np.full(len(a), venue_avg))
            p = np.where(done, 1 - pc, p)
        rows.append(pd.DataFrame({"innings": 1, "seq": np.arange(1, len(a) + 1), "over": a.over.to_numpy(),
                                  "label": [f"1: {l // 6}.{l % 6}" for l in a.cum_legal], "p_bat_first": p,
                                  "runs": a.cum_runs.to_numpy(), "wkts": a.cum_wkts.to_numpy(),
                                  "legal": a.cum_legal.to_numpy()}))
    if inn2 is not None and len(inn2):
        target = int(inn1.total_run.sum()) + 1
        b = _cum(inn2)
        need = (target - b.cum_runs).clip(lower=0)
        pc = win_prob.chase_win_prob(models["win_prob"], need, (120 - b.cum_legal).clip(lower=0),
                                     (10 - b.cum_wkts).clip(lower=0), np.full(len(b), target), np.full(len(b), venue_avg))
        rows.append(pd.DataFrame({"innings": 2, "seq": np.arange(1, len(b) + 1), "over": b.over.to_numpy(),
                                  "label": [f"2: {l // 6}.{l % 6}" for l in b.cum_legal], "p_bat_first": 1 - pc,
                                  "runs": b.cum_runs.to_numpy(), "wkts": b.cum_wkts.to_numpy(),
                                  "legal": b.cum_legal.to_numpy()}))
    out = pd.concat(rows, ignore_index=True)
    out["step"] = np.arange(len(out))
    return out


def over_swings(wp: pd.DataFrame) -> pd.DataFrame:
    """Win-probability change over each over (end of over minus end of previous over)."""
    ends = wp[wp.label != "start"].groupby(["innings", "over"]).p_bat_first.last()
    prev = ends.shift(1)
    prev.iloc[0] = wp.p_bat_first.iloc[0]
    sw = (ends - prev).rename("swing").reset_index()
    sw["abs_swing"] = sw.swing.abs()
    return sw

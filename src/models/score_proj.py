"""First-innings projected score with a range (10th-90th percentile).

Features: runs, wickets, balls bowled, current run rate, runs in the last 30 legal balls,
phase, venue average first-innings score (leak-free). Mean model + two quantile models.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

PROJ_FEATURES = ["runs", "wickets", "balls_bowled", "crr", "last30", "phase_code", "venue_avg"]
QUANTILES = (0.1, 0.9)


def _phase_code(balls_bowled):
    bb = np.asarray(balls_bowled)
    return np.where(bb < 36, 0, np.where(bb < 90, 1, 2))


def proj_frame(runs, wickets, balls_bowled, last30, venue_avg) -> pd.DataFrame:
    r = np.asarray(runs, float)
    bb = np.asarray(balls_bowled, float)
    d = pd.DataFrame({
        "runs": r, "wickets": np.asarray(wickets, float), "balls_bowled": bb,
        "crr": np.where(bb > 0, 6 * r / np.maximum(bb, 1), 0.0),
        "last30": np.asarray(last30, float), "phase_code": _phase_code(bb),
        "venue_avg": np.broadcast_to(np.asarray(venue_avg, float), r.shape),
    })
    return d


def last_n_legal_runs(b: pd.DataFrame, n: int = 30) -> np.ndarray:
    """Runs scored since the state after legal ball (cum_legal - n). Needs cum_runs/cum_legal columns,
    deliveries ordered within each match. Uses only deliveries up to the current one."""
    leg = b.loc[b["counted_ball"], ["match_id", "cum_legal", "cum_runs"]]
    leg = leg.drop_duplicates(["match_id", "cum_legal"], keep="last").rename(
        columns={"cum_legal": "k", "cum_runs": "runs_at_k"})
    back = pd.DataFrame({"match_id": b["match_id"].to_numpy(), "k": (b["cum_legal"] - n).to_numpy()})
    m = back.merge(leg, on=["match_id", "k"], how="left")
    runs_back = np.where(back["k"].to_numpy() <= 0, 0, m["runs_at_k"].to_numpy())
    return b["cum_runs"].to_numpy() - np.nan_to_num(runs_back.astype(float))


def first_innings_states(balls: pd.DataFrame, innings: pd.DataFrame, matches: pd.DataFrame,
                         venue_avg: pd.Series) -> pd.DataFrame:
    """States after each first-innings ball (plus start). Only complete, non-D/L innings."""
    inn1 = innings[(innings.innings == 1) & ~innings.is_reduced]  # 20-over innings only
    complete = inn1[(inn1.legal_balls >= 120) | inn1.all_out]
    ok = set(complete.match_id) & set(matches[matches.has_result | (matches.won_by == "SuperOver")].match_id)
    final = complete.set_index("match_id")["runs"]
    b = balls[(balls.innings == 1) & balls.match_id.isin(ok)].sort_values(["match_id", "ball_seq"]).copy()
    g = b.groupby("match_id")
    b["cum_runs"] = g["total_run"].cumsum()
    b["cum_wkts"] = g["team_wicket"].cumsum()
    b["cum_legal"] = g["counted_ball"].cumsum()
    b["last30"] = last_n_legal_runs(b)
    start = b.drop_duplicates("match_id")[["match_id", "season"]].copy()
    start[["cum_runs", "cum_wkts", "cum_legal", "last30", "ball_seq"]] = 0
    s = pd.concat([start, b[["match_id", "season", "cum_runs", "cum_wkts", "cum_legal", "last30", "ball_seq"]]],
                  ignore_index=True)
    s = s[s.cum_wkts < 10]
    X = proj_frame(s.cum_runs, s.cum_wkts, s.cum_legal, s.last30, s.match_id.map(venue_avg))
    out = pd.concat([s[["match_id", "season", "ball_seq"]].reset_index(drop=True), X], axis=1)
    out["final"] = s.match_id.map(final).to_numpy()
    return out[out.balls_bowled < 120].reset_index(drop=True)


BUCKET_BALLS = 12  # residual quantiles are estimated per 2-over bucket of balls bowled


@dataclass
class ScoreProjector:
    """Mean model + split-conformal range: residual quantiles from a held-out season,
    per bucket of balls bowled, give a calibrated 10th-90th percentile range."""
    mean: object
    resid_q: pd.DataFrame  # index bucket, columns q_lo, q_hi

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[PROJ_FEATURES]
        mid = self.mean.predict(X)
        bucket = (X["balls_bowled"].to_numpy() // BUCKET_BALLS).astype(int)
        q = self.resid_q.reindex(bucket).ffill().bfill()
        floor = X["runs"].to_numpy()
        lo = mid + q["q_lo"].to_numpy()
        hi = mid + q["q_hi"].to_numpy()
        return pd.DataFrame({"projected": np.maximum(mid, floor), "low": np.maximum(lo, floor),
                             "high": np.maximum(hi, floor)})


def _reg():
    return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=1000, l2_regularization=1.0, random_state=0)


def residual_quantiles(mean_model, cal: pd.DataFrame) -> pd.DataFrame:
    r = cal["final"].to_numpy() - mean_model.predict(cal[PROJ_FEATURES])
    b = (cal["balls_bowled"].to_numpy() // BUCKET_BALLS).astype(int)
    d = pd.DataFrame({"b": b, "r": r}).groupby("b")["r"]
    return pd.DataFrame({"q_lo": d.quantile(QUANTILES[0]), "q_hi": d.quantile(QUANTILES[1])})


def fit_projector(fit_states: pd.DataFrame, cal_states: pd.DataFrame) -> ScoreProjector:
    mean = _reg().fit(fit_states[PROJ_FEATURES], fit_states["final"])
    return ScoreProjector(mean, residual_quantiles(mean, cal_states))


def naive_projection(X: pd.DataFrame) -> np.ndarray:
    """Baseline: current run rate carried to 20 overs."""
    return X["runs"] + X["crr"] * (120 - X["balls_bowled"]) / 6


def project(model: ScoreProjector, runs, wickets, balls_bowled, last30, venue_avg) -> pd.DataFrame:
    return model.predict(proj_frame(runs, wickets, balls_bowled, last30, venue_avg))

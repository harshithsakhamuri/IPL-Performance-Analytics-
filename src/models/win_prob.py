"""Second-innings win probability.

State features: runs needed, balls left, wickets left, current run rate, required run rate,
venue average first-innings score (computed only from earlier matches at that venue, shrunk
toward the league average). Baseline: logistic regression. Main: gradient boosting with
monotonic constraints, calibrated (isotonic) on a held-out season.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

STATE_FEATURES = ["runs_needed", "balls_left", "wickets_left", "crr", "rrr", "venue_avg"]
LR_FEATURES = STATE_FEATURES + ["rrr_minus_crr", "needed_per_wicket", "log_balls_left", "rrr_x_wkts"]
RRR_CAP = 36.0
VENUE_PRIOR_K = 5.0
DEFAULT_VENUE_AVG = 160.0


# --------------------------------------------------------------------------
# Leak-free venue averages
# --------------------------------------------------------------------------
def venue_avg_before(innings: pd.DataFrame, matches: pd.DataFrame) -> pd.Series:
    """match_id -> avg first-innings score at that venue from matches strictly before that date.

    Shrunk toward the league average of all earlier first innings (pseudo-count 5).
    """
    first = innings[(innings.innings == 1) & ~innings.is_reduced & innings.has_result].sort_values("date")
    out = {}
    m = matches.sort_values(["date", "match_id"])
    for date, day in m.groupby("date", sort=True):
        prior = first[first.date < date]
        lg = prior.runs.mean() if len(prior) else DEFAULT_VENUE_AVG
        for r in day.itertuples(index=False):
            v = prior[prior.venue == r.venue].runs
            out[r.match_id] = (v.sum() + VENUE_PRIOR_K * lg) / (len(v) + VENUE_PRIOR_K)
    return pd.Series(out, name="venue_avg")


def venue_avg_for(innings: pd.DataFrame, venue: str, before=None) -> float:
    first = innings[(innings.innings == 1) & ~innings.is_reduced & innings.has_result]
    if before is not None:
        first = first[first.date < pd.Timestamp(before)]
    lg = first.runs.mean() if len(first) else DEFAULT_VENUE_AVG
    if venue is None:
        return float(lg)
    v = first[first.venue == venue].runs
    return float((v.sum() + VENUE_PRIOR_K * lg) / (len(v) + VENUE_PRIOR_K))


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def state_frame(runs_needed, balls_left, wickets_left, target, venue_avg) -> pd.DataFrame:
    rn = np.asarray(runs_needed, float)
    bl = np.asarray(balls_left, float)
    wl = np.asarray(wickets_left, float)
    tg = np.asarray(target, float)
    bowled = 120 - bl
    scored = tg - 1 - rn
    crr = np.where(bowled > 0, 6 * scored / np.maximum(bowled, 1), 0.0)
    rrr = np.where(bl > 0, np.minimum(6 * rn / np.maximum(bl, 1), RRR_CAP), RRR_CAP)
    d = pd.DataFrame({"runs_needed": rn, "balls_left": bl, "wickets_left": wl, "crr": crr, "rrr": rrr,
                      "venue_avg": np.broadcast_to(np.asarray(venue_avg, float), rn.shape)})
    d["rrr_minus_crr"] = d.rrr - d.crr
    d["needed_per_wicket"] = d.runs_needed / (d.wickets_left + 1)
    d["log_balls_left"] = np.log1p(d.balls_left)
    d["rrr_x_wkts"] = d.rrr * (10 - d.wickets_left)
    return d


def chase_states(balls: pd.DataFrame, innings: pd.DataFrame, matches: pd.DataFrame,
                 venue_avg: pd.Series | None = None) -> pd.DataFrame:
    """One row per second-innings delivery (state AFTER the ball) plus the pre-innings state."""
    # 20-over chases with a result (D/L, rain-reduced and tied/super-over matches excluded)
    ok = matches[matches.has_result & ~matches.is_reduced & ~matches.is_super_over].match_id
    first = innings[innings.innings == 1].set_index("match_id")["runs"]
    b = balls[(balls.innings == 2) & balls.match_id.isin(ok) & balls.match_id.isin(first.index)].copy()
    b = b.sort_values(["match_id", "ball_seq"])
    g = b.groupby("match_id")
    b["cum_runs"] = g["total_run"].cumsum()
    b["cum_wkts"] = g["team_wicket"].cumsum()
    b["cum_legal"] = g["counted_ball"].cumsum()
    b["target"] = b.match_id.map(first) + 1
    start = b.drop_duplicates("match_id")[["match_id", "season", "target", "bat_won"]].copy()
    start[["cum_runs", "cum_wkts", "cum_legal", "over", "ball_seq"]] = 0
    s = pd.concat([start, b[["match_id", "season", "target", "bat_won", "cum_runs", "cum_wkts", "cum_legal",
                             "over", "ball_seq"]]], ignore_index=True)
    s["runs_needed"] = (s.target - s.cum_runs).clip(lower=0)
    s["balls_left"] = (120 - s.cum_legal).clip(lower=0)
    s["wickets_left"] = (10 - s.cum_wkts).clip(lower=0)
    va = venue_avg if venue_avg is not None else venue_avg_before(innings, matches)
    feats = state_frame(s.runs_needed, s.balls_left, s.wickets_left, s.target, s.match_id.map(va))
    out = pd.concat([s[["match_id", "season", "over", "ball_seq", "target"]].reset_index(drop=True), feats], axis=1)
    out["chase_won"] = s["bat_won"].astype(int).to_numpy()
    # drop terminal states (decided), they are handled by rules
    live = (out.runs_needed > 0) & (out.balls_left > 0) & (out.wickets_left > 0)
    return out[live].reset_index(drop=True)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
@dataclass
class WinProbModel:
    kind: str
    model: object
    calibrator: object | None = None
    features: tuple = tuple(STATE_FEATURES)

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[list(self.features)])[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self._raw(X)
        if self.calibrator is not None:
            p = self.calibrator.predict(p)
        p = np.clip(p, 0.001, 0.999)
        # hard rules for decided states
        rn, bl, wl = X["runs_needed"].to_numpy(), X["balls_left"].to_numpy(), X["wickets_left"].to_numpy()
        p = np.where(rn <= 0, 1.0, p)
        p = np.where((rn > 0) & ((bl <= 0) | (wl <= 0)), 0.0, p)
        return p


def fit_logistic(states: pd.DataFrame) -> WinProbModel:
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    pipe.fit(states[LR_FEATURES], states.chase_won)
    return WinProbModel("logistic", pipe, features=tuple(LR_FEATURES))


def fit_gbm(states: pd.DataFrame) -> WinProbModel:
    # Large leaves: ~120 correlated states per chase, small leaves memorise matches.
    # monotonic: more runs needed -> lower p; more balls / wickets left -> higher p; higher rrr -> lower
    mono = {"runs_needed": -1, "balls_left": 1, "wickets_left": 1, "crr": 0, "rrr": -1, "venue_avg": 0}
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=2000,
                                         l2_regularization=1.0, monotonic_cst=[mono[f] for f in STATE_FEATURES],
                                         random_state=0)
    clf.fit(states[STATE_FEATURES], states.chase_won)
    return WinProbModel("gbm", clf)


def calibrate(model: WinProbModel, cal_states: pd.DataFrame) -> WinProbModel:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(model._raw(cal_states), cal_states.chase_won)
    return WinProbModel(model.kind + "+isotonic", model.model, iso, model.features)


def chase_win_prob(model: WinProbModel, runs_needed, balls_left, wickets_left, target, venue_avg) -> np.ndarray:
    X = state_frame(runs_needed, balls_left, wickets_left, target, venue_avg)
    return model.predict_proba(X)

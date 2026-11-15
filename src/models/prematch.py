"""Pre-toss win probability model.

Features for a fixture (team1 vs team2 at venue on date) are computed ONLY from matches with
date strictly before the fixture date. All features are "team1 minus team2" differences, so the
model (logistic regression without intercept) is symmetric: P(A beats B) = 1 - P(B beats A).

  elo_diff        Elo ratings (K=20, 25% regression to the mean between seasons)
  form_diff       shrunk win rate over each team's last 10 results
  season_diff     shrunk win rate in the current season so far
  venue_diff      shrunk win rate at this venue (all prior seasons)
  h2h_diff        shrunk head-to-head win rate (team1's minus team2's)
  home_diff       home ground flag difference
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.mappings import FRANCHISE_HOME_VENUES

# All candidate features are computed (and shown in the UI); the model uses the subset that did best on
# 2017-2019 validation (trained <= 2016). See train.py / metrics.json.
ALL_FEATURES = ["elo_diff", "form_diff", "season_diff", "venue_diff", "h2h_diff", "home_diff"]
FEATURES = ["elo_diff", "venue_diff", "home_diff"]
ELO_K = 20.0
ELO_BASE = 1500.0
ELO_SEASON_REGRESS = 0.25
FORM_N = 10


def _shrunk_rate(wins: float, n: float, k: float = 4.0) -> float:
    return (wins + 0.5 * k) / (n + k)


def elo_ratings(history: pd.DataFrame, upto_season: int | None = None) -> dict[str, float]:
    """Elo ratings after processing every result in `history` (chronological).

    Ratings regress 25% toward 1500 whenever a new season starts, and once more if
    `upto_season` is later than the last season processed.
    """
    r: dict[str, float] = {}
    season = None
    h = history.sort_values(["date", "match_id"])
    for row in h.itertuples(index=False):
        if season is not None and row.season != season:
            r = {k: ELO_BASE + (1 - ELO_SEASON_REGRESS) * (v - ELO_BASE) for k, v in r.items()}
        season = row.season
        if not row.has_result:
            continue
        a, b = row.team1_fid, row.team2_fid
        ra, rb = r.get(a, ELO_BASE), r.get(b, ELO_BASE)
        ea = 1 / (1 + 10 ** ((rb - ra) / 400))
        sa = 1.0 if row.winning_team_fid == a else 0.0
        r[a] = ra + ELO_K * (sa - ea)
        r[b] = rb - ELO_K * (sa - ea)
    if upto_season is not None and season is not None and upto_season != season:
        r = {k: ELO_BASE + (1 - ELO_SEASON_REGRESS) * (v - ELO_BASE) for k, v in r.items()}
    return r


def _team_feats(hist: pd.DataFrame, fid: str, opp: str, venue: str, season: int) -> dict:
    res = hist[hist.has_result & ((hist.team1_fid == fid) | (hist.team2_fid == fid))]
    won = (res.winning_team_fid == fid)
    last = won.tail(FORM_N)
    cur = won[res.season == season]
    at_v = won[res.venue == venue]
    h2h = won[(res.team1_fid == opp) | (res.team2_fid == opp)]
    return {
        "form": _shrunk_rate(last.sum(), len(last)),
        "season": _shrunk_rate(cur.sum(), len(cur)),
        "venue": _shrunk_rate(at_v.sum(), len(at_v)),
        "h2h": _shrunk_rate(h2h.sum(), len(h2h)),
        "home": float(venue in FRANCHISE_HOME_VENUES.get(fid, ())),
        "n_form": len(last), "n_season": len(cur), "n_venue": len(at_v), "n_h2h": len(h2h),
    }


def fixture_features(matches: pd.DataFrame, team1: str, team2: str, venue: str, date,
                     season: int | None = None, elo: dict | None = None) -> dict:
    """Features for one fixture using only matches strictly before `date`."""
    date = pd.Timestamp(date)
    season = int(season if season is not None else date.year)
    hist = matches[matches.date < date].sort_values(["date", "match_id"])
    if elo is None:
        elo = elo_ratings(hist, upto_season=season)
    a = _team_feats(hist, team1, team2, venue, season)
    b = _team_feats(hist, team2, team1, venue, season)
    return {
        "elo_diff": elo.get(team1, ELO_BASE) - elo.get(team2, ELO_BASE),
        "form_diff": a["form"] - b["form"],
        "season_diff": a["season"] - b["season"],
        "venue_diff": a["venue"] - b["venue"],
        "h2h_diff": a["h2h"] - b["h2h"],
        "home_diff": a["home"] - b["home"],
        "elo_team1": elo.get(team1, ELO_BASE), "elo_team2": elo.get(team2, ELO_BASE),
        **{f"t1_{k}": v for k, v in a.items()}, **{f"t2_{k}": v for k, v in b.items()},
    }


def build_dataset(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per match (results only) with leak-free features and the team1_won label."""
    m = matches.sort_values(["date", "match_id"]).reset_index(drop=True)
    rows = []
    for date, day in m.groupby("date", sort=True):
        hist = m[m.date < date]
        season = int(day.season.iloc[0])
        elo = elo_ratings(hist, upto_season=season)
        for r in day.itertuples(index=False):
            if not r.has_result:
                continue
            f = fixture_features(hist, r.team1_fid, r.team2_fid, r.venue, date, season, elo)
            f.update(match_id=r.match_id, date=date, season=season, team1_fid=r.team1_fid, team2_fid=r.team2_fid,
                     venue=r.venue, team1_won=int(r.winning_team_fid == r.team1_fid))
            rows.append(f)
    return pd.DataFrame(rows)


def _symmetric(X: pd.DataFrame, y: pd.Series):
    """Augment with the swapped fixture (features negated, label flipped)."""
    return pd.concat([X, -X], ignore_index=True), pd.concat([y, 1 - y], ignore_index=True)


@dataclass
class PrematchModel:
    pipeline: object
    features: tuple = tuple(FEATURES)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X = X[list(self.features)]
        p = self.pipeline.predict_proba(X)[:, 1]
        q = self.pipeline.predict_proba(-X)[:, 1]
        return (p + (1 - q)) / 2  # exact symmetry


def fit_prematch(ds: pd.DataFrame, C: float = 0.1, features=FEATURES) -> PrematchModel:
    X, y = _symmetric(ds[list(features)], ds["team1_won"])
    pipe = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(C=C, fit_intercept=False, max_iter=1000))
    pipe.fit(X, y)
    return PrematchModel(pipe, tuple(features))


def predict_fixture(model: PrematchModel, matches: pd.DataFrame, team1: str, team2: str, venue: str, date,
                    season: int | None = None) -> tuple[float, dict]:
    f = fixture_features(matches, team1, team2, venue, date, season)
    p = float(model.predict_proba(pd.DataFrame([f]))[0])
    return p, f

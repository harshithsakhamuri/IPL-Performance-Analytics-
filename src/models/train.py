"""Train, evaluate and save all models.

    python -m src.models.train

Time-based evaluation (never random splits):
  pre-match    train <= 2019, test 2020-2022
  win prob     model fit <= 2018, isotonic calibration on 2019, test 2020-2022
  projection   train <= 2019, test 2020-2022
After evaluation each model is refit on more data for deployment (see `deploy` notes in metrics.json).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, mean_absolute_error, roc_auc_score

from src.data.load import PROJECT_ROOT
from src.models import prematch, score_proj, win_prob

MODELS_DIR = PROJECT_ROOT / "models"
TRAIN_END = 2019
FILES = {"prematch": "prematch.joblib", "win_prob": "win_prob.joblib", "win_prob_alt": "win_prob_alt.joblib",
         "score_proj": "score_proj.joblib"}


def binary_metrics(y, p) -> dict:
    y = np.asarray(y)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, p >= 0.5)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)),
            "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan")}


def calib(y, p, bins=10) -> dict:
    frac, mean = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    return {"mean_predicted": mean.tolist(), "fraction_positive": frac.tolist()}


# --------------------------------------------------------------------------
def train_prematch(t: dict) -> tuple[object, dict, pd.DataFrame]:
    ds = prematch.build_dataset(t["matches"])
    tr, te = ds[ds.season <= TRAIN_END], ds[ds.season > TRAIN_END]
    m = prematch.fit_prematch(tr)
    p = m.predict_proba(te)
    elo_only = 1 / (1 + 10 ** (-te.elo_diff / 400))
    metrics = {
        "split": f"train <= {TRAIN_END} ({len(tr)} matches), test {TRAIN_END + 1}-2022 ({len(te)} matches)",
        "model": binary_metrics(te.team1_won, p),
        "baseline_coin_flip": binary_metrics(te.team1_won, np.full(len(te), 0.5)),
        "baseline_elo_formula": binary_metrics(te.team1_won, elo_only),
        "calibration": calib(te.team1_won, p, bins=5),
        "features": list(prematch.FEATURES),
        "coefficients": dict(zip(prematch.FEATURES, m.pipeline[-1].coef_[0].round(4).tolist())),
        "note": ("Feature subset and C chosen on 2017-2019 validation (trained <= 2016). Pre-match IPL outcomes are "
                 "close to a coin flip; treat the probability as a mild prior, not a prediction."),
        "deploy": "refit on all seasons 2008-2022",
    }
    final = prematch.fit_prematch(ds)
    return final, metrics, ds


def train_win_prob(t: dict) -> tuple[object, object, dict]:
    va = win_prob.venue_avg_before(t["innings"], t["matches"])
    st = win_prob.chase_states(t["balls"], t["innings"], t["matches"], va)
    fit, cal, te = st[st.season <= TRAIN_END - 1], st[st.season == TRAIN_END], st[st.season > TRAIN_END]
    lr = win_prob.fit_logistic(st[st.season <= TRAIN_END])
    gbm = win_prob.fit_gbm(fit)
    gbm_cal = win_prob.calibrate(gbm, cal)
    y = te.chase_won
    lr_fit = win_prob.fit_logistic(fit)
    val = {"logistic": binary_metrics(cal.chase_won, lr_fit.predict_proba(cal)),
           "gbm": binary_metrics(cal.chase_won, gbm.predict_proba(cal))}
    chosen = min(val, key=lambda k: val[k]["log_loss"])
    res = {k: binary_metrics(y, m.predict_proba(te)) for k, m in
           (("logistic", lr), ("gbm", gbm), ("gbm+isotonic", gbm_cal))}
    # check-points: start of chase, after 10 overs, after 15 overs
    cps = {}
    for label, cond in (("start", te.balls_left == 120), ("after_10_overs", te.balls_left == 60),
                        ("after_15_overs", te.balls_left == 30)):
        sub = te[cond]
        if len(sub) > 10:
            cps[label] = {k: binary_metrics(sub.chase_won, m.predict_proba(sub)) for k, m in
                          (("logistic", lr), ("gbm+isotonic", gbm_cal))}
    metrics = {
        "split": (f"fit <= {TRAIN_END - 1}, calibrate {TRAIN_END}, test {TRAIN_END + 1}-2022 "
                  f"({te.match_id.nunique()} chases, {len(te)} ball states)"),
        "test": res, "checkpoints": cps,
        "calibration": {"logistic": calib(y, lr.predict_proba(te)), "gbm+isotonic": calib(y, gbm_cal.predict_proba(te)),
                        "gbm": calib(y, gbm.predict_proba(te))},
        "validation_2019": val, "chosen": chosen,
        "deploy": ("logistic refit on 2008-2022" if chosen == "logistic"
                   else "gbm fit on 2008-2020, isotonic calibration on 2021-2022"),
    }
    lr_all = win_prob.fit_logistic(st)
    gbm_dep = win_prob.calibrate(win_prob.fit_gbm(st[st.season <= 2020]), st[st.season > 2020])
    dep = lr_all if chosen == "logistic" else gbm_dep
    return dep, gbm_dep, metrics


def train_score_proj(t: dict) -> tuple[object, dict]:
    va = win_prob.venue_avg_before(t["innings"], t["matches"])
    st = score_proj.first_innings_states(t["balls"], t["innings"], t["matches"], va)
    tr, te = st[st.season <= TRAIN_END], st[st.season > TRAIN_END]
    m = score_proj.fit_projector(tr[tr.season <= TRAIN_END - 2], tr[tr.season > TRAIN_END - 2])
    pr = m.predict(te)
    naive = score_proj.naive_projection(te)
    out = {"split": (f"mean model <= {TRAIN_END - 2}, range calibrated on {TRAIN_END - 1}-{TRAIN_END}, "
                     f"test {TRAIN_END + 1}-2022 ({te.match_id.nunique()} innings)"),
           "overall": {"mae": float(mean_absolute_error(te.final, pr.projected)),
                       "naive_mae": float(mean_absolute_error(te.final, naive)),
                       "interval_coverage_10_90": float(((te.final.to_numpy() >= pr.low) & (te.final.to_numpy() <= pr.high)).mean())},
           "checkpoints": {}}
    for label, bb in (("after_6_overs", 36), ("after_10_overs", 60), ("after_15_overs", 90)):
        sel = te.balls_bowled.to_numpy() == bb
        # first state at that legal-ball count per innings
        sub = te[sel].drop_duplicates("match_id")
        p = m.predict(sub)
        out["checkpoints"][label] = {
            "n": int(len(sub)), "mae": float(mean_absolute_error(sub.final, p.projected)),
            "naive_mae": float(mean_absolute_error(sub.final, score_proj.naive_projection(sub))),
            "coverage_10_90": float(((sub.final.to_numpy() >= p.low) & (sub.final.to_numpy() <= p.high)).mean()),
            "avg_range_width": float((p.high - p.low).mean()),
        }
    out["deploy"] = "mean model fit on 2008-2020, residual quantiles from 2021-2022"
    return score_proj.fit_projector(st[st.season <= 2020], st[st.season > 2020]), out


def train_all(t: dict | None = None, models_dir: Path | str = MODELS_DIR, verbose: bool = True) -> dict:
    if t is None:
        from src.data.store import load_tables
        t = load_tables()
    d = Path(models_dir)
    d.mkdir(parents=True, exist_ok=True)
    pm, pm_metrics, _ = train_prematch(t)
    wp, wp_alt, wp_metrics = train_win_prob(t)
    sp, sp_metrics = train_score_proj(t)
    joblib.dump(pm, d / FILES["prematch"])
    joblib.dump(wp, d / FILES["win_prob"])
    joblib.dump(wp_alt, d / FILES["win_prob_alt"])
    joblib.dump(sp, d / FILES["score_proj"])
    metrics = {"prematch": pm_metrics, "win_prob": wp_metrics, "score_proj": sp_metrics}
    (d / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if verbose:
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "calibration"} for k, v in metrics.items()},
                         indent=2))
    return metrics


def load_models(models_dir: Path | str = MODELS_DIR) -> dict:
    d = Path(models_dir)
    if not all((d / f).exists() for f in FILES.values()) or not (d / "metrics.json").exists():
        train_all(models_dir=d, verbose=False)
    out = {k: joblib.load(d / f) for k, f in FILES.items()}
    out["metrics"] = json.loads((d / "metrics.json").read_text())
    return out


if __name__ == "__main__":
    train_all()

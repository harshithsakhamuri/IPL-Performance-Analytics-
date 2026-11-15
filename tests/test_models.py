"""Phase 4: models, including the required leakage tests."""
import numpy as np
import pandas as pd
import pytest

from src.models import prematch, score_proj, win_prob


@pytest.fixture(scope="session")
def t():
    from src.data.store import load_tables
    return load_tables()


@pytest.fixture(scope="session")
def models():
    from src.models.train import load_models
    return load_models()


def _perturb_future(matches: pd.DataFrame, date) -> pd.DataFrame:
    """Flip the result of every match on/after `date` (and swap toss decisions)."""
    m = matches.copy()
    fut = (m.date >= pd.Timestamp(date)) & m.has_result
    other = np.where(m.winning_team_fid == m.team1_fid, m.team2_fid, m.team1_fid)
    m.loc[fut, "winning_team_fid"] = other[fut.to_numpy()]
    m.loc[fut, "toss_decision"] = m.loc[fut, "toss_decision"].map({"bat": "field", "field": "bat"})
    return m


# --------------------------------------------------------------------------
# Required: leakage tests
# --------------------------------------------------------------------------
def test_prematch_features_ignore_future(t):
    m = t["matches"]
    target = m[(m.season == 2018) & m.has_result].iloc[10]
    base = prematch.fixture_features(m, target.team1_fid, target.team2_fid, target.venue, target.date)
    perturbed = prematch.fixture_features(_perturb_future(m, target.date), target.team1_fid, target.team2_fid,
                                          target.venue, target.date)
    truncated = prematch.fixture_features(m[m.date < target.date], target.team1_fid, target.team2_fid,
                                          target.venue, target.date)
    for k in prematch.ALL_FEATURES:
        assert base[k] == pytest.approx(perturbed[k]), k
        assert base[k] == pytest.approx(truncated[k]), k


def test_prematch_dataset_rows_use_only_prior_matches(t):
    m = t["matches"]
    ds = prematch.build_dataset(m).set_index("match_id")
    rng = np.random.default_rng(0)
    for mid in rng.choice(ds.index.to_numpy(), size=25, replace=False):
        row = ds.loc[mid]
        hist = m[m.date < row.date]
        f = prematch.fixture_features(hist, row.team1_fid, row.team2_fid, row.venue, row.date, int(row.season))
        for k in prematch.ALL_FEATURES:
            assert row[k] == pytest.approx(f[k]), (mid, k)


def test_same_day_matches_do_not_see_each_other(t):
    m = t["matches"]
    days = m.groupby("date").match_id.count()
    d = days[days >= 2].index[5]
    day = m[m.date == d]
    first = day.iloc[0]
    # flipping the other same-day result must not change the first match's features
    m2 = m.copy()
    j = day.index[1]
    m2.loc[j, "winning_team_fid"] = m2.loc[j, "team1_fid"] if m2.loc[j, "winning_team_fid"] != m2.loc[j, "team1_fid"] \
        else m2.loc[j, "team2_fid"]
    a = prematch.fixture_features(m, first.team1_fid, first.team2_fid, first.venue, d)
    b = prematch.fixture_features(m2, first.team1_fid, first.team2_fid, first.venue, d)
    assert all(a[k] == pytest.approx(b[k]) for k in prematch.ALL_FEATURES)


def test_venue_avg_ignores_future(t):
    inn, m = t["innings"], t["matches"]
    va = win_prob.venue_avg_before(inn, m)
    target = m[m.season == 2019].iloc[20]
    inn2 = inn.copy()
    inn2.loc[inn2.date >= target.date, "runs"] += 100  # corrupt the future (and today)
    va2 = win_prob.venue_avg_before(inn2, m)
    assert va[target.match_id] == pytest.approx(va2[target.match_id])
    assert va[target.match_id] == pytest.approx(win_prob.venue_avg_for(inn, target.venue, before=target.date))


def test_time_split_is_respected(models):
    met = models["metrics"]
    assert "train <= 2019" in met["prematch"]["split"]
    assert "test 2020-2022" in met["win_prob"]["split"]
    assert "test 2020-2022" in met["score_proj"]["split"]


# --------------------------------------------------------------------------
# Model behaviour
# --------------------------------------------------------------------------
def test_prematch_symmetry(models, t):
    m = models["prematch"]
    pa, _ = prematch.predict_fixture(m, t["matches"], "CSK", "MI", "Wankhede Stadium", "2022-05-01")
    pb, _ = prematch.predict_fixture(m, t["matches"], "MI", "CSK", "Wankhede Stadium", "2022-05-01")
    assert pa + pb == pytest.approx(1.0)
    assert 0.05 < pa < 0.95


def test_win_prob_monotonic(models):
    wp = models["win_prob"]
    p = win_prob.chase_win_prob(wp, runs_needed=[30, 50, 70], balls_left=[36] * 3, wickets_left=[6] * 3,
                                target=[170] * 3, venue_avg=[165] * 3)
    assert p[0] > p[1] > p[2]
    p = win_prob.chase_win_prob(wp, [50] * 3, [24, 36, 48], [6] * 3, [170] * 3, [165] * 3)
    assert p[0] < p[1] < p[2]
    p = win_prob.chase_win_prob(wp, [0, 10, 10], [10, 0, 10], [5, 5, 0], [170] * 3, [165] * 3)
    assert list(p) == [1.0, 0.0, 0.0]


def test_projection(models):
    sp = models["score_proj"]
    r = score_proj.project(sp, runs=[50, 50], wickets=[1, 6], balls_bowled=[36, 36], last30=[45, 45],
                           venue_avg=[165, 165])
    assert (r.low <= r.projected).all() and (r.projected <= r.high).all()
    assert (r.projected >= 50).all()
    assert r.projected[0] > r.projected[1]  # losing wickets lowers the projection


def test_metrics_reported(models):
    met = models["metrics"]
    for k in ("accuracy", "log_loss", "brier"):
        assert k in met["prematch"]["model"]
    assert len(met["prematch"]["calibration"]["mean_predicted"]) > 0
    assert set(met["win_prob"]["test"]) == {"logistic", "gbm", "gbm+isotonic"}
    assert met["score_proj"]["overall"]["mae"] < met["score_proj"]["overall"]["naive_mae"]

"""Phase 0: sanity checks on the raw CSVs copied into data/raw/."""
from pathlib import Path

import pandas as pd
import pytest

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
MATCHES = RAW / "IPL_Matches_2008_2022.csv"
BALLS = RAW / "IPL_Ball_by_Ball_2008_2022.csv"


@pytest.fixture(scope="module")
def matches():
    return pd.read_csv(MATCHES)


@pytest.fixture(scope="module")
def balls():
    return pd.read_csv(BALLS)


def test_matches_shape(matches):
    assert matches.shape == (950, 20)


def test_balls_shape(balls):
    assert balls.shape == (225_954, 17)


def test_ids_join_both_ways(matches, balls):
    assert set(matches.ID) == set(balls.ID)


def test_2022_final_raw(balls):
    f = balls[balls.ID == 1312200]
    totals = f.groupby("BattingTeam").total_run.sum().to_dict()
    assert totals == {"Rajasthan Royals": 130, "Gujarat Titans": 133}
    jb = f[f.batter == "JC Buttler"]
    assert jb.batsman_run.sum() == 39
    assert (jb.extra_type != "wides").sum() == 35

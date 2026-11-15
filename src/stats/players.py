"""Player-level participation stats and role inference."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stats._util import div
from src.stats.filters import Filters

ROLES = ["opener", "top order", "middle order", "finisher", "bowler", "all-rounder", "keeper"]


def filter_match_players(mp: pd.DataFrame, f: Filters | None) -> pd.DataFrame:
    if f is None:
        return mp
    m = pd.Series(True, index=mp.index)
    if f.seasons:
        m &= mp.season.between(*f.seasons)
    if f.teams:
        m &= mp.fid.isin(f.teams)
    if f.opponents:
        m &= mp.opp_fid.isin(f.opponents)
    if f.venues:
        m &= mp.venue.isin(f.venues)
    if f.stage:
        m &= mp.match_stage.eq(f.stage)
    if f.before is not None:
        m &= mp.date < pd.Timestamp(f.before)
    if f.since is not None:
        m &= mp.date >= pd.Timestamp(f.since)
    return mp[m.to_numpy()]


def participation(mp: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Matches, results, win % when in the XI, PoM awards, last season and last team."""
    g = mp.groupby("player")
    t = pd.DataFrame({
        "matches": g["match_id"].nunique(),
        "results": g["won"].count(),
        "wins": g["won"].sum(),
        "last_season": g["season"].max(),
        "first_season": g["season"].min(),
    })
    t["win_pct"] = 100 * div(t["wins"], t["results"])
    last = mp.sort_values("date").groupby("player").tail(1).set_index("player")
    t["last_team"] = last["fid"]
    pom = matches[matches.match_id.isin(mp.match_id)].player_of_match.value_counts()
    t["pom"] = pom.reindex(t.index).fillna(0).astype(int)
    t.index.name = "player"
    return t.reset_index()


def _batting_role(pos: float) -> str:
    if np.isnan(pos):
        return "tail"
    if pos <= 2.0:
        return "opener"
    if pos <= 3.5:
        return "top order"
    if pos <= 5.5:
        return "middle order"
    if pos <= 7.5:
        return "finisher"
    return "tail"


def infer_roles(balls: pd.DataFrame, mp: pd.DataFrame, keepers: pd.DataFrame,
                recent_seasons: int = 3) -> pd.DataFrame:
    """Infer roles from each player's last `recent_seasons` seasons in the data.

    - batting role from median batting position: <=2 opener, <=3.5 top order,
      <=5.5 middle order, <=7.5 finisher, else tail
    - bowling option: >= 9 legal balls bowled per match (1.5 overs)
    - bowler: >= 12 balls per match; all-rounder: bowler who also bats in the top 7
      and faces >= 8 balls per match
    - keeper: a stumping in the window, or >= 3 career stumpings with the last one no more than
      2 seasons before the window
    """
    last = mp.groupby("player").season.max()
    window_start = (last - recent_seasons + 1).rename("start")
    mpw = mp.join(window_start, on="player")
    mpw = mpw[mpw.season >= mpw.start]
    matches = mpw.groupby("player").match_id.nunique()
    pos = mpw.groupby("player").batting_position.median()

    bw = balls.join(window_start, on="batter")
    bw = bw[bw.season >= bw.start]
    faced = bw.groupby("batter").ball_faced.sum()
    death_share = div(bw[bw.phase == "Death"].groupby("batter").ball_faced.sum(), faced)
    bo = balls.join(window_start, on="bowler")
    bo = bo[bo.season >= bo.start]
    bowled = bo.groupby("bowler").counted_ball.sum()

    kw = keepers.join(window_start, on="player")
    st_window = kw[kw.match_id.isin(mpw.match_id) & kw.player.isin(mpw.player)]
    st_window = st_window.merge(mpw[["match_id", "player"]], on=["match_id", "player"]).groupby("player").size()
    # last season in which the player made a stumping
    k_season = keepers.merge(mp[["match_id", "season"]].drop_duplicates(), on="match_id", how="left")
    last_st = k_season.groupby("player").season.max()
    st_career = keepers.groupby("player").size()

    t = pd.DataFrame({"matches_window": matches})
    t["median_position"] = pos.reindex(t.index)
    t["balls_faced_pm"] = div(faced.reindex(t.index).fillna(0), t["matches_window"])
    t["balls_bowled_pm"] = div(bowled.reindex(t.index).fillna(0), t["matches_window"])
    t["death_share"] = death_share.reindex(t.index)
    # Keeper: a stumping in the recent window, or an established keeper (>= 3 career stumpings) whose
    # last stumping is within 2 seasons of the window (so ex-keepers like AB de Villiers drop out).
    recent_keeper = (st_career.reindex(t.index).fillna(0) >= 3) &                     (last_st.reindex(t.index) >= (window_start.reindex(t.index) - 2))
    # kept wicket in >= 25% of their matches in the window (inferred per match from stumpings)
    kept = mpw.groupby("player").kept_wicket.mean() if "kept_wicket" in mpw else pd.Series(dtype=float)
    t["keeper_share"] = kept.reindex(t.index).fillna(0.0)
    t["is_keeper"] = ((st_window.reindex(t.index).fillna(0) >= 1) | recent_keeper.fillna(False)
                      | (t["keeper_share"] >= 0.25))
    t["bowling_option"] = t["balls_bowled_pm"] >= 9
    t["batting_role"] = [_batting_role(p) for p in t["median_position"].astype(float)]

    def primary(r):
        bats = r.batting_role != "tail" and r.balls_faced_pm >= 8
        if r.is_keeper:
            return "keeper"
        if r.balls_bowled_pm >= 12 and bats and (r.median_position <= 7.5):
            return "all-rounder"
        if r.balls_bowled_pm >= 12 or (r.batting_role == "tail" and r.balls_bowled_pm >= 6):
            return "bowler"
        return r.batting_role if r.batting_role != "tail" else ("bowler" if r.balls_bowled_pm > 0 else "tail")

    t["role"] = [primary(r) for r in t.itertuples()]

    def role_set(r):
        s = []
        if r.batting_role != "tail":
            s.append(r.batting_role)
        if r.role in ("bowler", "all-rounder") or r.balls_bowled_pm >= 12:
            s.append("bowler")
        if r.role == "all-rounder":
            s.append("all-rounder")
        if r.is_keeper:
            s.append("keeper")
        return ", ".join(dict.fromkeys(s)) or r.role

    t["roles"] = [role_set(r) for r in t.itertuples()]
    t.index.name = "player"
    return t.reset_index()

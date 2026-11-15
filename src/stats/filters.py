"""Common delivery filters used by every stats module."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class Filters:
    seasons: tuple[int, int] | None = None          # inclusive range
    teams: tuple[str, ...] = ()                     # franchise ids of the player's side
    opponents: tuple[str, ...] = ()                 # franchise ids of the opposition
    venues: tuple[str, ...] = ()                    # canonical venue names
    phases: tuple[str, ...] = ()                    # Powerplay / Middle / Death
    batting_order: str | None = None                # "bat_first" / "chase" (player's team)
    stage: str | None = None                        # "League" / "Playoff"
    before: pd.Timestamp | None = None              # strictly before this date
    since: pd.Timestamp | None = None               # on/after this date
    match_ids: tuple[int, ...] = field(default=())


def filter_balls(balls: pd.DataFrame, f: Filters | None, side: str = "bat") -> pd.DataFrame:
    """Filter deliveries. side='bat' means the player's team is batting, 'bowl' fielding."""
    if f is None:
        return balls
    if side not in ("bat", "bowl"):
        raise ValueError("side must be 'bat' or 'bowl'")
    own, opp = ("batting_fid", "bowling_fid") if side == "bat" else ("bowling_fid", "batting_fid")
    m = pd.Series(True, index=balls.index)
    if f.seasons:
        m &= balls["season"].between(f.seasons[0], f.seasons[1])
    if f.teams:
        m &= balls[own].isin(f.teams)
    if f.opponents:
        m &= balls[opp].isin(f.opponents)
    if f.venues:
        m &= balls["venue"].isin(f.venues)
    if f.phases:
        m &= balls["phase"].isin(f.phases)
    if f.batting_order:
        # Team batting first bats in innings 1 and bowls in innings 2.
        bat_first_innings = 1 if side == "bat" else 2
        want = bat_first_innings if f.batting_order == "bat_first" else 3 - bat_first_innings
        m &= balls["innings"].eq(want)
    if f.stage:
        m &= balls["match_stage"].eq(f.stage)
    if f.before is not None:
        m &= balls["date"] < pd.Timestamp(f.before)
    if f.since is not None:
        m &= balls["date"] >= pd.Timestamp(f.since)
    if f.match_ids:
        m &= balls["match_id"].isin(f.match_ids)
    return balls[m.to_numpy()]


def filter_matches(matches: pd.DataFrame, f: Filters | None) -> pd.DataFrame:
    """Match-level filter (season, venue, stage, dates). Team filters apply to either side."""
    if f is None:
        return matches
    m = pd.Series(True, index=matches.index)
    if f.seasons:
        m &= matches["season"].between(f.seasons[0], f.seasons[1])
    if f.venues:
        m &= matches["venue"].isin(f.venues)
    if f.stage:
        m &= matches["match_stage"].eq(f.stage)
    if f.teams:
        m &= matches["team1_fid"].isin(f.teams) | matches["team2_fid"].isin(f.teams)
    if f.before is not None:
        m &= matches["date"] < pd.Timestamp(f.before)
    if f.since is not None:
        m &= matches["date"] >= pd.Timestamp(f.since)
    if f.match_ids:
        m &= matches["match_id"].isin(f.match_ids)
    return matches[m.to_numpy()]

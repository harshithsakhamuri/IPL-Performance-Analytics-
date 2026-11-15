"""Venue intelligence and toss strategy."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.mappings import PHASES
from src.stats._util import div, sdiv


def _window(df: pd.DataFrame, seasons=None, before=None) -> pd.DataFrame:
    if seasons:
        df = df[df.season.between(seasons[0], seasons[1])]
    if before is not None:
        df = df[df.date < pd.Timestamp(before)]
    return df


def venue_summary(innings: pd.DataFrame, matches: pd.DataFrame, balls: pd.DataFrame, venue: str | None,
                  seasons=None, before=None) -> dict:
    """Headline numbers for one venue (venue=None: all venues). Every rate comes with its sample size."""
    m = _window(matches if venue is None else matches[matches.venue == venue], seasons, before)
    inn = _window(innings if venue is None else innings[innings.venue == venue], seasons, before)
    res = m[m.has_result & ~m.is_super_over]
    first = inn[(inn.innings == 1) & ~inn.is_reduced & inn.has_result]
    chase_wins = int((res.winning_team_fid != res.bat_first_fid).sum())
    tw = res[res.toss_decision == "bat"]
    tf = res[res.toss_decision == "field"]
    out = {
        "venue": venue or "All venues",
        "matches": len(m),
        "avg_first_innings": float(first.runs.mean()) if len(first) else float("nan"),
        "median_first_innings": float(first.runs.median()) if len(first) else float("nan"),
        "n_first_innings": len(first),
        "chasing_win_pct": 100 * sdiv(chase_wins, len(res)),
        "n_results": len(res),
        "bat_first_win_pct": 100 * sdiv(len(res) - chase_wins, len(res)),
        "toss_bat_win_pct": 100 * sdiv((tw.winning_team_fid == tw.toss_winner_fid).sum(), len(tw)),
        "n_toss_bat": len(tw),
        "toss_field_win_pct": 100 * sdiv((tf.winning_team_fid == tf.toss_winner_fid).sum(), len(tf)),
        "n_toss_field": len(tf),
        "toss_winner_win_pct": 100 * sdiv((res.winning_team_fid == res.toss_winner_fid).sum(), len(res)),
    }
    b = _window(balls if venue is None else balls[balls.venue == venue], seasons, before)
    out["phases"] = phase_table(b)
    cols = ["date", "season", "batting_team", "innings", "runs", "wkts", "legal_balls"]
    out["highest"] = inn.nlargest(5, "runs")[cols]
    # Lowest totals: only innings that were completed (all out or full allocation), not curtailed chases
    full = inn[inn.full_innings & ~inn.is_reduced]
    out["lowest"] = full.nsmallest(5, "runs")[cols]
    return out


def phase_table(balls: pd.DataFrame) -> pd.DataFrame:
    order = [p for p, _, _ in PHASES]
    if balls.empty:
        return pd.DataFrame({"phase": order})
    g = balls.groupby("phase")
    inns = balls.groupby("phase").apply(lambda d: d[["match_id", "innings"]].drop_duplicates().shape[0],
                                       include_groups=False)
    t = pd.DataFrame({"runs": g["total_run"].sum(), "balls": g["counted_ball"].sum(),
                      "wkts": g["team_wicket"].sum(), "inns": inns}).reindex(order)
    t["runs_per_inns"] = div(t["runs"], t["inns"])
    t["wkts_per_inns"] = div(t["wkts"], t["inns"])
    t["rpo"] = 6 * div(t["runs"], t["balls"])
    t.index.name = "phase"
    return t.reset_index()


def venues_overview(innings: pd.DataFrame, matches: pd.DataFrame, seasons=None, before=None) -> pd.DataFrame:
    m = _window(matches, seasons, before)
    inn = _window(innings, seasons, before)
    first = inn[(inn.innings == 1) & ~inn.is_reduced & inn.has_result]
    res = m[m.has_result & ~m.is_super_over]
    t = pd.DataFrame({
        "matches": m.groupby("venue").size(),
        "avg_first_innings": first.groupby("venue").runs.mean(),
        "n_results": res.groupby("venue").size(),
        "chase_wins": (res.winning_team_fid != res.bat_first_fid).groupby(res.venue).sum(),
    })
    t["chasing_win_pct"] = 100 * div(t["chase_wins"], t["n_results"])
    t["city"] = m.groupby("venue").city.first()
    t.index.name = "venue"
    return t.sort_values("matches", ascending=False).reset_index()


def toss_recommendation(matches: pd.DataFrame, venue: str | None, before=None, recent_seasons: int = 3,
                        prior_strength: float = 20.0) -> dict:
    """Recommend bat/field from chasing win % at the venue in recent seasons.

    The venue rate is shrunk toward the league-wide recent chasing rate with a pseudo-count of
    `prior_strength` matches, so tiny venue samples defer to the league.
    """
    hist = matches[matches.has_result & ~matches.is_super_over]
    if before is not None:
        hist = hist[hist.date < pd.Timestamp(before)]
    if hist.empty:
        return {"recommendation": "field", "reason": "no history", "p_chase_win": 0.5}
    latest = hist.season.max()
    recent = hist[hist.season > latest - recent_seasons]
    chase = lambda d: (d.winning_team_fid != d.bat_first_fid)  # noqa: E731
    lg_n, lg_w = len(recent), int(chase(recent).sum())
    v_recent = recent if venue is None else recent[recent.venue == venue]
    v_all = hist if venue is None else hist[hist.venue == venue]
    vr_n, vr_w = len(v_recent), int(chase(v_recent).sum())
    va_n, va_w = len(v_all), int(chase(v_all).sum())
    p_league = sdiv(lg_w, lg_n)
    # blend: recent venue data, then all-time venue data (half weight), then league prior
    p = (vr_w + 0.5 * va_w + prior_strength * p_league) / (vr_n + 0.5 * va_n + prior_strength)
    rec = "field" if p >= 0.5 else "bat"
    tw = v_all[v_all.toss_decision == "bat"]
    tf = v_all[v_all.toss_decision == "field"]
    return {
        "recommendation": rec,
        "p_chase_win": p,
        "venue_recent_chase_win_pct": 100 * sdiv(vr_w, vr_n), "n_venue_recent": vr_n,
        "venue_all_chase_win_pct": 100 * sdiv(va_w, va_n), "n_venue_all": va_n,
        "league_recent_chase_win_pct": 100 * p_league, "n_league_recent": lg_n,
        "toss_bat_win_pct": 100 * sdiv((tw.winning_team_fid == tw.toss_winner_fid).sum(), len(tw)), "n_toss_bat": len(tw),
        "toss_field_win_pct": 100 * sdiv((tf.winning_team_fid == tf.toss_winner_fid).sum(), len(tf)), "n_toss_field": len(tf),
        "seasons_used": (int(latest - recent_seasons + 1), int(latest)),
        "reason": (f"Blended chasing win rate {100 * p:.0f}% (venue last {recent_seasons} seasons: "
                   f"{vr_w}/{vr_n}; venue all-time: {va_w}/{va_n}; league recent: {lg_w}/{lg_n})"),
    }


def par_curve(balls: pd.DataFrame, venue: str | None = None, innings: int = 2, successful: bool = True,
              before=None, exclude_dl_ids=()) -> pd.DataFrame:
    """Cumulative runs at the end of each over, across historical innings (median, p25, p75, n).

    innings=2 & successful=True -> successful chases; innings=1 & successful=True -> winning first innings.
    """
    b = balls[balls.innings == innings]
    if venue:
        b = b[b.venue == venue]
    if before is not None:
        b = b[b.date < pd.Timestamp(before)]
    if exclude_dl_ids:
        b = b[~b.match_id.isin(exclude_dl_ids)]
    if "is_reduced" in b:
        b = b[~b.is_reduced]  # rain-reduced / D/L matches distort over-by-over progressions
    if successful and "bat_won" in b:
        b = b[b.bat_won == 1]
    if b.empty:
        return pd.DataFrame(columns=["over", "median", "p25", "p75", "n", "wkts_median"])
    per = b.groupby(["match_id", "over"]).agg(r=("total_run", "sum"), w=("team_wicket", "sum")).reset_index()
    per["cum"] = per.groupby("match_id")["r"].cumsum()
    per["cum_w"] = per.groupby("match_id")["w"].cumsum()
    g = per.groupby("over")
    t = pd.DataFrame({"median": g["cum"].median(), "p25": g["cum"].quantile(0.25), "p75": g["cum"].quantile(0.75),
                      "n": g["match_id"].nunique(), "wkts_median": g["cum_w"].median()})
    t.index = t.index + 1  # "after over k" (1-based)
    t.index.name = "over"
    return t.reset_index()

"""Module 1: player scouting explorer, profiles, comparison and leaderboards."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.stats._util import div
from src.stats.batting import batting_stats, batting_summary_by, dismissals, player_batting_balls
from src.stats.bowling import bowling_stats, bowling_summary_by
from src.stats.fielding import fielding_stats
from src.stats.filters import Filters, filter_balls
from src.stats.players import filter_match_players, participation


def scouting_table(t: dict, f: Filters | None = None, roles: list[str] | None = None,
                   min_balls_faced: int = 0, min_balls_bowled: int = 0, active_only: bool = False,
                   bowl_styles: list[str] | None = None) -> pd.DataFrame:
    """Wide table: batting + bowling + fielding + participation + roles, one row per player."""
    balls, mp, matches = t["balls"], t["match_players"], t["matches"]
    bat = batting_stats(filter_balls(balls, f, "bat")).add_prefix("bat_").rename(columns={"bat_player": "player"})
    bowl_b = filter_balls(balls, f, "bowl")
    bowl = bowling_stats(bowl_b).add_prefix("bowl_").rename(columns={"bowl_player": "player"})
    fld = fielding_stats(bowl_b)
    part = participation(filter_match_players(mp, f), matches)
    df = part.merge(bat, on="player", how="left").merge(bowl, on="player", how="left").merge(fld, on="player", how="left")
    for c in ("catches", "run_outs", "stumpings", "dismissals"):
        df[c] = df[c].fillna(0).astype(int)
    for c in ("bat_balls", "bowl_balls", "bat_runs", "bowl_wkts"):
        df[c] = df[c].fillna(0).astype(int)
    df["impact_score"] = 100 * div(df["bat_bat_value"].fillna(0) + df["bowl_bowl_value"].fillna(0),
                                   df["bat_balls"] + df["bowl_balls"])
    df = df.merge(t["roles"][["player", "role", "roles", "is_keeper", "bowling_option", "median_position"]],
                  on="player", how="left")
    info = t.get("player_info")
    if info is not None:
        df = df.merge(info[["player", "nationality", "is_overseas", "bowl_type", "bowl_style", "bat_hand", "price"]],
                      on="player", how="left")
        if bowl_styles:
            df = df[df["bowl_style"].isin(bowl_styles)]
    if roles:
        df = df[df["roles"].fillna("").apply(lambda s: any(r in s.split(", ") for r in roles))]
    if min_balls_faced:
        df = df[df["bat_balls"] >= min_balls_faced]
    if min_balls_bowled:
        df = df[df["bowl_balls"] >= min_balls_bowled]
    if active_only:
        df = df[df["last_season"] == matches.season.max()]
    df = df[(df["bat_balls"] > 0) | (df["bowl_balls"] > 0) | (df["matches"] > 0)]
    return _int_counts(df).reset_index(drop=True)


_COUNT = re.compile(r"^(bat|bowl)_(inns|runs|balls|outs|not_outs|fours|sixes|dots|s30|s50|s100|hs|out_.*|"
                    r"balls_.*|runs_in_.*|wkts.*|maidens|hauls_.*|wides|noballs|boundaries|wkt_.*)$|"
                    r"^(matches|results|wins|pom|catches|run_outs|stumpings|dismissals|first_season|last_season)$")


def _int_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Counts stay whole numbers (players with no batting / bowling get 0, not NaN or 170.0)."""
    df = df.copy()
    for c in df.columns:
        if _COUNT.match(c) and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].fillna(0).round().astype(int)
    return df


BATTING_VIEW = ["player", "role", "last_team", "matches", "bat_inns", "bat_runs", "bat_balls", "bat_avg", "bat_sr",
                "bat_fours", "bat_sixes", "bat_boundary_pct", "bat_dot_pct", "bat_s30", "bat_s50", "bat_s100",
                "bat_hs", "bat_not_outs", "bat_balls_per_dismissal", "bat_sr_powerplay", "bat_sr_middle", "bat_sr_death",
                "bat_usual_position", "bat_avg_in_wins", "bat_sr_in_wins", "bat_avg_in_losses", "bat_sr_in_losses",
                "bat_out_caught", "bat_out_bowled", "bat_out_lbw", "bat_out_run_out", "bat_out_stumped",
                "bat_bat_impact", "impact_score", "pom", "win_pct"]
BOWLING_VIEW = ["player", "role", "last_team", "matches", "bowl_inns", "bowl_overs", "bowl_balls", "bowl_wkts",
                "bowl_econ", "bowl_avg", "bowl_sr", "bowl_dot_pct", "bowl_boundary_pct", "bowl_wides_per_over",
                "bowl_noballs_per_over", "bowl_econ_powerplay", "bowl_wkts_powerplay", "bowl_econ_middle",
                "bowl_wkts_middle", "bowl_econ_death", "bowl_wkts_death", "bowl_hauls_3w", "bowl_hauls_4w",
                "bowl_hauls_5w", "bowl_best", "bowl_maidens", "bowl_wkt_caught", "bowl_wkt_bowled", "bowl_wkt_lbw",
                "bowl_wkt_stumped", "bowl_bowl_impact", "impact_score", "pom", "win_pct"]
FIELDING_VIEW = ["player", "role", "last_team", "matches", "catches", "run_outs", "stumpings", "dismissals"]
OVERVIEW_VIEW = ["player", "role", "roles", "last_team", "matches", "win_pct", "pom", "bat_runs", "bat_balls",
                 "bat_avg", "bat_sr", "bowl_balls", "bowl_wkts", "bowl_econ", "catches", "impact_score"]
VIEWS = {"Overview": OVERVIEW_VIEW, "Batting": BATTING_VIEW, "Bowling": BOWLING_VIEW, "Fielding": FIELDING_VIEW}


def view_columns(df: pd.DataFrame, view: str) -> pd.DataFrame:
    cols = [c for c in VIEWS[view] if c in df.columns]
    extra = [c for c in ("nationality", "bowl_type") if c in df.columns]
    return df[cols + extra]


# --------------------------------------------------------------------------
# Player profile
# --------------------------------------------------------------------------
@dataclass
class PlayerProfile:
    player: str
    batting: pd.DataFrame          # one-row career batting
    bowling: pd.DataFrame
    bat_by_season: pd.DataFrame
    bowl_by_season: pd.DataFrame
    bat_by_phase: pd.DataFrame
    bowl_by_phase: pd.DataFrame
    bat_by_venue: pd.DataFrame
    bowl_by_venue: pd.DataFrame
    bat_by_opponent: pd.DataFrame
    bowl_by_opponent: pd.DataFrame
    dismissal_kinds: pd.DataFrame
    dismissed_by: pd.DataFrame     # bowlers who dismiss them most
    teams: list[str]


def player_profile(t: dict, player: str, f: Filters | None = None) -> PlayerProfile:
    bb = player_batting_balls(filter_balls(t["balls"], f, "bat"), player)
    ob = filter_balls(t["balls"], f, "bowl")
    ob = ob[ob.bowler == player]
    bat = batting_stats(bb)
    bat = bat[bat.player == player]
    bowl = bowling_stats(ob)
    w = dismissals(bb)
    w = w[w.player_out == player]
    kinds = w.groupby("kind").size().rename("count").reset_index().sort_values("count", ascending=False)
    by_bowler = (w[w.bowler_wicket].groupby("bowler").size().rename("dismissals")
                 .sort_values(ascending=False).head(10).reset_index())
    faced_only = bb[bb.batter == player]
    teams = t["match_players"].query("player == @player").sort_values("date").fid.unique().tolist()
    return PlayerProfile(
        player=player, batting=bat, bowling=bowl,
        bat_by_season=batting_summary_by(faced_only, "season"),
        bowl_by_season=bowling_summary_by(ob, "season"),
        bat_by_phase=batting_summary_by(faced_only, "phase"),
        bowl_by_phase=bowling_summary_by(ob, "phase"),
        bat_by_venue=batting_summary_by(faced_only, "venue").sort_values("balls", ascending=False),
        bowl_by_venue=bowling_summary_by(ob, "venue").sort_values("balls", ascending=False),
        bat_by_opponent=batting_summary_by(faced_only, "bowling_fid").sort_values("balls", ascending=False),
        bowl_by_opponent=bowling_summary_by(ob, "batting_fid").sort_values("balls", ascending=False),
        dismissal_kinds=kinds, dismissed_by=by_bowler, teams=teams,
    )


# --------------------------------------------------------------------------
# Compare
# --------------------------------------------------------------------------
BAT_RADAR = {"bat_avg": True, "bat_sr": True, "bat_boundary_pct": True, "bat_dot_pct": False,
             "bat_sr_death": True, "bat_sr_powerplay": True}
BOWL_RADAR = {"bowl_econ": False, "bowl_sr": False, "bowl_dot_pct": True, "bowl_econ_death": False,
              "bowl_econ_powerplay": False, "bowl_boundary_pct": False}


def radar_percentiles(table: pd.DataFrame, players: list[str], metrics: dict[str, bool],
                      min_col: str, min_value: int) -> pd.DataFrame:
    """Percentile (0-100) of each player on each metric among qualified players.
    metrics maps column -> higher_is_better."""
    pool = table[table[min_col] >= min_value]
    rows = []
    for p in players:
        r = table[table.player == p]
        if r.empty:
            continue
        r = r.iloc[0]
        for col, hib in metrics.items():
            vals = pool[col].dropna()
            v = r.get(col)
            if pd.isna(v) or vals.empty:
                pct = np.nan
            else:
                pct = 100 * ((vals < v).mean() if hib else (vals > v).mean())
            rows.append({"player": p, "metric": col, "value": v, "percentile": pct})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Leaderboards
# --------------------------------------------------------------------------
LEADERBOARDS = {
    "Best death bowlers (economy)": dict(phase=("Death",), side="bowl", sort="bowl_econ", asc=True,
                                         min_col="bowl_balls", min_val=120,
                                         cols=["bowl_balls", "bowl_econ", "bowl_wkts", "bowl_dot_pct", "bowl_sr"]),
    "Powerplay hitters (strike rate)": dict(phase=("Powerplay",), side="bat", sort="bat_sr", asc=False,
                                            min_col="bat_balls", min_val=150,
                                            cols=["bat_balls", "bat_runs", "bat_sr", "bat_boundary_pct", "bat_avg"]),
    "Death-overs finishers (strike rate)": dict(phase=("Death",), side="bat", sort="bat_sr", asc=False,
                                                min_col="bat_balls", min_val=100,
                                                cols=["bat_balls", "bat_runs", "bat_sr", "bat_sixes", "bat_avg"]),
    "Best chasers (runs, batting second)": dict(batting_order="chase", side="bat", sort="bat_runs", asc=False,
                                                min_col="bat_balls", min_val=200,
                                                cols=["bat_inns", "bat_runs", "bat_avg", "bat_sr", "bat_avg_in_wins"]),
    "Powerplay wicket-takers": dict(phase=("Powerplay",), side="bowl", sort="bowl_wkts", asc=False,
                                    min_col="bowl_balls", min_val=120,
                                    cols=["bowl_balls", "bowl_wkts", "bowl_econ", "bowl_sr", "bowl_dot_pct"]),
    "Middle-overs controllers (economy)": dict(phase=("Middle",), side="bowl", sort="bowl_econ", asc=True,
                                               min_col="bowl_balls", min_val=180,
                                               cols=["bowl_balls", "bowl_econ", "bowl_wkts", "bowl_dot_pct"]),
    "Most runs": dict(side="bat", sort="bat_runs", asc=False, min_col="bat_balls", min_val=1,
                      cols=["bat_inns", "bat_runs", "bat_avg", "bat_sr", "bat_s50", "bat_s100"]),
    "Most wickets": dict(side="bowl", sort="bowl_wkts", asc=False, min_col="bowl_balls", min_val=1,
                         cols=["bowl_inns", "bowl_wkts", "bowl_econ", "bowl_avg", "bowl_hauls_4w", "bowl_hauls_5w"]),
    "Six hitters": dict(side="bat", sort="bat_sixes", asc=False, min_col="bat_balls", min_val=1,
                        cols=["bat_balls", "bat_sixes", "bat_sr", "bat_boundary_pct"]),
    "Highest impact (per 100 balls)": dict(side="both", sort="impact_score", asc=False, min_col="total_balls",
                                           min_val=300, cols=["bat_balls", "bowl_balls", "impact_score",
                                                              "bat_bat_impact", "bowl_bowl_impact"]),
    "Best fielders (dismissals)": dict(side="field", sort="dismissals", asc=False, min_col="matches", min_val=1,
                                       cols=["matches", "catches", "run_outs", "stumpings", "dismissals"]),
}


def leaderboard(t: dict, name: str, f: Filters | None = None, top: int = 20) -> pd.DataFrame:
    spec = LEADERBOARDS[name]
    f = f or Filters()
    if "phase" in spec:
        f = replace(f, phases=spec["phase"])
    if "batting_order" in spec:
        f = replace(f, batting_order=spec["batting_order"])
    df = scouting_table(t, f)
    df["total_balls"] = df["bat_balls"] + df["bowl_balls"]
    df = df[df[spec["min_col"]] >= spec["min_val"]]
    df = df.sort_values(spec["sort"], ascending=spec["asc"]).head(top)
    return df[["player", "role", "last_team"] + spec["cols"]].reset_index(drop=True)

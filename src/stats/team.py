"""Team-level statistics: results, innings summaries, head-to-head, scouting, points table."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from src.data.mappings import FRANCHISE_HOME_VENUES, PHASES
from src.stats._util import div
from src.stats.batting import dismissals


def team_results(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per (match, franchise) with result, toss and batting-order info."""
    rows = []
    for side, opp in (("team1", "team2"), ("team2", "team1")):
        d = pd.DataFrame({
            "match_id": matches["match_id"], "date": matches["date"], "season": matches["season"],
            "venue": matches["venue"], "match_stage": matches["match_stage"],
            "team": matches[side], "fid": matches[f"{side}_fid"], "opp_fid": matches[f"{opp}_fid"],
            "has_result": matches["has_result"], "is_dl": matches["is_dl"],
            "toss_won": matches["toss_winner_fid"] == matches[f"{side}_fid"],
            "toss_decision": matches["toss_decision"],
            "bat_first": matches["bat_first_fid"] == matches[f"{side}_fid"],
            "is_super_over": matches["is_super_over"],
        })
        d["won"] = np.where(matches["has_result"], matches["winning_team_fid"] == matches[f"{side}_fid"], np.nan)
        rows.append(d)
    r = pd.concat(rows, ignore_index=True)
    r["is_home"] = [v in FRANCHISE_HOME_VENUES.get(f, ()) for f, v in zip(r["fid"], r["venue"])]
    return r.sort_values(["date", "match_id"]).reset_index(drop=True)


def innings_summary(balls: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    g = balls.groupby(["match_id", "innings"])
    s = pd.DataFrame({
        "batting_fid": g["batting_fid"].first(),
        "bowling_fid": g["bowling_fid"].first(),
        "batting_team": g["batting_team"].first(),
        "runs": g["total_run"].sum().astype(int),
        "wkts": g["team_wicket"].sum().astype(int),          # retired hurt is not a wicket
        "legal_balls": g["counted_ball"].sum().astype(int),  # umpire 7th balls not counted
        "extras": g["extras_run"].sum().astype(int),
    }).reset_index()
    s["all_out"] = s["wkts"] >= 10
    ctx = matches.set_index("match_id")[["date", "season", "venue", "match_stage", "is_dl", "is_reduced",
                                         "has_result", "winning_team_fid", "is_super_over",
                                         "scheduled_balls_1", "scheduled_balls_2"]]
    s = s.join(ctx, on="match_id")
    s["scheduled_balls"] = np.where(s["innings"] == 1, s["scheduled_balls_1"], s["scheduled_balls_2"])
    s = s.drop(columns=["scheduled_balls_1", "scheduled_balls_2"])
    # A "full" innings: all out or batted its full allocation (used for totals and par scores)
    s["full_innings"] = s["all_out"] | (s["legal_balls"] >= s["scheduled_balls"].fillna(120))
    s["won"] = np.where(s["has_result"], s["batting_fid"] == s["winning_team_fid"], np.nan)
    return s.drop(columns="winning_team_fid")


# --------------------------------------------------------------------------
# Head to head
# --------------------------------------------------------------------------
def head_to_head(matches: pd.DataFrame, a: str, b: str, venue: str | None = None,
                 last_n_seasons: int | None = None, before=None) -> tuple[dict, pd.DataFrame]:
    m = matches[((matches.team1_fid == a) & (matches.team2_fid == b)) |
                ((matches.team1_fid == b) & (matches.team2_fid == a))]
    if before is not None:
        m = m[m.date < pd.Timestamp(before)]
    if last_n_seasons:
        latest = (matches.season.max() if before is None else matches[matches.date < pd.Timestamp(before)].season.max())
        m = m[m.season > latest - last_n_seasons]
    if venue:
        m = m[m.venue == venue]
    res = m[m.has_result]
    summary = {
        "matches": len(m), "results": len(res),
        f"{a}_wins": int((res.winning_team_fid == a).sum()),
        f"{b}_wins": int((res.winning_team_fid == b).sum()),
        "no_result": int((~m.has_result).sum()),
    }
    summary[f"{a}_win_pct"] = 100 * summary[f"{a}_wins"] / len(res) if len(res) else float("nan")
    cols = ["date", "season", "venue", "team1", "team2", "toss_winner", "toss_decision",
            "winning_team", "won_by", "margin", "match_stage"]
    return summary, m[cols].sort_values("date", ascending=False)


# --------------------------------------------------------------------------
# Team phase profile
# --------------------------------------------------------------------------
def team_phase_profile(balls: pd.DataFrame, fid: str) -> pd.DataFrame:
    """Batting and bowling per-phase run rates/wickets for a team vs the league (same balls)."""
    def agg(b):
        if b.empty:  # e.g. a new franchise with no matches yet
            return pd.DataFrame(columns=["runs", "balls", "wkts", "inns"], dtype=float)
        g = b.groupby("phase")
        inns = b.groupby("phase").apply(lambda d: d[["match_id", "innings"]].drop_duplicates().shape[0],
                                       include_groups=False)
        return pd.DataFrame({"runs": g["total_run"].sum(), "balls": g["counted_ball"].sum(),
                             "wkts": g["team_wicket"].sum(), "inns": inns})
    order = [p for p, _, _ in PHASES]
    bat = agg(balls[balls.batting_fid == fid]).reindex(order)
    bowl = agg(balls[balls.bowling_fid == fid]).reindex(order)
    lg = agg(balls).reindex(order)
    out = pd.DataFrame({
        "bat_rpo": 6 * div(bat["runs"], bat["balls"]),
        "bat_wkts_per_inns": div(bat["wkts"], bat["inns"]),
        "bowl_rpo": 6 * div(bowl["runs"], bowl["balls"]),
        "bowl_wkts_per_inns": div(bowl["wkts"], bowl["inns"]),
        "league_rpo": 6 * div(lg["runs"], lg["balls"]),
        "league_wkts_per_inns": div(lg["wkts"], lg["inns"]),
        "bat_balls": bat["balls"], "bowl_balls": bowl["balls"],
    }, index=order)
    out["bat_rpo_vs_league"] = out["bat_rpo"] - out["league_rpo"]
    out["bowl_rpo_vs_league"] = out["league_rpo"] - out["bowl_rpo"]  # positive = concedes less
    out.index.name = "phase"
    return out.reset_index()


# --------------------------------------------------------------------------
# Opposition scouting
# --------------------------------------------------------------------------
def recent_team_matches(match_players: pd.DataFrame, fid: str, before=None, last_n: int = 5) -> pd.DataFrame:
    mp = match_players[match_players.fid == fid]
    if before is not None:
        mp = mp[mp.date < pd.Timestamp(before)]
    ids = mp.drop_duplicates("match_id").sort_values("date").match_id.tail(last_n)
    return mp[mp.match_id.isin(ids)]


def likely_xi(match_players: pd.DataFrame, fid: str, before=None, last_n: int = 5) -> tuple[pd.DataFrame, list[str]]:
    """Player frequencies in the last N matches plus the most common full XI (or top-11 by frequency)."""
    mp = recent_team_matches(match_players, fid, before, last_n)
    if mp.empty:
        return pd.DataFrame(columns=["player", "apps", "of", "last_played", "usual_position", "is_keeper"]), []
    n = mp.match_id.nunique()
    freq = mp.groupby("player").agg(apps=("match_id", "nunique"), last_played=("date", "max"),
                                    usual_position=("batting_position", "median"),
                                    is_keeper=("kept_wicket", "any")).reset_index()
    freq["of"] = n
    freq = freq.sort_values(["apps", "last_played", "usual_position"], ascending=[False, False, True])
    xis = Counter(tuple(sorted(g.player)) for _, g in mp.groupby("match_id"))
    best, cnt = xis.most_common(1)[0]
    xi = list(best) if cnt > 1 else freq.player.head(11).tolist()
    # order XI by usual batting position
    pos = freq.set_index("player")["usual_position"]
    xi = sorted(xi, key=lambda p: (np.nan_to_num(pos.get(p, 99), nan=99)))
    return freq.reset_index(drop=True), xi


def key_players(balls: pd.DataFrame, match_players: pd.DataFrame, fid: str, before=None,
                last_n_matches: int = 14, top: int = 8) -> pd.DataFrame:
    """Players ranked by total value-above-par for the team over its last N matches."""
    mp = recent_team_matches(match_players, fid, before, last_n_matches)
    ids = set(mp.match_id)
    b = balls[balls.match_id.isin(ids)]
    bat = b[b.batting_fid == fid].groupby("batter").agg(bat_value=("bat_value", "sum"), runs=("batsman_run", "sum"),
                                                      balls_faced=("ball_faced", "sum"))
    bowl = b[b.bowling_fid == fid].groupby("bowler").agg(bowl_value=("bowl_value", "sum"),
                                                       wkts=("bowler_wicket", "sum"), balls_bowled=("counted_ball", "sum"),
                                                       runs_conceded=("bowler_runs", "sum"))
    t = bat.join(bowl, how="outer").fillna(0)
    t["matches"] = mp.groupby("player").match_id.nunique().reindex(t.index).fillna(0).astype(int)
    t = t[t["matches"] > 0]
    t["total_value"] = t["bat_value"] + t["bowl_value"]
    t["value_per_match"] = div(t["total_value"], t["matches"])
    t["sr"] = 100 * div(t["runs"], t["balls_faced"])
    t["econ"] = div(t["runs_conceded"], t["balls_bowled"] / 6)
    t.index.name = "player"
    return t.sort_values("total_value", ascending=False).head(top).reset_index()


def batter_dismissal_profile(balls: pd.DataFrame, players: list[str]) -> pd.DataFrame:
    """How the given batters get out: counts by dismissal kind and by phase."""
    w = dismissals(balls[balls.player_out.isin(players)])
    if w.empty:
        return pd.DataFrame()
    by_kind = w.groupby(["player_out", "kind_group"]).size().unstack(fill_value=0)
    by_phase = w.groupby(["player_out", "phase"]).size().unstack(fill_value=0).add_prefix("out_in_")
    t = by_kind.join(by_phase, how="outer").fillna(0).astype(int)
    t["total"] = by_kind.sum(axis=1)
    t.index.name = "player"
    return t.sort_values("total", ascending=False).reset_index()


# --------------------------------------------------------------------------
# Points table / NRR
# --------------------------------------------------------------------------
def points_table(matches: pd.DataFrame, innings: pd.DataFrame, season: int, upto=None,
                 league_only: bool = True) -> pd.DataFrame:
    """Points (2 per win incl. super-over wins, 1 per no result) and NRR.

    Ranking: points, then NRR. A side bowled out is charged its full allocation of overs."""
    m = matches[matches.season == season]
    if league_only:
        m = m[m.match_stage == "League"]
    if upto is not None:
        m = m[m.date <= pd.Timestamp(upto)]
    teams = sorted(set(m.team1_fid) | set(m.team2_fid))
    t = pd.DataFrame(index=teams, data={"P": 0, "W": 0, "L": 0, "NR": 0}, dtype=int)
    for r in m.itertuples():
        for f in (r.team1_fid, r.team2_fid):
            t.loc[f, "P"] += 1
            if not r.has_result:
                t.loc[f, "NR"] += 1
            elif r.winning_team_fid == f:
                t.loc[f, "W"] += 1
            else:
                t.loc[f, "L"] += 1
    t["Pts"] = 2 * t["W"] + t["NR"]
    inn = innings[innings.match_id.isin(m.loc[m.has_result, "match_id"])].copy()
    # NRR (IPL playing conditions): a side bowled out is charged its full allocation of overs;
    # otherwise the overs actually faced. Allocations come from the (possibly reduced) schedule.
    quota = inn["scheduled_balls"].fillna(inn["legal_balls"].where(~inn["all_out"], 120)) / 6
    inn["overs_nrr"] = np.where(inn["all_out"], quota, inn["legal_balls"] / 6)
    sc = inn.groupby("batting_fid")[["runs", "overs_nrr"]].sum()
    co = inn.groupby("bowling_fid")[["runs", "overs_nrr"]].sum()
    t["runs_for"] = sc["runs"].reindex(teams).fillna(0).astype(int)
    t["overs_for"] = sc["overs_nrr"].reindex(teams).fillna(0)
    t["runs_against"] = co["runs"].reindex(teams).fillna(0).astype(int)
    t["overs_against"] = co["overs_nrr"].reindex(teams).fillna(0)
    t["NRR"] = div(t["runs_for"], t["overs_for"]).fillna(0) - div(t["runs_against"], t["overs_against"]).fillna(0)
    t.index.name = "fid"
    return t.sort_values(["Pts", "NRR"], ascending=False).reset_index()

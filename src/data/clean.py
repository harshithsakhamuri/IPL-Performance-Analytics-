"""Cleaning pipeline: raw matches/balls -> tidy, enriched tables.

Run as a script to rebuild data/processed/*.parquet:
    python -m src.data.clean

All transform functions are pure (DataFrame in, DataFrame out).
"""
from __future__ import annotations

import ast
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import mappings as M
from src.data.load import PROCESSED_DIR, RAW_DIR, load_raw


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def season_to_year(season) -> int:
    """'2007/08' -> 2008, '2009/10' -> 2010, '2020/21' -> 2020, '2015' -> 2015."""
    s = str(season).strip()
    if s in M.SEASON_MAP:
        return M.SEASON_MAP[s]
    if "/" in s:  # generic fallback for future split seasons: take the first year
        return int(s.split("/")[0])
    return int(float(s))


def team_to_franchise(name):
    if pd.isna(name):
        return None
    fid = M.TEAM_TO_FRANCHISE.get(name)
    if fid is None:
        warnings.warn(f"Unmapped team name: {name!r} (add it to TEAM_TO_FRANCHISE)")
        return name
    return fid


def canonical_venue(name: str) -> str:
    if name in M.VENUE_MAP:
        return M.VENUE_MAP[name]
    warnings.warn(f"Unmapped venue: {name!r} (add it to VENUE_MAP)")
    return name


def canonical_city(city, venue: str) -> str | None:
    if venue in M.VENUE_CITY:
        return M.VENUE_CITY[venue]
    if pd.isna(city):
        # Unknown venue with no city: use the text after the last comma, if any.
        return venue.rsplit(",", 1)[-1].strip() if "," in venue else None
    return M.CITY_MAP.get(city, city)


def match_stage(match_number) -> str:
    return "Playoff" if str(match_number).strip() in M.PLAYOFF_LABELS else "League"


def phase_of_over(over: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=over.index, dtype="object")
    for name, lo, hi in M.PHASES:
        out[(over >= lo) & (over <= hi)] = name
    return out.astype("string")


def _parse_xi(s) -> list[str]:
    if isinstance(s, list):
        return s
    if pd.isna(s):
        return []
    return list(ast.literal_eval(s))


# --------------------------------------------------------------------------
# Matches
# --------------------------------------------------------------------------
def clean_matches(raw: pd.DataFrame) -> pd.DataFrame:
    m = pd.DataFrame({
        "match_id": raw["ID"].astype("int64"),
        "date": pd.to_datetime(raw["Date"], format="mixed"),
        "season": raw["Season"].map(season_to_year).astype("int64"),
        "match_number": raw["MatchNumber"].astype(str),
        "team1": raw["Team1"],
        "team2": raw["Team2"],
        "venue_raw": raw["Venue"],
        "city_raw": raw["City"],
        "toss_winner": raw["TossWinner"],
        "toss_decision": raw["TossDecision"],
        "winning_team": raw["WinningTeam"],
        "won_by": raw["WonBy"],
        "margin": pd.to_numeric(raw["Margin"], errors="coerce"),
        "method": raw["method"],
        "player_of_match": raw["Player_of_Match"],
        "team1_players": raw["Team1Players"].map(_parse_xi),
        "team2_players": raw["Team2Players"].map(_parse_xi),
        "umpire1": raw["Umpire1"],
        "umpire2": raw["Umpire2"],
    })
    m["venue"] = m["venue_raw"].map(canonical_venue)
    m["city"] = [canonical_city(c, v) for c, v in zip(m["city_raw"], m["venue"])]
    for col in ("team1", "team2", "toss_winner", "winning_team"):
        m[f"{col}_fid"] = m[col].map(team_to_franchise)
    m["team1_name"] = m["team1_fid"].map(M.FRANCHISE_NAME)
    m["team2_name"] = m["team2_fid"].map(M.FRANCHISE_NAME)
    m["team1_defunct"] = m["team1_fid"].isin(M.DEFUNCT_FRANCHISES)
    m["team2_defunct"] = m["team2_fid"].isin(M.DEFUNCT_FRANCHISES)

    m["match_stage"] = m["match_number"].map(match_stage)
    m["is_super_over"] = raw["SuperOver"].eq("Y").to_numpy() | m["won_by"].eq("SuperOver").to_numpy()
    m["is_no_result"] = m["won_by"].eq("NoResults") | m["winning_team"].isna()
    m["is_dl"] = m["method"].eq("D/L")
    # Valid for win/loss analysis: has a winner (super-over wins count).
    m["has_result"] = ~m["is_no_result"]

    # Who batted first (from toss; corrected later from ball data in build_tables)
    toss_other = np.where(m["toss_winner_fid"] == m["team1_fid"], m["team2_fid"], m["team1_fid"])
    m["bat_first_fid"] = np.where(m["toss_decision"] == "bat", m["toss_winner_fid"], toss_other)
    return m.sort_values(["date", "match_id"]).reset_index(drop=True)


def build_match_players(matches: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per (match, team, player) from the playing XIs."""
    parts = []
    for side in ("team1", "team2"):
        opp = "team2" if side == "team1" else "team1"
        p = matches[["match_id", "date", "season", "venue", "match_stage",
                     side, f"{side}_fid", f"{opp}_fid", f"{side}_players",
                     "winning_team_fid", "has_result"]].rename(columns={
            side: "team", f"{side}_fid": "fid", f"{opp}_fid": "opp_fid",
            f"{side}_players": "player"})
        parts.append(p.explode("player"))
    mp = pd.concat(parts, ignore_index=True).dropna(subset=["player"])
    mp["won"] = np.where(mp["has_result"], mp["fid"] == mp["winning_team_fid"], np.nan)
    return mp.drop(columns=["winning_team_fid"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Balls
# --------------------------------------------------------------------------
def clean_balls(raw: pd.DataFrame, matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (balls, super_over_balls). Super-over innings (3+) are split out."""
    b = raw.rename(columns={
        "ID": "match_id", "overs": "over", "ballnumber": "ball",
        "non-striker": "non_striker", "isWicketDelivery": "is_wicket",
        "BattingTeam": "batting_team",
    }).copy()
    b = b.sort_values(["match_id", "innings", "over", "ball"], kind="stable").reset_index(drop=True)
    b["is_wicket"] = b["is_wicket"].astype(bool)
    b["non_boundary"] = b["non_boundary"].fillna(0).astype(int)
    b["extra_type"] = b["extra_type"].astype("string")

    # Match context
    ctx = matches.set_index("match_id")[["team1", "team2", "season", "date", "venue", "match_stage"]]
    b = b.join(ctx, on="match_id")
    b["bowling_team"] = np.where(b["batting_team"] == b["team1"], b["team2"], b["team1"])
    b = b.drop(columns=["team1", "team2"])
    b["batting_fid"] = b["batting_team"].map(team_to_franchise)
    b["bowling_fid"] = b["bowling_team"].map(team_to_franchise)

    # Derived delivery columns
    et = b["extra_type"].fillna("")
    b["legal_ball"] = ~et.isin(M.NON_LEGAL_EXTRAS)
    b["ball_faced"] = et.ne("wides")
    # Runs charged to the bowler (Law 41): wides -> all wide runs; no-ball -> the 1-run penalty plus
    # runs off the bat (byes / leg-byes run off a no-ball are NOT charged); byes, leg-byes and
    # penalty runs -> nothing.
    nb = et.eq("noballs")
    b["noball_byes"] = np.where(nb, (b["extras_run"] - M.NOBALL_PENALTY).clip(lower=0), 0)
    b["bowler_runs"] = np.select(
        [et.eq("wides"), nb],
        [b["batsman_run"] + b["extras_run"], b["batsman_run"] + np.minimum(b["extras_run"], M.NOBALL_PENALTY)],
        default=b["batsman_run"])
    b["bowler_wicket"] = b["is_wicket"] & ~b["kind"].isin(M.NON_BOWLER_DISMISSALS)
    # Team wicket: every dismissal except "retired hurt" (the batter may return; retired out counts)
    b["team_wicket"] = b["is_wicket"] & ~b["kind"].isin(M.NOT_OUT_DISMISSALS)
    b["phase"] = phase_of_over(b["over"])
    b["is_four"] = b["batsman_run"].eq(4) & b["non_boundary"].eq(0)
    b["is_six"] = b["batsman_run"].eq(6) & b["non_boundary"].eq(0)
    b["batter_dot"] = b["ball_faced"] & b["batsman_run"].eq(0)
    b["bowler_dot"] = b["legal_ball"] & b["bowler_runs"].eq(0)
    b["batting_first"] = b["innings"].eq(1)

    # Sequence within innings + legal-ball counters
    b["ball_seq"] = b.groupby(["match_id", "innings"]).cumcount() + 1
    legal_in_over = b.groupby(["match_id", "innings", "over"])["legal_ball"].cumsum()
    # Umpire miscounts: a 7th+ legal ball in an over is real but flagged.
    b["excess_ball"] = b["legal_ball"] & (legal_in_over > 6)
    # Legal balls that count toward overs (an over is 6 balls even if the umpire allowed 7)
    b["counted_ball"] = b["legal_ball"] & ~b["excess_ball"]

    so = b[b["innings"] > 2].reset_index(drop=True)
    b = b[b["innings"] <= 2].reset_index(drop=True)
    b = add_batting_positions(b)
    return b, so


def add_scheduled_overs(matches: pd.DataFrame, balls: pd.DataFrame) -> pd.DataFrame:
    """Infer the overs available to each innings (rain-reduced matches are not always flagged D/L).

    First innings: 20 overs unless it ended short without being all out (<= 19 overs, allowing for a
    one-ball umpire miscount), in which case its overs were reduced to the next whole over.
    Second innings: same as the first unless D/L applied; for D/L chases that were not completed
    (chasing side lost, not all out) the overs used are taken as the revised allocation; otherwise unknown.
    """
    g = balls.groupby(["match_id", "innings"])
    inn = pd.DataFrame({"legal": g["counted_ball"].sum(), "wk": g["team_wicket"].sum()}).reset_index()
    i1 = inn[inn.innings == 1].set_index("match_id")
    i2 = inn[inn.innings == 2].set_index("match_id")
    m = matches.copy()
    l1 = m.match_id.map(i1["legal"])
    w1 = m.match_id.map(i1["wk"])
    short1 = (l1 <= 114) & (w1 < 10)
    sched1 = np.where(short1, np.ceil(l1 / 6) * 6, 120.0)
    l2 = m.match_id.map(i2["legal"])
    w2 = m.match_id.map(i2["wk"])
    chase_lost = m.has_result & (m.winning_team_fid == m.bat_first_fid)
    sched2 = np.where(~m.is_dl, sched1,
                      np.where(chase_lost & (w2 < 10), np.ceil(l2 / 6) * 6, np.nan))
    m["scheduled_balls_1"] = sched1
    m["scheduled_balls_2"] = sched2
    m["is_reduced"] = m.is_dl | (m["scheduled_balls_1"] < 120) | (pd.Series(sched2, index=m.index) < 120)
    return m


def infer_match_keepers(mp: pd.DataFrame, k: pd.DataFrame) -> pd.Series:
    """Who kept wicket in each team-match (bool per match_players row).

    A stumping identifies the keeper directly. Otherwise, a player who made a stumping for the same
    franchise in the same season and is in this XI is taken as the keeper (if several, the one with
    the most stumpings that season). Covers ~80% of team-matches; the rest stay unknown.
    """
    kk = k[~k["is_substitute"]].merge(mp[["match_id", "season"]].drop_duplicates(), on="match_id")
    ts = kk.groupby(["fid", "season", "player"]).size().rename("st_season")
    direct = set(zip(kk.match_id, kk.player))
    x = mp[["match_id", "fid", "season", "player"]].join(ts, on=["fid", "season", "player"])
    x["direct"] = [(m, p) in direct for m, p in zip(x.match_id, x.player)]
    cand = x[x.st_season.notna()].sort_values(["direct", "st_season"], ascending=False)
    chosen = cand.drop_duplicates(["match_id", "fid"])
    keep = set(zip(chosen.match_id, chosen.player))
    return pd.Series([(m, p) in keep for m, p in zip(mp.match_id, mp.player)], index=mp.index)


def batting_positions(balls: pd.DataFrame) -> pd.DataFrame:
    """Order of first appearance (as batter or non-striker) within each innings."""
    s = balls[["match_id", "innings", "ball_seq", "batter", "batting_team"]].rename(columns={"batter": "player"})
    s["sub"] = 0
    n = balls[["match_id", "innings", "ball_seq", "non_striker", "batting_team"]].rename(columns={"non_striker": "player"})
    n["sub"] = 1
    a = pd.concat([s, n], ignore_index=True).sort_values(["match_id", "innings", "ball_seq", "sub"])
    a = a.drop_duplicates(["match_id", "innings", "player"], keep="first")
    a["batting_position"] = a.groupby(["match_id", "innings"]).cumcount() + 1
    return a[["match_id", "innings", "batting_team", "player", "batting_position"]].reset_index(drop=True)


def add_batting_positions(balls: pd.DataFrame) -> pd.DataFrame:
    pos = batting_positions(balls)
    key = pos.set_index(["match_id", "innings", "player"])["batting_position"]
    idx = pd.MultiIndex.from_arrays([balls["match_id"], balls["innings"], balls["batter"]])
    out = balls.copy()
    out["batter_position"] = key.reindex(idx).to_numpy()
    return out


def keepers(balls: pd.DataFrame) -> pd.DataFrame:
    """Players who effected a stumping are keepers for that match (fielding side)."""
    st = balls[balls["kind"].eq("stumped") & balls["fielders_involved"].notna()]
    k = st[["match_id", "bowling_team", "bowling_fid", "fielders_involved"]].copy()
    k["player"] = k["fielders_involved"].str.split(",")
    k = k.explode("player")
    k["player"] = k["player"].str.strip()
    return (k.drop(columns="fielders_involved")
             .drop_duplicates(["match_id", "player"])
             .rename(columns={"bowling_team": "team", "bowling_fid": "fid"})
             .reset_index(drop=True))


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def build_tables(raw_matches: pd.DataFrame, raw_balls: pd.DataFrame) -> dict[str, pd.DataFrame]:
    matches = clean_matches(raw_matches)
    balls, super_overs = clean_balls(raw_balls, matches)

    # Correct batting-first team from ball data where available.
    first = balls[balls["innings"] == 1].groupby("match_id")["batting_fid"].first()
    matches["bat_first_fid"] = matches["match_id"].map(first).fillna(matches["bat_first_fid"])
    matches = add_scheduled_overs(matches, balls)

    mp = build_match_players(matches)
    k = keepers(balls)
    # Substitute fielders can keep wicket without being in the XI (e.g. AP Tare, 2018).
    k["is_substitute"] = ~pd.MultiIndex.from_frame(k[["match_id", "fid", "player"]]).isin(
        pd.MultiIndex.from_frame(mp[["match_id", "fid", "player"]]))
    mp["is_keeper"] = pd.MultiIndex.from_frame(mp[["match_id", "player"]]).isin(
        pd.MultiIndex.from_frame(k[["match_id", "player"]]))
    # Stumpings are rare, so per-match detection misses most keepers. A player
    # who has ever made a stumping is treated as a keeper option (career flag).
    mp["career_keeper"] = mp["player"].isin(set(k["player"]))
    mp["kept_wicket"] = infer_match_keepers(mp, k)
    pos = batting_positions(balls)
    mp = mp.merge(pos[["match_id", "player", "batting_position"]], on=["match_id", "player"], how="left")

    return {
        "matches": matches,
        "balls": balls,
        "super_overs": super_overs,
        "match_players": mp,
        "keepers": k,
        "batting_positions": pos,
    }


def save_tables(tables: dict[str, pd.DataFrame], out_dir: Path | str = PROCESSED_DIR) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)


def venue_mapping_report(raw_matches: pd.DataFrame) -> pd.DataFrame:
    """Raw venue -> canonical venue/city, with match counts, for review."""
    r = raw_matches.groupby("Venue").size().rename("matches").reset_index()
    r["canonical_venue"] = r["Venue"].map(canonical_venue)
    r["city"] = r["canonical_venue"].map(M.VENUE_CITY)
    return r.rename(columns={"Venue": "raw_venue"}).sort_values(["canonical_venue", "raw_venue"])


def run_pipeline(raw_dir: Path | str = RAW_DIR, out_dir: Path | str = PROCESSED_DIR,
                 verbose: bool = True) -> dict[str, pd.DataFrame]:
    raw_m, raw_b = load_raw(raw_dir)
    tables = build_tables(raw_m, raw_b)
    save_tables(tables, out_dir)
    rep = venue_mapping_report(raw_m)
    rep.to_csv(Path(out_dir) / "venue_mapping.csv", index=False)
    if verbose:
        pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_colwidth", 60)
        print(f"Raw venues: {rep.raw_venue.nunique()} -> canonical grounds: {rep.canonical_venue.nunique()}\n")
        print(rep.to_string(index=False))
        print()
        for name, df in tables.items():
            print(f"{name:18s} {df.shape}")
    return tables


if __name__ == "__main__":
    run_pipeline()

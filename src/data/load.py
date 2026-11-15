"""Raw data loading.

Sources, in priority order (an ID already loaded is never overwritten):
1. data/raw/IPL_Matches_2008_2022.csv + data/raw/IPL_Ball_by_Ball_2008_2022.csv
2. Extra CSV pairs in data/raw/extra/ with the same schema
   (any file whose name contains "matches" / "ball" respectively).
3. Cricsheet IPL JSON files (https://cricsheet.org/downloads/ipl_json.zip)
   unzipped into data/raw/cricsheet/ — converted to the same raw schema.

All functions return DataFrames in the *raw* schema; cleaning lives in clean.py.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MATCHES_FILE = "IPL_Matches_2008_2022.csv"
BALLS_FILE = "IPL_Ball_by_Ball_2008_2022.csv"

MATCH_COLS = [
    "ID", "City", "Date", "Season", "MatchNumber", "Team1", "Team2", "Venue",
    "TossWinner", "TossDecision", "SuperOver", "WinningTeam", "WonBy", "Margin",
    "method", "Player_of_Match", "Team1Players", "Team2Players", "Umpire1", "Umpire2",
]
BALL_COLS = [
    "ID", "innings", "overs", "ballnumber", "batter", "bowler", "non-striker",
    "extra_type", "batsman_run", "extras_run", "total_run", "non_boundary",
    "isWicketDelivery", "player_out", "kind", "fielders_involved", "BattingTeam",
]


def read_matches_csv(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(MATCH_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing match columns {sorted(missing)}")
    return df[MATCH_COLS]


def read_balls_csv(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(BALL_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing ball columns {sorted(missing)}")
    return df[BALL_COLS]


# --------------------------------------------------------------------------
# Cricsheet JSON -> raw schema
# --------------------------------------------------------------------------
_EXTRA_KEYS = ("wides", "noballs", "legbyes", "byes", "penalty")


def cricsheet_match_to_rows(data: dict, match_id: int) -> tuple[dict, list[dict]]:
    """Convert one Cricsheet JSON match (already parsed) to (match_row, ball_rows)."""
    info = data["info"]
    teams = list(info["teams"])
    event = info.get("event", {}) or {}
    outcome = info.get("outcome", {}) or {}
    by = outcome.get("by", {}) or {}
    players = info.get("players", {}) or {}
    umpires = (info.get("officials", {}) or {}).get("umpires", []) or []
    has_super_over = any(inn.get("super_over") for inn in data.get("innings", []))

    if outcome.get("result") == "no result":
        won_by, margin, winner = "NoResults", None, None
    elif has_super_over or outcome.get("eliminator"):
        won_by, margin, winner = "SuperOver", None, outcome.get("eliminator") or outcome.get("winner")
    elif "runs" in by:
        won_by, margin, winner = "Runs", by["runs"], outcome.get("winner")
    elif "wickets" in by:
        won_by, margin, winner = "Wickets", by["wickets"], outcome.get("winner")
    else:  # tie without super over, or unknown
        won_by, margin, winner = "NoResults", None, outcome.get("winner")

    match_row = {
        "ID": match_id,
        "City": info.get("city"),
        "Date": info["dates"][0],
        "Season": str(info.get("season")),
        "MatchNumber": str(event.get("match_number", event.get("stage", ""))),
        "Team1": teams[0],
        "Team2": teams[1],
        "Venue": info.get("venue"),
        "TossWinner": (info.get("toss") or {}).get("winner"),
        "TossDecision": (info.get("toss") or {}).get("decision"),
        "SuperOver": "Y" if has_super_over else "N",
        "WinningTeam": winner,
        "WonBy": won_by,
        "Margin": margin,
        "method": outcome.get("method"),
        "Player_of_Match": (info.get("player_of_match") or [None])[0],
        "Team1Players": str(list(players.get(teams[0], []))),
        "Team2Players": str(list(players.get(teams[1], []))),
        "Umpire1": umpires[0] if len(umpires) > 0 else None,
        "Umpire2": umpires[1] if len(umpires) > 1 else None,
    }

    balls: list[dict] = []
    for inn_no, inn in enumerate(data.get("innings", []), start=1):
        for over in inn.get("overs", []):
            for ball_no, d in enumerate(over.get("deliveries", []), start=1):
                extras = d.get("extras", {}) or {}
                extra_type = next((k for k in _EXTRA_KEYS if k in extras), None)
                runs = d.get("runs", {})
                wickets = d.get("wickets", []) or []
                w = wickets[0] if wickets else {}
                fielders = [f.get("name") for f in w.get("fielders", []) if f.get("name")]
                balls.append({
                    "ID": match_id,
                    "innings": inn_no,
                    "overs": over["over"],
                    "ballnumber": ball_no,
                    "batter": d["batter"],
                    "bowler": d["bowler"],
                    "non-striker": d["non_striker"],
                    "extra_type": extra_type,
                    "batsman_run": runs.get("batter", 0),
                    "extras_run": runs.get("extras", 0),
                    "total_run": runs.get("total", 0),
                    "non_boundary": int(bool(runs.get("non_boundary", False))),
                    "isWicketDelivery": int(bool(wickets)),
                    "player_out": w.get("player_out"),
                    "kind": w.get("kind"),
                    "fielders_involved": ", ".join(fielders) if fielders else None,
                    "BattingTeam": inn["team"],
                })
    return match_row, balls


def load_cricsheet_dir(directory: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    directory = Path(directory)
    m_rows, b_rows = [], []
    for f in sorted(directory.glob("*.json")):
        try:
            match_id = int(f.stem)
        except ValueError:
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        mr, br = cricsheet_match_to_rows(data, match_id)
        m_rows.append(mr)
        b_rows.extend(br)
    return (pd.DataFrame(m_rows, columns=MATCH_COLS), pd.DataFrame(b_rows, columns=BALL_COLS))


# --------------------------------------------------------------------------
# Combined loader
# --------------------------------------------------------------------------
def _append_new(base_m, base_b, new_m, new_b, source: str):
    if new_m.empty:
        return base_m, base_b
    new_ids = set(new_m.ID) - set(base_m.ID)
    skipped = len(set(new_m.ID)) - len(new_ids)
    if skipped:
        warnings.warn(f"{source}: skipped {skipped} match IDs already loaded")
    new_m = new_m[new_m.ID.isin(new_ids)]
    new_b = new_b[new_b.ID.isin(new_ids)]
    return (pd.concat([base_m, new_m], ignore_index=True),
            pd.concat([base_b, new_b], ignore_index=True))


def load_raw(raw_dir: Path | str = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load base CSVs plus any appended sources. Returns (matches, balls) in raw schema."""
    raw_dir = Path(raw_dir)
    matches = read_matches_csv(raw_dir / MATCHES_FILE)
    balls = read_balls_csv(raw_dir / BALLS_FILE)

    extra = raw_dir / "extra"
    if extra.is_dir():
        mfiles = sorted(p for p in extra.glob("*.csv") if "match" in p.name.lower())
        bfiles = sorted(p for p in extra.glob("*.csv") if "ball" in p.name.lower())
        if mfiles and bfiles:
            nm = pd.concat([read_matches_csv(p) for p in mfiles], ignore_index=True)
            nb = pd.concat([read_balls_csv(p) for p in bfiles], ignore_index=True)
            matches, balls = _append_new(matches, balls, nm, nb, "data/raw/extra")

    cs = raw_dir / "cricsheet"
    if cs.is_dir():
        nm, nb = load_cricsheet_dir(cs)
        matches, balls = _append_new(matches, balls, nm, nb, "cricsheet")

    return matches, balls

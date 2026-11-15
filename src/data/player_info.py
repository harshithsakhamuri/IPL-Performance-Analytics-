"""Optional player metadata: data/raw/player_info.csv

Columns: player, nationality, role, bat_hand, bowl_type, price
If the file is absent every function degrades gracefully (returns None / no-op).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.load import RAW_DIR

PLAYER_INFO_FILE = "player_info.csv"
INFO_COLS = ["player", "nationality", "role", "bat_hand", "bowl_type", "price"]
SPIN_WORDS = ("spin", "off", "leg", "orthodox", "chinaman", "wrist", "slow left")
PACE_WORDS = ("fast", "medium", "pace", "seam")
MAX_OVERSEAS = 4


def load_player_info(raw_dir: Path | str = RAW_DIR) -> pd.DataFrame | None:
    path = Path(raw_dir) / PLAYER_INFO_FILE
    if not path.exists():
        return None
    df = pd.read_csv(path)
    for c in INFO_COLS:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[INFO_COLS].drop_duplicates("player")
    df["is_overseas"] = df["nationality"].fillna("India").str.strip().str.lower().ne("india")
    df["bowl_style"] = df["bowl_type"].map(bowl_style)
    return df


def bowl_style(bowl_type) -> str | None:
    if pd.isna(bowl_type):
        return None
    s = str(bowl_type).lower()
    if any(w in s for w in PACE_WORDS):
        return "pace"
    if any(w in s for w in SPIN_WORDS):
        return "spin"
    return None

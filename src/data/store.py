"""Single entry point to get all tables (core + derived), building parquet caches as needed.

    from src.data.store import load_tables
    t = load_tables()        # dict of DataFrames

Rebuild everything from raw:  python -m src.data.store --rebuild
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data.clean import run_pipeline
from src.data.load import PROCESSED_DIR, RAW_DIR
from src.data.player_info import load_player_info

CORE = ["matches", "balls", "super_overs", "match_players", "keepers", "batting_positions"]
DERIVED = ["balls_enriched", "innings", "pairs", "roles"]


def build_derived(t: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    from src.stats.impact import add_impact
    from src.stats.matchups import pair_stats
    from src.stats.players import infer_roles
    from src.stats.team import innings_summary

    balls = add_impact(t["balls"], t["matches"])
    return {
        "balls_enriched": balls,
        "innings": innings_summary(balls, t["matches"]),
        "pairs": pair_stats(balls),
        "roles": infer_roles(balls, t["match_players"], t["keepers"]),
    }


def _stale(processed: Path) -> bool:
    core_files = [processed / f"{n}.parquet" for n in CORE]
    der_files = [processed / f"{n}.parquet" for n in DERIVED]
    if not all(p.exists() for p in core_files + der_files):
        return True
    raw_mtime = max(p.stat().st_mtime for p in Path(RAW_DIR).rglob("*") if p.is_file())
    newest_core = max(p.stat().st_mtime for p in core_files)
    oldest_der = min(p.stat().st_mtime for p in der_files)
    return raw_mtime > min(p.stat().st_mtime for p in core_files) or newest_core > oldest_der


def build_all(processed_dir: Path | str = PROCESSED_DIR, verbose: bool = False) -> None:
    processed = Path(processed_dir)
    core = run_pipeline(out_dir=processed, verbose=verbose)
    for name, df in build_derived(core).items():
        df.to_parquet(processed / f"{name}.parquet", index=False)


def load_tables(processed_dir: Path | str = PROCESSED_DIR, rebuild: bool = False) -> dict[str, pd.DataFrame]:
    """Load all tables. 'balls' is the enriched balls table (with impact/value columns)."""
    processed = Path(processed_dir)
    if rebuild or _stale(processed):
        build_all(processed)
    t = {n: pd.read_parquet(processed / f"{n}.parquet") for n in CORE + DERIVED if n != "balls"}
    t["balls"] = t.pop("balls_enriched")
    for c in ("team1_players", "team2_players"):
        t["matches"][c] = t["matches"][c].map(list)
    t["player_info"] = load_player_info()
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    build_all(verbose=True) if a.rebuild else load_tables()
    print("tables ready in", PROCESSED_DIR)

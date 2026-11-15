"""In-match state from a list of deliveries (replay or live).

A delivery needs at least: over, batter, non_striker, bowler, batsman_run, extras_run, total_run,
extra_type, is_wicket, player_out, kind. `make_delivery` builds a complete one for live input.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.mappings import NON_BOWLER_DISMISSALS, NON_LEGAL_EXTRAS, NOT_OUT_DISMISSALS, PHASES

EXTRA_TYPES = [None, "wides", "noballs", "byes", "legbyes", "penalty"]
DISMISSAL_KINDS = ["caught", "bowled", "lbw", "run out", "stumped", "caught and bowled", "hit wicket",
                   "retired hurt", "retired out", "obstructing the field"]


def phase_name(over: int) -> str:
    for name, lo, hi in PHASES:
        if lo <= over <= hi:
            return name
    return "Death"


def make_delivery(over: int, batter: str, non_striker: str, bowler: str, batsman_run: int = 0,
                  extra_type: str | None = None, extras_run: int = 0, is_wicket: bool = False,
                  player_out: str | None = None, kind: str | None = None, fielders: str | None = None,
                  non_boundary: bool = False) -> dict:
    """Build a delivery row with the same derived columns as the cleaned data."""
    et = extra_type or None
    if et in ("wides", "noballs") and extras_run < 1:
        extras_run = 1
    legal = et not in NON_LEGAL_EXTRAS
    bowler_runs = batsman_run + extras_run if et in NON_LEGAL_EXTRAS else batsman_run
    if is_wicket and not player_out:
        player_out = batter
    return {
        "over": int(over), "batter": batter, "non_striker": non_striker, "bowler": bowler,
        "batsman_run": int(batsman_run), "extras_run": int(extras_run), "total_run": int(batsman_run + extras_run),
        "extra_type": et, "is_wicket": bool(is_wicket), "player_out": player_out if is_wicket else None,
        "kind": kind if is_wicket else None, "fielders_involved": fielders, "non_boundary": int(non_boundary),
        "legal_ball": legal, "ball_faced": et != "wides", "bowler_runs": int(bowler_runs),
        "bowler_wicket": bool(is_wicket and kind not in NON_BOWLER_DISMISSALS),
        "phase": phase_name(int(over)),
        "is_four": batsman_run == 4 and not non_boundary, "is_six": batsman_run == 6 and not non_boundary,
        "batter_dot": et != "wides" and batsman_run == 0, "bowler_dot": legal and bowler_runs == 0,
    }


def runs_ran(d: dict | pd.Series) -> int:
    """Runs physically run on a delivery (decides strike rotation)."""
    et = d.get("extra_type")
    et = None if (et is None or (isinstance(et, float) and np.isnan(et)) or et is pd.NA) else et
    r = int(d["total_run"])
    if et in ("wides", "noballs"):
        r -= 1
    if et == "penalty":
        r -= int(d["extras_run"])
    return max(r, 0)


@dataclass
class InningsState:
    innings: int
    runs: int = 0
    wkts: int = 0
    legal_balls: int = 0
    target: int | None = None
    striker: str | None = None
    non_striker: str | None = None
    last_bowler: str | None = None
    last_over_bowler: str | None = None      # bowler of the most recent completed over
    over_complete: bool = True               # True if the next ball starts a new over
    next_over: int = 0                       # 0-based index of the over the next ball belongs to
    bowler_overs: dict = field(default_factory=dict)
    bowler_balls: dict = field(default_factory=dict)
    bowler_runs: dict = field(default_factory=dict)
    bowler_wkts: dict = field(default_factory=dict)
    batter_runs: dict = field(default_factory=dict)
    batter_balls: dict = field(default_factory=dict)
    batted: list = field(default_factory=list)
    out: list = field(default_factory=list)
    partnership_runs: int = 0
    partnership_balls: int = 0
    extras: int = 0
    max_balls: int = 120

    @property
    def balls_left(self) -> int:
        return max(self.max_balls - self.legal_balls, 0)

    @property
    def wickets_left(self) -> int:
        return max(10 - self.wkts, 0)

    @property
    def runs_needed(self) -> int | None:
        return None if self.target is None else max(self.target - self.runs, 0)

    @property
    def crr(self) -> float:
        return 6 * self.runs / self.legal_balls if self.legal_balls else 0.0

    @property
    def rrr(self) -> float | None:
        if self.target is None:
            return None
        return 6 * self.runs_needed / self.balls_left if self.balls_left else float("inf")

    @property
    def overs_str(self) -> str:
        return f"{self.legal_balls // 6}.{self.legal_balls % 6}"

    @property
    def is_complete(self) -> bool:
        return (self.wkts >= 10 or self.legal_balls >= self.max_balls
                or (self.target is not None and self.runs >= self.target))


def innings_state(deliveries: pd.DataFrame | list[dict], innings: int = 1, target: int | None = None) -> InningsState:
    d = pd.DataFrame(deliveries) if not isinstance(deliveries, pd.DataFrame) else deliveries
    s = InningsState(innings=innings, target=target)
    legal_in_over = 0
    cur_over = None
    over_sets: dict[str, set] = {}
    for r in d.to_dict("records"):
        if cur_over is not None and r["over"] != cur_over:
            if legal_in_over > 0:
                s.last_over_bowler = s.last_bowler
            legal_in_over = 0
        cur_over = r["over"]
        b = r["bowler"]
        over_sets.setdefault(b, set()).add(r["over"])
        for p in (r["batter"], r["non_striker"]):
            if p not in s.batted:
                s.batted.append(p)
        s.runs += int(r["total_run"])
        s.extras += int(r["extras_run"])
        s.batter_runs[r["batter"]] = s.batter_runs.get(r["batter"], 0) + int(r["batsman_run"])
        if r["ball_faced"]:
            s.batter_balls[r["batter"]] = s.batter_balls.get(r["batter"], 0) + 1
        s.bowler_runs[b] = s.bowler_runs.get(b, 0) + int(r["bowler_runs"])
        if r["legal_ball"]:
            s.legal_balls += 1
            legal_in_over += 1
            s.bowler_balls[b] = s.bowler_balls.get(b, 0) + 1
            s.partnership_balls += 1
        s.partnership_runs += int(r["total_run"])
        s.last_bowler = b
        # strike rotation
        striker, non = r["batter"], r["non_striker"]
        if runs_ran(r) % 2 == 1:
            striker, non = non, striker
        if r["is_wicket"]:
            po = r["player_out"]
            if r["kind"] not in NOT_OUT_DISMISSALS:
                s.wkts += 1
            if r["bowler_wicket"]:
                s.bowler_wkts[b] = s.bowler_wkts.get(b, 0) + 1
            s.out.append(po)
            if striker == po:
                striker = None
            elif non == po:
                non = None
            s.partnership_runs, s.partnership_balls = 0, 0
        if legal_in_over >= 6:
            striker, non = non, striker
        s.striker, s.non_striker = striker, non
        s.over_complete = legal_in_over >= 6
        s.next_over = cur_over + 1 if s.over_complete else cur_over
        if s.over_complete:
            s.last_over_bowler = b
    s.bowler_overs = {k: len(v) for k, v in over_sets.items()}
    return s


def eligible_bowlers(state: InningsState, bowlers: list[str], max_overs: int = 4) -> list[str]:
    """Overs bowled < max and not the bowler of the previous over (only when a new over starts)."""
    out = []
    for b in bowlers:
        if state.bowler_overs.get(b, 0) >= max_overs:
            continue
        if state.over_complete and b == state.last_over_bowler:
            continue
        out.append(b)
    return out

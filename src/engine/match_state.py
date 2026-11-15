"""In-match state from a list of deliveries (replay or live), following the Laws of Cricket and
IPL playing conditions:

* Overs are 6 legal balls (wides / no-balls are re-bowled). Umpire miscounts in the historical data
  (7-ball overs) are flagged `excess_ball` and do not count toward overs.
* A bowler may bowl at most one-fifth of the innings' overs (4 in a 20-over innings; rounded up
  for reduced matches) and may not bowl two consecutive overs, nor any part of each (Law 17.8):
  everyone who bowled part of the previous over is ineligible for the next one.
* Strike rotation: odd runs physically run swap ends; the no-ball / wide penalty run and penalty
  runs are not "run". Ends change at the end of each over.
* Caught (2022 Laws, used by the IPL from 2022): the incoming batter takes strike unless the
  over has just ended. Other dismissals: the new batter replaces the dismissed one at their end.
* Free hit (IPL): the delivery after a no-ball is a free hit; it carries over through further
  wides / no-balls. On a free hit, and on any no-ball, a batter can only be out run out or
  obstructing the field (plus hit the ball twice / handled the ball). Off a wide: stumped, run out,
  hit wicket or obstructing.
* Retired hurt is not a wicket and that batter may resume later; retired out is a wicket.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.mappings import NOBALL_PENALTY, NON_BOWLER_DISMISSALS, NON_LEGAL_EXTRAS, NOT_OUT_DISMISSALS

EXTRA_TYPES = [None, "wides", "noballs", "byes", "legbyes", "penalty"]
DISMISSAL_KINDS = ["caught", "bowled", "lbw", "run out", "stumped", "caught and bowled", "hit wicket",
                   "retired hurt", "retired out", "obstructing the field"]
ANY_BALL = {"run out", "obstructing the field", "retired hurt", "retired out"}
OFF_WIDE = ANY_BALL | {"stumped", "hit wicket"}
CAUGHT = {"caught", "caught and bowled"}
# dismissals that can only happen to the striker
STRIKER_ONLY = {"caught", "caught and bowled", "bowled", "lbw", "stumped", "hit wicket"}


def valid_dismissals(extra_type: str | None, free_hit: bool = False) -> list[str]:
    if extra_type == "noballs" or free_hit:
        allowed = ANY_BALL
    elif extra_type == "wides":
        allowed = OFF_WIDE
    else:
        allowed = set(DISMISSAL_KINDS)
    return [k for k in DISMISSAL_KINDS if k in allowed]


def powerplay_overs(total_overs: int = 20) -> int:
    """IPL powerplay: 6 overs in a 20-over innings, scaled (30%) for reduced matches, at least 1."""
    return 6 if total_overs >= 20 else max(1, int(round(0.3 * total_overs)))


def death_start(total_overs: int = 20) -> int:
    """First over (0-based) of the death phase: the last 25% of the innings (15 in a 20-over game)."""
    return 15 if total_overs >= 20 else total_overs - max(1, int(round(0.25 * total_overs)))


def phase_name(over: int, total_overs: int = 20) -> str:
    if over < powerplay_overs(total_overs):
        return "Powerplay"
    if over >= death_start(total_overs):
        return "Death"
    return "Middle"


def max_overs_per_bowler(total_overs: int = 20) -> int:
    return math.ceil(total_overs / 5)


def make_delivery(over: int, batter: str, non_striker: str, bowler: str, batsman_run: int = 0,
                  extra_type: str | None = None, extras_run: int = 0, is_wicket: bool = False,
                  player_out: str | None = None, kind: str | None = None, fielders: str | None = None,
                  non_boundary: bool = False, total_overs: int = 20) -> dict:
    """Build a delivery row with the same derived columns as the cleaned data."""
    et = extra_type or None
    if et in ("wides", "noballs") and extras_run < 1:
        extras_run = 1
    if et == "wides":
        batsman_run = 0  # nothing can be scored off the bat from a wide
    legal = et not in NON_LEGAL_EXTRAS
    if et == "wides":
        bowler_runs = extras_run
    elif et == "noballs":
        bowler_runs = batsman_run + min(extras_run, NOBALL_PENALTY)
    else:
        bowler_runs = batsman_run
    if is_wicket and not player_out:
        player_out = batter
    return {
        "over": int(over), "batter": batter, "non_striker": non_striker, "bowler": bowler,
        "batsman_run": int(batsman_run), "extras_run": int(extras_run), "total_run": int(batsman_run + extras_run),
        "extra_type": et, "is_wicket": bool(is_wicket), "player_out": player_out if is_wicket else None,
        "kind": kind if is_wicket else None, "fielders_involved": fielders, "non_boundary": int(non_boundary),
        "legal_ball": legal, "counted_ball": legal, "excess_ball": False, "ball_faced": et != "wides",
        "bowler_runs": int(bowler_runs),
        "bowler_wicket": bool(is_wicket and kind not in NON_BOWLER_DISMISSALS),
        "team_wicket": bool(is_wicket and kind not in NOT_OUT_DISMISSALS),
        "phase": phase_name(int(over), total_overs),
        "is_four": batsman_run == 4 and not non_boundary, "is_six": batsman_run == 6 and not non_boundary,
        "batter_dot": et != "wides" and batsman_run == 0, "bowler_dot": legal and bowler_runs == 0,
    }


def _clean_et(et):
    if et is None or et is pd.NA or (isinstance(et, float) and np.isnan(et)):
        return None
    return et


def runs_ran(d: dict | pd.Series) -> int:
    """Runs physically run on a delivery (decides strike rotation)."""
    et = _clean_et(d.get("extra_type"))
    r = int(d["total_run"])
    if et in ("wides", "noballs"):
        r -= NOBALL_PENALTY
    if et == "penalty":
        r -= int(d["extras_run"])
    if d.get("is_four") or d.get("is_six"):
        return 0  # boundaries: the batters stay at their ends
    if et == "wides" and int(d["extras_run"]) == 5:
        return 0  # wide to the boundary
    return max(r, 0)


@dataclass
class InningsState:
    innings: int
    runs: int = 0
    wkts: int = 0
    legal_balls: int = 0
    target: int | None = None
    total_overs: int = 20
    striker: str | None = None
    non_striker: str | None = None
    last_bowler: str | None = None
    last_over_bowlers: set = field(default_factory=set)    # bowled any part of the last completed over
    current_over_bowlers: set = field(default_factory=set)  # bowled part of the over in progress
    over_complete: bool = True               # True if the next ball starts a new over
    next_over: int = 0                       # 0-based index of the over the next ball belongs to
    free_hit: bool = False                   # the next delivery is a free hit
    bowler_overs: dict = field(default_factory=dict)
    bowler_balls: dict = field(default_factory=dict)
    bowler_runs: dict = field(default_factory=dict)
    bowler_wkts: dict = field(default_factory=dict)
    batter_runs: dict = field(default_factory=dict)
    batter_balls: dict = field(default_factory=dict)
    batted: list = field(default_factory=list)
    out: list = field(default_factory=list)        # dismissed (cannot bat again)
    retired: list = field(default_factory=list)    # retired hurt (may resume)
    this_over: list = field(default_factory=list)  # short labels of the deliveries in the current over
    partnership_runs: int = 0
    partnership_balls: int = 0
    extras: int = 0

    @property
    def max_balls(self) -> int:
        return 6 * self.total_overs

    @property
    def max_overs_per_bowler(self) -> int:
        return max_overs_per_bowler(self.total_overs)

    @property
    def last_over_bowler(self) -> str | None:
        return next(iter(self.last_over_bowlers), None) if len(self.last_over_bowlers) == 1 else \
            (self.last_bowler if self.last_over_bowlers else None)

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
    def phase(self) -> str:
        return phase_name(self.next_over, self.total_overs)

    @property
    def is_complete(self) -> bool:
        return (self.wkts >= 10 or self.legal_balls >= self.max_balls
                or (self.target is not None and self.runs >= self.target))


def ball_label(r: dict) -> str:
    et = _clean_et(r.get("extra_type"))
    if r.get("is_wicket") and r.get("kind") not in NOT_OUT_DISMISSALS:
        return "W"
    if et == "wides":
        return f"{r['extras_run']}wd" if r["extras_run"] > 1 else "wd"
    if et == "noballs":
        return f"nb+{r['batsman_run']}" if r["batsman_run"] else "nb"
    if et in ("byes", "legbyes"):
        return f"{r['extras_run']}{'b' if et == 'byes' else 'lb'}"
    return str(int(r["batsman_run"])) if r["batsman_run"] else "•"


def innings_state(deliveries: pd.DataFrame | list[dict], innings: int = 1, target: int | None = None,
                  total_overs: int = 20, caught_new_batter_on_strike: bool = True) -> InningsState:
    d = pd.DataFrame(deliveries) if not isinstance(deliveries, pd.DataFrame) else deliveries
    s = InningsState(innings=innings, target=target, total_overs=int(total_overs))
    legal_in_over = 0
    cur_over = None
    over_sets: dict[str, set] = {}
    for r in d.to_dict("records"):
        counted = bool(r.get("counted_ball", r["legal_ball"]))
        if cur_over is not None and r["over"] != cur_over:
            if not s.over_complete:
                # a new over started before 6 counted balls (umpire miscount): it still ended
                s.last_over_bowlers = set(s.current_over_bowlers)
            s.current_over_bowlers = set()
            s.this_over = []
            legal_in_over = 0
        cur_over = r["over"]
        b = r["bowler"]
        over_sets.setdefault(b, set()).add(r["over"])
        s.current_over_bowlers.add(b)
        for p in (r["batter"], r["non_striker"]):
            if p not in s.batted:
                s.batted.append(p)
            if p in s.retired:
                s.retired.remove(p)  # resumed
        s.runs += int(r["total_run"])
        s.extras += int(r["extras_run"])
        s.batter_runs[r["batter"]] = s.batter_runs.get(r["batter"], 0) + int(r["batsman_run"])
        if r["ball_faced"]:
            s.batter_balls[r["batter"]] = s.batter_balls.get(r["batter"], 0) + 1
        s.bowler_runs[b] = s.bowler_runs.get(b, 0) + int(r["bowler_runs"])
        if counted:
            s.legal_balls += 1
            legal_in_over += 1
            s.bowler_balls[b] = s.bowler_balls.get(b, 0) + 1
        if r["legal_ball"]:
            s.partnership_balls += 1
        s.partnership_runs += int(r["total_run"])
        s.last_bowler = b
        s.this_over.append(ball_label(r))
        # free hit: after a no-ball; carries over while the free-hit delivery is a wide / no-ball
        et = _clean_et(r.get("extra_type"))
        s.free_hit = et == "noballs" or (s.free_hit and et == "wides")
        # strike rotation
        striker, non = r["batter"], r["non_striker"]
        if runs_ran(r) % 2 == 1:
            striker, non = non, striker
        if r["is_wicket"]:
            po, kind = r["player_out"], r["kind"]
            if kind in NOT_OUT_DISMISSALS:
                s.retired.append(po)
            else:
                s.wkts += 1
                s.out.append(po)
            if r["bowler_wicket"]:
                s.bowler_wkts[b] = s.bowler_wkts.get(b, 0) + 1
            if kind in CAUGHT and caught_new_batter_on_strike:
                # 2022 Laws: incoming batter faces next; the not-out batter stays where they started
                striker, non = None, r["non_striker"]
            elif striker == po:
                striker = None
            elif non == po:
                non = None
            s.partnership_runs, s.partnership_balls = 0, 0
        # end of over: on the 6th counted ball (or on an umpire's extra 7th ball, which ended it)
        if (counted and legal_in_over == 6) or bool(r.get("excess_ball", False)):
            striker, non = non, striker
        s.striker, s.non_striker = striker, non
        s.over_complete = legal_in_over >= 6
        s.next_over = cur_over + 1 if s.over_complete else cur_over
        if s.over_complete:
            s.last_over_bowlers = set(s.current_over_bowlers)
    if s.over_complete:
        s.current_over_bowlers = set()
    s.bowler_overs = {k: len(v) for k, v in over_sets.items()}
    return s


def eligible_bowlers(state: InningsState, bowlers: list[str], for_next_new_over: bool = True) -> list[str]:
    """Bowlers who may bowl the next new over.

    Excludes anyone at their over limit and anyone who bowled any part of the previous over.
    If an over is in progress, "the previous over" is the one being bowled now, and that over
    already counts toward each of its bowlers' totals.
    """
    blocked = state.last_over_bowlers if state.over_complete else state.current_over_bowlers
    cap = state.max_overs_per_bowler
    return [b for b in bowlers if state.bowler_overs.get(b, 0) < cap and b not in blocked]


def available_batters(state: InningsState, xi: list[str]) -> list[str]:
    """Batters who can still come in: not dismissed and not currently at the crease
    (retired-hurt batters may resume)."""
    at_crease = {state.striker, state.non_striker}
    return [p for p in xi if p not in state.out and p not in at_crease and
            (p not in state.batted or p in state.retired)]

"""Next-over bowler suggestion.

Eligible: under the one-fifth over limit (4 of 20) and did not bowl any part of the previous over.
For each eligible bowler:
  prior     = bowler's economy / wicket rate in the upcoming phase, shrunk toward the league phase
              average (pseudo-count 60 balls; bowlers with < 60 career balls are part-timers: +30% runs prior,
              and only suggested when fewer than `top` regular bowlers are eligible)
  matchup   = bowler vs current striker / non-striker, shrunk toward that prior (pseudo-count 24 balls)
  expected  = 6 * (0.6 * striker + 0.4 * non-striker) runs and wickets for the over
  score     = -expected_runs + 10 * expected_wickets   (runs saved, a wicket worth 10 runs)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.engine.match_state import InningsState, death_start, eligible_bowlers, phase_name
from src.stats.impact import WICKET_RUNS

K_PHASE = 60.0
K_PAIR = 24.0
PART_TIMER_BALLS = 60
PART_TIMER_PENALTY = 1.3
STRIKER_WEIGHT = 0.6


def bowler_phase_table(hist_balls: pd.DataFrame, bowlers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    b = hist_balls[hist_balls.bowler.isin(bowlers)]
    per = b.groupby(["bowler", "phase"]).agg(balls=("counted_ball", "sum"), runs=("bowler_runs", "sum"),
                                            wkts=("bowler_wicket", "sum"))
    lg = hist_balls.groupby("phase").agg(balls=("counted_ball", "sum"), runs=("bowler_runs", "sum"),
                                         wkts=("bowler_wicket", "sum"))
    lg["rpb"] = lg.runs / lg.balls
    lg["wpb"] = lg.wkts / lg.balls
    return per, lg


def _pair(pairs: pd.DataFrame, batter: str | None, bowler: str) -> tuple[int, int, int]:
    if batter is None:
        return 0, 0, 0
    r = pairs[(pairs.batter == batter) & (pairs.bowler == bowler)]
    if r.empty:
        return 0, 0, 0
    r = r.iloc[0]
    return int(r.balls), int(r.runs), int(r.outs)


def suggest_bowlers(hist_balls: pd.DataFrame, pairs: pd.DataFrame, state: InningsState, bowlers: list[str],
                    next_over: int | None = None, top: int = 3) -> pd.DataFrame:
    over = state.next_over if next_over is None else next_over
    phase = phase_name(over, state.total_overs)
    cap = state.max_overs_per_bowler
    elig = eligible_bowlers(state, bowlers)
    if not elig:
        return pd.DataFrame(columns=["bowler", "score", "exp_runs", "exp_wkts", "reasons"])
    per, lg = bowler_phase_table(hist_balls, bowlers)
    totals = per.groupby(level=0).balls.sum() if len(per) else pd.Series(dtype=float)
    lg_rpb, lg_wpb = float(lg.loc[phase, "rpb"]), float(lg.loc[phase, "wpb"])
    death_econ = {}
    rows = []
    for b in elig:
        n_tot = int(totals.get(b, 0))
        pen = PART_TIMER_PENALTY if n_tot < PART_TIMER_BALLS else 1.0
        if (b, phase) in per.index:
            ph = per.loc[(b, phase)]
            n, r, w = float(ph.balls), float(ph.runs), float(ph.wkts)
        else:
            n = r = w = 0.0
        prior_rpb = (r + K_PHASE * lg_rpb * pen) / (n + K_PHASE)
        prior_wpb = (w + K_PHASE * lg_wpb / pen) / (n + K_PHASE)
        if (b, "Death") in per.index:
            d = per.loc[(b, "Death")]
            death_econ[b] = 6 * (d.runs + K_PHASE * lg.loc["Death", "rpb"]) / (d.balls + K_PHASE)
        exp_r, exp_w, notes = 0.0, 0.0, []
        for batter, wt in ((state.striker, STRIKER_WEIGHT), (state.non_striker, 1 - STRIKER_WEIGHT)):
            pb, pr, po = _pair(pairs, batter, b)
            rpb = (pr + K_PAIR * prior_rpb) / (pb + K_PAIR)
            wpb = (po + K_PAIR * prior_wpb) / (pb + K_PAIR)
            exp_r += 6 * wt * rpb
            exp_w += 6 * wt * wpb
            if batter and pb >= 6:
                sr = 100 * pr / pb
                notes.append(f"vs {batter}: {pr} off {pb}b, {po} out (SR {sr:.0f})")
        score = -exp_r + WICKET_RUNS * exp_w
        econ_txt = f"{phase} econ {6 * r / n:.1f} over {int(n)} balls" if n else f"no {phase.lower()} history"
        reasons = [econ_txt] + notes
        if pen > 1:
            reasons.append("part-timer (little bowling history)")
        rows.append({"bowler": b, "score": score, "exp_runs": exp_r, "exp_wkts": exp_w,
                     "overs_bowled": state.bowler_overs.get(b, 0), "phase_balls": int(n),
                     "career_balls": n_tot, "reasons": reasons})
    out = pd.DataFrame(rows)
    out["part_timer"] = out["career_balls"] < PART_TIMER_BALLS
    # Part-timers are only suggested when there are not enough regular bowlers available.
    regulars = out[~out.part_timer]
    if top and len(regulars) >= top:
        out = regulars
    out = out.sort_values(["part_timer", "score"], ascending=[True, False]).reset_index(drop=True)
    # Note when a top death bowler might be saved
    if over < death_start(state.total_overs) and death_econ:
        best_death = sorted(death_econ, key=death_econ.get)[:2]
        for i, r in out.iterrows():
            left = cap - r.overs_bowled
            if r.bowler in best_death and left <= 2:
                out.at[i, "reasons"] = r.reasons + [f"one of the best death options ({death_econ[r.bowler]:.1f} econ); "
                                                    f"only {left} over(s) left: consider saving"]
    out["overs_left"] = cap - out["overs_bowled"]
    out["rank"] = np.arange(1, len(out) + 1)
    out["reason_text"] = out["reasons"].map(lambda r: "; ".join(r))
    return out.head(top) if top else out

"""Batting order suggestion: who should come in next.

For each batter yet to bat:
  phase SR          strike rate in the current/next phase, shrunk to the league phase SR (60 balls)
  survival          balls per dismissal, shrunk to the league value (60 balls)
  matchup           value per ball vs the bowlers likely to bowl next (shrunk, 24 balls)
  position          usual batting position as a mild prior (specialists ahead of tail-enders)
The weight on scoring vs survival depends on resources: balls left per wicket in hand.
Few balls per wicket -> attack (SR matters most); many -> protect the wicket.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.mappings import NOT_OUT_DISMISSALS
from src.engine.match_state import phase_name
from src.stats.impact import WICKET_RUNS
from src.stats.matchups import batter_baselines

K_PHASE = 60.0
K_PAIR = 24.0
REPLACEMENT_SR = 0.8   # unknown batters are assumed to strike at 80% of league
REPLACEMENT_BPD = 0.5  # ...and last half as long


def aggression(balls_left: int, wickets_left: int) -> float:
    """0.3 (protect) .. 0.9 (attack) from balls left per wicket in hand."""
    r = balls_left / max(wickets_left, 1)
    return float(np.clip(0.9 - (r - 6) * (0.6 / 14), 0.3, 0.9))


def suggest_batters(hist_balls: pd.DataFrame, pairs: pd.DataFrame, remaining: list[str], next_over: int,
                    balls_left: int, wickets_left: int, upcoming_bowlers: list[str] | None = None,
                    total_overs: int = 20) -> pd.DataFrame:
    if not remaining:
        return pd.DataFrame(columns=["batter", "score", "reasons"])
    phase = phase_name(min(next_over, total_overs - 1), total_overs)
    b = hist_balls[hist_balls.batter.isin(remaining)]
    lg = hist_balls[hist_balls.phase == phase]
    lg_sr = 100 * lg.batsman_run.sum() / max(lg.ball_faced.sum(), 1)
    outs_all = hist_balls[hist_balls.is_wicket & ~hist_balls.kind.isin(NOT_OUT_DISMISSALS)]
    lg_bpd = hist_balls.ball_faced.sum() / max(len(outs_all), 1)
    a = aggression(balls_left, wickets_left)
    base = batter_baselines(pairs)
    rows = []
    lg_all_sr = 100 * hist_balls.batsman_run.sum() / max(hist_balls.ball_faced.sum(), 1)
    for p in remaining:
        mine = b[b.batter == p]
        ph = mine[mine.phase == phase]
        n, r = float(ph.ball_faced.sum()), float(ph.batsman_run.sum())
        tot_b, tot_r = float(mine.ball_faced.sum()), float(mine.batsman_run.sum())
        # hierarchical shrinkage: phase SR -> player's overall SR (phase-adjusted) -> replacement level
        overall_sr = (tot_r + K_PHASE * REPLACEMENT_SR * lg_all_sr / 100) / (tot_b + K_PHASE) * 100
        prior_phase_sr = overall_sr * lg_sr / lg_all_sr
        sr = (r + K_PHASE * prior_phase_sr / 100) / (n + K_PHASE) * 100
        outs = float(mine.batter_out.sum()) if "batter_out" in mine else float((mine.player_out == p).sum())
        bpd = (tot_b + K_PHASE) / (outs + K_PHASE / (REPLACEMENT_BPD * lg_bpd))
        mu, mu_notes = 0.0, []
        if upcoming_bowlers and p in base.index:
            vals = []
            for bw in upcoming_bowlers:
                pr = pairs[(pairs.batter == p) & (pairs.bowler == bw)]
                if pr.empty:
                    continue
                pr = pr.iloc[0]
                v = (pr.runs - pr.balls * base.loc[p, "rpb"]) - WICKET_RUNS * (pr.outs - pr.balls * base.loc[p, "opb"])
                vals.append(v / (pr.balls + K_PAIR))
                if pr.balls >= 6:
                    mu_notes.append(f"vs {bw}: {int(pr.runs)} off {int(pr.balls)}b, {int(pr.outs)} out")
            mu = float(np.mean(vals)) if vals else 0.0
        pos = float(mine.batter_position.median()) if len(mine) and mine.batter_position.notna().any() else 10.0
        pos_term = float(np.clip(-(pos - 6.5) * 0.12, -0.4, 0.4))  # usual position as a mild prior
        score = a * (sr - lg_sr) / 30 + (1 - a) * (bpd - lg_bpd) / 10 + 2 * mu + pos_term
        reasons = [f"{phase} SR {sr:.0f} (raw {100 * r / n:.0f} over {int(n)}b)" if n else f"no {phase.lower()} history",
                   f"balls per dismissal {bpd:.0f}", f"usual position {pos:.0f}" if pos < 10 else "rarely bats"] + mu_notes
        rows.append({"batter": p, "score": score, "usual_position": pos, "phase_sr": sr, "phase_balls": int(n), "balls_per_dismissal": bpd,
                     "matchup": mu, "reasons": reasons})
    out = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["aggression"] = a
    out["reason_text"] = out["reasons"].map(lambda r: "; ".join(r))
    return out

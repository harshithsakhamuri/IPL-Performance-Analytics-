"""Post-match decision review: toss, bowling changes, XI — each against what the engines
would have recommended using only data from before the match."""
from __future__ import annotations

import pandas as pd

from src.engine.bowler_suggest import suggest_bowlers
from src.engine.match_state import innings_state
from src.engine.xi_recommender import recommend_xi, team_season_squad
from src.models.match_wp import match_win_prob, over_swings
from src.models.win_prob import venue_avg_for
from src.stats.matchups import pair_stats
from src.stats.venue import toss_recommendation


def review_toss(matches: pd.DataFrame, match_id: int, recent_seasons: int = 3) -> dict:
    m = matches.set_index("match_id").loc[match_id]
    rec = toss_recommendation(matches, m.venue, before=m.date, recent_seasons=recent_seasons)
    winner_won = (m.winning_team_fid == m.toss_winner_fid) if m.has_result else None
    return {"toss_winner": m.toss_winner, "decision": m.toss_decision, "recommended": rec["recommendation"],
            "agreed": m.toss_decision == rec["recommendation"], "toss_winner_won": winner_won,
            "reason": rec["reason"], "p_chase_win": rec["p_chase_win"]}


def review_bowling(t: dict, match_id: int, top: int = 3) -> pd.DataFrame:
    """For every over: actual bowler vs the suggestion engine at the start of that over."""
    b = t["balls"]
    mb = b[b.match_id == match_id]
    m = t["matches"].set_index("match_id").loc[match_id]
    hist = b[b.date < m.date]
    pairs = pair_stats(hist)
    xi = {m.team1: list(m.team1_players), m.team2: list(m.team2_players)}
    rows = []
    for i in (1, 2):
        inn = mb[mb.innings == i]
        if inn.empty:
            continue
        target = int(mb[mb.innings == 1].total_run.sum()) + 1 if i == 2 else None
        bowlers = xi[inn.bowling_team.iloc[0]]
        for ov, od in inn.groupby("over", sort=True):
            before = inn[inn.ball_seq < od.ball_seq.min()]
            sched = m.scheduled_balls_1 if i == 1 else m.scheduled_balls_2
            overs = int(sched // 6) if pd.notna(sched) else 20
            s = innings_state(before, i, target, total_overs=overs)
            s.striker, s.non_striker = od.batter.iloc[0], od.non_striker.iloc[0]
            sug = suggest_bowlers(hist, pairs, s, bowlers, int(ov), top=0)
            actual = od.bowler.iloc[0]
            ranks = dict(zip(sug.bowler, sug["rank"]))
            best = sug.iloc[0] if len(sug) else None
            act = sug[sug.bowler == actual]
            rows.append({
                "innings": i, "over": int(ov) + 1, "bowling_team": inn.bowling_team.iloc[0], "actual": actual,
                "actual_rank": ranks.get(actual), "in_top3": ranks.get(actual, 99) <= top,
                "suggested": ", ".join(sug.bowler.head(top)),
                "exp_runs_actual": float(act.exp_runs.iloc[0]) if len(act) else None,
                "exp_runs_best": float(best.exp_runs) if best is not None else None,
                "runs_conceded": int(od.total_run.sum()), "wkts": int(od.team_wicket.sum()),
            })
    return pd.DataFrame(rows)


def review_xi(t: dict, match_id: int, fid: str) -> dict:
    m = t["matches"].set_index("match_id").loc[match_id]
    side = "team1" if m.team1_fid == fid else "team2"
    opp = m.team2_fid if side == "team1" else m.team1_fid
    actual = list(m[f"{side}_players"])
    squad = team_season_squad(t["match_players"], fid, int(m.season))
    res = recommend_xi(t, squad, opp, m.venue, as_of=m.date)
    rec = res.xi.player.tolist()
    return {"actual": actual, "recommended": rec, "overlap": len(set(actual) & set(rec)),
            "model_only": [p for p in rec if p not in actual], "actual_only": [p for p in actual if p not in rec],
            "result": res, "squad": squad}


def turning_points(t: dict, models: dict, match_id: int, top: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    b = t["balls"]
    mb = b[b.match_id == match_id]
    m = t["matches"].set_index("match_id").loc[match_id]
    va = venue_avg_for(t["innings"], m.venue, before=m.date)
    i1, i2 = mb[mb.innings == 1], mb[mb.innings == 2]
    b1 = int(m.scheduled_balls_1) if pd.notna(m.scheduled_balls_1) else 120
    b2 = int(m.scheduled_balls_2) if pd.notna(m.scheduled_balls_2) else b1
    wp = match_win_prob(models, i1, i2 if len(i2) else None, va, b1, b2)
    sw = over_swings(wp)
    desc = []
    for r in sw.itertuples():
        od = mb[(mb.innings == r.innings) & (mb.over == r.over)]
        outs = od[od.is_wicket].player_out.tolist()
        desc.append(f"{od.bowler.iloc[0]} to {', '.join(od.batter.unique())}: {int(od.total_run.sum())} runs"
                    + (f", wicket(s): {', '.join(outs)}" if outs else ""))
    sw["what_happened"] = desc
    sw["batting_team"] = sw.innings.map({1: i1.batting_team.iloc[0] if len(i1) else "",
                                         2: i2.batting_team.iloc[0] if len(i2) else ""})
    sw["over_no"] = sw.over + 1
    return wp, sw.sort_values("abs_swing", ascending=False).head(top).reset_index(drop=True)

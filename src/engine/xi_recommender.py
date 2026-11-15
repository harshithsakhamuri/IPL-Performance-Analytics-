"""Playing XI recommender.

Score per player (all in "runs above par per match"):
  form     recency-weighted value per match (batting runs above par + bowling runs saved,
           wicket = 10 runs), exponential decay with a half-life, shrunk toward 0 for few matches
  venue    how much better/worse the player does at this venue than their own average (shrunk)
  matchup  value vs the opposition's likely XI from batter-vs-bowler history (shrunk per pair)
  total = form + venue_weight * venue + matchup_weight * matchup

Constraints: exactly 11, >= 1 keeper, >= 5 bowling options, >= 2 openers, >= 3 top/middle-order
batters, >= 1 finisher, <= 4 tail-enders, and <= 4 overseas (only if player_info is available).
Selection: take the top 11 by score, then repair constraint violations with the
lowest-cost swaps. Every pick gets a plain-English reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.stats.impact import WICKET_RUNS, revalue
from src.stats.matchups import batter_baselines, pair_stats
from src.stats.players import _batting_role, infer_roles
from src.stats.team import likely_xi

MIN_REASON_BALLS = 6  # only cite matchups with at least this many balls


@dataclass
class XIConfig:
    size: int = 11
    min_keepers: int = 1
    min_bowling_options: int = 5
    min_openers: int = 2
    min_top_middle: int = 3
    min_finishers: int = 1
    max_tail: int = 4
    max_overseas: int = 4
    half_life_days: float = 365.0
    lookback_days: int = 3 * 365
    form_shrink_matches: float = 3.0
    venue_weight: float = 0.5
    matchup_weight: float = 0.5
    pair_shrink_balls: float = 30.0


@dataclass
class XIResult:
    xi: pd.DataFrame                  # selected players with scores, roles and reasons
    bench: pd.DataFrame               # the rest, with reasons
    constraints: pd.DataFrame         # constraint, required, achieved, ok
    warnings: list[str] = field(default_factory=list)
    opponent_xi: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Scoring components
# --------------------------------------------------------------------------
def player_match_values(balls: pd.DataFrame, mp: pd.DataFrame) -> pd.DataFrame:
    """Value per (match, player) for every XI appearance (0 if they neither batted nor bowled)."""
    bv = balls.groupby(["match_id", "batter"]).agg(bat_value=("bat_value", "sum"), faced=("ball_faced", "sum"))
    bv.index.names = ["match_id", "player"]
    wv = balls.groupby(["match_id", "bowler"]).agg(bowl_value=("bowl_value", "sum"), bowled=("counted_ball", "sum"))
    wv.index.names = ["match_id", "player"]
    a = mp[["match_id", "date", "venue", "player", "fid"]].set_index(["match_id", "player"])
    a = a.join(bv).join(wv).fillna({"bat_value": 0, "bowl_value": 0, "faced": 0, "bowled": 0})
    a["value"] = a["bat_value"] + a["bowl_value"]
    return a.reset_index()


def form_scores(values: pd.DataFrame, players: list[str], as_of: pd.Timestamp, cfg: XIConfig) -> pd.DataFrame:
    v = values[(values.player.isin(players)) & (values.date < as_of)
               & (values.date >= as_of - pd.Timedelta(days=cfg.lookback_days))].copy()
    days = (as_of - v.date).dt.days.astype(float)
    v["w"] = 0.5 ** (days / cfg.half_life_days)
    g = v.groupby("player")
    wsum = g["w"].sum()
    out = pd.DataFrame({
        "form": (g.apply(lambda d: (d.w * d.value).sum(), include_groups=False) / (wsum + cfg.form_shrink_matches)),
        "recent_matches": g.size(),
        "faced_pm": g.apply(lambda d: (d.w * d.faced).sum(), include_groups=False) / wsum,
        "bowled_pm": g.apply(lambda d: (d.w * d.bowled).sum(), include_groups=False) / wsum,
        "last_match": g["date"].max(),
    })
    return out.reindex(players)


def venue_scores(values: pd.DataFrame, players: list[str], venue: str | None, as_of, k: float = 5.0) -> pd.DataFrame:
    if not venue:
        return pd.DataFrame({"venue_score": 0.0, "venue_matches": 0}, index=players)
    v = values[values.player.isin(players) & (values.date < as_of)]
    overall = v.groupby("player").value.mean()
    at = v[v.venue == venue].groupby("player").value.agg(["mean", "size"])
    diff = (at["mean"] - overall.reindex(at.index)) * at["size"] / (at["size"] + k)
    return pd.DataFrame({"venue_score": diff.reindex(players).fillna(0.0),
                         "venue_matches": at["size"].reindex(players).fillna(0).astype(int)})


def matchup_scores(pairs: pd.DataFrame, players: list[str], opp_batters: list[str], opp_bowlers: list[str],
                   form: pd.DataFrame, cfg: XIConfig) -> pd.DataFrame:
    """Shrunk value per ball vs the opposition, scaled by expected balls per match."""
    base = batter_baselines(pairs)
    k = cfg.pair_shrink_balls
    rows = []
    for p in players:
        # As a batter vs their bowlers
        pb = pairs[(pairs.batter == p) & pairs.bowler.isin(opp_bowlers)]
        rpb = base["rpb"].get(p, np.nan)
        opb = base["opb"].get(p, np.nan)
        bat_v, bat_n, best_bat, worst_bat = 0.0, 0, None, None
        if len(pb) and not np.isnan(rpb):
            val = (pb.runs - pb.balls * rpb) - WICKET_RUNS * (pb.outs - pb.balls * opb)
            per_ball = val / (pb.balls + k)
            bat_v = float(per_ball.mean())
            bat_n = int(pb.balls.sum())
            shown = per_ball[pb.balls >= MIN_REASON_BALLS]
            if len(shown):
                i_best, i_worst = shown.idxmax(), shown.idxmin()
                best_bat = (pb.loc[i_best, "bowler"], int(pb.loc[i_best, "balls"]), float(pb.loc[i_best, "sr"]),
                            int(pb.loc[i_best, "outs"]))
                worst_bat = (pb.loc[i_worst, "bowler"], int(pb.loc[i_worst, "balls"]), float(pb.loc[i_worst, "sr"]),
                             int(pb.loc[i_worst, "outs"]))
        # As a bowler vs their batters (relative to each batter's own baseline)
        pw = pairs[(pairs.bowler == p) & pairs.batter.isin(opp_batters)]
        bowl_v, bowl_n, best_bowl = 0.0, 0, None
        if len(pw):
            brpb = pw.batter.map(base["rpb"])
            bopb = pw.batter.map(base["opb"])
            val = -(pw.runs - pw.balls * brpb) + WICKET_RUNS * (pw.outs - pw.balls * bopb)
            per_ball = val / (pw.balls + k)
            bowl_v = float(per_ball.mean())
            bowl_n = int(pw.balls.sum())
            shown = per_ball[pw.balls >= MIN_REASON_BALLS]
            if len(shown):
                i_best = shown.idxmax()
                best_bowl = (pw.loc[i_best, "batter"], int(pw.loc[i_best, "balls"]), float(pw.loc[i_best, "sr"]),
                             int(pw.loc[i_best, "outs"]))
        faced = form["faced_pm"].get(p, np.nan)
        bowled = form["bowled_pm"].get(p, np.nan)
        faced = 15.0 if np.isnan(faced) else faced
        bowled = 0.0 if np.isnan(bowled) else bowled
        rows.append({"player": p, "matchup_score": bat_v * faced + bowl_v * bowled,
                     "matchup_bat_balls": bat_n, "matchup_bowl_balls": bowl_n,
                     "best_bat_matchup": best_bat, "worst_bat_matchup": worst_bat, "best_bowl_matchup": best_bowl})
    return pd.DataFrame(rows).set_index("player")


# --------------------------------------------------------------------------
# Roles
# --------------------------------------------------------------------------
def history_roles(balls, mp, keepers, as_of) -> pd.DataFrame:
    """Roles inferred only from matches before as_of."""
    hist_mp = mp[mp.date < as_of]
    return infer_roles(balls[balls.date < as_of], hist_mp, keepers[keepers.match_id.isin(hist_mp.match_id)])


def squad_roles(roles: pd.DataFrame, players, overrides=None) -> pd.DataFrame:
    r = roles.set_index("player").reindex(players)
    r["known"] = r["role"].notna()
    r["is_keeper"] = r["is_keeper"].fillna(False).astype(bool)
    r["bowling_option"] = r["bowling_option"].fillna(False).astype(bool)
    r["batting_role"] = r["batting_role"].fillna("tail")
    for p, o in (overrides or {}).items():
        if p not in r.index:
            continue
        if "is_keeper" in o:
            r.loc[p, "is_keeper"] = bool(o["is_keeper"])
        if "bowling_option" in o:
            r.loc[p, "bowling_option"] = bool(o["bowling_option"])
        if "batting_role" in o and o["batting_role"]:
            r.loc[p, "batting_role"] = o["batting_role"]
        if "batting_position" in o and o["batting_position"]:
            r.loc[p, "batting_role"] = _batting_role(float(o["batting_position"]))
    return r


# --------------------------------------------------------------------------
# Constraints
# --------------------------------------------------------------------------
def _counts(sel: pd.DataFrame) -> dict:
    br = sel["batting_role"]
    return {
        "keepers": int(sel["is_keeper"].sum()),
        "bowling_options": int(sel["bowling_option"].sum()),
        "openers": int((br == "opener").sum()),
        "top_middle": int(br.isin(["top order", "middle order"]).sum()),
        "finishers": int((br == "finisher").sum()),
        "tail": int((br == "tail").sum()),
        "overseas": int(sel["is_overseas"].sum()) if "is_overseas" in sel else 0,
    }


def _requirements(cfg: XIConfig, has_info: bool):
    req = [("keepers", ">=", cfg.min_keepers), ("bowling_options", ">=", cfg.min_bowling_options),
           ("openers", ">=", cfg.min_openers), ("top_middle", ">=", cfg.min_top_middle),
           ("finishers", ">=", cfg.min_finishers), ("tail", "<=", cfg.max_tail)]
    if has_info:
        req.append(("overseas", "<=", cfg.max_overseas))
    return req


def _satisfies(row: pd.Series, name: str) -> bool:
    return {
        "keepers": bool(row.is_keeper), "bowling_options": bool(row.bowling_option),
        "openers": row.batting_role == "opener", "top_middle": row.batting_role in ("top order", "middle order"),
        "finishers": row.batting_role == "finisher", "tail": row.batting_role == "tail",
        "overseas": bool(row.get("is_overseas", False)),
    }[name]


def _violations(sel: pd.DataFrame, req) -> list[tuple[str, str, int, int]]:
    c = _counts(sel)
    return [(n, op, v, c[n]) for n, op, v in req if (c[n] < v if op == ">=" else c[n] > v)]


def select_xi(scored: pd.DataFrame, cfg: XIConfig, has_info: bool) -> tuple[list[str], dict[str, str], list[str]]:
    """Greedy top-N then repair. Returns (selected players, reason-overrides, warnings)."""
    req = _requirements(cfg, has_info)
    order = scored.sort_values("total", ascending=False)
    sel = list(order.index[:cfg.size])
    forced: dict[str, str] = {}
    warnings: list[str] = []
    for _ in range(60):
        viol = _violations(scored.loc[sel], req)
        if not viol:
            break
        name, op, need, have = viol[0]
        n_before = len(viol)
        done = False
        if op == ">=":
            cands = [p for p in order.index if p not in sel and _satisfies(scored.loc[p], name)]
            for c in cands:
                # remove the lowest-scoring player whose removal keeps things no worse
                for r in sorted(sel, key=lambda p: scored.loc[p, "total"]):
                    if forced.get(r) and _satisfies(scored.loc[r], name):
                        continue
                    trial = [p for p in sel if p != r] + [c]
                    if len(_violations(scored.loc[trial], req)) < n_before:
                        sel, done = trial, True
                        forced[c] = f"added to meet the {name.replace('_', ' ')} requirement (≥{need})"
                        break
                if done:
                    break
        else:  # too many of something: swap out the weakest offender
            offenders = sorted([p for p in sel if _satisfies(scored.loc[p], name)], key=lambda p: scored.loc[p, "total"])
            cands = [p for p in order.index if p not in sel and not _satisfies(scored.loc[p], name)]
            for r in offenders:
                for c in cands:
                    trial = [p for p in sel if p != r] + [c]
                    if len(_violations(scored.loc[trial], req)) < n_before:
                        sel, done = trial, True
                        forced[c] = f"brought in to keep {name.replace('_', ' ')} ≤ {need}"
                        break
                if done:
                    break
        if not done:
            warnings.append(f"Could not satisfy {name.replace('_', ' ')} {op} {need} (have {have}) with this squad.")
            req = [q for q in req if q[0] != name]
    return sel, forced, warnings


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def _fmt_m(m) -> str:
    if not m:
        return ""
    name, balls, sr, outs = m
    return f"{name}: {balls}b, SR {sr:.0f}, {outs} out"


def recommend_xi(t: dict, squad: list[str], opponent_fid: str | None = None, venue: str | None = None,
                 as_of=None, cfg: XIConfig | None = None, overrides: dict | None = None,
                 opponent_xi: list[str] | None = None) -> XIResult:
    cfg = cfg or XIConfig()
    squad = list(dict.fromkeys(p.strip() for p in squad if p and p.strip()))
    if not squad:
        empty = pd.DataFrame(columns=["player", "batting_role", "bowling_option", "is_keeper", "form", "venue_score",
                                      "matchup_score", "total", "rank", "recent_matches", "median_position", "reason"])
        return XIResult(xi=empty, bench=empty.copy(), constraints=pd.DataFrame(columns=["constraint", "rule", "achieved", "ok"]),
                        warnings=["The squad is empty: enter the players available for selection."])
    balls, mp = t["balls"], t["match_players"]
    as_of = pd.Timestamp(as_of) if as_of is not None else balls.date.max() + pd.Timedelta(days=1)
    hist_balls = balls[balls.date < as_of]
    if as_of <= balls.date.max():
        hist_balls = revalue(hist_balls)  # par from pre-match data only
    values = player_match_values(hist_balls, mp[mp.date < as_of])

    hroles = history_roles(balls, mp, t["keepers"], as_of)
    roles = squad_roles(hroles, squad, overrides)
    form = form_scores(values, squad, as_of, cfg)
    ven = venue_scores(values, squad, venue, as_of)

    opp_xi = opponent_xi or []
    if opponent_fid and not opp_xi:
        _, opp_xi = likely_xi(mp, opponent_fid, before=as_of, last_n=5)
    pairs = pair_stats(hist_balls) if as_of <= balls.date.max() else t["pairs"]
    opp_roles = hroles.set_index("player")
    opp_bowlers = [p for p in opp_xi if p in opp_roles.index and bool(opp_roles.loc[p, "bowling_option"])]
    mu = matchup_scores(pairs, squad, opp_xi, opp_bowlers, form, cfg)

    s = roles.join(form).join(ven).join(mu)
    s["form"] = s["form"].fillna(0.0)
    s["total"] = s["form"] + cfg.venue_weight * s["venue_score"] + cfg.matchup_weight * s["matchup_score"]
    info = t.get("player_info")
    has_info = info is not None
    if has_info:
        s = s.join(info.set_index("player")[["nationality", "is_overseas"]])
        s["is_overseas"] = s["is_overseas"].fillna(False).astype(bool)

    sel, forced, warns = select_xi(s, cfg, has_info)
    unknown = s.index[~s["known"]].tolist()
    if unknown:
        warns.append("No IPL history for: " + ", ".join(unknown) + " (scored 0; set roles manually).")

    s["rank"] = s["total"].rank(ascending=False, method="min").astype(int)

    def reason(p) -> str:
        r = s.loc[p]
        bits = []
        if p in forced:
            bits.append(forced[p].capitalize())
        bits.append(f"form {r.form:+.1f} runs/match (rank {r['rank']} of {len(s)}, {int(np.nan_to_num(r.recent_matches))} recent matches)")
        if r.venue_matches:
            bits.append(f"venue {r.venue_score:+.1f} over {int(r.venue_matches)} games here")
        if r.best_bat_matchup:
            bits.append(f"bats well vs {_fmt_m(r.best_bat_matchup)}")
        if r.best_bowl_matchup:
            bits.append(f"bowls well vs {_fmt_m(r.best_bowl_matchup)}")
        role = [r.batting_role] if r.batting_role != "tail" else []
        if r.bowling_option:
            role.append("bowling option")
        if r.is_keeper:
            role.append("keeper")
        bits.append("role: " + (", ".join(role) or "lower order"))
        return "; ".join(bits)

    def bench_reason(p) -> str:
        r = s.loc[p]
        if not r.known:
            return "no IPL history in the data"
        worst_in = min((s.loc[q, "total"] for q in sel), default=np.nan)
        if r.total > worst_in:
            return "left out for team balance (role constraints)"
        return f"lower score ({r.total:+.1f}) than the last pick ({worst_in:+.1f})"

    cols = ["batting_role", "bowling_option", "is_keeper", "form", "venue_score", "matchup_score", "total", "rank",
            "recent_matches", "median_position"] + (["nationality", "is_overseas"] if has_info else [])
    xi = s.loc[sel, cols].copy()
    xi["reason"] = [reason(p) for p in xi.index]
    xi = xi.assign(_pos=xi["median_position"].fillna(9.5)).sort_values("_pos").drop(columns="_pos")
    bench = s.drop(index=sel)[cols].copy()
    bench["reason"] = [bench_reason(p) for p in bench.index]
    bench = bench.sort_values("total", ascending=False)

    c = _counts(s.loc[sel])
    cons = pd.DataFrame([{"constraint": n.replace("_", " "), "rule": f"{op} {v}", "achieved": c[n],
                          "ok": (c[n] >= v if op == ">=" else c[n] <= v)} for n, op, v in _requirements(cfg, has_info)])
    cons.loc[len(cons)] = {"constraint": "players", "rule": f"= {cfg.size}", "achieved": len(sel),
                           "ok": len(sel) == cfg.size}
    if len(squad) < cfg.size:
        warns.append(f"Squad has only {len(squad)} players.")
    return XIResult(xi=xi.rename_axis("player").reset_index(), bench=bench.rename_axis("player").reset_index(),
                    constraints=cons, warnings=warns, opponent_xi=list(opp_xi))


def team_season_squad(match_players: pd.DataFrame, fid: str, season: int) -> list[str]:
    """Everyone who played for the franchise in a season (a proxy for the squad)."""
    mp = match_players[(match_players.fid == fid) & (match_players.season == season)]
    return mp.groupby("player").size().sort_values(ascending=False).index.tolist()

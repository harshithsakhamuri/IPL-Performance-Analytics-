"""In-match alerts from the deliveries of the current innings."""
from __future__ import annotations

import pandas as pd

from src.data.mappings import NOT_OUT_DISMISSALS


def _rrr_at(legal_cum, runs_cum, target, max_balls=120):
    left = max_balls - legal_cum
    need = target - runs_cum
    return 6 * need / left if left > 0 else float("inf")


def match_alerts(deliveries: pd.DataFrame | list[dict], target: int | None = None, dot_threshold: int = 6,
                 wicket_window_overs: int = 3, rrr_jump: float = 1.5,
                 partnership_marks=(50, 100, 150), batter_marks=(50, 100)) -> list[dict]:
    d = pd.DataFrame(deliveries) if not isinstance(deliveries, pd.DataFrame) else deliveries
    if d.empty:
        return []
    alerts: list[dict] = []
    # 1) consecutive dot balls (legal balls with no runs at all)
    streak = 0
    for r in d.iloc[::-1].itertuples():
        if r.legal_ball and r.total_run == 0:
            streak += 1
        elif r.legal_ball or r.total_run > 0:
            break
    if streak >= dot_threshold:
        alerts.append({"level": "warning", "type": "dots", "message": f"{streak} consecutive dot balls"})

    # 2) wickets in the last N overs (by legal balls)
    legal_cum = d.legal_ball.cumsum()
    window = d[legal_cum > legal_cum.iloc[-1] - 6 * wicket_window_overs]
    w = int((window.is_wicket & ~window.kind.isin(NOT_OUT_DISMISSALS)).sum())
    if w >= 2:
        alerts.append({"level": "error", "type": "collapse",
                       "message": f"{w} wickets in the last {wicket_window_overs} overs"})

    # 3) required rate rising fast (vs 2 overs ago)
    if target is not None:
        runs_cum = d.total_run.cumsum()
        now = _rrr_at(int(legal_cum.iloc[-1]), int(runs_cum.iloc[-1]), target)
        earlier = d[legal_cum <= legal_cum.iloc[-1] - 12]
        if len(earlier) and now != float("inf"):
            then = _rrr_at(int(legal_cum[earlier.index[-1]]), int(runs_cum[earlier.index[-1]]), target)
            if now - then >= rrr_jump:
                alerts.append({"level": "warning", "type": "rrr",
                               "message": f"Required rate up {now - then:.1f} in 2 overs (now {now:.1f})"})

    # 4) partnership milestones crossed on the last ball
    last_w = d.index[d.is_wicket].max() if d.is_wicket.any() else None
    part = d if last_w is None else d.loc[d.index > last_w]
    if len(part):
        pr = int(part.total_run.sum())
        prev = pr - int(part.total_run.iloc[-1])
        for mk in partnership_marks:
            if prev < mk <= pr:
                alerts.append({"level": "success", "type": "partnership",
                               "message": f"{mk}-run partnership ({pr} off {int(part.legal_ball.sum())} balls)"})
    # 5) batter milestones on the last ball
    last = d.iloc[-1]
    runs = int(d.loc[d.batter == last.batter, "batsman_run"].sum())
    prev = runs - int(last.batsman_run)
    for mk in batter_marks:
        if prev < mk <= runs:
            alerts.append({"level": "success", "type": "milestone", "message": f"{last.batter} reaches {mk}"})
    return alerts

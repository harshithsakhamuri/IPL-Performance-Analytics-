import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from src.engine.alerts import match_alerts
from src.engine.batting_order import suggest_batters
from src.engine.bowler_suggest import suggest_bowlers
from src.engine.match_state import (STRIKER_ONLY, available_batters, eligible_bowlers, innings_state,
                                    make_delivery, max_overs_per_bowler, valid_dismissals)
from src.models.match_wp import match_win_prob
from src.models.score_proj import last_n_legal_runs, project
from src.models.win_prob import chase_win_prob, venue_avg_for
from src.stats.matchups import pair_stats
from src.stats.team import likely_xi
from src.stats.venue import par_curve

ui.page_setup("In-match Assistant", "🎮", "Replay any match ball by ball, or score a live game — with win "
              "probability, projections and suggestions that follow the Laws.")
t = ui.tables()
mods = ui.models()
m = t["matches"]


@st.cache_resource(show_spinner="Preparing history…")
def history(date_str: str):
    b = ui.tables()["balls"]
    d = pd.Timestamp(date_str)
    hist = b[b.date < d]
    pairs = pair_stats(hist) if d <= b.date.max() else ui.tables()["pairs"]
    return hist, pairs


@st.cache_data(show_spinner=False)
def venue_avg(venue: str | None, date_str: str) -> float:
    return venue_avg_for(ui.tables()["innings"], venue, before=pd.Timestamp(date_str))


@st.cache_data(show_spinner=False)
def par(venue: str | None, date_str: str, innings: int) -> pd.DataFrame:
    return par_curve(ui.tables()["balls"], venue, innings=innings, successful=True, before=pd.Timestamp(date_str))


# ======================================================================
# Shared analysis panel
# ======================================================================
def scoreboard(s, bat_fid: str, bowl_fid: str, p_now: float, projected=None):
    c = ui.team_color(bat_fid)
    bat = " · ".join(f"{html.escape(p)}{'*' if p == s.striker else ''} {s.batter_runs.get(p, 0)} ({s.batter_balls.get(p, 0)})"
                     for p in (s.striker, s.non_striker) if p)
    bw = s.last_bowler
    bowl = (f"{html.escape(bw)} {s.bowler_balls.get(bw, 0) // 6}.{s.bowler_balls.get(bw, 0) % 6}-"
            f"{s.bowler_runs.get(bw, 0)}-{s.bowler_wkts.get(bw, 0)}") if bw else ""
    if s.target:
        need = (f"<div class='need'>Need <b>{s.runs_needed}</b> off <b>{s.balls_left}</b> · RRR "
                f"<b>{s.rrr:.2f}</b></div>" if not s.is_complete else "")
    else:
        need = (f"<div class='need'>Projected <b>{projected[0]:.0f}</b> ({projected[1]:.0f}–{projected[2]:.0f})</div>"
                if projected is not None else "")
    fh = "<span class='freehit'>FREE HIT</span>" if s.free_hit and not s.is_complete else ""
    overs_note = f" / {s.total_overs}" if s.total_overs != 20 else ""
    st.markdown(
        f"<div class='score' style='background:linear-gradient(115deg,#0f2a4a 0%,#16365e 55%,{c} 140%)'>"
        f"<div class='top'><div><span style='font-weight:700;opacity:.9'>{html.escape(ui.team_name(bat_fid))}</span><br>"
        f"<span class='big'>{s.runs}/{s.wkts}</span><span class='ov'>({s.overs_str}{overs_note} ov)</span>{fh}</div>{need}</div>"
        f"<div class='row'><span>🏏 {bat or '–'}</span><span>🎯 {bowl or '–'}</span><span>CRR {s.crr:.2f}</span>"
        f"<span>Partnership {s.partnership_runs} ({s.partnership_balls})</span><span>Extras {s.extras}</span>"
        + (f"<span>Target {s.target}</span>" if s.target else "") +
        f"</div>{ui.ball_chips(s.this_over) if s.this_over else ''}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='card' style='padding:10px 16px'><h4>Win probability</h4>"
                f"{ui.prob_bar(p_now, bat_fid, bowl_fid, ui.team_name(bat_fid), ui.team_name(bowl_fid))}</div>",
                unsafe_allow_html=True)


def analysis(inn1: pd.DataFrame, inn2: pd.DataFrame | None, innings: int, bat_fid: str, bowl_fid: str,
             bat_xi: list[str], bowl_xi: list[str], venue: str | None, date_str: str, target: int | None = None,
             overs1: int = 20, overs2: int | None = None, next_ball=None, have_inn1: bool = True):
    overs2 = overs2 or overs1
    cur = inn1 if innings == 1 else inn2
    if innings == 2 and target is None:
        target = int(inn1.total_run.sum()) + 1
    total_overs = overs1 if innings == 1 else overs2
    s = innings_state(cur, innings, target, total_overs=total_overs)
    if next_ball is not None:  # replay: the real batters at the crease for the next ball
        s.striker, s.non_striker = next_ball.batter, next_ball.non_striker
    va = venue_avg(venue, date_str)
    hist, pairs = history(date_str)

    proj = None
    if innings == 1:
        legal = cur.counted_ball.astype(int).cumsum() if len(cur) else pd.Series([0])
        d = cur.assign(cum_runs=cur.total_run.cumsum(), cum_legal=legal, match_id=0) if len(cur) else None
        l30 = float(last_n_legal_runs(d)[-1]) if d is not None else 0.0
        offset = 120 - 6 * overs1
        pr = project(mods["score_proj"], [s.runs], [min(s.wkts, 9)], [min(s.legal_balls + offset, 119)], [l30], [va]).iloc[0]
        proj = (pr.projected, pr.low, pr.high)
    wp = None
    if have_inn1:
        wp = match_win_prob(mods, inn1, inn2 if innings == 2 else None, va, 6 * overs1, 6 * overs2,
                            target if innings == 2 else None)
        p_bat_first = float(wp.p_bat_first.iloc[-1])
        p_now = p_bat_first if innings == 1 else 1 - p_bat_first
    else:
        p_now = float(chase_win_prob(mods["win_prob"], [s.runs_needed], [s.balls_left], [s.wickets_left],
                                     [target], [va])[0])
    scoreboard(s, bat_fid, bowl_fid, p_now, proj)

    for a in match_alerts(cur, target if innings == 2 else None):
        ui.alert_box(a["message"], a["level"])

    c1, c2 = st.columns([3, 2])
    with c1:
        if wp is not None:
            fig = go.Figure()
            fig.add_scatter(x=wp.step, y=100 * wp.p_bat_first, mode="lines", line=dict(width=3, color=ui.ACCENT),
                            fill="tozeroy", fillcolor="rgba(31,95,168,0.08)", hovertext=wp.label,
                            hovertemplate="%{hovertext}: %{y:.0f}%<extra></extra>")
            fig.add_hline(y=50, line_dash="dot", line_color="#9aa5b5")
            n1 = int((wp.innings == 1).sum())
            if innings == 2:
                fig.add_vline(x=n1 - 0.5, line_dash="dash", line_color="#9aa5b5")
            first_fid = bat_fid if innings == 1 else bowl_fid
            fig.update_layout(height=300, yaxis=dict(range=[0, 100], title="%"), xaxis_title="ball",
                              title=f"Win probability — {ui.team_name(first_fid)} (batting first)", showlegend=False)
            st.plotly_chart(fig, width="stretch")
    with c2:
        pc = par(venue, date_str, innings)
        ov = cur.groupby("over").total_run.sum().cumsum() if len(cur) else pd.Series(dtype=float)
        fig = go.Figure()
        if len(pc) and total_overs == 20:
            fig.add_scatter(x=pc["over"], y=pc["p75"], line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=pc["over"], y=pc["p25"], fill="tonexty", line=dict(width=0),
                            name="IQR", fillcolor="rgba(43,147,72,0.18)")
            fig.add_scatter(x=pc["over"], y=pc["median"], name="median", line=dict(dash="dash", color="#2b9348"))
        if innings == 2:
            fig.add_scatter(x=[0, total_overs], y=[0, target], name="even pace to target", line=dict(color="#9aa5b5", dash="dot"))
        if len(ov):
            fig.add_scatter(x=ov.index + 1, y=ov.values, name="this innings", mode="lines+markers",
                            line=dict(color=ui.team_color(bat_fid) if ui.team_color(bat_fid) != "#F9CD05" else "#e8590c", width=3))
        what = "successful chases" if innings == 2 else "winning first innings"
        fig.update_layout(height=300, legend=dict(orientation="h", y=-0.2),
                          title=f"vs {what} {'here' if venue else 'everywhere'} (n={int(pc.n.max()) if len(pc) else 0})")
        st.plotly_chart(fig, width="stretch")

    if s.is_complete:
        st.success("Innings complete.")
        return s
    c1, c2 = st.columns(2)
    with c1:
        new_over = s.over_complete
        title = (f"Next over ({s.next_over + 1})" if new_over else
                 f"Over {s.next_over + 1} in progress — options for over {s.next_over + 2}")
        sug = suggest_bowlers(hist, pairs, s, bowl_xi, s.next_over + (0 if new_over else 1), top=3)
        lines = "".join(
            f"<div style='padding:7px 0;border-bottom:1px solid #eef1f6'><b>{r.rank}. {html.escape(r.bowler)}</b>"
            f"<span class='pill' style='margin-left:8px'>{r.exp_runs:.1f} runs · {r.exp_wkts:.2f} wkts</span>"
            f"<span class='pill'>{r.overs_left} over(s) left</span><div class='small-note'>{html.escape(r.reason_text)}</div></div>"
            for r in sug.itertuples())
        blocked = s.last_over_bowlers if new_over else s.current_over_bowlers
        st.markdown(f"<div class='card'><h4>🎯 Bowler · {html.escape(title)}</h4>{lines or 'No eligible bowler'}"
                    f"<div class='small-note' style='margin-top:6px'>Not eligible: "
                    f"{html.escape(', '.join(sorted(blocked)) or '–')} (bowled the previous over); "
                    f"limit {s.max_overs_per_bowler} overs each.</div></div>", unsafe_allow_html=True)
    with c2:
        remaining = available_batters(s, bat_xi)
        if remaining:
            nxt = suggest_batters(hist, pairs, remaining, s.next_over, s.balls_left, s.wickets_left,
                                  list(sug.bowler) if len(sug) else None, total_overs=total_overs)
            lines = "".join(
                f"<div style='padding:7px 0;border-bottom:1px solid #eef1f6'><b>{r.rank}. {html.escape(r.batter)}</b>"
                f"<div class='small-note'>{html.escape(r.reason_text)}</div></div>" for r in nxt.head(4).itertuples())
            st.markdown(f"<div class='card'><h4>🏏 Next batter · {len(remaining)} to come, {s.wickets_left} wkts in hand</h4>"
                        f"{lines}<div class='small-note' style='margin-top:6px'>Aggression weight "
                        f"{nxt.aggression.iloc[0]:.2f} (balls left per wicket in hand)</div></div>", unsafe_allow_html=True)
    return s


# ======================================================================
mode = st.segmented_control("Mode", ["Replay a historical match", "Live scoring"], default="Replay a historical match",
                            key="im_mode") or "Replay a historical match"

if mode.startswith("Replay"):
    c1, c2 = st.columns([1, 3])
    season = c1.selectbox("Season", sorted(m.season.unique(), reverse=True), key="im_season")
    ms = m[(m.season == season)].sort_values("date", ascending=False)
    labels = {r.match_id: f"{r.date.date()} · {r.team1_fid} vs {r.team2_fid} · {r.match_number} · {r.venue}"
              for r in ms.itertuples()}
    mid = c2.selectbox("Match", list(labels), format_func=labels.get, key="im_match")
    row = m.set_index("match_id").loc[mid]
    b = t["balls"][t["balls"].match_id == mid]
    inn1, inn2 = b[b.innings == 1], b[b.innings == 2]
    n1, n2 = len(inn1), len(inn2)
    if n1 == 0:
        st.warning("No ball-by-ball data for this match.")
        st.stop()
    if row.is_dl:
        st.warning("D/L match: the revised target and overs are not in the data, so the chase view is approximate.")
    elif row.is_reduced:
        st.info(f"Rain-reduced match: {int(row.scheduled_balls_1 // 6)} overs a side.")
    o1 = int(row.scheduled_balls_1 // 6) if pd.notna(row.scheduled_balls_1) else 20
    o2 = int(row.scheduled_balls_2 // 6) if pd.notna(row.scheduled_balls_2) else o1
    leg1 = inn1.counted_ball.astype(int).cumsum().to_numpy()
    leg2 = inn2.counted_ball.astype(int).cumsum().to_numpy()
    pos_labels = ["Start"] + [f"Inns 1 · {l // 6}.{l % 6}" + ("" if lb else " (extra)") for l, lb in zip(leg1, inn1.legal_ball)] + \
                 [f"Inns 2 · {l // 6}.{l % 6}" + ("" if lb else " (extra)") for l, lb in zip(leg2, inn2.legal_ball)]
    k = st.select_slider("Replay position — state after this ball (drag, or use ← → keys)",
                         options=list(range(len(pos_labels))), value=min(n1 + n2, n1 + 60),
                         format_func=lambda i: pos_labels[i], key=f"im_pos_{mid}")
    date_str = str(row.date.date())
    xi_of = {row.team1_fid: list(row.team1_players), row.team2_fid: list(row.team2_players)}
    f1 = inn1.batting_fid.iloc[0]
    f2 = row.team2_fid if f1 == row.team1_fid else row.team1_fid
    if k <= n1:
        nxt = inn1.iloc[k:]
        s = analysis(inn1.iloc[:k], None, 1, f1, f2, xi_of[f1], xi_of[f2], row.venue, date_str, overs1=o1, overs2=o2,
                     next_ball=nxt.iloc[0] if len(nxt) else None)
    else:
        nxt = inn2.iloc[k - n1:]
        s = analysis(inn1, inn2.iloc[:k - n1], 2, f2, f1, xi_of[f2], xi_of[f1], row.venue, date_str, overs1=o1,
                     overs2=o2, next_ball=nxt.iloc[0] if len(nxt) else None)
    if len(nxt) and s is not None and not s.is_complete:
        nb = nxt.iloc[0]
        st.caption(f"What actually happened next: over {nb.over + 1} bowled by **{nb.bowler}** to **{nb.batter}**.")
    res = (f"{row.winning_team} won by {row.margin:.0f} {str(row.won_by).lower()}" if pd.notna(row.margin)
           else f"{row.winning_team or 'No result'} ({row.won_by})")
    st.caption(f"Result: {res}")

else:
    # ------------------------------------------------------------------ Live
    ss = st.session_state
    ss.setdefault("live", {1: [], 2: []})
    ss.setdefault("live_inn", 1)
    with st.expander("⚙️ Match setup", expanded=not (ss["live"][1] or ss["live"][2])):
        c = st.columns(4)
        first_fid = c[0].selectbox("Batting first", ui.franchise_options(True), format_func=ui.team_name, key="lv_bat")
        second_fid = c[1].selectbox("Bowling first", [f for f in ui.franchise_options(True) if f != first_fid],
                                    format_func=ui.team_name, key="lv_bowl")
        venue = ui.venue_select("Venue", m.venue.unique(), "lv_venue", container=c[2])
        overs = c[3].number_input("Overs per side", 5, 20, 20, key="lv_overs",
                                  help=f"Reduced matches: each bowler may bowl one-fifth (rounded up), "
                                       f"e.g. {max_overs_per_bowler(12)} overs in a 12-over game.")
        start2 = st.toggle("Start directly with the chase (enter a target)", key="lv_start2")
        target_manual = st.number_input("Target", 1, 400, 170, key="lv_target") if start2 else None
        date_str = str((m.date.max() + pd.Timedelta(days=1)).date())
        _, xi1 = likely_xi(t["match_players"], first_fid, last_n=5)
        _, xi2 = likely_xi(t["match_players"], second_fid, last_n=5)
        players = sorted(t["match_players"].player.unique())
        c1, c2 = st.columns(2)
        xi_first = c1.multiselect(f"{first_fid} XI (batting order)", players, default=xi1, key=f"lv_xi1_{first_fid}")
        xi_second = c2.multiselect(f"{second_fid} XI (batting order)", players, default=xi2, key=f"lv_xi2_{second_fid}")
        if st.button("Reset match", key="lv_reset"):
            ss["live"] = {1: [], 2: []}
            ss["live_inn"] = 1
            ss.pop("lv_ends", None)
            st.rerun()
    if start2 and not ss["live"][1]:
        ss["live_inn"] = 2
    inn_no = ss["live_inn"]
    bat_fid, bowl_fid = (first_fid, second_fid) if inn_no == 1 else (second_fid, first_fid)
    bat_xi, bowl_xi = (xi_first, xi_second) if inn_no == 1 else (xi_second, xi_first)
    if len(bat_xi) < 2 or not bowl_xi:
        st.info("Pick at least two batters and one bowler in the setup.")
        st.stop()
    inn1_df = pd.DataFrame(ss["live"][1])
    cur_df = pd.DataFrame(ss["live"][inn_no])
    target = (int(inn1_df.total_run.sum()) + 1 if len(inn1_df) else target_manual) if inn_no == 2 else None
    s = innings_state(cur_df, inn_no, target, total_overs=int(overs))

    # default batters for the next ball: last entry's ends (with the chosen new batter), else the state
    if ss.get("lv_ends"):
        striker_d, non_d = ss["lv_ends"]
    elif not len(cur_df):
        striker_d, non_d = bat_xi[0], bat_xi[1]
    else:
        pool = available_batters(s, bat_xi)
        striker_d, non_d = s.striker, s.non_striker
        if striker_d is None and pool:
            striker_d = pool.pop(0)
        if non_d is None and pool:
            non_d = pool.pop(0)

    st.markdown(f"#### {'1st' if inn_no == 1 else '2nd'} innings · {ui.team_name(bat_fid)} batting")
    if s.is_complete:
        if inn_no == 1:
            st.success(f"Innings complete: {s.runs}/{s.wkts}. Target {s.runs + 1}.")
            if st.button("▶ Start 2nd innings", type="primary", key="lv_next"):
                ss["live_inn"] = 2
                ss.pop("lv_ends", None)
                st.rerun()
        else:
            won = s.runs >= s.target
            st.success(f"{ui.team_name(bat_fid)} won by {10 - s.wkts} wickets" if won else
                       (f"{ui.team_name(bowl_fid)} won by {s.target - 1 - s.runs} runs" if s.runs < s.target - 1
                        else "Match tied — super over!"))
    else:
        with st.form("ball", clear_on_submit=False, border=True):
            c = st.columns([2, 2, 2])
            at_crease_opts = [p for p in bat_xi if p not in s.out]
            striker = c[0].selectbox("Striker", at_crease_opts,
                                     index=at_crease_opts.index(striker_d) if striker_d in at_crease_opts else 0)
            non_opts = [p for p in at_crease_opts if p != striker]
            non = c[1].selectbox("Non-striker", non_opts, index=non_opts.index(non_d) if non_d in non_opts else 0)
            if s.over_complete:
                elig = eligible_bowlers(s, bowl_xi) or bowl_xi
                hist, pairs = history(date_str)
                top = suggest_bowlers(hist, pairs, s, bowl_xi, s.next_over, top=1)
                dflt = top.bowler.iloc[0] if len(top) else elig[0]
                bowler = c[2].selectbox(f"Bowler (over {s.next_over + 1})", elig,
                                        index=elig.index(dflt) if dflt in elig else 0,
                                        help="Only bowlers who did not bowl the previous over and are under the limit.")
            else:
                cur_b = s.last_bowler
                change_ok = [b for b in bowl_xi if b not in s.last_over_bowlers and
                             s.bowler_overs.get(b, 0) < s.max_overs_per_bowler] or bowl_xi
                opts_b = [cur_b] + [b for b in change_ok if b != cur_b]
                bowler = c[2].selectbox(f"Bowler (over {s.next_over + 1} continues)", opts_b, index=0,
                                        help="Change only if the bowler is injured or suspended mid-over; the replacement "
                                             "cannot have bowled the previous over.")
            c = st.columns([3, 2, 1])
            runs = c[0].segmented_control("Runs off the bat", [0, 1, 2, 3, 4, 5, 6], default=0) or 0
            extra = c[1].segmented_control("Extra", ["—", "wide", "no-ball", "bye", "leg-bye"], default="—") or "—"
            extra_runs = c[2].number_input("Extra runs", 0, 7, 0, help="Wide / no-ball: the 1-run penalty is added "
                                                                     "automatically; enter byes run on top of it.")
            et = {"—": None, "wide": "wides", "no-ball": "noballs", "bye": "byes", "leg-bye": "legbyes"}[extra]
            c = st.columns([1, 2, 2, 2])
            wicket = c[0].toggle("Wicket")
            kinds = valid_dismissals(et, s.free_hit)
            kind = c[1].selectbox("How out", kinds, help="Only dismissals allowed on this delivery are listed "
                                                         "(free hit / no-ball: run out; wide: + stumped, hit wicket).")
            who = c[2].selectbox("Who is out", ["striker", "non-striker"])
            incoming = [p for p in available_batters(s, bat_xi) if p not in (striker, non)]
            new_bat = c[3].selectbox("New batter", incoming or ["–"])
            if s.free_hit:
                st.markdown("<span class='freehit'>FREE HIT — only run out / obstructing possible</span>", unsafe_allow_html=True)
            if st.form_submit_button("➕ Add ball", type="primary"):
                errors = []
                if wicket and kind in STRIKER_ONLY and who == "non-striker":
                    errors.append(f"A non-striker cannot be out '{kind}'.")
                if wicket and kind not in valid_dismissals(et, s.free_hit):
                    errors.append(f"'{kind}' is not possible on this delivery.")
                if et == "wides" and runs:
                    errors.append("Runs off the bat cannot be scored from a wide — record them as wide runs.")
                if et in ("byes", "legbyes") and runs:
                    errors.append("Byes / leg-byes and runs off the bat cannot both be scored on one delivery.")
                if et in ("byes", "legbyes") and extra_runs == 0:
                    errors.append("Enter the number of byes / leg-byes.")
                if errors:
                    for e in errors:
                        st.error(e)
                else:
                    po = (striker if who == "striker" else non) if wicket else None
                    dlv = make_delivery(s.next_over, striker, non, bowler, int(runs), et, int(extra_runs), wicket, po,
                                        kind if wicket else None, total_overs=int(overs))
                    ss["live"][inn_no].append(dlv)
                    s2 = innings_state(pd.DataFrame(ss["live"][inn_no]), inn_no, target, total_overs=int(overs))
                    a_, b_ = s2.striker, s2.non_striker
                    if wicket and new_bat != "–":  # incoming batter takes the vacated end
                        if a_ is None:
                            a_ = new_bat
                        elif b_ is None:
                            b_ = new_bat
                    ss["lv_ends"] = (a_, b_) if a_ and b_ else None
                    st.rerun()
    c1, c2 = st.columns([1, 6])
    if c1.button("↩ Undo", disabled=not ss["live"][inn_no], key="lv_undo"):
        ss["live"][inn_no].pop()
        ss.pop("lv_ends", None)
        st.rerun()
    c2.caption(f"{len(ss['live'][inn_no])} deliveries this innings")
    if len(cur_df):
        if inn_no == 1:
            analysis(cur_df, None, 1, bat_fid, bowl_fid, bat_xi, bowl_xi, venue, date_str, overs1=int(overs))
        else:
            analysis(inn1_df if len(inn1_df) else pd.DataFrame(columns=cur_df.columns), cur_df, 2, bat_fid, bowl_fid,
                     bat_xi, bowl_xi, venue, date_str, target=target, overs1=int(overs), have_inn1=bool(len(inn1_df)))
        with st.expander("Ball log"):
            st.dataframe(cur_df[["over", "batter", "non_striker", "bowler", "batsman_run", "extra_type", "extras_run",
                                 "is_wicket", "player_out", "kind"]], hide_index=True, width="stretch")
            ui.download(cur_df, f"live_innings_{inn_no}.csv", "dl_live")
    else:
        hist, pairs = history(date_str)
        sug = suggest_bowlers(hist, pairs, s, bowl_xi, 0, top=3)
        st.info("Enter the first ball to start. Suggested opening bowlers: " + ", ".join(sug.bowler))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from src.engine.alerts import match_alerts
from src.engine.batting_order import suggest_batters
from src.engine.bowler_suggest import suggest_bowlers
from src.engine.match_state import DISMISSAL_KINDS, innings_state, make_delivery
from src.models.match_wp import match_win_prob
from src.models.score_proj import last_n_legal_runs, project
from src.models.win_prob import chase_win_prob, venue_avg_for
from src.stats.matchups import pair_stats
from src.stats.team import likely_xi
from src.stats.venue import par_curve

ui.page_setup("In-match Assistant", "🎮")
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
def venue_avg(venue: str, date_str: str) -> float:
    return venue_avg_for(ui.tables()["innings"], venue, before=pd.Timestamp(date_str))


@st.cache_data(show_spinner=False)
def chase_par(venue: str, date_str: str) -> pd.DataFrame:
    return par_curve(ui.tables()["balls"], venue, innings=2, successful=True, before=pd.Timestamp(date_str))


# ======================================================================
# Shared analysis panel
# ======================================================================
def scoreboard(s, bat_name: str, innings: int):
    head = f"### {bat_name} {s.runs}/{s.wkts} ({s.overs_str} ov)"
    if innings == 2 and s.target:
        need = s.runs_needed
        head += f" · target {s.target} · need **{need}** off **{s.balls_left}**"
    st.markdown(head)
    c = st.columns(5)
    c[0].metric("CRR", f"{s.crr:.2f}")
    if innings == 2 and s.target:
        c[1].metric("RRR", f"{s.rrr:.2f}" if np.isfinite(s.rrr) else "–")
    c[2].metric("Partnership", f"{s.partnership_runs} ({s.partnership_balls}b)")
    c[3].metric("Extras", s.extras)
    c[4].metric("Wickets in hand", s.wickets_left)
    bat_rows = [{"batter": p + (" *" if p == s.striker else ""), "runs": s.batter_runs.get(p, 0),
                 "balls": s.batter_balls.get(p, 0)} for p in (s.striker, s.non_striker) if p]
    bowl_rows = [{"bowler": b, "overs": f"{s.bowler_balls.get(b, 0) // 6}.{s.bowler_balls.get(b, 0) % 6}",
                  "runs": s.bowler_runs.get(b, 0), "wkts": s.bowler_wkts.get(b, 0)} for b in s.bowler_overs]
    c1, c2 = st.columns(2)
    c1.dataframe(pd.DataFrame(bat_rows), hide_index=True, width="stretch")
    c2.dataframe(pd.DataFrame(bowl_rows), hide_index=True, width="stretch")


def analysis(inn1: pd.DataFrame, inn2: pd.DataFrame | None, innings: int, bat_name: str, bowl_name: str,
             bat_xi: list[str], bowl_xi: list[str], venue: str, date_str: str, target: int | None = None,
             full_inn1: bool = True):
    cur = inn1 if innings == 1 else inn2
    if innings == 2 and target is None:
        target = int(inn1.total_run.sum()) + 1
    s = innings_state(cur, innings, target)
    scoreboard(s, bat_name, innings)
    va = venue_avg(venue, date_str)
    hist, pairs = history(date_str)

    for a in match_alerts(cur, target if innings == 2 else None):
        st.markdown(f"<div class='alert'>⚠️ {a['message']}</div>", unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2])
    # ---- win probability curve
    with c1:
        if full_inn1 or innings == 1:
            wp = match_win_prob(mods, inn1, inn2 if innings == 2 else None, va)
            p_bat_first = wp.p_bat_first.iloc[-1]
            p_now = p_bat_first if innings == 1 else 1 - p_bat_first
            fig = go.Figure()
            fig.add_scatter(x=wp.step, y=100 * wp.p_bat_first, mode="lines", line=dict(width=2.5),
                            hovertext=wp.label, name="P(bat-first side wins)")
            fig.add_hline(y=50, line_dash="dot", line_color="grey")
            if innings == 2:
                fig.add_vline(x=len(inn1) + 0.5, line_dash="dash", line_color="#999")
            fig.update_layout(height=300, template="plotly_white", yaxis=dict(range=[0, 100], title="%"),
                              xaxis_title="ball", title="Win probability (team batting first)", showlegend=False)
            st.plotly_chart(fig, width="stretch")
        else:
            rn = s.runs_needed
            p_now = float(chase_win_prob(mods["win_prob"], [rn], [s.balls_left], [s.wickets_left], [target], [va])[0])
        st.metric(f"{bat_name} win probability", f"{100 * p_now:.0f}%")

    # ---- projection / chase tracker
    with c2:
        if innings == 1:
            legal = cur.legal_ball.astype(int).cumsum() if len(cur) else pd.Series([0])
            d = cur.assign(cum_runs=cur.total_run.cumsum(), cum_legal=legal, match_id=0) if len(cur) else None
            l30 = float(last_n_legal_runs(d)[-1]) if d is not None else 0.0
            pr = project(mods["score_proj"], [s.runs], [min(s.wkts, 9)], [min(s.legal_balls, 119)], [l30], [va]).iloc[0]
            st.metric("Projected total", f"{pr.projected:.0f}", help="10th–90th percentile range below")
            st.markdown(f"Range **{pr.low:.0f} – {pr.high:.0f}** · venue avg first innings **{va:.0f}**")
            par = par_curve(hist, venue, innings=1, successful=True)
            if len(cur) and len(par):
                ov = cur.groupby("over").total_run.sum().cumsum()
                fig = go.Figure()
                fig.add_scatter(x=par["over"], y=par["median"], name="winning 1st inns (median)", line=dict(dash="dash"))
                fig.add_scatter(x=ov.index + 1, y=ov.values, name="this innings", mode="lines+markers")
                fig.update_layout(height=260, template="plotly_white", title=f"vs winning first innings here (n={int(par.n.max())})",
                                  legend=dict(orientation="h"), margin=dict(t=40))
                st.plotly_chart(fig, width="stretch")
        else:
            par = chase_par(venue, date_str)
            ov = cur.groupby("over").total_run.sum().cumsum() if len(cur) else pd.Series(dtype=float)
            fig = go.Figure()
            if len(par):
                fig.add_scatter(x=par["over"], y=par["p75"], line=dict(width=0), showlegend=False, hoverinfo="skip")
                fig.add_scatter(x=par["over"], y=par["p25"], fill="tonexty", line=dict(width=0), name="IQR successful chases",
                                fillcolor="rgba(84,162,75,0.2)")
                fig.add_scatter(x=par["over"], y=par["median"], name="median successful chase", line=dict(dash="dash"))
            fig.add_scatter(x=[0, 20], y=[0, target], name="required (even pace)", line=dict(color="grey", dash="dot"))
            if len(ov):
                fig.add_scatter(x=ov.index + 1, y=ov.values, name="this chase", mode="lines+markers")
            fig.update_layout(height=320, template="plotly_white", legend=dict(orientation="h"),
                              title=f"Chase tracker vs successful chases here (n={int(par.n.max()) if len(par) else 0})")
            st.plotly_chart(fig, width="stretch")

    if s.is_complete:
        st.success("Innings complete.")
        return s
    # ---- suggestions
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Next-over bowler** (over {s.next_over + 1}, {bowl_name})" if s.over_complete
                    else f"**Bowler options for over {s.next_over + 1}** (over in progress, {s.last_bowler} bowling)")
        sug = suggest_bowlers(hist, pairs, s, bowl_xi, s.next_over + (0 if s.over_complete else 1), top=3)
        for r in sug.itertuples():
            st.markdown(f"**{r.rank}. {r.bowler}** · exp {r.exp_runs:.1f} runs, {r.exp_wkts:.2f} wkts · "
                        f"{r.overs_left} over(s) left  \n<span class='small-note'>{r.reason_text}</span>",
                        unsafe_allow_html=True)
    with c2:
        remaining = [p for p in bat_xi if p not in s.batted]
        st.markdown(f"**Batting order** ({len(remaining)} yet to bat, {s.wickets_left} wickets in hand)")
        if remaining:
            nxt = suggest_batters(hist, pairs, remaining, s.next_over, s.balls_left, s.wickets_left,
                                  list(sug.bowler) if len(sug) else None)
            st.caption(f"Aggression weight {nxt.aggression.iloc[0]:.2f} (balls left per wicket in hand)")
            for r in nxt.head(4).itertuples():
                st.markdown(f"**{r.rank}. {r.batter}**  \n<span class='small-note'>{r.reason_text}</span>",
                            unsafe_allow_html=True)
    return s


# ======================================================================
mode = st.radio("Mode", ["Replay a historical match", "Live input"], horizontal=True, key="im_mode")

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
    leg1 = inn1.legal_ball.astype(int).cumsum().to_numpy()
    leg2 = inn2.legal_ball.astype(int).cumsum().to_numpy()
    pos_labels = ["Start"] + [f"Inns 1 · {l // 6}.{l % 6}" + (" (wd/nb)" if not lb else "")
                              for l, lb in zip(leg1, inn1.legal_ball)] + \
                 [f"Inns 2 · {l // 6}.{l % 6}" + (" (wd/nb)" if not lb else "") for l, lb in zip(leg2, inn2.legal_ball)]
    k = st.select_slider("Replay position (state after this ball)", options=list(range(len(pos_labels))),
                         value=min(n1 + n2, n1 + 60), format_func=lambda i: pos_labels[i], key=f"im_pos_{mid}")
    date_str = str(row.date.date())
    team_of = {row.team1: row.team1_players, row.team2: row.team2_players}
    bat1 = inn1.batting_team.iloc[0]
    bowl1 = row.team2 if bat1 == row.team1 else row.team1
    if k <= n1:
        cur1 = inn1.iloc[:k]
        s = analysis(cur1, None, 1, bat1, bowl1, list(team_of[bat1]), list(team_of[bowl1]), row.venue, date_str)
        nxt = inn1.iloc[k:]
    else:
        cur2 = inn2.iloc[:k - n1]
        s = analysis(inn1, cur2, 2, bowl1, bat1, list(team_of[bowl1]), list(team_of[bat1]), row.venue, date_str)
        nxt = inn2.iloc[k - n1:]
    if len(nxt) and s is not None and not s.is_complete:
        nb = nxt.iloc[0]
        st.caption(f"What actually happened next: over {nb.over + 1} bowled by **{nb.bowler}** to **{nb.batter}**.")
    st.caption(f"Result: {row.winning_team or 'No result'} won by {row.margin:.0f} {str(row.won_by).lower()}"
               if pd.notna(row.margin) else f"Result: {row.winning_team or 'No result'} ({row.won_by})")

else:
    # ------------------------------------------------------------------ Live
    ss = st.session_state
    ss.setdefault("live", [])
    with st.expander("Match setup", expanded=not ss["live"]):
        c = st.columns(4)
        bat_fid = c[0].selectbox("Batting team", ui.franchise_options(True), format_func=ui.team_name, key="lv_bat")
        bowl_fid = c[1].selectbox("Bowling team", ui.franchise_options(True), index=1, format_func=ui.team_name,
                                  key="lv_bowl")
        venue = c[2].selectbox("Venue", sorted(m.venue.unique()), key="lv_venue")
        innings = c[3].radio("Innings", [1, 2], horizontal=True, key="lv_inn")
        target = st.number_input("Target (2nd innings)", 1, 400, 170, key="lv_target") if innings == 2 else None
        date_str = str((m.date.max() + pd.Timedelta(days=1)).date())
        _, xi_bat = likely_xi(t["match_players"], bat_fid, last_n=5)
        _, xi_bowl = likely_xi(t["match_players"], bowl_fid, last_n=5)
        players = sorted(t["match_players"].player.unique())
        c1, c2 = st.columns(2)
        bat_xi = c1.multiselect("Batting XI (in batting order)", players, default=xi_bat, key=f"lv_batxi_{bat_fid}")
        bowl_xi = c2.multiselect("Bowling XI", players, default=xi_bowl, key=f"lv_bowlxi_{bowl_fid}")
        if st.button("Reset innings", key="lv_reset"):
            ss["live"] = []
            ss.pop("lv_ends", None)
            st.rerun()
    if len(bat_xi) < 2 or not bowl_xi:
        st.info("Pick at least two batters and one bowler.")
        st.stop()
    deliveries = pd.DataFrame(ss["live"])
    s = innings_state(deliveries, innings, target) if len(deliveries) else innings_state(pd.DataFrame(), innings, target)
    striker_d, non_d = ss.get("lv_ends", (bat_xi[0], bat_xi[1]))

    st.subheader("Enter the next ball")
    with st.form("ball", clear_on_submit=False):
        c = st.columns(4)
        alive = [p for p in bat_xi if p not in s.out]
        striker = c[0].selectbox("Striker", alive, index=alive.index(striker_d) if striker_d in alive else 0)
        non_opts = [p for p in alive if p != striker]
        non = c[1].selectbox("Non-striker", non_opts, index=non_opts.index(non_d) if non_d in non_opts else 0)
        default_bowler = s.last_bowler if (s.last_bowler and not s.over_complete) else None
        bowler = c[2].selectbox("Bowler", bowl_xi, index=bowl_xi.index(default_bowler) if default_bowler in bowl_xi else 0)
        runs = c[3].radio("Runs off bat", [0, 1, 2, 3, 4, 6], horizontal=True)
        c = st.columns(5)
        extra = c[0].selectbox("Extra", ["none", "wides", "noballs", "byes", "legbyes"])
        extra_runs = c[1].number_input("Extra runs", 0, 7, 0, help="Wides/no-balls: at least 1")
        wicket = c[2].checkbox("Wicket")
        kind = c[3].selectbox("How out", DISMISSAL_KINDS)
        who = c[4].selectbox("Who is out", ["striker", "non-striker"])
        incoming = [p for p in bat_xi if p not in s.batted and p not in (striker, non)]
        new_bat = st.selectbox("New batter (if wicket)", incoming or ["–"])
        if st.form_submit_button("Add ball", type="primary"):
            et = None if extra == "none" else extra
            po = (striker if who == "striker" else non) if wicket else None
            dlv = make_delivery(s.next_over, striker, non, bowler, runs, et, extra_runs, wicket, po, kind if wicket else None)
            ss["live"].append(dlv)
            s2 = innings_state(pd.DataFrame(ss["live"]), innings, target)
            a, b_ = s2.striker, s2.non_striker
            if wicket and new_bat != "–":
                a, b_ = (new_bat, b_) if a is None else (a, new_bat)
            ss["lv_ends"] = (a or striker, b_ or non)
            st.rerun()
    c1, c2 = st.columns([1, 5])
    if c1.button("Undo last ball", disabled=not ss["live"]):
        ss["live"].pop()
        ss.pop("lv_ends", None)
        st.rerun()
    c2.caption(f"{len(ss['live'])} deliveries entered")
    if len(deliveries):
        if innings == 1:
            analysis(deliveries, None, 1, ui.team_name(bat_fid), ui.team_name(bowl_fid), bat_xi, bowl_xi, venue, date_str)
        else:
            analysis(pd.DataFrame(columns=deliveries.columns), deliveries, 2, ui.team_name(bat_fid), ui.team_name(bowl_fid),
                     bat_xi, bowl_xi, venue, date_str, target=target, full_inn1=False)
        with st.expander("Ball log"):
            st.dataframe(deliveries[["over", "batter", "non_striker", "bowler", "batsman_run", "extra_type", "extras_run",
                                     "is_wicket", "player_out", "kind"]], hide_index=True, width="stretch")
            ui.download(deliveries, "live_innings.csv", "dl_live")
    else:
        st.info("Add the first ball to start the analysis. Suggested opening bowlers:")
        hist, pairs = history(date_str)
        sug = suggest_bowlers(hist, pairs, s, bowl_xi, 0, top=3)
        st.dataframe(sug[["bowler", "exp_runs", "exp_wkts", "reason_text"]].round(2), hide_index=True, width="stretch")

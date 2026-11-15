import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from src.stats.explorer import (BAT_RADAR, BOWL_RADAR, LEADERBOARDS, leaderboard, player_profile,
                                radar_percentiles, scouting_table, view_columns)
from src.stats.filters import Filters
from src.stats.matchups import lookup
from src.stats.players import ROLES

ui.page_setup("Player Scouting", "🔎")
t = ui.tables()
f = ui.filters_sidebar(t, "sc")
sb = st.sidebar
roles = sb.multiselect("Inferred role", ROLES, key="sc_roles")
min_bf = sb.number_input("Min balls faced", 0, 5000, 0, step=30, key="sc_mbf")
min_bb = sb.number_input("Min balls bowled", 0, 5000, 0, step=30, key="sc_mbb")
active = sb.checkbox(f"Active only (played in {int(t['matches'].season.max())})", key="sc_active")
styles = None
if t.get("player_info") is not None:
    styles = sb.multiselect("Bowling style", ["pace", "spin"], key="sc_styles") or None
else:
    sb.caption("Add data/raw/player_info.csv to enable pace/spin filters and overseas checks.")


@st.cache_data(show_spinner="Computing stats…")
def table(f: Filters, roles: tuple, mbf: int, mbb: int, active: bool, styles: tuple | None):
    return scouting_table(ui.tables(), f, list(roles), mbf, mbb, active, list(styles) if styles else None)


df = table(f, tuple(roles), int(min_bf), int(min_bb), active, tuple(styles) if styles else None)

tabs = st.tabs(["📋 Explorer", "👤 Player profile", "⚖️ Compare", "🎯 Batter vs bowler", "🏆 Leaderboards"])

# ----------------------------------------------------------------- Explorer
with tabs[0]:
    c1, c2 = st.columns([3, 1])
    view = c1.radio("View", ["Overview", "Batting", "Bowling", "Fielding"], horizontal=True, key="sc_view")
    search = c2.text_input("Search player", key="sc_search")
    v = view_columns(df, view)
    if search:
        v = v[v.player.str.contains(search, case=False, na=False)]
    sort_col = {"Overview": "impact_score", "Batting": "bat_runs", "Bowling": "bowl_wkts", "Fielding": "dismissals"}[view]
    v = v.sort_values(sort_col, ascending=False)
    sample = {"Batting": "bat_balls", "Bowling": "bowl_balls"}.get(view)
    if view == "Overview":
        v = v.assign(_balls=v.bat_balls + v.bowl_balls)
        sample = "_balls"
    st.caption(f"{len(v)} players · click a column header to sort")
    ui.show_table(v.drop(columns=[c for c in ["_balls"] if c in v and view != "Overview"]),
                  sample_col=sample, height=560)
    ui.download(v, f"scouting_{view.lower()}.csv", "dl_explorer")
    with st.expander("How are roles and impact computed?"):
        st.markdown(
            "- **Roles** use each player's last 3 seasons: median batting position (≤2 opener, ≤3.5 top order, "
            "≤5.5 middle order, ≤7.5 finisher), ≥12 balls bowled per match = bowler (all-rounder if they also bat "
            "in the top 7 and face ≥8 balls/match), keeper = a stumping in that window or ≥3 career stumpings.\n"
            "- **Impact** = runs above the season-and-phase par per 100 balls involved (batting runs above par "
            "+ bowling runs saved; a wicket is worth 10 runs).")

# ----------------------------------------------------------------- Profile
with tabs[1]:
    players = df.player.tolist() or t["match_players"].player.unique().tolist()
    default = "V Kohli" if "V Kohli" in players else None
    p = ui.player_select("Player", players, "sc_prof_player", default)
    prof = player_profile(t, p, f)
    row = df[df.player == p]
    r = row.iloc[0] if len(row) else None
    st.markdown(" ".join(f"<span class='pill'>{x}</span>" for x in
                         [f"Role: {r.roles if r is not None else '–'}",
                          "Teams: " + " → ".join(prof.teams)]), unsafe_allow_html=True)
    if r is not None:
        m = st.columns(8)
        m[0].metric("Matches", int(r.matches))
        m[1].metric("Runs", int(r.bat_runs), help=f"{int(r.bat_balls)} balls")
        m[2].metric("Bat avg", f"{r.bat_avg:.1f}" if pd.notna(r.bat_avg) else "–")
        m[3].metric("Bat SR", f"{r.bat_sr:.1f}" if pd.notna(r.bat_sr) else "–")
        m[4].metric("Wickets", int(r.bowl_wkts), help=f"{int(r.bowl_balls)} balls")
        m[5].metric("Economy", f"{r.bowl_econ:.2f}" if pd.notna(r.bowl_econ) else "–")
        m[6].metric("PoM", int(r.pom))
        m[7].metric("Win % in XI", f"{r.win_pct:.0f}%" if pd.notna(r.win_pct) else "–", help=f"n={int(r.matches)}")

    has_bat = not prof.bat_by_season.empty and prof.bat_by_season.balls.sum() > 0
    has_bowl = not prof.bowl_by_season.empty and prof.bowl_by_season.balls.sum() > 0
    c1, c2 = st.columns(2)
    if has_bat:
        s = prof.bat_by_season
        fig = go.Figure()
        fig.add_bar(x=s.season, y=s.runs, name="Runs", marker_color="#4C78A8")
        fig.add_scatter(x=s.season, y=s.sr, name="SR", yaxis="y2", mode="lines+markers", line_color="#F58518")
        fig.update_layout(title="Batting by season", yaxis_title="Runs",
                          yaxis2=dict(title="SR", overlaying="y", side="right"), template="plotly_white",
                          height=340, legend=dict(orientation="h"))
        c1.plotly_chart(fig, width="stretch")
    if has_bowl:
        s = prof.bowl_by_season
        fig = go.Figure()
        fig.add_bar(x=s.season, y=s.wkts, name="Wickets", marker_color="#54A24B")
        fig.add_scatter(x=s.season, y=s.econ, name="Econ", yaxis="y2", mode="lines+markers", line_color="#E45756")
        fig.update_layout(title="Bowling by season", yaxis_title="Wickets",
                          yaxis2=dict(title="Economy", overlaying="y", side="right"), template="plotly_white",
                          height=340, legend=dict(orientation="h"))
        c2.plotly_chart(fig, width="stretch")

    st.subheader("By phase")
    c1, c2 = st.columns(2)
    if has_bat:
        c1.markdown("**Batting**")
        with c1:
            ui.show_table(prof.bat_by_phase[["phase", "inns", "runs", "balls", "outs", "avg", "sr", "dot_pct",
                                             "boundary_pct"]], "balls", 30)
    if has_bowl:
        c2.markdown("**Bowling**")
        with c2:
            ui.show_table(prof.bowl_by_phase[["phase", "inns", "balls", "runs", "wkts", "econ", "sr", "dot_pct"]],
                          "balls", 30)

    st.subheader("Venues and opponents")
    c1, c2 = st.columns(2)
    with c1:
        if has_bat:
            st.markdown("**Batting by venue**")
            ui.show_table(prof.bat_by_venue[["venue", "inns", "runs", "balls", "avg", "sr"]], "balls", 30, height=250)
            st.markdown("**Batting by opponent**")
            o = prof.bat_by_opponent.rename(columns={"bowling_fid": "opponent"})
            ui.show_table(o[["opponent", "inns", "runs", "balls", "avg", "sr"]], "balls", 30, height=250)
    with c2:
        if has_bowl:
            st.markdown("**Bowling by venue**")
            ui.show_table(prof.bowl_by_venue[["venue", "inns", "balls", "wkts", "econ", "sr"]], "balls", 30, height=250)
            st.markdown("**Bowling by opponent**")
            o = prof.bowl_by_opponent.rename(columns={"batting_fid": "opponent"})
            ui.show_table(o[["opponent", "inns", "balls", "wkts", "econ", "sr"]], "balls", 30, height=250)

    if not prof.dismissal_kinds.empty:
        st.subheader("Dismissals")
        c1, c2 = st.columns(2)
        fig = px.pie(prof.dismissal_kinds, names="kind", values="count", hole=0.45, title="How they get out")
        fig.update_layout(height=320, template="plotly_white")
        c1.plotly_chart(fig, width="stretch")
        c2.markdown("**Bowlers who dismiss them most**")
        with c2:
            ui.show_table(prof.dismissed_by, pretty_names=False)

# ----------------------------------------------------------------- Compare
with tabs[2]:
    opts = df.sort_values("impact_score", ascending=False).player.tolist()
    defaults = [p for p in ["V Kohli", "RG Sharma", "KL Rahul"] if p in opts]
    sel = st.multiselect("Players (2–4)", opts, default=defaults, max_selections=4, key="sc_cmp")
    kind = st.radio("Radar", ["Batting", "Bowling"], horizontal=True, key="sc_cmp_kind")
    if len(sel) >= 2:
        cols = (["player", "role", "matches", "bat_inns", "bat_runs", "bat_balls", "bat_avg", "bat_sr",
                 "bat_boundary_pct", "bat_dot_pct", "bat_sr_powerplay", "bat_sr_death", "bat_s50"]
                if kind == "Batting" else
                ["player", "role", "matches", "bowl_balls", "bowl_wkts", "bowl_econ", "bowl_avg", "bowl_sr",
                 "bowl_dot_pct", "bowl_econ_powerplay", "bowl_econ_death", "bowl_hauls_4w"])
        sample = "bat_balls" if kind == "Batting" else "bowl_balls"
        ui.show_table(df[df.player.isin(sel)][cols], sample)
        metrics, min_col, min_v = (BAT_RADAR, "bat_balls", 300) if kind == "Batting" else (BOWL_RADAR, "bowl_balls", 300)
        rp = radar_percentiles(df, sel, metrics, min_col, min_v)
        fig = go.Figure()
        for p_ in sel:
            d = rp[rp.player == p_]
            labels = [ui.PRETTY.get(m_, m_) for m_ in d.metric]
            fig.add_trace(go.Scatterpolar(r=list(d.percentile) + [d.percentile.iloc[0]],
                                          theta=labels + [labels[0]], name=p_, fill="toself", opacity=0.55))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), height=480, template="plotly_white",
                          title=f"Percentile vs players with ≥{min_v} {min_col.replace('_', ' ')} (current filters)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Percentiles: higher is always better (economy and dot % conceded are inverted).")
    else:
        st.info("Pick at least two players.")

# ----------------------------------------------------------------- Batter vs bowler
with tabs[3]:
    pairs = t["pairs"]
    c1, c2 = st.columns(2)
    batters = pairs.groupby("batter").balls.sum().sort_values(ascending=False).index.tolist()
    bat = c1.selectbox("Batter", batters, index=batters.index("V Kohli") if "V Kohli" in batters else 0, key="bvb_bat")
    bowlers = pairs[pairs.batter == bat].sort_values("balls", ascending=False).bowler.tolist()
    if bowlers:
        bowl = c2.selectbox("Bowler (faced, most balls first)", bowlers, key="bvb_bowl")
        r = lookup(pairs, bat, bowl)
        m = st.columns(7)
        m[0].metric("Balls", r["balls"])
        m[1].metric("Runs", r["runs"])
        m[2].metric("Outs", r["outs"])
        m[3].metric("SR", f"{r['sr']:.1f}" if pd.notna(r["sr"]) else "–")
        m[4].metric("Dot %", f"{r['dot_pct']:.0f}%" if pd.notna(r["dot_pct"]) else "–")
        m[5].metric("4s / 6s", f"{r['fours']} / {r['sixes']}")
        m[6].metric("Matches", r["matches"])
        if r["balls"] < 12:
            st.warning(f"Small sample: only {r['balls']} balls.")
        b = t["balls"]
        log = b[(b.batter == bat) & (b.bowler == bowl)]
        per = log.groupby(["season"]).agg(balls=("ball_faced", "sum"), runs=("batsman_run", "sum"),
                                         outs=("bowler_wicket", "sum")).reset_index()
        st.markdown("**By season**")
        ui.show_table(per, "balls", 12, pretty_names=False)
        st.markdown(f"**All bowlers {bat} has faced**")
        ui.show_table(pairs[pairs.batter == bat].sort_values("balls", ascending=False)
                      [["bowler", "balls", "runs", "outs", "sr", "dot_pct", "fours", "sixes"]], "balls", 12,
                      height=300, pretty_names=False)

# ----------------------------------------------------------------- Leaderboards
with tabs[4]:
    name = st.selectbox("Leaderboard", list(LEADERBOARDS), key="sc_lb")
    lb = leaderboard(t, name, f)
    spec = LEADERBOARDS[name]
    st.caption(f"Minimum {spec['min_val']} {spec['min_col'].replace('_', ' ')} · uses the sidebar filters "
               "(the leaderboard sets its own phase / batting order).")
    ui.show_table(lb)
    ui.download(lb, "leaderboard.csv", "dl_lb")

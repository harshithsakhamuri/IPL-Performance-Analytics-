import html

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from src.engine.season import (league_fixtures, player_form, player_season_summary, points_progression,
                               simulate_playoffs)
from src.stats.team import points_table

ui.page_setup("Season Tracker", "🏆", "The table, the form guide and the playoff race — at any point in a season.")
t = ui.tables()
mods = ui.models()
m = t["matches"]

season = st.sidebar.selectbox("Season", sorted(m.season.unique(), reverse=True), key="se_season")
fx = league_fixtures(m, season)
dates = sorted(fx.date.dt.date.unique())
cut = st.sidebar.select_slider("As of (after matches on)", options=dates, value=dates[-1], key=f"se_cut_{season}")
cut = pd.Timestamp(cut)
played = fx[fx.date <= cut]
st.progress(len(played) / max(len(fx), 1), text=f"League stage: {len(played)} of {len(fx)} matches played as of {cut.date()}")


@st.cache_data(show_spinner="Simulating the rest of the season…")
def _sim(season, cut, n):
    sim = simulate_playoffs(ui.models()["prematch"], ui.tables()["matches"], ui.tables()["innings"], season, cut, n_sims=n)
    return sim, sim.attrs["remaining"]


tabs = st.tabs(["📋 Points table", "📈 Race", "🧑‍🤝‍🧑 Player form", "🎲 Playoff odds"])

with tabs[0]:
    pt = points_table(m, t["innings"], season, upto=cut)
    pt.insert(0, "pos", range(1, len(pt) + 1))
    pt.insert(1, "team", pt.fid.map(ui.team_name))
    pp_all = points_progression(m, season)
    pp_all = pp_all[pp_all.date <= cut]
    last5 = pp_all.sort_values("date").groupby("fid").tail(5).groupby("fid").won.apply(
        lambda s: "".join("✅" if w == 1 else ("❌" if w == 0 else "⚪") for w in s))
    pt["last 5"] = pt.fid.map(last5).fillna("")
    st.dataframe(pt[["pos", "team", "P", "W", "L", "NR", "Pts", "NRR", "last 5", "runs_for", "overs_for", "runs_against",
                     "overs_against"]].round(3), hide_index=True, width="stretch",
                 column_config={"Pts": st.column_config.ProgressColumn("Pts", min_value=0, max_value=int(max(pt.Pts.max(), 2)), format="%d"),
                                "NRR": st.column_config.NumberColumn("NRR", format="%+.3f")})
    st.caption("2 points per win (super-over wins included), 1 per no result; ranked by points, then NRR. NRR charges a "
               "side bowled out with its full allocation of overs. Top 4 qualify for the playoffs.")

with tabs[1]:
    pp = points_progression(m, season)
    pp = pp[pp.date <= cut]
    fig = go.Figure()
    for fid, d in pp.groupby("fid"):
        fig.add_scatter(x=d.game, y=d.cum_pts, mode="lines+markers", name=fid,
                        line=dict(color=ui.team_color(fid), width=3), marker=dict(size=6),
                        hovertemplate=f"{fid}: game %{{x}}, %{{y}} pts<extra></extra>")
    fig.update_layout(height=470, title="Points race", xaxis_title="league game", yaxis_title="points")
    st.plotly_chart(fig, width="stretch")

with tabs[2]:
    teams = sorted(set(fx.team1_fid) | set(fx.team2_fid))
    choice = st.segmented_control("Team", ["All teams"] + teams, default="All teams", key="se_team") or "All teams"
    sel = teams if choice == "All teams" else [choice]
    form = pd.concat([player_form(t["balls"], t["match_players"], season, f).assign(team=f) for f in sel],
                     ignore_index=True)
    form = form[form.date <= cut]
    if len(form):
        summ = player_season_summary(form)
        summ.insert(1, "team", summ.player.map(form.groupby("player").team.last()))
        ui.show_table(summ[["player", "team", "matches", "runs", "balls", "sr", "wkts", "bowled", "econ", "value",
                            "last3_value", "trend"]], "balls", 30, pretty_names=False, height=380)
        st.caption("value = runs above par (batting + bowling, wicket = 10 runs). Trend compares the last 3 games "
                   "with the season average.")
        pick = st.multiselect("Players to chart", summ.player.tolist(), default=summ.player.head(5).tolist(),
                              key=f"se_pick_{choice}_{season}")
        metric = st.segmented_control("Chart", ["cum_value", "cum_runs", "cum_wkts", "rolling_value_3"],
                                      default="cum_value", key="se_metric") or "cum_value"
        fig = px.line(form[form.player.isin(pick)], x="date", y=metric, color="player", markers=True,
                      color_discrete_sequence=ui.PALETTE)
        fig.update_layout(height=420, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("No matches yet.")

with tabs[3]:
    n = st.select_slider("Simulations", [1000, 2000, 5000, 10000, 20000], value=5000, key="se_nsims")
    sim, rem = _sim(season, cut, n)
    if rem.empty:
        st.info("League stage complete: the table is final.")
    sim.insert(1, "team", sim.fid.map(ui.team_name))
    fig = go.Figure(go.Bar(x=100 * sim.p_top4, y=sim.fid, orientation="h", marker_color=[ui.team_color(f) for f in sim.fid],
                           text=[f"{100 * p:.0f}%" for p in sim.p_top4], textposition="outside"))
    fig.update_layout(height=60 + 34 * len(sim), title="Chance of reaching the playoffs (top 4)",
                      xaxis=dict(range=[0, 110], title="%"), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")
    view = sim.assign(**{c: (100 * sim[c]).round(1) for c in ("p_top4", "p_top2", "p_first")})
    st.dataframe(view[["team", "played", "points_now", "nrr_now", "expected_points", "p_top4", "p_top2", "p_first"]],
                 hide_index=True, width="stretch",
                 column_config={"p_top4": st.column_config.ProgressColumn("playoffs %", min_value=0, max_value=100, format="%.1f"),
                                "p_top2": st.column_config.NumberColumn("top-2 %", format="%.1f"),
                                "p_first": st.column_config.NumberColumn("1st %", format="%.1f")})
    st.caption(f"Monte Carlo over {len(rem)} remaining league fixtures with the pre-match model (form frozen at the "
               "cutoff); ties on points broken by current NRR plus noise. The pre-match model is weak (≈ coin flip "
               "on 2020–22), so these odds mostly reflect the points gap and fixtures left.")
    if len(rem):
        with st.expander("Remaining fixtures and model probabilities"):
            st.dataframe(rem.assign(p_team1=(100 * rem.p_team1).round(0)), hide_index=True, width="stretch")
    actual = m[(m.season == season) & (m.match_stage == "Playoff")]
    if len(actual) and cut < fx.date.max():
        qual = sorted(set(actual.team1_fid) | set(actual.team2_fid))
        st.markdown("**What actually happened:** " + " ".join(ui.team_chip(q, ui.team_name(q)) for q in qual),
                    unsafe_allow_html=True)

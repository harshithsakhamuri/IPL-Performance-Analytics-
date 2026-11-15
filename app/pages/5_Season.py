import pandas as pd
import plotly.express as px
import streamlit as st

import ui
from src.engine.season import (league_fixtures, player_form, player_season_summary, points_progression,
                               simulate_playoffs)
from src.stats.team import points_table

ui.page_setup("Season Tracker", "🏆")
t = ui.tables()
mods = ui.models()
m = t["matches"]

season = st.sidebar.selectbox("Season", sorted(m.season.unique(), reverse=True), key="se_season")
fx = league_fixtures(m, season)
dates = sorted(fx.date.dt.date.unique())
cut = st.sidebar.select_slider("As of (after matches on)", options=dates, value=dates[-1], key=f"se_cut_{season}")
cut = pd.Timestamp(cut)
played = fx[fx.date <= cut]
st.caption(f"{len(played)} of {len(fx)} league matches played as of {cut.date()}")

tabs = st.tabs(["📋 Points table", "📈 Progression", "🧑‍🤝‍🧑 Player form", "🎲 Playoff odds"])

with tabs[0]:
    pt = points_table(m, t["innings"], season, upto=cut)
    pt.insert(1, "team", pt.fid.map(ui.team_name))
    pt.insert(0, "pos", range(1, len(pt) + 1))
    st.dataframe(pt[["pos", "team", "P", "W", "L", "NR", "Pts", "NRR", "runs_for", "overs_for", "runs_against",
                     "overs_against"]].round(3), hide_index=True, width="stretch")
    st.caption("NRR: runs per over scored minus conceded; an all-out innings counts as the full 20 overs. "
               "Super-over results count as wins.")

with tabs[1]:
    pp = points_progression(m, season)
    pp = pp[pp.date <= cut]
    fig = px.line(pp, x="game", y="cum_pts", color="fid", markers=True, color_discrete_map=ui.TEAM_COLORS,
                  labels={"cum_pts": "points", "game": "league game", "fid": "team"})
    fig.update_layout(height=460, template="plotly_white")
    st.plotly_chart(fig, width="stretch")

with tabs[2]:
    teams = sorted(set(fx.team1_fid) | set(fx.team2_fid))
    fid = st.selectbox("Team", teams, format_func=ui.team_name, key="se_team")
    form = player_form(t["balls"], t["match_players"], season, fid)
    form = form[form.date <= cut]
    if len(form):
        summ = player_season_summary(form)
        ui.show_table(summ[["player", "matches", "runs", "balls", "sr", "wkts", "bowled", "econ", "value",
                            "last3_value", "trend"]], "balls", 30, pretty_names=False)
        st.caption("value = runs above par (batting + bowling, wicket = 10 runs). Trend compares the last 3 games "
                   "with the season average.")
        pick = st.multiselect("Players to chart", summ.player.tolist(), default=summ.player.head(5).tolist(),
                              key=f"se_pick_{fid}")
        f2 = form[form.player.isin(pick)]
        metric = st.radio("Chart", ["cum_value", "cum_runs", "cum_wkts", "rolling_value_3"], horizontal=True,
                          key="se_metric")
        fig = px.line(f2, x="date", y=metric, color="player", markers=True)
        fig.update_layout(height=420, template="plotly_white")
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("No matches yet for this team.")

with tabs[3]:
    n = st.slider("Simulations", 1000, 20000, 5000, step=1000, key="se_nsims")
    sim = simulate_playoffs(mods["prematch"], m, t["innings"], season, cut, n_sims=n)
    rem = sim.attrs["remaining"]
    if rem.empty:
        st.info("League stage complete: the table is final.")
    sim.insert(1, "team", sim.fid.map(ui.team_name))
    view = sim.assign(**{c: (100 * sim[c]).round(1) for c in ("p_top4", "p_top2", "p_first")})
    st.dataframe(view[["team", "played", "points_now", "nrr_now", "expected_points", "p_top4", "p_top2", "p_first"]],
                 hide_index=True, width="stretch",
                 column_config={"p_top4": st.column_config.ProgressColumn("playoffs %", min_value=0, max_value=100, format="%.1f"),
                                "p_top2": st.column_config.NumberColumn("top-2 %", format="%.1f"),
                                "p_first": st.column_config.NumberColumn("1st %", format="%.1f")})
    st.caption(f"Monte Carlo over {len(rem)} remaining league fixtures with the pre-match model (form frozen at the "
               "cutoff); ties on points broken by current NRR plus noise. The pre-match model is weak "
               "(≈ coin flip on 2020–22), so these odds are driven mostly by the current points gap.")
    if len(rem):
        with st.expander("Remaining fixtures and model probabilities"):
            st.dataframe(rem.assign(p_team1=(100 * rem.p_team1).round(0)), hide_index=True, width="stretch")
    actual = m[(m.season == season) & (m.match_stage == "Playoff")]
    if len(actual) and cut < fx.date.max():
        qual = sorted(set(actual.team1_fid) | set(actual.team2_fid))
        st.markdown("**What actually happened:** playoff teams were " + ", ".join(ui.team_name(q) for q in qual))

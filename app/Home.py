import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui

ui.page_setup("IPL Team Analytics Assistant", "🏏",
              "Scouting, pre-match planning, in-match decisions and post-match review — built on every IPL ball.")
t = ui.tables()
m, b = t["matches"], t["balls"]

ui.stat_cards([
    ("Seasons", m.season.nunique(), f"{m.season.min()}–{m.season.max()}"),
    ("Matches", f"{len(m):,}", f"{int(m.is_super_over.sum())} super overs · {int(m.is_no_result.sum())} no result"),
    ("Deliveries", f"{len(b):,}", "ball-by-ball"),
    ("Players", f"{t['match_players'].player.nunique():,}", "who made an XI"),
    ("Grounds", m.venue.nunique(), "after merging 49 venue names"),
])

cards = [
    ("pages/1_Scouting.py", "🔎 Scouting", "Explorer, profiles, comparisons, batter-vs-bowler, leaderboards."),
    ("pages/2_PreMatch.py", "📋 Pre-match", "Head-to-head, venue and toss, matchup grid, opposition, best XI."),
    ("pages/3_InMatch.py", "🎮 In-match", "Replay or score live: win probability, projections, next bowler and batter."),
    ("pages/4_PostMatch.py", "📝 Post-match", "Scorecards, ratings vs par, turning points, decision review."),
    ("pages/5_Season.py", "🏆 Season", "Points table and NRR, player form, playoff odds."),
]
cols = st.columns(5)
for col, (page, title, text) in zip(cols, cards):
    with col.container(border=True):
        st.page_link(page, label=title)
        st.caption(text)

c1, c2 = st.columns([3, 2])
with c1:
    champs = m[m.match_number == "Final"].sort_values("season")
    if len(champs):
        champs = champs.assign(fid=champs.winning_team.map(ui.fid_of))
        st.markdown("<div class='card'><h4>Champions</h4>" + "".join(
            f"<span class='chip' style='background:{ui.team_color(r.fid)};color:{ui.text_on(ui.team_color(r.fid))}'>"
            f"{r.season} · {html.escape(r.fid)}</span>" for r in champs.itertuples()) + "</div>", unsafe_allow_html=True)
    inn = t["innings"]
    first = inn[(inn.innings == 1) & ~inn.is_reduced & inn.has_result]
    trend = first.groupby("season").runs.mean()
    rr = b.groupby("season").apply(lambda d: 6 * d.total_run.sum() / d.counted_ball.sum(), include_groups=False)
    fig = go.Figure()
    fig.add_bar(x=trend.index, y=trend.values, name="avg 1st-innings score", marker_color=ui.ACCENT, opacity=0.85)
    fig.add_scatter(x=rr.index, y=rr.values, name="run rate", yaxis="y2", mode="lines+markers",
                    line=dict(color="#e8590c", width=3))
    fig.update_layout(title="How scoring has changed", height=330, legend=dict(orientation="h", y=-0.2),
                      yaxis=dict(title="runs", range=[120, max(trend.max() + 10, 180)]),
                      yaxis2=dict(title="runs per over", overlaying="y", side="right", showgrid=False))
    st.plotly_chart(fig, width="stretch")
with c2:
    latest = m[m.season == m.season.max()]
    final = latest[latest.match_number == "Final"]
    if len(final):
        f = final.iloc[0]
        fid = ui.fid_of(f.winning_team)
        st.markdown(f"<div class='card'><h4>{f.season} champions</h4><div style='font-size:1.4rem;font-weight:800'>"
                    f"{ui.team_chip(fid)}{html.escape(f.winning_team)}</div><div class='small-note'>beat "
                    f"{html.escape(f.team2 if f.winning_team == f.team1 else f.team1)} at {html.escape(f.venue)}</div></div>",
                    unsafe_allow_html=True)
    try:
        met = ui.models()["metrics"]
        wp = met["win_prob"]["test"][met["win_prob"]["chosen"]]
        sp = met["score_proj"]["overall"]
        pm = met["prematch"]["model"]
        st.markdown("<div class='card'><h4>Model quality · held-out 2020–2022</h4>"
                    f"<div>🎯 <b>Chase win probability</b>: AUC {wp['auc']:.3f}, log-loss {wp['log_loss']:.3f}</div>"
                    f"<div>📈 <b>1st-innings projection</b>: error {sp['mae']:.0f} runs (naive {sp['naive_mae']:.0f}); "
                    f"range covers {100 * sp['interval_coverage_10_90']:.0f}%</div>"
                    f"<div>🪙 <b>Pre-toss</b>: {100 * pm['accuracy']:.0f}% accuracy — close to a coin flip, used as a "
                    "mild prior only</div></div>", unsafe_allow_html=True)
    except Exception as e:  # pragma: no cover
        st.info(f"Models not available yet: {e}")

with st.expander("Data notes and cricket rules applied"):
    st.markdown(
        "- **Franchises**: renamed teams are merged (Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings, "
        "Rising Pune Supergiant(s)); original names kept for display. Defunct: Deccan Chargers, Kochi Tuskers Kerala, "
        "Pune Warriors, Gujarat Lions, Rising Pune Supergiant.\n"
        "- **Venues**: 49 raw names → 33 grounds (`data/processed/venue_mapping.csv`).\n"
        "- **Bowler's runs**: wides and the no-ball penalty plus runs off the bat; byes / leg-byes (also off a "
        "no-ball) and penalty runs are not charged. Run outs, retired hurt/out and obstructing are not bowler wickets.\n"
        "- **Wickets**: retired hurt is not a wicket (the batter may return); retired out is.\n"
        "- **Overs**: 6 legal balls; the 15 real 7-ball overs in the data are flagged and not counted toward overs.\n"
        "- **Rain**: 19 D/L matches plus other rain-reduced matches (28 in all) are detected from the scorecards; their "
        "overs are used for NRR, and they are excluded from par scores and model training.\n"
        "- **Super overs** (14) are stored separately and excluded from player/team stats; super-over wins count as wins.\n"
        "- **Live scoring** follows the Laws: no consecutive overs (any part), one-fifth over limit, free hits, valid "
        "dismissals per delivery type, and the 2022 rule that a new batter takes strike after a catch.\n"
        "- Grey rows in tables are small samples; percentages show their sample size.")

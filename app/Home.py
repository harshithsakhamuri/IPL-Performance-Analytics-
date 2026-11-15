import pandas as pd
import streamlit as st

import ui

ui.page_setup("IPL Team Analytics Assistant", "🏏")
t = ui.tables()
m, b = t["matches"], t["balls"]

st.markdown("Scouting, pre-match planning, in-match decisions and post-match review, built on every IPL "
            f"ball from **{m.season.min()}–{m.season.max()}**.")

c = st.columns(5)
c[0].metric("Seasons", m.season.nunique())
c[1].metric("Matches", f"{len(m):,}")
c[2].metric("Deliveries", f"{len(b):,}")
c[3].metric("Players", f"{t['match_players'].player.nunique():,}")
c[4].metric("Grounds", m.venue.nunique())

st.divider()
cols = st.columns(5)
cards = [
    ("pages/1_Scouting.py", "🔎 Scouting", "Filterable player explorer, profiles, comparisons, batter-vs-bowler, leaderboards."),
    ("pages/2_PreMatch.py", "📋 Pre-match", "Head-to-head, venue and toss intelligence, matchup grid, opposition scouting, XI recommender, win probability."),
    ("pages/3_InMatch.py", "🎮 In-match", "Replay any match or enter balls live: win probability, projected score, bowler and batting-order suggestions, alerts."),
    ("pages/4_PostMatch.py", "📝 Post-match", "Scorecards, Manhattan and worm, ratings vs par, turning points, decision review."),
    ("pages/5_Season.py", "🏆 Season", "Points table and NRR, player form, Monte Carlo playoff odds."),
]
for col, (page, title, text) in zip(cols, cards):
    with col.container(border=True):
        st.page_link(page, label=title)
        st.caption(text)

st.divider()
c1, c2 = st.columns(2)
with c1:
    st.subheader("Latest season")
    latest = m[m.season == m.season.max()]
    final = latest[latest.match_number == "Final"]
    if len(final):
        f = final.iloc[0]
        st.markdown(f"**{f.season} champions: {f.winning_team}** (beat "
                    f"{f.team2 if f.winning_team == f.team1 else f.team1} in the Final at {f.venue})")
    pom = latest.player_of_match.value_counts().head(5)
    st.markdown("Most Player-of-the-Match awards: " + ", ".join(f"{p} ({n})" for p, n in pom.items()))
with c2:
    st.subheader("Model quality (held-out 2020–2022)")
    try:
        met = ui.models()["metrics"]
        wp = met["win_prob"]["test"][met["win_prob"]["chosen"] if met["win_prob"]["chosen"] in met["win_prob"]["test"] else "logistic"]
        sp = met["score_proj"]["overall"]
        pm = met["prematch"]["model"]
        st.dataframe(pd.DataFrame([
            {"model": "Chase win probability", "metric": f"AUC {wp['auc']:.3f} · log-loss {wp['log_loss']:.3f}",
             "n": f"{wp['n']:,} ball states"},
            {"model": "1st-innings projection", "metric": f"MAE {sp['mae']:.1f} runs (naive {sp['naive_mae']:.1f}) · "
                                                          f"10–90% range covers {100 * sp['interval_coverage_10_90']:.0f}%",
             "n": "194 innings"},
            {"model": "Pre-toss win probability", "metric": f"accuracy {100 * pm['accuracy']:.0f}% · log-loss {pm['log_loss']:.3f}",
             "n": f"{pm['n']} matches"},
        ]), hide_index=True, width="stretch")
        st.caption("Pre-toss outcomes are close to a coin flip; that model is a mild prior, not a forecast.")
    except Exception as e:  # pragma: no cover - models are built on first use
        st.info(f"Models not available yet: {e}")

with st.expander("Data notes"):
    st.markdown(
        "- Renamed franchises are merged (Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings, "
        "Rising Pune Supergiant(s)); original names are kept for display. Defunct: Deccan Chargers, Kochi Tuskers "
        "Kerala, Pune Warriors, Gujarat Lions, Rising Pune Supergiant.\n"
        "- 49 raw venue names are merged into 33 grounds (see `data/processed/venue_mapping.csv`).\n"
        "- Super Overs (14 matches) are stored separately and excluded from player/team stats; 4 no-result matches "
        "are excluded from win/loss analysis; 19 D/L matches are flagged.\n"
        "- The raw data contains 15 real 7-ball overs (umpire miscounts); those extra balls are kept and flagged.\n"
        "- Grey rows in tables are small samples. Percentages show their sample size.\n"
        "- Optional `data/raw/player_info.csv` (player, nationality, role, bat_hand, bowl_type, price) enables "
        "the overseas limit in the XI recommender and pace/spin filters in the explorer.")

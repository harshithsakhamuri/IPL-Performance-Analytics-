import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from src.data.mappings import TEAM_TO_FRANCHISE
from src.engine.review import review_bowling, review_toss, review_xi, turning_points
from src.stats.scorecard import match_ratings, scorecard

ui.page_setup("Post-match Feedback", "📝")
t = ui.tables()
mods = ui.models()
m = t["matches"]

c1, c2 = st.columns([1, 3])
season = c1.selectbox("Season", sorted(m.season.unique(), reverse=True), key="po_season")
ms = m[m.season == season].sort_values("date", ascending=False)
labels = {r.match_id: f"{r.date.date()} · {r.team1_fid} vs {r.team2_fid} · {r.match_number} · {r.venue}"
          for r in ms.itertuples()}
mid = c2.selectbox("Match", list(labels), format_func=labels.get, key="po_match")
row = m.set_index("match_id").loc[mid]
result = (f"{row.winning_team} won by {row.margin:.0f} {str(row.won_by).lower()}" if pd.notna(row.margin)
          else (f"{row.winning_team} won ({row.won_by})" if row.has_result else "No result"))
st.markdown(f"**{result}**" + (" · D/L" if row.is_dl else "") + f" · Player of the match: **{row.player_of_match}** · "
            f"Toss: {row.toss_winner} chose to {row.toss_decision}")


@st.cache_data(show_spinner="Building scorecard…")
def _sc(mid):
    return scorecard(ui.tables(), mid)


@st.cache_data(show_spinner="Reviewing bowling changes…")
def _bowl_review(mid):
    return review_bowling(ui.tables(), mid)


@st.cache_data(show_spinner="Running the XI recommender as of the match date…")
def _xi_review(mid, fid):
    r = review_xi(ui.tables(), mid, fid)
    return {k: v for k, v in r.items() if k != "result"}, r["result"].xi


@st.cache_data(show_spinner="Computing win probability…")
def _tp(mid):
    return turning_points(ui.tables(), ui.models(), mid, top=6)


sc = _sc(mid)
tabs = st.tabs(["🧾 Scorecard", "📊 Charts", "⭐ Player ratings", "🔀 Turning points", "🧐 Decision review"])

with tabs[0]:
    for inn in sc["innings"]:
        st.subheader(f"{inn['team']} — {inn['runs']}/{inn['wkts']} ({inn['overs']} ov)")
        c1, c2 = st.columns([3, 2])
        c1.dataframe(inn["batting"], hide_index=True, width="stretch")
        e = inn["extras"]
        c1.caption(f"Extras {e['total']} (b {e['byes']}, lb {e['legbyes']}, w {e['wides']}, nb {e['noballs']}, "
                   f"p {e['penalty']})" + (f" · Did not bat: {', '.join(inn['did_not_bat'])}" if inn["did_not_bat"] else ""))
        c2.dataframe(inn["bowling"], hide_index=True, width="stretch")
        if len(inn["fow"]):
            c2.caption("Fall of wickets: " + ", ".join(f"{r.score}-{r.wkt} ({r.player}, {r.over})"
                                                       for r in inn["fow"].itertuples()))

with tabs[1]:
    mh = sc["manhattan"]
    fig = go.Figure()
    for (inn, team), d in mh.groupby(["innings", "batting_team"]):
        fig.add_bar(x=d.over_no, y=d.runs, name=f"{team}", offsetgroup=str(inn),
                    marker_color=ui.TEAM_COLORS.get(TEAM_TO_FRANCHISE.get(team)),
                    text=["W" * int(w) if w else "" for w in d.wkts], textposition="outside")
    fig.update_layout(barmode="group", title="Manhattan (W = wicket in the over)", xaxis_title="over",
                      yaxis_title="runs", height=360, template="plotly_white", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    fig = go.Figure()
    for (inn, team), d in mh.groupby(["innings", "batting_team"]):
        fig.add_scatter(x=[0] + d.over_no.tolist(), y=[0] + d.cum_runs.tolist(), mode="lines+markers", name=team)
        w = d[d.wkts > 0]
        fig.add_scatter(x=w.over_no, y=w.cum_runs, mode="markers", marker=dict(symbol="x", size=11, color="red"),
                        showlegend=False, hovertext=[f"{int(x)} wkt" for x in w.wkts])
    fig.update_layout(title="Worm", xaxis_title="over", yaxis_title="cumulative runs", height=360,
                      template="plotly_white", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

with tabs[2]:
    r = match_ratings(t["balls"][t["balls"].match_id == mid])
    st.caption("Par = season-and-phase averages for exactly the balls each player faced or bowled. "
               "A wicket is worth 10 runs. Rating 6 = par; each +7 runs of value adds a point (0–10).")
    view = r[["player", "team", "rating", "total_value", "runs", "balls", "sr", "par_sr", "runs_vs_par", "wkts",
              "balls_bowled", "conceded", "econ", "par_econ", "conceded_vs_par"]]
    st.dataframe(view, hide_index=True, width="stretch",
                 column_config={"rating": st.column_config.ProgressColumn("rating", min_value=0, max_value=10, format="%.1f")})

with tabs[3]:
    wp, tp = _tp(mid)
    fig = go.Figure()
    fig.add_scatter(x=wp.step, y=100 * wp.p_bat_first, mode="lines", hovertext=wp.label, name="P(bat-first side wins)")
    n1 = int((wp.innings == 1).sum())
    fig.add_vline(x=n1 - 0.5, line_dash="dash", line_color="#999")
    fig.add_hline(y=50, line_dash="dot", line_color="grey")
    bat_first = sc["innings"][0]["team"] if sc["innings"] else ""
    fig.update_layout(title=f"Win probability: {bat_first} (batting first)", yaxis=dict(range=[0, 100], title="%"),
                      xaxis_title="ball", height=360, template="plotly_white")
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Biggest swings (by over)**")
    tp_v = tp.assign(swing_pct=(100 * tp.swing).round(1))[["innings", "over_no", "batting_team", "swing_pct", "what_happened"]]
    st.dataframe(tp_v, hide_index=True, width="stretch")
    st.caption(f"Swing = change in {bat_first}'s win probability over that over (percentage points). "
               "1st innings uses the projected score + chase model; 2nd innings uses the chase model.")

with tabs[4]:
    st.subheader("Toss")
    tr = review_toss(m, mid)
    c = st.columns(3)
    c[0].metric("Actual call", f"{tr['toss_winner']}: {tr['decision']}")
    c[1].metric("Historical recommendation", tr["recommended"], delta="agreed" if tr["agreed"] else "differed",
                delta_color="normal" if tr["agreed"] else "inverse")
    c[2].metric("Toss winner won?", "–" if tr["toss_winner_won"] is None else ("yes" if tr["toss_winner_won"] else "no"))
    st.caption(tr["reason"] + " — computed only from matches before this one.")

    st.subheader("Bowling changes vs the suggestion engine")
    rb = _bowl_review(mid)
    if len(rb):
        for team, d in rb.groupby("bowling_team"):
            st.markdown(f"**{team}**: actual bowler was in the engine's top 3 for {int(d.in_top3.sum())}/{len(d)} overs "
                        f"({100 * d.in_top3.mean():.0f}%).")
        st.dataframe(rb, hide_index=True, width="stretch")
        st.caption("Engine sees the state at the start of each over and only pre-match history. "
                   "exp_runs = engine's expected runs for the over.")

    st.subheader("Playing XI vs the recommender")
    fid = st.radio("Team", [row.team1_fid, row.team2_fid], format_func=ui.team_name, horizontal=True, key="po_xi_team")
    info, xi_df = _xi_review(mid, fid)
    c = st.columns(3)
    c[0].metric("Overlap", f"{info['overlap']}/11")
    c[1].markdown("**Recommended, didn't play**  \n" + ("  \n".join(info["model_only"]) or "–"))
    c[2].markdown("**Played, not recommended**  \n" + ("  \n".join(info["actual_only"]) or "–"))
    st.caption(f"Squad proxy: the {len(info['squad'])} players who played for {fid} in {row.season}; data before "
               f"{row.date.date()} only.")
    st.dataframe(xi_df[["player", "batting_role", "total", "reason"]].round(2), hide_index=True, width="stretch")

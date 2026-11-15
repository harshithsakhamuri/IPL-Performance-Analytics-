import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from src.engine.review import review_bowling, review_toss, review_xi, turning_points
from src.stats.scorecard import match_ratings, scorecard

ui.page_setup("Post-match Feedback", "📝", "Scorecards, ratings against par, the moments that decided the game, "
              "and a review of the big calls.")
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
result = (f"{row.winning_team} won by {row.margin:.0f} {str(row.won_by).lower()}" if pd.notna(row.margin)
          else (f"{row.winning_team} won the super over" if row.won_by == "SuperOver"
                else "No result"))
tags = []
if row.is_dl:
    tags.append("D/L method")
elif row.is_reduced:
    tags.append(f"Reduced to {int(row.scheduled_balls_1 // 6)} overs")
if row.match_stage == "Playoff":
    tags.append(row.match_number)
score_line = " &nbsp; ".join(
    f"{ui.team_chip(ui.fid_of(i['team']))}<b>{i['runs']}/{i['wkts']}</b> <span class='small-note'>({i['overs']} ov)</span>"
    for i in sc["innings"])
st.markdown(f"<div class='card'><div style='font-size:1.25rem;font-weight:800'>{html.escape(result)}</div>"
            f"<div style='margin:6px 0'>{score_line}</div>"
            f"<div class='small-note'>{html.escape(row.venue)} · {row.date.date()} · Toss: {html.escape(row.toss_winner)} chose to "
            f"{row.toss_decision} · Player of the match: <b>{html.escape(str(row.player_of_match))}</b></div>"
            + "".join(f"<span class='pill'>{html.escape(x)}</span>" for x in tags) + "</div>", unsafe_allow_html=True)

tabs = st.tabs(["🧾 Scorecard", "📊 Charts", "⭐ Player ratings", "🔀 Turning points", "🧐 Decision review"])

with tabs[0]:
    for inn in sc["innings"]:
        fid = ui.fid_of(inn["team"])
        st.markdown(f"### {ui.team_chip(fid)} {html.escape(inn['team'])} — {inn['runs']}/{inn['wkts']} "
                    f"<span class='small-note'>({inn['overs']} ov)</span>", unsafe_allow_html=True)
        c1, c2 = st.columns([3, 2])
        c1.dataframe(inn["batting"], hide_index=True, width="stretch",
                     column_config={"runs": st.column_config.ProgressColumn("runs", min_value=0,
                                                                            max_value=max(100, int(inn["batting"].runs.max())),
                                                                            format="%d")})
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
        c = ui.team_color(ui.fid_of(team))
        fig.add_bar(x=d.over_no, y=d.runs, name=team, offsetgroup=str(inn), marker_color=c,
                    marker_line=dict(color="#1f2937", width=0.5),
                    text=["●" * int(w) if w else "" for w in d.wkts], textposition="outside",
                    hovertemplate="over %{x}: %{y} runs<extra>" + team + "</extra>")
    fig.update_layout(barmode="group", title="Manhattan (● = wicket in the over)", xaxis_title="over",
                      yaxis_title="runs", height=380, legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    fig = go.Figure()
    for (inn, team), d in mh.groupby(["innings", "batting_team"]):
        c = ui.team_color(ui.fid_of(team))
        fig.add_scatter(x=[0] + d.over_no.tolist(), y=[0] + d.cum_runs.tolist(), mode="lines", name=team,
                        line=dict(width=3.5, color=c if c != "#F9CD05" else "#d4a800"))
        w = d[d.wkts > 0]
        fig.add_scatter(x=w.over_no, y=w.cum_runs, mode="markers", marker=dict(symbol="circle", size=11, color="#c9184a",
                        line=dict(color="#fff", width=2)), showlegend=False, hovertext=[f"{int(x)} wkt" for x in w.wkts])
    fig.update_layout(title="Worm", xaxis_title="over", yaxis_title="cumulative runs", height=380,
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")

with tabs[2]:
    r = match_ratings(t["balls"][t["balls"].match_id == mid])
    top3 = r.head(3)
    ui.stat_cards([(f"#{i + 1} {x.player}", f"{x.rating:.1f}", f"{x.total_value:+.1f} runs vs par · {x.team}")
                   for i, x in enumerate(top3.itertuples())])
    st.caption("Par = season-and-phase averages for exactly the balls each player faced or bowled. "
               "A wicket is worth 10 runs. Rating 6 = par; each +7 runs of value adds a point (0–10).")
    view = r[["player", "team", "rating", "total_value", "runs", "balls", "sr", "par_sr", "runs_vs_par", "wkts",
              "balls_bowled", "conceded", "econ", "par_econ", "conceded_vs_par"]]
    st.dataframe(view, hide_index=True, width="stretch",
                 column_config={"rating": st.column_config.ProgressColumn("rating", min_value=0, max_value=10, format="%.1f")})

with tabs[3]:
    wp, tp = _tp(mid)
    bat_first = sc["innings"][0]["team"] if sc["innings"] else ""
    fig = go.Figure()
    fig.add_scatter(x=wp.step, y=100 * wp.p_bat_first, mode="lines", hovertext=wp.label, line=dict(width=3, color=ui.ACCENT),
                    fill="tozeroy", fillcolor="rgba(31,95,168,0.08)", hovertemplate="%{hovertext}: %{y:.0f}%<extra></extra>")
    n1 = int((wp.innings == 1).sum())
    fig.add_vline(x=n1 - 0.5, line_dash="dash", line_color="#9aa5b5")
    fig.add_hline(y=50, line_dash="dot", line_color="#9aa5b5")
    # mark turning points
    for x in tp.itertuples():
        pts = wp[(wp.innings == x.innings) & (wp.over == x.over)]
        if len(pts):
            p_ = pts.iloc[-1]
            fig.add_annotation(x=p_.step, y=100 * p_.p_bat_first, text=f"{x.innings}·{x.over_no}", showarrow=True,
                               arrowhead=2, ax=0, ay=-28, bgcolor="#fff", bordercolor="#c9184a" if x.swing < 0 else "#2b9348")
    fig.update_layout(title=f"Win probability: {bat_first} (batting first)", yaxis=dict(range=[0, 100], title="%"),
                      xaxis_title="ball", height=380)
    st.plotly_chart(fig, width="stretch")
    if row.is_dl:
        st.caption("D/L match: the revised target is not in the data, so 2nd-innings probabilities are approximate.")
    for x in tp.itertuples():
        good = x.swing > 0
        st.markdown(f"<div class='alert {'good' if good else 'bad'}'><b>Inns {x.innings}, over {x.over_no}</b> "
                    f"({html.escape(x.batting_team)} batting): {bat_first} {'+' if good else ''}{100 * x.swing:.0f} pts — "
                    f"{html.escape(x.what_happened)}</div>", unsafe_allow_html=True)

with tabs[4]:
    st.subheader("Toss")
    tr = review_toss(m, mid)
    ui.stat_cards([("Actual call", f"{tr['decision']}", tr["toss_winner"]),
                   ("Historical recommendation", tr["recommended"], "agreed ✓" if tr["agreed"] else "differed ✗"),
                   ("Toss winner won?", "–" if tr["toss_winner_won"] is None else ("yes" if tr["toss_winner_won"] else "no"))])
    st.caption(tr["reason"] + " — computed only from matches before this one.")

    st.subheader("Bowling changes vs the suggestion engine")
    rb = _bowl_review(mid)
    if len(rb):
        cols = st.columns(len(rb.bowling_team.unique()))
        for col, (team, d) in zip(cols, rb.groupby("bowling_team")):
            with col:
                ui.stat_cards([(team, f"{100 * d.in_top3.mean():.0f}%", f"actual bowler in engine's top 3 · {int(d.in_top3.sum())}/{len(d)} overs")])
        st.dataframe(rb, hide_index=True, width="stretch")
        st.caption("The engine sees the state at the start of each over and only pre-match history; it never suggests "
                   "anyone who bowled the previous over or has used their overs.")

    st.subheader("Playing XI vs the recommender")
    fid = st.segmented_control("Team", [row.team1_fid, row.team2_fid], format_func=ui.team_name,
                               default=row.team1_fid, key=f"po_xi_team_{mid}") or row.team1_fid
    info, xi_df = _xi_review(mid, fid)
    ui.stat_cards([("Overlap", f"{info['overlap']}/11", "recommended players who actually played"),
                   ("Recommended, didn't play", ", ".join(info["model_only"]) or "–"),
                   ("Played, not recommended", ", ".join(info["actual_only"]) or "–")])
    st.caption(f"Squad proxy: the {len(info['squad'])} players who played for {fid} in {row.season}; data before "
               f"{row.date.date()} only.")
    st.dataframe(xi_df[["player", "batting_role", "total", "reason"]].round(2), hide_index=True, width="stretch")

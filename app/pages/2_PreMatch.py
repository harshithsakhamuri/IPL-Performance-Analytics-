import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from src.engine.xi_recommender import XIConfig, recommend_xi, team_season_squad
from src.models.prematch import predict_fixture
from src.stats.matchups import grid_pivot, matchup_grid, pair_stats
from src.stats.team import (batter_dismissal_profile, head_to_head, key_players, likely_xi,
                            team_phase_profile)
from src.stats.venue import toss_recommendation, venue_summary, venues_overview

ui.page_setup("Pre-match Analysis", "📋", "Everything to prepare for the next fixture: history, ground, toss, "
              "matchups, the opposition and your best XI.")
t = ui.tables()
m = t["matches"]
latest = m.date.max()

# ------------------------------------------------------------------ fixture
st.sidebar.markdown("### Fixture")
team_a = ui.team_select("Your team", "pm_a", "RR")
team_b = ui.team_select("Opponent", "pm_b", "GT", exclude=team_a)
venue = ui.venue_select("Venue", m.venue.unique(), "pm_venue", "Narendra Modi Stadium, Ahmedabad")
as_of = pd.Timestamp(st.sidebar.date_input("Match date (analysis uses only data before it)",
                                           (latest + pd.Timedelta(days=1)).date(), key="pm_date"))
last_n = st.sidebar.slider("Recent window (seasons)", 1, 10, 3, key="pm_lastn")
hist_m = m[m.date < as_of]
date_key = str(as_of.date())


@st.cache_data(show_spinner=False)
def _pairs_before(as_of):
    b = ui.tables()["balls"]
    return pair_stats(b[b.date < as_of]) if as_of <= b.date.max() else ui.tables()["pairs"]


@st.cache_data(show_spinner=False)
def _likely(fid, as_of):
    return likely_xi(ui.tables()["match_players"], fid, before=as_of, last_n=5)


@st.cache_data(show_spinner=False)
def _predict(a, b, venue, as_of):
    return predict_fixture(ui.models()["prematch"], ui.tables()["matches"], a, b, venue, as_of)


@st.cache_data(show_spinner="Picking the XI…")
def _xi(squad: tuple, opp, venue, as_of, cfg_json: str, overrides_json: str):
    cfg = XIConfig(**json.loads(cfg_json))
    return recommend_xi(ui.tables(), list(squad), opp, venue, as_of, cfg, json.loads(overrides_json))


p_fixture, feats = _predict(team_a, team_b, venue, as_of)
ui.fixture_card(team_a, team_b, venue, f"{as_of.date()} · data to {hist_m.date.max().date() if len(hist_m) else '–'}",
                p_fixture)

tabs = st.tabs(["🤝 Head-to-head", "🏟️ Venue", "🪙 Toss", "🎯 Matchups", "🕵️ Opposition", "🧩 Playing XI",
                "📈 Win probability"])

# ------------------------------------------------------------------ H2H
with tabs[0]:
    scopes = [("Overall", {}), (f"At {venue}" if venue else "All venues", {"venue": venue}),
              (f"Last {last_n} seasons", {"last_n_seasons": last_n})]
    cols = st.columns(3)
    for col, (label, kw) in zip(cols, scopes):
        s, _ = head_to_head(m, team_a, team_b, before=as_of, **kw)
        with col:
            st.markdown(f"<div class='card'><h4>{label}</h4>"
                        f"<div style='font-size:1.5rem;font-weight:800'>{s[f'{team_a}_wins']} – {s[f'{team_b}_wins']}</div>"
                        f"<div class='small-note'>{s['matches']} matches · {s['no_result']} no result</div>"
                        + (ui.prob_bar(s[f"{team_a}_win_pct"] / 100, team_a, team_b) if s["results"] else "")
                        + "</div>", unsafe_allow_html=True)
    _, ms = head_to_head(m, team_a, team_b, before=as_of, venue=venue)
    if len(ms):
        res = ms.assign(winner=ms.winning_team.fillna("No result"))
        res["winner_fid"] = res.winning_team.map(ui.fid_of).fillna("NR")
        fig = px.histogram(res, x="season", color="winner_fid", barmode="group", title="Results by season",
                           color_discrete_map={**ui.TEAM_COLORS, "NR": "#adb5bd"}, labels={"winner_fid": "winner"})
        fig.update_layout(height=320, bargap=0.25)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(ms.head(20), hide_index=True, width="stretch")
    else:
        st.info("These teams have not met in the selected scope.")

# ------------------------------------------------------------------ Venue
with tabs[1]:
    vs = venue_summary(t["innings"], m, t["balls"], venue, before=as_of)
    ui.stat_cards([
        ("Matches", vs["matches"], vs["venue"]),
        ("Avg 1st-innings score", f"{vs['avg_first_innings']:.0f}" if vs["n_first_innings"] else "–",
         f"n={vs['n_first_innings']} full 20-over innings"),
        ("Chasing win %", f"{vs['chasing_win_pct']:.0f}%" if vs["n_results"] else "–", f"n={vs['n_results']}"),
        ("Toss → bat, win %", f"{vs['toss_bat_win_pct']:.0f}%" if vs["n_toss_bat"] else "–", f"n={vs['n_toss_bat']}"),
        ("Toss → field, win %", f"{vs['toss_field_win_pct']:.0f}%" if vs["n_toss_field"] else "–", f"n={vs['n_toss_field']}"),
    ])
    if vs["n_results"] < 15:
        st.warning(f"Small sample: only {vs['n_results']} completed matches here.")
    ph = vs["phases"]
    if "runs_per_inns" in ph:
        fig = go.Figure()
        fig.add_bar(x=ph.phase, y=ph.runs_per_inns, name="Runs per innings", marker_color=ui.ACCENT,
                    text=ph.runs_per_inns.round(0), textposition="outside")
        fig.add_scatter(x=ph.phase, y=ph.wkts_per_inns, name="Wickets per innings", yaxis="y2", mode="lines+markers",
                        line=dict(color="#c9184a", width=3), marker=dict(size=10))
        fig.update_layout(title="Phase profile", height=320, legend=dict(orientation="h", y=-0.2),
                          yaxis=dict(title="runs"), yaxis2=dict(title="wickets", overlaying="y", side="right", showgrid=False))
        st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    c1.markdown("**Highest totals**")
    c1.dataframe(vs["highest"], hide_index=True, width="stretch")
    c2.markdown("**Lowest completed totals** (all out or full overs; rain-reduced excluded)")
    c2.dataframe(vs["lowest"], hide_index=True, width="stretch")
    with st.expander("Compare all venues"):
        ov = venues_overview(t["innings"], m, before=as_of)
        fig = px.scatter(ov[ov.n_results >= 8], x="avg_first_innings", y="chasing_win_pct", size="matches",
                         hover_name="venue", color="chasing_win_pct", color_continuous_scale="RdYlGn",
                         title="Grounds: scoring vs chasing (≥8 results)",
                         labels={"avg_first_innings": "avg 1st-innings score", "chasing_win_pct": "chasing win %"})
        fig.add_hline(y=50, line_dash="dot", line_color="#9aa5b5")
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")
        ui.show_table(ov, "n_results", 15, pretty_names=False)

# ------------------------------------------------------------------ Toss
with tabs[2]:
    rec_seasons = st.slider("Seasons used for the recommendation", 1, 8, last_n, key="pm_toss_n")
    rec = toss_recommendation(m, venue, before=as_of, recent_seasons=rec_seasons)
    choice = "FIELD first (chase)" if rec["recommendation"] == "field" else "BAT first"
    st.markdown(f"<div class='card'><h4>Recommendation if you win the toss</h4>"
                f"<div style='font-size:1.8rem;font-weight:800;color:{ui.ACCENT}'>{choice}</div>"
                f"<div class='small-note'>{rec['reason']}</div></div>", unsafe_allow_html=True)
    rows = [
        (f"{'This venue' if venue else 'All venues'}, last {rec_seasons} seasons", rec["venue_recent_chase_win_pct"], rec["n_venue_recent"]),
        (f"{'This venue' if venue else 'All venues'}, all seasons", rec["venue_all_chase_win_pct"], rec["n_venue_all"]),
        (f"League, last {rec_seasons} seasons", rec["league_recent_chase_win_pct"], rec["n_league_recent"]),
    ]
    d = pd.DataFrame(rows, columns=["scope", "chasing win %", "n"])
    fig = go.Figure(go.Bar(x=d["chasing win %"], y=d.scope, orientation="h", text=[ui.pct_n(p, n) for p, n in zip(d["chasing win %"], d.n)],
                           textposition="outside", marker_color=[ui.ACCENT, "#5c8fd6", "#9aa5b5"]))
    fig.add_vline(x=50, line_dash="dot", line_color="#6b7280")
    fig.update_layout(height=260, title="Chasing side's win rate", xaxis=dict(range=[0, 100]))
    st.plotly_chart(fig, width="stretch")
    ui.stat_cards([("Toss winners who batted won", ui.pct_n(rec["toss_bat_win_pct"], rec["n_toss_bat"])),
                   ("Toss winners who fielded won", ui.pct_n(rec["toss_field_win_pct"], rec["n_toss_field"]))])
    st.caption("The venue rate is blended with the league rate (20-match prior), so small samples defer to the league. "
               "Super-over ties are excluded.")

# ------------------------------------------------------------------ Matchups
with tabs[3]:
    _, xi_a = _likely(team_a, as_of)
    _, xi_b = _likely(team_b, as_of)
    all_players = sorted(t["match_players"].player.unique())
    c1, c2 = st.columns(2)
    sel_a = c1.multiselect(f"{team_a} XI", all_players, default=xi_a, key=f"pm_mu_a_{team_a}_{date_key}")
    sel_b = c2.multiselect(f"{team_b} XI", all_players, default=xi_b, key=f"pm_mu_b_{team_b}_{date_key}")
    c1, c2 = st.columns([2, 1])
    direction = c1.segmented_control("Direction", [f"{team_a} bat", f"{team_b} bat"], default=f"{team_a} bat",
                                     key="pm_mu_dir") or f"{team_a} bat"
    min_balls = c2.slider("Minimum balls for a flag", 6, 36, 12, key="pm_mu_min")
    bats, bowls = (sel_a, sel_b) if direction.startswith(team_a) else (sel_b, sel_a)
    if bats and bowls:
        pairs = _pairs_before(as_of)
        bowled = pairs[pairs.bowler.isin(bowls)].groupby("bowler").balls.sum()
        bowls = [b for b in bowls if bowled.get(b, 0) >= 60] or bowls
        g = matchup_grid(pairs, bats, bowls, min_balls=min_balls)
        txt = g.assign(txt=g.apply(lambda r: f"{r.runs}/{r.balls}" + (f" {r.outs}w" if r.outs else "") if r.balls else "", axis=1))
        piv_txt = txt.pivot(index="batter", columns="bowler", values="txt").reindex(index=bats, columns=bowls)
        val = grid_pivot(g.assign(v=g.value_per_ball.where(g.balls >= min_balls)), "v").reindex(index=bats, columns=bowls)
        sr = grid_pivot(g, "sr").reindex(index=bats, columns=bowls)
        fig = go.Figure(go.Heatmap(z=val.values, x=bowls, y=bats, text=piv_txt.values, texttemplate="%{text}",
                                   customdata=sr.values, colorscale="RdYlGn", zmid=0, zmin=-1, zmax=1, xgap=2, ygap=2,
                                   hovertemplate="%{y} vs %{x}<br>%{text}<br>SR %{customdata:.0f}<extra></extra>",
                                   colorbar=dict(title="runs vs<br>batter's<br>norm /ball")))
        fig.update_layout(height=80 + 40 * len(bats), title="Batter vs bowler — cells: runs/balls, wickets",
                          xaxis=dict(side="top", tickangle=-30), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Colour only where ≥{min_balls} balls. Green = batter on top, red = bowler on top. "
                   "Bowlers with <60 career balls are hidden.")
        flags = g[g.flag.isin(["batter strong", "bowler strong"])].sort_values("value_per_ball")
        c1, c2 = st.columns(2)
        c1.markdown("**🔴 Bowler on top**")
        c1.dataframe(flags[flags.flag == "bowler strong"][["batter", "bowler", "balls", "runs", "outs", "sr", "batter_career_sr"]].round(1),
                     hide_index=True, width="stretch")
        c2.markdown("**🟢 Batter on top**")
        c2.dataframe(flags[flags.flag == "batter strong"][["batter", "bowler", "balls", "runs", "outs", "sr", "batter_career_sr"]]
                     .iloc[::-1].round(1), hide_index=True, width="stretch")

# ------------------------------------------------------------------ Opposition
with tabs[4]:
    freq, xi = _likely(team_b, as_of)
    c1, c2 = st.columns([1, 2])
    with c1:
        pos = freq.set_index("player")
        items = "".join(
            f"<div style='display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid #eef1f6'>"
            f"<span><b>{i}.</b> {p}{' 🧤' if bool(pos.loc[p, 'is_keeper']) else ''}</span>"
            f"<span class='small-note'>{int(pos.loc[p, 'apps'])}/{int(pos.loc[p, 'of'])}</span></div>"
            for i, p in enumerate(xi, 1) if p in pos.index)
        st.markdown(f"<div class='card'><h4>Likely XI · {ui.team_name(team_b)}</h4>{items}"
                    "<div class='small-note' style='margin-top:6px'>apps in last 5 matches · 🧤 keeper</div></div>",
                    unsafe_allow_html=True)
    with c2:
        kp = key_players(t["balls"], t["match_players"], team_b, before=as_of)
        if len(kp):
            k2 = kp.iloc[::-1]
            fig = go.Figure()
            fig.add_bar(y=k2.player, x=k2.bat_value, name="batting", orientation="h", marker_color=ui.ACCENT)
            fig.add_bar(y=k2.player, x=k2.bowl_value, name="bowling", orientation="h", marker_color="#2b9348")
            fig.update_layout(barmode="relative", height=340, title="Key players: runs above par, last 14 matches",
                              legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    bt = t["balls"][t["balls"].date < as_of]
    with c1:
        st.markdown("**How their likely batters get out (career)**")
        dp = batter_dismissal_profile(bt, xi)
        if len(dp):
            long = dp.melt(id_vars="player", value_vars=[c for c in ["caught", "bowled", "lbw", "run_out", "stumped", "other"]
                                                         if c in dp], var_name="how", value_name="n")
            fig = px.bar(long, y="player", x="n", color="how", orientation="h", height=360,
                         color_discrete_sequence=ui.PALETTE)
            fig.update_layout(yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown(f"**Phase strengths, last {last_n} seasons (vs league)**")
        seasons_b = bt[bt.season > bt.season.max() - last_n]
        prof = team_phase_profile(seasons_b, team_b)
        fig = go.Figure()
        fig.add_bar(x=prof.phase, y=prof.bat_rpo_vs_league, name="Batting: RPO above league", marker_color=ui.ACCENT)
        fig.add_bar(x=prof.phase, y=prof.bowl_rpo_vs_league, name="Bowling: RPO saved vs league", marker_color="#2b9348")
        fig.add_hline(y=0, line_color="#9aa5b5")
        fig.update_layout(height=360, barmode="group", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ Playing XI
with tabs[5]:
    season_default = int(hist_m.season.max()) if len(hist_m) else int(m.season.max())
    default_squad = team_season_squad(t["match_players"], team_a, season_default)
    c1, c2 = st.columns([1, 2])
    with c1:
        squad_txt = st.text_area(f"{ui.team_name(team_a)} squad (one player per line)", "\n".join(default_squad),
                                 height=360, key=f"pm_squad_{team_a}_{season_default}",
                                 help=f"Pre-filled with everyone who played for {team_a} in {season_default}. "
                                      "Edit freely; names must match the data.")
        with st.expander("Weights and constraints"):
            cfg = XIConfig(venue_weight=st.slider("Venue weight", 0.0, 1.5, 0.5, key="pm_vw"),
                           matchup_weight=st.slider("Matchup weight", 0.0, 1.5, 0.5, key="pm_mw"),
                           half_life_days=float(st.slider("Form half-life (days)", 60, 1095, 365, key="pm_hl")),
                           min_bowling_options=st.slider("Min bowling options", 4, 7, 5, key="pm_mbo"))
    squad = [s.strip() for s in squad_txt.splitlines() if s.strip()]
    known = set(t["match_players"].player)
    unknown = [p for p in squad if p not in known]
    overrides = {}
    with c2:
        if unknown:
            st.info("Set roles for players with no IPL history:")
            ed = st.data_editor(pd.DataFrame({"player": unknown, "is_keeper": False, "bowling_option": False,
                                              "batting_position": 8}), hide_index=True, key=f"pm_ovr_{team_a}")
            overrides = {r.player: {"is_keeper": bool(r.is_keeper), "bowling_option": bool(r.bowling_option),
                                    "batting_position": int(r.batting_position)} for r in ed.itertuples()}
        if not squad:
            st.info(f"No {team_a} players found for {season_default} (a new franchise?). Type the squad on the left, "
                    "one player per line.")
        res = _xi(tuple(squad), team_b, venue, as_of, json.dumps(cfg.__dict__), json.dumps(overrides))
        for w in res.warnings:
            st.warning(w)
        chips = "".join(f"<span class='chip' style='background:{'#ecf8f0' if r.ok else '#fdecef'};"
                        f"color:{'#145c2c' if r.ok else '#7d0f2e'}'>{'✓' if r.ok else '✗'} {r.constraint} {r.rule} "
                        f"({r.achieved})</span>" for r in res.constraints.itertuples())
        st.markdown(chips, unsafe_allow_html=True)
        rows_html = []
        for i, r in enumerate(res.xi.itertuples(), 1):
            tags = []
            if r.batting_role != "tail":
                tags.append(r.batting_role)
            if r.bowling_option:
                tags.append("bowler")
            if r.is_keeper:
                tags.append("🧤 keeper")
            tag_html = "".join(f"<span class='pill'>{x}</span>" for x in tags)
            rows_html.append(
                f"<div style='padding:8px 0;border-bottom:1px solid #eef1f6'>"
                f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                f"<span style='font-weight:700'>{i}. {r.player}</span>"
                f"<span style='font-weight:700;color:{'#2b9348' if r.total >= 0 else '#c9184a'}'>{r.total:+.1f}</span></div>"
                f"{tag_html}<div class='small-note'>{r.reason}</div></div>")
        st.markdown(f"<div class='card'><h4>Recommended XI · score = runs above par per match</h4>{''.join(rows_html)}</div>",
                    unsafe_allow_html=True)
        with st.expander(f"Bench ({len(res.bench)})"):
            st.dataframe(res.bench[["player", "batting_role", "bowling_option", "total", "reason"]].round(2),
                         hide_index=True, width="stretch")
        if res.opponent_xi:
            st.caption("Form is recency-weighted; venue and matchup adjustments use the opposition's likely XI ("
                       + ", ".join(res.opponent_xi[:4]) + "…). Only data before the match date is used.")
        if t.get("player_info") is None:
            st.caption("Overseas limit (max 4) not checked: add data/raw/player_info.csv with a nationality column.")

# ------------------------------------------------------------------ Win probability
with tabs[6]:
    mods = ui.models()
    f = feats
    st.markdown(f"<div class='card'><h4>Pre-toss win probability</h4>{ui.prob_bar(p_fixture, team_a, team_b, ui.team_name(team_a), ui.team_name(team_b))}</div>",
                unsafe_allow_html=True)
    factors = pd.DataFrame([
        {"factor": "Elo rating", team_a: f"{f['elo_team1']:.0f}", team_b: f"{f['elo_team2']:.0f}", "sample": "all prior results"},
        {"factor": "Form (last 10)", team_a: f"{100 * f['t1_form']:.0f}%", team_b: f"{100 * f['t2_form']:.0f}%",
         "sample": f"n={f['t1_n_form']} / {f['t2_n_form']}"},
        {"factor": "This season", team_a: f"{100 * f['t1_season']:.0f}%", team_b: f"{100 * f['t2_season']:.0f}%",
         "sample": f"n={f['t1_n_season']} / {f['t2_n_season']}"},
        {"factor": "At this venue" if venue else "At any venue", team_a: f"{100 * f['t1_venue']:.0f}%",
         team_b: f"{100 * f['t2_venue']:.0f}%", "sample": f"n={f['t1_n_venue']} / {f['t2_n_venue']}"},
        {"factor": "Head-to-head", team_a: f"{100 * f['t1_h2h']:.0f}%", team_b: f"{100 * f['t2_h2h']:.0f}%",
         "sample": f"n={f['t1_n_h2h']}"},
        {"factor": "Home ground", team_a: "yes" if f["t1_home"] else "no", team_b: "yes" if f["t2_home"] else "no", "sample": ""},
    ])
    c1, c2 = st.columns([3, 2])
    c1.dataframe(factors, hide_index=True, width="stretch")
    c1.caption("Win rates are shrunk toward 50% for small samples. Model uses: " + ", ".join(mods["prematch"].features))
    met = mods["metrics"]["prematch"]
    cal = met["calibration"]
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#9aa5b5"), name="perfect")
    fig.add_scatter(x=cal["mean_predicted"], y=cal["fraction_positive"], mode="lines+markers", name="model",
                    line=dict(width=3, color=ui.ACCENT), marker=dict(size=10))
    fig.update_layout(title="Calibration, 2020–2022", xaxis_title="predicted", yaxis_title="observed", height=320,
                      legend=dict(orientation="h", y=-0.25))
    c2.plotly_chart(fig, width="stretch")
    st.markdown("**Model evaluation (time-based split)** — " + met["split"])
    ev = pd.DataFrame({k: met[k] for k in ("model", "baseline_coin_flip", "baseline_elo_formula")}).T
    st.dataframe(ev[["n", "accuracy", "log_loss", "brier", "auc"]].round(3), width="stretch")
    st.info(met.get("note", ""))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from src.stats.batting import batting_summary_by
from src.stats.bowling import bowling_summary_by
from src.stats.explorer import (BAT_RADAR, BOWL_RADAR, LEADERBOARDS, leaderboard, player_profile,
                                radar_percentiles, scouting_table, view_columns)
from src.stats.filters import Filters
from src.stats.matchups import lookup
from src.stats.players import ROLES

ui.page_setup("Player Scouting", "🔎", "Find, profile and compare players — every number filtered the way you need it.")
t = ui.tables()
f = ui.filters_sidebar(t, "sc")
sb = st.sidebar
sb.markdown("### Player filters")
roles = sb.multiselect("Inferred role", ROLES, key="sc_roles", placeholder="All roles")
c1, c2 = sb.columns(2)
min_bf = c1.number_input("Min balls faced", 0, 5000, 0, step=30, key="sc_mbf")
min_bb = c2.number_input("Min balls bowled", 0, 5000, 0, step=30, key="sc_mbb")
active = sb.toggle(f"Active only (played in {int(t['matches'].season.max())})", key="sc_active")
styles = None
if t.get("player_info") is not None:
    styles = sb.multiselect("Bowling style", ["pace", "spin"], key="sc_styles", placeholder="Pace and spin") or None
else:
    sb.caption("Add data/raw/player_info.csv to enable pace/spin filters and overseas checks.")


@st.cache_data(show_spinner="Crunching numbers…")
def table(f: Filters, roles: tuple, mbf: int, mbb: int, active: bool, styles: tuple | None):
    return scouting_table(ui.tables(), f, list(roles), mbf, mbb, active, list(styles) if styles else None)


@st.cache_data(show_spinner=False)
def profile(player: str, f: Filters):
    return player_profile(ui.tables(), player, f)


df = table(f, tuple(roles), int(min_bf), int(min_bb), active, tuple(styles) if styles else None)


def role_chips(r) -> str:
    chips = "".join(f"<span class='pill'>{x}</span>" for x in str(r.roles or r.role).split(", ") if x)
    team = ui.team_chip(r.last_team) if isinstance(r.last_team, str) else ""
    return team + chips


def quick_card(r):
    st.markdown(f"<div class='card'><h4>Selected player</h4><div style='font-size:1.35rem;font-weight:800'>"
                f"{r.player}</div>{role_chips(r)}</div>", unsafe_allow_html=True)
    items = [("Matches", int(r.matches), f"win % in XI {r.win_pct:.0f}" if pd.notna(r.win_pct) else "")]
    if r.bat_balls:
        items += [("Runs", f"{int(r.bat_runs):,}", f"{int(r.bat_balls)} balls · HS {int(r.bat_hs)}"),
                  ("Avg / SR", f"{r.bat_avg:.1f} / {r.bat_sr:.0f}" if pd.notna(r.bat_avg) else f"– / {r.bat_sr:.0f}",
                   f"{int(r.bat_s50)}×50 · {int(r.bat_s100)}×100")]
    if r.bowl_balls:
        items += [("Wickets", int(r.bowl_wkts), f"{int(r.bowl_balls)} balls · best {r.bowl_best}"),
                  ("Econ / SR", f"{r.bowl_econ:.2f} / {r.bowl_sr:.1f}" if pd.notna(r.bowl_sr) else f"{r.bowl_econ:.2f} / –",
                   f"dot % {r.bowl_dot_pct:.0f}")]
    items += [("Impact /100b", f"{r.impact_score:+.1f}" if pd.notna(r.impact_score) else "–", f"PoM {int(r.pom)}")]
    ui.stat_cards(items)


tabs = st.tabs(["📋 Explorer", "👤 Player profile", "⚖️ Compare", "🎯 Batter vs bowler", "🏆 Leaderboards"])

# ----------------------------------------------------------------- Explorer
with tabs[0]:
    c1, c2 = st.columns([3, 1])
    view = c1.segmented_control("View", ["Overview", "Batting", "Bowling", "Fielding"], default="Overview",
                                key="sc_view") or "Overview"
    search = c2.text_input("Search player", key="sc_search", placeholder="e.g. Kohli")
    v = view_columns(df, view)
    if search:
        v = v[v.player.str.contains(search, case=False, na=False)]
    sort_col = {"Overview": "impact_score", "Batting": "bat_runs", "Bowling": "bowl_wkts", "Fielding": "dismissals"}[view]
    v = v.sort_values(sort_col, ascending=False).reset_index(drop=True)
    sample = {"Batting": "bat_balls", "Bowling": "bowl_balls"}.get(view)
    if view == "Overview":
        v = v.assign(total_balls=v.bat_balls + v.bowl_balls)
        sample = "total_balls"
    st.caption(f"**{len(v)} players** · click a column header to sort · click a row to preview the player")
    ev = ui.show_table(v, sample_col=sample, height=480, selectable=True, key="sc_tbl")
    rows = ev.selection.rows if ev is not None and hasattr(ev, "selection") else []
    if rows:
        chosen = v.iloc[rows[0]].player
        if st.session_state.get("sc_focus") != chosen:  # a new row was clicked: profile tab follows it
            st.session_state["sc_focus"] = chosen
            st.session_state["sc_prof_player"] = chosen
        quick_card(df[df.player == chosen].iloc[0])
        st.caption("Open the **Player profile** tab for the full breakdown.")
    ui.download(v, f"scouting_{view.lower()}.csv", "dl_explorer")
    with st.expander("How are roles and impact computed?"):
        st.markdown(
            "- **Roles** use each player's last 3 seasons: median batting position (≤2 opener, ≤3.5 top order, "
            "≤5.5 middle order, ≤7.5 finisher), ≥12 balls bowled per match = bowler (all-rounder if they also bat "
            "in the top 7 and face ≥8 balls/match), keeper = kept wicket in ≥25% of matches (inferred from "
            "stumpings) or an established keeper.\n"
            "- **Impact** = runs above the season-and-phase par per 100 balls involved (batting runs above par "
            "+ bowling runs saved; a wicket is worth 10 runs).\n"
            "- Bowling figures count 6 balls per over (umpire 7-ball overs are flagged) and charge the bowler "
            "for wides, the no-ball penalty and runs off the bat — not byes/leg-byes, even off a no-ball.")

# ----------------------------------------------------------------- Profile
with tabs[1]:
    players = df.player.tolist() or t["match_players"].player.unique().tolist()
    default = st.session_state.get("sc_focus") or ("V Kohli" if "V Kohli" in players else None)
    p = ui.player_select("Player", players, "sc_prof_player", default)
    prof = profile(p, f)
    row = df[df.player == p]
    if len(row):
        r = row.iloc[0]
        st.markdown(f"<div class='card'><div style='font-size:1.6rem;font-weight:800'>{p}</div>"
                    f"{role_chips(r)}<div class='small-note' style='margin-top:6px'>Teams: "
                    f"{' → '.join(prof.teams)}</div></div>", unsafe_allow_html=True)
        quick_card(r)

    has_bat = not prof.bat_by_season.empty and prof.bat_by_season.balls.sum() > 0
    has_bowl = not prof.bowl_by_season.empty and prof.bowl_by_season.balls.sum() > 0
    c1, c2 = st.columns(2)
    if has_bat:
        s = prof.bat_by_season
        fig = go.Figure()
        fig.add_bar(x=s.season, y=s.runs, name="Runs", marker_color=ui.ACCENT,
                    customdata=s[["balls", "avg", "inns"]], hovertemplate="%{x}: %{y} runs<br>%{customdata[0]} balls"
                    " · avg %{customdata[1]:.1f} · %{customdata[2]} inns<extra></extra>")
        fig.add_scatter(x=s.season, y=s.sr, name="Strike rate", yaxis="y2", mode="lines+markers",
                        line=dict(color="#e8590c", width=3))
        fig.update_layout(title="Batting by season", yaxis_title="Runs", height=340, legend=dict(orientation="h", y=-0.2),
                          yaxis2=dict(title="SR", overlaying="y", side="right", showgrid=False))
        c1.plotly_chart(fig, width="stretch")
    if has_bowl:
        s = prof.bowl_by_season
        fig = go.Figure()
        fig.add_bar(x=s.season, y=s.wkts, name="Wickets", marker_color="#2b9348",
                    customdata=s[["balls", "avg"]], hovertemplate="%{x}: %{y} wkts<br>%{customdata[0]} balls · avg "
                    "%{customdata[1]:.1f}<extra></extra>")
        fig.add_scatter(x=s.season, y=s.econ, name="Economy", yaxis="y2", mode="lines+markers",
                        line=dict(color="#c9184a", width=3))
        fig.update_layout(title="Bowling by season", yaxis_title="Wickets", height=340, legend=dict(orientation="h", y=-0.2),
                          yaxis2=dict(title="Economy", overlaying="y", side="right", showgrid=False))
        c2.plotly_chart(fig, width="stretch")

    st.subheader("By phase")
    c1, c2 = st.columns(2)
    if has_bat:
        ph = prof.bat_by_phase
        fig = px.bar(ph, x="phase", y="sr", text=ph.apply(lambda r: f"SR {r.sr:.0f}<br>{int(r.balls)}b", axis=1),
                     color="phase", color_discrete_sequence=["#0096c7", ui.ACCENT, "#e8590c"],
                     category_orders={"phase": ["Powerplay", "Middle", "Death"]}, title="Batting strike rate by phase")
        fig.update_layout(height=300, showlegend=False)
        c1.plotly_chart(fig, width="stretch")
        with c1:
            ui.show_table(ph[["phase", "inns", "runs", "balls", "outs", "avg", "sr", "dot_pct", "boundary_pct"]], "balls", 30)
    if has_bowl:
        ph = prof.bowl_by_phase
        fig = px.bar(ph, x="phase", y="econ", text=ph.apply(lambda r: f"{r.econ:.2f}<br>{int(r.wkts)}w", axis=1),
                     color="phase", color_discrete_sequence=["#0096c7", ui.ACCENT, "#e8590c"],
                     category_orders={"phase": ["Powerplay", "Middle", "Death"]}, title="Bowling economy by phase")
        fig.update_layout(height=300, showlegend=False)
        c2.plotly_chart(fig, width="stretch")
        with c2:
            ui.show_table(ph[["phase", "inns", "balls", "runs", "wkts", "econ", "sr", "dot_pct"]], "balls", 30)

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
        fig = px.pie(prof.dismissal_kinds, names="kind", values="count", hole=0.55, title="How they get out")
        fig.update_traces(textinfo="label+percent")
        fig.update_layout(height=330, showlegend=False)
        c1.plotly_chart(fig, width="stretch")
        c2.markdown("**Bowlers who dismiss them most**")
        with c2:
            ui.show_table(prof.dismissed_by, pretty_names=False)

# ----------------------------------------------------------------- Compare
with tabs[2]:
    opts = df.sort_values("impact_score", ascending=False).player.tolist()
    defaults = [p for p in ["V Kohli", "RG Sharma", "KL Rahul"] if p in opts]
    c1, c2 = st.columns([3, 1])
    sel = c1.multiselect("Players (2–4)", opts, default=defaults, max_selections=4, key="sc_cmp")
    kind = c2.segmented_control("Compare", ["Batting", "Bowling"], default="Batting", key="sc_cmp_kind") or "Batting"
    if len(sel) >= 2:
        cols = (["player", "role", "matches", "bat_inns", "bat_runs", "bat_balls", "bat_avg", "bat_sr",
                 "bat_boundary_pct", "bat_dot_pct", "bat_sr_powerplay", "bat_sr_death", "bat_s50", "bat_s100"]
                if kind == "Batting" else
                ["player", "role", "matches", "bowl_balls", "bowl_wkts", "bowl_econ", "bowl_avg", "bowl_sr",
                 "bowl_dot_pct", "bowl_econ_powerplay", "bowl_econ_death", "bowl_hauls_4w", "bowl_hauls_5w"])
        sample = "bat_balls" if kind == "Batting" else "bowl_balls"
        metrics, min_col, min_v = (BAT_RADAR, "bat_balls", 300) if kind == "Batting" else (BOWL_RADAR, "bowl_balls", 300)
        rp = radar_percentiles(df, sel, metrics, min_col, min_v)
        fig = go.Figure()
        for i, p_ in enumerate(sel):
            d = rp[rp.player == p_]
            labels = [ui.PRETTY.get(m_, m_) for m_ in d.metric]
            fig.add_trace(go.Scatterpolar(r=list(d.percentile) + [d.percentile.iloc[0]], theta=labels + [labels[0]],
                                          name=p_, fill="toself", opacity=0.45,
                                          line=dict(width=2.5, color=ui.PALETTE[i % len(ui.PALETTE)]),
                                          customdata=list(d.value) + [d.value.iloc[0]],
                                          hovertemplate="%{theta}: %{r:.0f}th pct (value %{customdata:.1f})<extra>" + p_ + "</extra>"))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], showticklabels=False), bgcolor="rgba(0,0,0,0)"),
                          height=470, title=f"Percentile vs players with ≥{min_v} {min_col.replace('_', ' ')} (current filters)",
                          legend=dict(orientation="h"))
        c1, c2 = st.columns([1, 1])
        c1.plotly_chart(fig, width="stretch")
        with c2:
            ui.show_table(df[df.player.isin(sel)][cols], sample)
            st.caption("Radar: higher is always better (economy, strike rate conceded and dot % faced are inverted).")
        sub = t["balls"]
        trend = []
        for p_ in sel:
            pb = sub[sub.batter == p_] if kind == "Batting" else sub[sub.bowler == p_]
            g = batting_summary_by(pb, "season") if kind == "Batting" else bowling_summary_by(pb, "season")
            trend.append(g.assign(player=p_))
        tr = pd.concat(trend)
        y = "runs" if kind == "Batting" else "wkts"
        fig = px.line(tr, x="season", y=y, color="player", markers=True, title=f"{y.title()} per season",
                      color_discrete_sequence=ui.PALETTE)
        fig.update_layout(height=320, legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")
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
        bowl = c2.selectbox("Bowler (most balls faced first)", bowlers, key=f"bvb_bowl_{bat}")
        r = lookup(pairs, bat, bowl)
        ui.stat_cards([("Balls", r["balls"]), ("Runs", r["runs"]), ("Dismissals", r["outs"]),
                       ("Strike rate", f"{r['sr']:.1f}" if pd.notna(r["sr"]) else "–"),
                       ("Dot %", f"{r['dot_pct']:.0f}%" if pd.notna(r["dot_pct"]) else "–"),
                       ("4s / 6s", f"{r['fours']} / {r['sixes']}"), ("Matches", r["matches"])])
        if r["balls"] < 12:
            st.warning(f"Small sample: only {r['balls']} balls.")
        all_b = pairs[pairs.batter == bat].sort_values("balls", ascending=False)
        top = all_b[all_b.balls >= 12].head(25)
        if len(top):
            fig = px.scatter(top, x="balls", y="sr", size="balls", color="outs", hover_name="bowler",
                             color_continuous_scale="Reds", title=f"{bat} vs every bowler faced (≥12 balls)",
                             labels={"sr": "strike rate", "outs": "dismissals"})
            fig.add_hline(y=100 * all_b.runs.sum() / max(all_b.balls.sum(), 1), line_dash="dot",
                          annotation_text="career SR", line_color="#6b7280")
            fig.update_layout(height=380)
            st.plotly_chart(fig, width="stretch")
        st.markdown(f"**All bowlers {bat} has faced**")
        ui.show_table(all_b[["bowler", "balls", "runs", "outs", "sr", "dot_pct", "fours", "sixes"]], "balls", 12,
                      height=300, pretty_names=False)

# ----------------------------------------------------------------- Leaderboards
with tabs[4]:
    name = st.pills("Leaderboard", list(LEADERBOARDS), default=list(LEADERBOARDS)[0], key="sc_lb") or list(LEADERBOARDS)[0]
    lb = leaderboard(t, name, f)
    spec = LEADERBOARDS[name]
    st.caption(f"Minimum {spec['min_val']} {spec['min_col'].replace('_', ' ')} · uses the sidebar filters "
               "(the leaderboard sets its own phase / batting order).")
    if len(lb):
        top = lb.head(12).iloc[::-1]
        fig = go.Figure(go.Bar(x=top[spec["sort"]], y=top.player, orientation="h",
                               marker_color=[ui.team_color(x) for x in top.last_team],
                               text=[f"{v:.2f}" if isinstance(v, float) else v for v in top[spec["sort"]]],
                               textposition="outside"))
        fig.update_layout(height=420, title=f"{name} — top 12 (bar colour = current team)",
                          xaxis_title=ui.PRETTY.get(spec["sort"], spec["sort"]))
        st.plotly_chart(fig, width="stretch")
    ui.show_table(lb)
    ui.download(lb, "leaderboard.csv", "dl_lb")

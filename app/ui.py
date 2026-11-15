"""Shared Streamlit helpers: cached data access, filter widgets, theme and small visual components.

Pages only call src/ functions for logic; this module is presentation and caching only.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.mappings import DEFUNCT_FRANCHISES, FRANCHISE_NAME, TEAM_TO_FRANCHISE  # noqa: E402
from src.data.store import load_tables  # noqa: E402
from src.stats.filters import Filters  # noqa: E402

SMALL_SAMPLE_BALLS = 60
GREY = "color: #a0a7b4;"
ALL_VENUES = "All venues"

TEAM_COLORS = {
    "CSK": "#F9CD05", "MI": "#004BA0", "KKR": "#3A225D", "RCB": "#D1171B", "RR": "#EA1A85",
    "DC": "#17479E", "PBKS": "#DD1F2D", "SRH": "#F26522", "GT": "#1B2133", "LSG": "#2ABFCB",
    "DCG": "#5A6B7B", "KTK": "#7B4F9D", "PWI": "#2F9BE3", "GL": "#E04F16", "RPS": "#6F2DA8",
}
ACCENT = "#1f5fa8"
PALETTE = ["#1f5fa8", "#e8590c", "#2b9348", "#c9184a", "#7b2cbf", "#0096c7", "#f4a261", "#6c757d"]

# --------------------------------------------------------------------------- theme
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame, button, input, select, textarea {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.block-container {padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1420px;}
h1, h2, h3 {letter-spacing: -0.02em;}
h3 {margin-top: 0.4rem;}

/* sidebar */
[data-testid="stSidebar"] {background: linear-gradient(180deg, #0f2a4a 0%, #16365e 60%, #1b3f6b 100%);}
[data-testid="stSidebar"] * {color: #e8eef7;}
[data-testid="stSidebar"] [data-baseweb="select"] *, [data-testid="stSidebar"] input {color: #1f2937 !important;}
[data-testid="stSidebar"] [data-baseweb="tag"] {background: #ffd166 !important;}
[data-testid="stSidebar"] [data-baseweb="tag"] * {color: #1f2937 !important;}
[data-testid="stSidebarNav"] a span {font-weight: 600;}

/* metric cards */
[data-testid="stMetric"] {
  background: #ffffff; border: 1px solid #e6ebf2; border-radius: 14px; padding: 12px 16px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 2px 8px rgba(16,24,40,.04);
}
[data-testid="stMetricLabel"] p {font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; color: #6b7280;}
[data-testid="stMetricValue"] {font-size: 1.55rem; font-weight: 700; color: #111827;}

/* tabs as pills */
.stTabs [data-baseweb="tab-list"] {gap: 6px; background: #f1f4f9; padding: 5px; border-radius: 12px;}
.stTabs [data-baseweb="tab"] {height: 40px; border-radius: 9px; padding: 0 16px; background: transparent;}
.stTabs [aria-selected="true"] {background: #ffffff; box-shadow: 0 1px 3px rgba(16,24,40,.12);}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

/* tables, expanders, containers */
[data-testid="stDataFrame"] {border: 1px solid #e6ebf2; border-radius: 12px; overflow: hidden;}
[data-testid="stExpander"] {border: 1px solid #e6ebf2; border-radius: 12px; background: #fbfcfe;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px;}

/* hero */
.hero {background: radial-gradient(1200px 300px at 0% 0%, #2a6fc9 0%, transparent 60%),
        linear-gradient(120deg, #0f2a4a 0%, #1f5fa8 55%, #e8590c 130%);
       color: #fff; border-radius: 18px; padding: 22px 26px; margin-bottom: 14px;
       box-shadow: 0 8px 24px rgba(15,42,74,.18);}
.hero h1 {color: #fff; font-size: 1.85rem; margin: 0; font-weight: 800;}
.hero p {color: #dbe7f7; margin: 6px 0 0 0; font-size: .98rem;}

/* chips, cards */
.chip {display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px;
       font-size:.80rem; font-weight:600; margin:2px 6px 2px 0; border:1px solid rgba(0,0,0,.06);}
.pill {display:inline-block; padding:3px 11px; border-radius:999px; background:#eef2f7; margin:2px 6px 2px 0;
       font-size:.82rem; color:#1f2937; font-weight:500;}
.card {background:#fff; border:1px solid #e6ebf2; border-radius:16px; padding:16px 18px;
       box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 4px 14px rgba(16,24,40,.05); margin-bottom: 12px;}
.card h4 {margin:0 0 6px 0; font-size:.82rem; text-transform:uppercase; letter-spacing:.05em; color:#6b7280;}
.statgrid {display:grid; grid-template-columns: repeat(auto-fit, minmax(150px,1fr)); gap:10px; margin: 4px 0 12px 0;}
.stat {background:#fff; border:1px solid #e6ebf2; border-radius:14px; padding:12px 14px;}
.stat .k {font-size:.74rem; text-transform:uppercase; letter-spacing:.05em; color:#6b7280;}
.stat .v {font-size:1.45rem; font-weight:750; color:#111827; line-height:1.25;}
.stat .s {font-size:.78rem; color:#8a93a3;}
.small-note {color: #8a93a3; font-size: 0.84rem;}
.alert {padding:9px 14px; border-left:4px solid #e8590c; background:#fff4e6; margin-bottom:6px; border-radius:8px;
        color:#7a2e0b; font-weight:500;}
.alert.good {border-color:#2b9348; background:#ecf8f0; color:#145c2c;}
.alert.bad {border-color:#c9184a; background:#fdecef; color:#7d0f2e;}

/* fixture card */
.fixture {display:grid; grid-template-columns: 1fr auto 1fr; align-items:center; gap:14px;
          background:#fff; border:1px solid #e6ebf2; border-radius:18px; padding:14px 18px; margin-bottom:12px;
          box-shadow: 0 2px 10px rgba(16,24,40,.05);}
.fixture .team {display:flex; align-items:center; gap:12px; font-weight:700; font-size:1.08rem;}
.fixture .team.right {justify-content:flex-end; text-align:right;}
.fixture .badge {width:46px; height:46px; border-radius:12px; display:flex; align-items:center; justify-content:center;
                 font-weight:800; font-size:.86rem; letter-spacing:.02em;}
.fixture .vs {text-align:center; color:#6b7280; font-size:.82rem;}
.fixture .vs b {display:block; font-size:1.25rem; color:#111827;}
.probbar {display:flex; height:12px; border-radius:999px; overflow:hidden; margin:6px 0 2px 0; background:#eef2f7;}
.probbar div {height:100%;}
.problabels {display:flex; justify-content:space-between; font-size:.82rem; font-weight:600; color:#374151;}

/* scoreboard */
.score {border-radius:18px; padding:16px 20px; color:#fff; margin-bottom:12px;
        box-shadow: 0 8px 24px rgba(15,42,74,.18);}
.score .top {display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:8px;}
.score .big {font-size:2.3rem; font-weight:800; letter-spacing:-0.02em;}
.score .ov {font-size:1.05rem; opacity:.85; margin-left:8px;}
.score .need {font-size:1.0rem; background:rgba(255,255,255,.14); padding:6px 12px; border-radius:10px;}
.score .row {display:flex; gap:22px; margin-top:8px; flex-wrap:wrap; font-size:.92rem; opacity:.95;}
.balls {display:flex; gap:6px; margin-top:10px; flex-wrap:wrap; align-items:center;}
.ball {min-width:30px; height:30px; border-radius:999px; display:flex; align-items:center; justify-content:center;
       font-size:.78rem; font-weight:700; background:rgba(255,255,255,.18); color:#fff; padding:0 6px;}
.ball.b4 {background:#2b9348;} .ball.b6 {background:#7b2cbf;} .ball.bw {background:#c9184a;}
.ball.bx {background:#f4a261; color:#1f2937;}
.freehit {display:inline-block; background:#ffd166; color:#1f2937; font-weight:800; padding:3px 10px;
          border-radius:8px; font-size:.8rem; margin-left:8px;}
</style>
"""


def _register_plotly_template() -> None:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family="Inter, system-ui, sans-serif", size=13, color="#1f2937"),
        colorway=PALETTE, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        title=dict(font=dict(size=15, color="#111827"), x=0.01, xanchor="left"),
        xaxis=dict(gridcolor="#eef1f6", zerolinecolor="#e3e8ef", linecolor="#e3e8ef"),
        yaxis=dict(gridcolor="#eef1f6", zerolinecolor="#e3e8ef", linecolor="#e3e8ef"),
        hoverlabel=dict(bgcolor="#0f2a4a", font=dict(color="#fff", family="Inter")),
        margin=dict(l=40, r=20, t=50, b=40), legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    pio.templates["ipl"] = t
    pio.templates.default = "plotly_white+ipl"


_register_plotly_template()


def page_setup(title: str, icon: str = "🏏", subtitle: str = "") -> None:
    st.set_page_config(page_title=f"{title} · IPL Assistant", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    hero(f"{icon} {title}", subtitle)


def hero(title: str, subtitle: str = "") -> None:
    sub = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    st.markdown(f"<div class='hero'><h1>{html.escape(title)}</h1>{sub}</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Loading IPL data…")
def tables() -> dict:
    return load_tables()


@st.cache_resource(show_spinner="Loading models…")
def models():
    from src.models.train import load_models
    return load_models()


# --------------------------------------------------------------------------- teams
def team_name(fid: str) -> str:
    return FRANCHISE_NAME.get(fid, fid)


def fid_of(team_name_: str) -> str:
    return TEAM_TO_FRANCHISE.get(team_name_, team_name_)


def team_color(fid: str) -> str:
    return TEAM_COLORS.get(fid, ACCENT)


def text_on(color: str) -> str:
    c = color.lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return "#111827" if (0.299 * r + 0.587 * g + 0.114 * b) > 165 else "#ffffff"


def team_chip(fid: str, label: str | None = None) -> str:
    c = team_color(fid)
    return (f"<span class='chip' style='background:{c};color:{text_on(c)}'>"
            f"{html.escape(label or fid)}</span>")


def franchise_options(active_only: bool = False) -> list[str]:
    fids = list(FRANCHISE_NAME)
    if active_only:
        fids = [f for f in fids if f not in DEFUNCT_FRANCHISES]
    return fids


def team_select(label: str, key: str, default: str | None = None, active_only: bool = True,
                container=None, exclude: str | None = None) -> str:
    c = container or st.sidebar
    opts = [f for f in franchise_options(active_only) if f != exclude]
    idx = opts.index(default) if default in opts else 0
    return c.selectbox(label, opts, index=idx, format_func=team_name, key=key)


def venue_select(label: str, venues, key: str, default: str | None = None, allow_all: bool = True,
                 container=None) -> str | None:
    """Single venue picker with an 'All venues' option (returns None for all)."""
    c = container or st.sidebar
    opts = ([ALL_VENUES] if allow_all else []) + sorted(venues)
    idx = opts.index(default) if default in opts else 0
    v = c.selectbox(label, opts, index=idx, key=key)
    return None if v == ALL_VENUES else v


def multiselect_all(label: str, options, key: str, format_func=str, container=None,
                    all_label: str | None = None) -> tuple:
    """Multiselect with an 'All' switch (on by default). Returns () when everything is selected."""
    c = container or st.sidebar
    options = list(options)
    all_on = c.toggle(all_label or f"All {label.lower()}", value=True, key=f"{key}_all")
    if all_on:
        return ()
    sel = c.multiselect(label, options, format_func=format_func, key=key,
                        placeholder=f"Choose {label.lower()}…")
    return tuple(sel)


def pct_n(p: float, n: int, digits: int = 0) -> str:
    if n == 0 or p is None or (isinstance(p, float) and np.isnan(p)):
        return f"– (n={n})"
    return f"{p:.{digits}f}% (n={n})"


def filters_sidebar(t: dict, key: str, show=("seasons", "teams", "opponents", "venues", "phases",
                                             "batting_order", "stage")) -> Filters:
    m = t["matches"]
    lo, hi = int(m.season.min()), int(m.season.max())
    sb = st.sidebar
    sb.markdown("### Filters")
    kw = {}
    if "seasons" in show:
        kw["seasons"] = sb.slider("Seasons", lo, hi, (lo, hi), key=f"{key}_seasons")
    if "teams" in show:
        kw["teams"] = multiselect_all("Teams", franchise_options(), f"{key}_teams", team_name,
                                      all_label="All teams (player's side)")
    if "opponents" in show:
        kw["opponents"] = multiselect_all("Opponents", franchise_options(), f"{key}_opp", team_name)
    if "venues" in show:
        kw["venues"] = multiselect_all("Venues", sorted(m.venue.unique()), f"{key}_venues")
    if "phases" in show:
        kw["phases"] = tuple(sb.multiselect("Phase", ["Powerplay", "Middle", "Death"], key=f"{key}_phases",
                                            placeholder="All phases"))
    if "batting_order" in show:
        bo = sb.segmented_control("Batting first / chasing", ["Any", "Batting first", "Chasing"], default="Any",
                                  key=f"{key}_bo") or "Any"
        kw["batting_order"] = {"Any": None, "Batting first": "bat_first", "Chasing": "chase"}[bo]
    if "stage" in show:
        stg = sb.segmented_control("Stage", ["Any", "League", "Playoff"], default="Any", key=f"{key}_stage") or "Any"
        kw["stage"] = None if stg == "Any" else stg
    return Filters(**kw)


# --------------------------------------------------------------------------- components
def stat_cards(items: list[tuple]) -> None:
    """items: (label, value, sub) tuples rendered as a responsive card grid."""
    cells = []
    for it in items:
        k, v = it[0], it[1]
        s = it[2] if len(it) > 2 and it[2] else ""
        cells.append(f"<div class='stat'><div class='k'>{html.escape(str(k))}</div>"
                     f"<div class='v'>{html.escape(str(v))}</div>"
                     + (f"<div class='s'>{html.escape(str(s))}</div>" if s else "") + "</div>")
    st.markdown("<div class='statgrid'>" + "".join(cells) + "</div>", unsafe_allow_html=True)


def prob_bar(p_a: float, fid_a: str, fid_b: str, label_a: str | None = None, label_b: str | None = None) -> str:
    ca, cb = team_color(fid_a), team_color(fid_b)
    if ca == cb:
        cb = "#9aa5b5"
    pa = max(0.0, min(1.0, float(p_a)))
    return (f"<div class='problabels'><span>{html.escape(label_a or fid_a)} {100 * pa:.0f}%</span>"
            f"<span>{100 * (1 - pa):.0f}% {html.escape(label_b or fid_b)}</span></div>"
            f"<div class='probbar'><div style='width:{100 * pa:.1f}%;background:{ca}'></div>"
            f"<div style='width:{100 * (1 - pa):.1f}%;background:{cb}'></div></div>")


def fixture_card(fid_a: str, fid_b: str, venue: str | None, date, p_a: float | None = None) -> None:
    def badge(f):
        c = team_color(f)
        return f"<div class='badge' style='background:{c};color:{text_on(c)}'>{html.escape(f)}</div>"
    bar = prob_bar(p_a, fid_a, fid_b) if p_a is not None else ""
    st.markdown(
        f"<div class='fixture'><div class='team'>{badge(fid_a)}<div>{html.escape(team_name(fid_a))}</div></div>"
        f"<div class='vs'><b>vs</b>{html.escape(venue or 'Any venue')}<br>{html.escape(str(date))}</div>"
        f"<div class='team right'><div>{html.escape(team_name(fid_b))}</div>{badge(fid_b)}</div></div>"
        + (f"<div class='card' style='padding:10px 16px'>{bar}"
           "<div class='small-note'>Pre-toss model (weak signal, see Win probability tab)</div></div>" if bar else ""),
        unsafe_allow_html=True)


def ball_chips(labels: list[str]) -> str:
    out = []
    for lb in labels:
        cls = "bw" if lb == "W" else "b6" if lb == "6" else "b4" if lb == "4" else \
            "bx" if any(x in lb for x in ("wd", "nb", "lb", "b")) and lb not in ("•",) else ""
        out.append(f"<span class='ball {cls}'>{html.escape(lb)}</span>")
    return "<div class='balls'>" + "".join(out) + "</div>"


def alert_box(message: str, level: str = "warning") -> None:
    cls = {"success": "good", "error": "bad"}.get(level, "")
    icon = {"success": "🎉", "error": "🚨"}.get(level, "⚠️")
    st.markdown(f"<div class='alert {cls}'>{icon} {html.escape(message)}</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- tables
PRETTY = {
    "bat_inns": "Inns", "bat_runs": "Runs", "bat_balls": "Balls", "bat_avg": "Avg", "bat_sr": "SR",
    "bat_fours": "4s", "bat_sixes": "6s", "bat_boundary_pct": "Boundary %", "bat_dot_pct": "Dot %",
    "bat_s30": "30s", "bat_s50": "50s", "bat_s100": "100s", "bat_hs": "HS", "bat_not_outs": "NO",
    "bat_balls_per_dismissal": "Balls/dismissal", "bat_sr_powerplay": "SR PP", "bat_sr_middle": "SR Mid",
    "bat_sr_death": "SR Death", "bat_usual_position": "Usual pos", "bat_avg_in_wins": "Avg (wins)",
    "bat_sr_in_wins": "SR (wins)", "bat_avg_in_losses": "Avg (losses)", "bat_sr_in_losses": "SR (losses)",
    "bat_out_caught": "Out ct", "bat_out_bowled": "Out bwd", "bat_out_lbw": "Out lbw",
    "bat_out_run_out": "Out ro", "bat_out_stumped": "Out st", "bat_bat_impact": "Bat impact /100b",
    "bowl_inns": "Inns", "bowl_overs": "Overs", "bowl_balls": "Balls", "bowl_wkts": "Wkts", "bowl_econ": "Econ",
    "bowl_avg": "Avg", "bowl_sr": "SR", "bowl_dot_pct": "Dot %", "bowl_boundary_pct": "Boundary %",
    "bowl_wides_per_over": "Wd/over", "bowl_noballs_per_over": "Nb/over", "bowl_econ_powerplay": "Econ PP",
    "bowl_wkts_powerplay": "Wkts PP", "bowl_econ_middle": "Econ Mid", "bowl_wkts_middle": "Wkts Mid",
    "bowl_econ_death": "Econ Death", "bowl_wkts_death": "Wkts Death", "bowl_hauls_3w": "3w", "bowl_hauls_4w": "4w",
    "bowl_hauls_5w": "5w", "bowl_best": "Best", "bowl_maidens": "Maidens", "bowl_wkt_caught": "Wkt ct",
    "bowl_wkt_bowled": "Wkt bwd", "bowl_wkt_lbw": "Wkt lbw", "bowl_wkt_stumped": "Wkt st",
    "bowl_bowl_impact": "Bowl impact /100b", "impact_score": "Impact /100b", "pom": "PoM", "win_pct": "Win % in XI",
    "last_team": "Team", "matches": "M", "role": "Role", "roles": "Roles", "player": "Player", "catches": "Ct",
    "run_outs": "RO", "stumpings": "St", "dismissals": "Dis", "total_balls": "Balls involved",
}


def pretty(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=lambda c: PRETTY.get(c, c.replace("_", " ")))


def styled(df: pd.DataFrame, sample_col: str | None = None, threshold: int = SMALL_SAMPLE_BALLS,
           digits: int = 1):
    """Round floats and grey out rows whose sample column is below threshold."""
    df = df.copy()
    fmt = {c: f"{{:.{digits}f}}" for c in df.columns if pd.api.types.is_float_dtype(df[c])}
    sty = df.style.format(fmt, na_rep="–")
    if sample_col and sample_col in df.columns:
        small = df[sample_col].fillna(0) < threshold
        sty = sty.apply(lambda r: [GREY if small.loc[r.name] else "" for _ in r], axis=1)
    return sty


def show_table(df: pd.DataFrame, sample_col: str | None = None, threshold: int = SMALL_SAMPLE_BALLS,
               height: int | None = None, pretty_names: bool = True, digits: int = 1, key: str | None = None,
               selectable: bool = False):
    """Render a table (optionally row-selectable). Returns the selection event when selectable."""
    view = pretty(df) if pretty_names else df
    sc = PRETTY.get(sample_col, sample_col.replace("_", " ")) if (pretty_names and sample_col) else sample_col
    if len(view.columns) != len(set(view.columns)):
        view, sc = df, sample_col
    kwargs = {"width": "stretch", "hide_index": True}
    if height:
        kwargs["height"] = height
    if selectable:
        kwargs.update(on_select="rerun", selection_mode="single-row", key=key)
    ev = st.dataframe(styled(view.reset_index(drop=True), sc, threshold, digits), **kwargs)
    if sample_col:
        st.caption(f"Grey rows: fewer than {threshold} {sample_col.replace('_', ' ')} (small sample).")
    return ev


def download(df: pd.DataFrame, name: str, key: str) -> None:
    st.download_button("⬇ Export CSV", df.to_csv(index=False).encode("utf-8"), file_name=name,
                       mime="text/csv", key=key)


def player_select(label: str, players, key: str, default: str | None = None, container=None):
    c = container or st
    players = sorted(players)
    idx = players.index(default) if default in players else 0
    return c.selectbox(label, players, index=idx, key=key)

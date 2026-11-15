"""Shared Streamlit helpers: cached data access, filters widgets, styling.

Pages only call src/ functions; this module just wires caching and presentation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.mappings import DEFUNCT_FRANCHISES, FRANCHISE_NAME  # noqa: E402
from src.data.store import load_tables  # noqa: E402
from src.stats.filters import Filters  # noqa: E402

SMALL_SAMPLE_BALLS = 60
GREY = "color: #9aa0a6;"

TEAM_COLORS = {
    "CSK": "#F9CD05", "MI": "#004BA0", "KKR": "#3A225D", "RCB": "#D1171B", "RR": "#EA1A85",
    "DC": "#17479E", "PBKS": "#DD1F2D", "SRH": "#F26522", "GT": "#1B2133", "LSG": "#2ABFCB",
    "DCG": "#5A6B7B", "KTK": "#7B4F9D", "PWI": "#2F9BE3", "GL": "#E04F16", "RPS": "#6F2DA8",
}

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
div[data-testid="stMetricValue"] {font-size: 1.6rem;}
.small-note {color: #8a8f98; font-size: 0.85rem;}
.pill {display:inline-block; padding:2px 10px; border-radius:12px; background:#eef2f7; margin:2px 4px 2px 0;
       font-size:0.85rem; color:#1f2937;}
.alert {padding:8px 12px; border-left:4px solid #e8590c; background:#fff4e6; margin-bottom:6px; border-radius:4px;
        color:#1f2937;}
</style>
"""


def page_setup(title: str, icon: str = "🏏") -> None:
    st.set_page_config(page_title=f"{title} · IPL Assistant", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(f"{icon} {title}")


@st.cache_resource(show_spinner="Loading IPL data…")
def tables() -> dict:
    return load_tables()


@st.cache_resource(show_spinner="Loading models…")
def models():
    from src.models.train import load_models
    return load_models()


def team_name(fid: str) -> str:
    return FRANCHISE_NAME.get(fid, fid)


def franchise_options(active_only: bool = False) -> list[str]:
    fids = list(FRANCHISE_NAME)
    if active_only:
        fids = [f for f in fids if f not in DEFUNCT_FRANCHISES]
    return fids


def team_select(label: str, key: str, default: str | None = None, active_only: bool = True) -> str:
    opts = franchise_options(active_only)
    idx = opts.index(default) if default in opts else 0
    return st.selectbox(label, opts, index=idx, format_func=team_name, key=key)


def pct_n(p: float, n: int, digits: int = 0) -> str:
    if n == 0 or p is None or (isinstance(p, float) and np.isnan(p)):
        return f"– (n={n})"
    return f"{p:.{digits}f}% (n={n})"


def filters_sidebar(t: dict, key: str, show=("seasons", "teams", "opponents", "venues", "phases",
                                             "batting_order", "stage")) -> Filters:
    m = t["matches"]
    lo, hi = int(m.season.min()), int(m.season.max())
    sb = st.sidebar
    sb.header("Filters")
    kw = {}
    if "seasons" in show:
        kw["seasons"] = sb.slider("Seasons", lo, hi, (lo, hi), key=f"{key}_seasons")
    if "teams" in show:
        kw["teams"] = tuple(sb.multiselect("Team (player's side)", franchise_options(), format_func=team_name,
                                           key=f"{key}_teams"))
    if "opponents" in show:
        kw["opponents"] = tuple(sb.multiselect("Opponent", franchise_options(), format_func=team_name,
                                               key=f"{key}_opp"))
    if "venues" in show:
        kw["venues"] = tuple(sb.multiselect("Venue", sorted(m.venue.unique()), key=f"{key}_venues"))
    if "phases" in show:
        kw["phases"] = tuple(sb.multiselect("Phase", ["Powerplay", "Middle", "Death"], key=f"{key}_phases"))
    if "batting_order" in show:
        bo = sb.radio("Batting first / chasing", ["Any", "Batting first", "Chasing"], horizontal=True,
                      key=f"{key}_bo")
        kw["batting_order"] = {"Any": None, "Batting first": "bat_first", "Chasing": "chase"}[bo]
    if "stage" in show:
        stg = sb.radio("Stage", ["Any", "League", "Playoff"], horizontal=True, key=f"{key}_stage")
        kw["stage"] = None if stg == "Any" else stg
    return Filters(**kw)


PRETTY = {
    "bat_inns": "Inns", "bat_runs": "Runs", "bat_balls": "Balls", "bat_avg": "Avg", "bat_sr": "SR",
    "bat_fours": "4s", "bat_sixes": "6s", "bat_boundary_pct": "Boundary %", "bat_dot_pct": "Dot %",
    "bat_s30": "30s", "bat_s50": "50s", "bat_s100": "100s", "bat_hs": "HS",
    "bat_balls_per_dismissal": "Balls/dismissal", "bat_sr_powerplay": "SR PP", "bat_sr_middle": "SR Mid",
    "bat_sr_death": "SR Death", "bat_usual_position": "Usual pos", "bat_avg_in_wins": "Avg (wins)",
    "bat_sr_in_wins": "SR (wins)", "bat_avg_in_losses": "Avg (losses)", "bat_sr_in_losses": "SR (losses)",
    "bat_out_caught": "Out ct", "bat_out_bowled": "Out bwd", "bat_out_lbw": "Out lbw",
    "bat_out_run_out": "Out ro", "bat_out_stumped": "Out st", "bat_bat_impact": "Bat impact /100b",
    "bowl_inns": "Inns", "bowl_overs": "Overs", "bowl_balls": "Balls", "bowl_wkts": "Wkts", "bowl_econ": "Econ",
    "bowl_avg": "Avg", "bowl_sr": "SR", "bowl_dot_pct": "Dot %", "bowl_boundary_pct": "Boundary %",
    "bowl_wides_per_over": "Wd/over", "bowl_noballs_per_over": "Nb/over", "bowl_econ_powerplay": "Econ PP",
    "bowl_wkts_powerplay": "Wkts PP", "bowl_econ_middle": "Econ Mid", "bowl_wkts_middle": "Wkts Mid",
    "bowl_econ_death": "Econ Death", "bowl_wkts_death": "Wkts Death", "bowl_hauls_3w": "3w", "bowl_hauls_4w": "4w+",
    "bowl_best": "Best", "bowl_maidens": "Maidens", "bowl_wkt_caught": "Wkt ct", "bowl_wkt_bowled": "Wkt bwd",
    "bowl_wkt_lbw": "Wkt lbw", "bowl_wkt_stumped": "Wkt st", "bowl_bowl_impact": "Bowl impact /100b",
    "impact_score": "Impact /100b", "pom": "PoM", "win_pct": "Win % in XI", "last_team": "Team",
    "matches": "M", "role": "Role", "roles": "Roles", "player": "Player", "catches": "Ct", "run_outs": "RO",
    "stumpings": "St", "dismissals": "Dis",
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
               height: int | None = None, pretty_names: bool = True, digits: int = 1, key: str | None = None):
    view = pretty(df) if pretty_names else df
    sc = PRETTY.get(sample_col, sample_col) if (pretty_names and sample_col) else sample_col
    if len(view.columns) != len(set(view.columns)):
        view = df  # fall back to raw names if prettifying collided
        sc = sample_col
    kwargs = {"width": "stretch", "hide_index": True}
    if height:
        kwargs["height"] = height
    st.dataframe(styled(view, sc, threshold, digits), **kwargs)
    if sample_col:
        st.caption(f"Grey rows: fewer than {threshold} {sample_col.replace('_', ' ')} (small sample).")


def download(df: pd.DataFrame, name: str, key: str) -> None:
    st.download_button("⬇ Export CSV", df.to_csv(index=False).encode("utf-8"), file_name=name,
                       mime="text/csv", key=key)


def player_select(label: str, players, key: str, default: str | None = None):
    players = sorted(players)
    idx = players.index(default) if default in players else 0
    return st.selectbox(label, players, index=idx, key=key)

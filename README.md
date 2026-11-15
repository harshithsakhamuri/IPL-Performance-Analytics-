# IPL Team Analytics Assistant

A Streamlit app for an IPL team's management through a season: player scouting, pre-match
analysis, in-match suggestions and post-match feedback. Built on every IPL delivery, 2008–2022
(950 matches, 225,954 deliveries).

## Setup (Windows, PowerShell)

```powershell
git clone https://github.com/harshithsakhamuri/IPL-Performance-Analytics-.git
cd IPL-Performance-Analytics-
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process RemoteSigned
pip install -r requirements.txt
```

macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

> **pyarrow is pinned to 19.0.1** — on this machine Windows Smart App Control blocks the DLLs of
> newer pyarrow builds (26.x), which breaks parquet. Keep the pin unless you know the policy allows newer ones.

The raw data lives in `data/raw/` (`IPL_Matches_2008_2022.csv`, `IPL_Ball_by_Ball_2008_2022.csv`).

## Run

```powershell
streamlit run app/Home.py
```

Run it from the project root. On first start the app builds `data/processed/*.parquet`
(~2 s) and, if `models/` is empty, trains the models (~1–2 min). Both are cached afterwards.

## Rebuild data and models

```powershell
python -m src.data.clean          # raw -> cleaned parquet, prints the venue mapping
python -m src.data.store --rebuild # cleaned + derived tables (impact values, innings, matchups, roles)
python -m src.models.train         # trains, evaluates (time-based split) and saves models + metrics.json
```

## Tests

```powershell
python -m pytest -q
```

Covers the required checks (2022 Final RR 130/9, GT 133/3, Buttler 39 off 35; ≤120 legal balls per
innings; ≤4 overs per bowler; no unmapped venue/team duplicates; feature builders use only data from
before the match), plus stats against official career totals, model behaviour, engines, and a headless
render of every page.

## Project layout

```
IPL-Performance-Analytics-/
  data/raw/            source CSVs (+ optional player_info.csv, extra/, cricsheet/)
  data/processed/      parquet outputs and venue_mapping.csv
  src/data/            load.py (raw + appended sources), clean.py (cleaning rules), mappings.py,
                       store.py (single entry point: load_tables()), player_info.py
  src/stats/           batting, bowling, fielding, team, venue, matchups, players (roles),
                       impact (par model), explorer (Module 1), scorecard (Module 4)
  src/models/          prematch.py, win_prob.py, score_proj.py, match_wp.py, train.py
  src/engine/          xi_recommender, bowler_suggest, batting_order, alerts, match_state,
                       review (decision review), season (playoff simulation)
  app/Home.py, app/pages/1_Scouting … 5_Season, app/ui.py (caching + presentation only)
  models/              trained models + metrics.json
  tests/
```

The UI only calls `src/` functions; all logic is pure and testable.

## Modules

| Page | What it does |
|---|---|
| **Scouting** | Explorer table (season range, team, opponent, venue, phase, batting first/chasing, league/playoff, role, minimum balls, active only; CSV export), player profile, compare 2–4 players with radar, batter-vs-bowler lookup, leaderboards. |
| **Pre-match** | Head-to-head (overall / venue / last N seasons), venue intelligence, toss recommendation with sample sizes, batter-vs-bowler grid for both XIs with strong/weak flags, opposition scouting (likely XI, key players, dismissal patterns, phase strengths), playing-XI recommender with reasons, pre-toss win probability with calibration. |
| **In-match** | Replay any match ball by ball, or enter balls live. Win probability, projected score with range, chase tracker vs successful chases at the venue, next-over bowler (top 3 with reasons), batting-order suggestion, alerts. |
| **Post-match** | Batting/bowling cards, fall of wickets, extras, Manhattan and worm, player ratings vs par, turning points (biggest win-probability swings), decision review (toss, bowling changes, XI). |
| **Season** | Points table and NRR at any date, points progression, player form, Monte Carlo playoff odds. |

## Key definitions

- **Cleaning**: seasons → years (2007/08→2008, 2009/10→2010, 2020/21→2020); `franchise_id` merges
  renamed teams; 49 venue names → 33 grounds; cities filled from venue; Super Overs stored separately;
  `legal_ball`, `ball_faced`, `bowler_runs` (byes/leg-byes/penalties not charged), `bowler_wicket`,
  `phase` (0–5 / 6–14 / 15–19), boundaries respecting `non_boundary`, batting position by first
  appearance, keeper = made a stumping.
- **7-ball overs**: the raw data has 15 genuine 7-ball overs (umpire miscounts). The deliveries are kept,
  and the 7th legal ball is flagged `excess_ball`; the 120-ball / 24-ball checks exclude flagged balls.
- **Par / impact**: for each season × phase, league runs and dismissals per ball. A player's value is
  runs above par (batting) or runs saved vs par (bowling), with a wicket worth 10 runs.
  Impact = value per 100 balls. Engines that work "as of" a date recompute par from earlier data only.
- **Roles** (from each player's last 3 seasons): median batting position → opener (≤2), top order (≤3.5),
  middle order (≤5.5), finisher (≤7.5); ≥12 balls bowled per match → bowler (all-rounder if they also bat
  in the top 7 and face ≥8 balls/match); keeper = stumping in the window or ≥3 career stumpings.
- **Small samples**: tables grey out rows below a sample threshold; percentages show `n`.

## Models (time-based split: train ≤ 2019, test 2020–2022)

| Model | Approach | Test result (see `models/metrics.json`) |
|---|---|---|
| Second-innings win probability | Logistic regression vs monotonic gradient boosting (+ isotonic); chosen on 2019 validation | Logistic chosen: AUC 0.886, log-loss 0.421 (GBM 0.867 / 0.452) |
| First-innings projected score | Gradient boosting mean + split-conformal 10–90% range | MAE 16.1 runs (naive run-rate projection 29.1); range covers 81% |
| Pre-toss win probability | Symmetric logistic regression on Elo, venue record, home flag (subset chosen on 2017–19 validation) | Accuracy 49.5%, log-loss 0.704 — no better than a coin flip |

Every feature uses only matches dated strictly before the match (same-day matches don't see each other).
`tests/test_models.py` checks this by corrupting future results and confirming the features don't change.

The **pre-match model is weak**: IPL results before the toss are close to random, and 2020–22 brought
UAE seasons, bio-bubble venues (so home advantage disappeared) and two new teams. The app shows it as a
mild prior with its evaluation next to it.

## Extending the data

- **Newer seasons**: download Cricsheet's IPL JSON (`ipl_json.zip`), unzip the match files into
  `data/raw/cricsheet/`, and rerun `python -m src.data.store --rebuild` and `python -m src.models.train`.
  Or drop CSVs with the same schema into `data/raw/extra/` (files with "match" / "ball" in the name).
  Match IDs already loaded are skipped. New team or venue names trigger a warning. Add them to
  `src/data/mappings.py` (e.g. "Royal Challengers Bengaluru" is already mapped to RCB).
- **Player info**: add `data/raw/player_info.csv` with columns
  `player, nationality, role, bat_hand, bowl_type, price` (names as in the ball-by-ball data). This turns
  on the max-4 overseas rule in the XI recommender and pace/spin filters in the explorer.

## Known limitations

- Nationality, age, batting hand, bowling type and price aren't in the source data (see player_info.csv).
- The "squad" in post-match XI review is approximated by everyone who played for the franchise that season.
- NRR treats all-out innings as 20 overs and doesn't apply D/L-revised overs.
- The keeper flag relies on stumpings, so a keeper who never made a stumping isn't detected
  (override this in the XI recommender for new players).

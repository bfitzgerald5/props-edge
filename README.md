# props-edge

A starter framework for finding +EV NBA player-prop bets against DraftKings lines.
NBA points is fully implemented end-to-end; NFL/MLB follow the same pattern (swap the
feature builder and the count distribution).

Design philosophy, in one line: **the model is the easy part — data quality and beating
the closing line are what make this profitable.** Realistic edges are small, main markets
are efficient, and books limit winners fast. Treat this as a research harness.

## The pipeline (5 layers)

```
  1. INGEST      DraftKings prop lines (odds aggregator API)      -+
                 + advanced stats (nba_api, pbpstats, etc.)        |
  2. STORE       Postgres: line snapshots (time series) + logs     |
  3. MODEL       Predict the FULL DISTRIBUTION of the stat,        |
                 not a point estimate  ->  P(over the line)        |
  4. EDGE        Devig the DK price -> fair prob. edge = model-fair |
  5. SIZE        Fractional Kelly on the edge, with caps          -+
       |
     BACKTEST    Point-in-time, judged on Closing Line Value (CLV)
```

## Real data (MLB, no API key)

`src/data/mlb_live.py` pulls **real** pitcher stats from the free MLB Stats API
(`statsapi.mlb.com`) — verified live — and maps them into the model's `RAW_SCHEMA`.
A real fixture (Gerrit Cole's 2024 log, pulled from statsapi) is bundled so the demo
runs offline and reproducibly:

```
python scripts/demo_mlb_real.py                       # real fixture
python scripts/demo_mlb_real.py --live Cole Gerrit 2024   # live pull (needs network)
```

It ingests real starts, builds real leakage-safe features, and projects strikeouts +
P(over) per start with the Negative Binomial model. It stops short of grading bets on
purpose: that needs real prop **lines**, which come from a paid odds feed and get
joined on `(game_date, pitcher)`. Everything up to the line is real today. For advanced
whiff/expected metrics, layer Baseball Savant (Statcast) on top of statsapi's core
counting stats. NFL uses nflverse the same way; NBA needs Basketball-Reference/a mirror
because the official `stats.nba.com` endpoint blocks non-browser traffic.

## Forward-collect your own lines (free)

Historical player-prop lines aren't free, but you can bank your own starting today:

```
python scripts/demo_collect_selftest.py            # offline proof (no key/network)
export ODDS_API_KEY=...                             # props need Odds API Business tier
python -m src.collect.collect_props --out data/lines/mlb_strikeout_snapshots.csv
```

`src/collect/collect_props.py` snapshots today's MLB strikeout props (The Odds API, or
the unofficial free DraftKings JSON via `--provider draftkings --dk-url ...`) and appends
them. `to_lines_schema()` reduces the day's snapshots to one row per prop with the OPEN
line/odds (what you'd act on) and the CLOSING odds (for CLV) — the table `join_lines()`
feeds the model + grade step. Run it a few times through the day to capture the close.

Schedule it daily on your machine — cron: `0 12,23 * * * cd /path && ODDS_API_KEY=... python -m src.collect.collect_props`
(noon + late capture), or Windows Task Scheduler. Over a few weeks you own a real,
timestamped lines history to backtest on — the free alternative to buying odds data.

Same-day you can already compare: model line vs today's collected line -> flag bets.
Grading (did it hit) happens after games, by pulling actual strikeouts from statsapi.

## After the games: grade + running ledger

```
python scripts/grade_today.py        # flag -> settle vs REAL strikeouts -> scoreboard
```

`src/grade.py` settles each flagged bet against the real strikeout total (statsapi live,
or a game-log fixture offline), writes a persistent ledger, and reports the running
**win% with a 95% CI, unit ROI, and CLV**. `pipeline.flag_prop_bets()` produces the
pending-bet ledger (model line vs posted line). The offline demo grades on real
strikeouts (win% is placeholder-driven only because the example *odds* are placeholders;
point it at collected real lines and the scoreboard is real).

## Real MLB: train on many pitchers, then grade against lines

```
python scripts/demo_mlb_train.py    # train MLBStrikeoutsModel on REAL 3-pitcher data
python scripts/demo_grade_stub.py   # model line vs posted line -> win% + ROI + CLV
```

- `data/fixtures/pitchers_2024.csv` — real 2024 game logs (Cole, Skubal, Wheeler; 80
  starts) pulled from statsapi. `mlb_live.build_pitcher_dataset(ids, season)` scales this
  to a full roster (`fetch_active_pitchers` returns every starter's id) on a networked
  machine.
- `data/fixtures/mlb_pitcher_whiff_2024.csv` — REAL Baseball Savant whiff% (verified
  live). `mlb_savant.attach_whiff()` joins it in as the `whiff_pct` feature (replacing
  the old swing-strike proxy); `fetch_whiff_leaderboard(year)` pulls it live. In the
  real training run whiff% is the model's top positive driver.
- PER-START whiff (pitch-level, updates game-to-game): `mlb_savant.fetch_pitcher_per_start_whiff()`
  computes it from statsapi play-by-play pitch codes (free/no key; verified on real
  pitches), or `fetch_pitcher_statcast_per_start()` from Statcast via pybaseball. Feed
  it through `attach_whiff_per_start()`; `build_features` turns whiff into a leakage-safe
  trailing mean, so per-start whiff moves the projection start to start.
- `src/data/lines.py` — the LINES seam. Fill `LINES_SCHEMA` from your odds feed and
  `join_lines()` merges it to features on `(game_date, player)`. `demo_grade_stub.py`
  runs the whole model-line-vs-posted-line method — flag, grade vs real outcomes, win%
  with a confidence interval, unit ROI, CLV — using EXAMPLE placeholder odds. Swap in a
  real feed and the same code produces real results.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Full pipeline end-to-end on synthetic data - no API keys needed.
python scripts/demo_synthetic.py
```

The demo generates a fake season, trains the points model, computes edges, sizes bets
with fractional Kelly, simulates outcomes, and prints ROI + CLV. It proves the wiring
before you plug in real data.

## Going live

1. Get an odds API key (see SPEC for provider tiers); copy `config.example.yaml` -> `config.yaml`.
2. Implement the two `TODO` fetch functions in `src/ingest/odds_api.py` and `src/data/nba_stats.py`.
3. Create the DB: `psql -f db/schema.sql`.
4. Schedule `src/pipeline.py` through the day to capture line movement and the CLOSING line.

## Layout

```
src/devig.py               odds<->prob conversions, vig removal (proportional + Shin)
src/kelly.py               fractional Kelly sizing with caps
src/ingest/odds_api.py     DraftKings line ingestion (provider client stub)
src/models/distributions.py shared Negative Binomial + Log-normal (no scipy)
src/models/nba_points.py   NBA points: LightGBM mean + Negative Binomial -> P(over)
src/models/nfl_yards.py    NFL yards: LightGBM mean + Log-normal -> P(over)
src/models/mlb_strikeouts.py MLB pitcher Ks: LightGBM mean + Negative Binomial -> P(over)
src/data/nba_stats.py      NBA feature builder (minutes/usage/pace/opponent) stub
src/data/nfl_stats.py      NFL feature builder (snaps/targets/air yards/game script)
src/data/mlb_stats.py      MLB feature builder (proj batters faced/K rate/opp lineup)
src/backtest/clv.py        CLV + ROI backtest harness
src/pipeline.py            glue: ingest -> features -> predict -> edge -> size
scripts/demo_synthetic.py  runnable end-to-end example (no keys)
db/schema.sql              line snapshots, game logs, predictions, bets
tests/                     unit tests for devig + kelly
```

## Three sports, one skeleton

Each sport keeps the same `predict_mean` + distribution + `predict_prob_over` shape;
only the features and the distribution change:

| Sport | Model | Prop | Distribution | Opportunity driver |
|---|---|---|---|---|
| NBA | `nba_points` | points | Negative Binomial | projected minutes x usage x pace |
| NFL | `nfl_yards` | rec/rush/pass yards | Log-normal | snaps, targets, air-yard share, game script (spread/total) |
| MLB | `mlb_strikeouts` | pitcher Ks | Negative Binomial | projected batters faced x K skill vs opp lineup |

The feature builders in `src/data/*` compute their FEATURES from a documented raw
DataFrame (see each file's `RAW_SCHEMA`) with trailing stats shifted one game to
prevent leakage; each ships a `load_raw_*` adapter stub to wire to the live source
(nba_api / nfl_data_py / pybaseball).

## Walk-forward backtests

Three runnable demos (no keys) exercise the whole pipeline on synthetic seasons that
carry a known ground truth, so you can see the intended CLV-positive pattern:

```
python scripts/demo_synthetic.py       # NBA points, single slate
python scripts/demo_nfl_backtest.py    # NFL yards, walk-forward by week
python scripts/demo_mlb_backtest.py    # MLB strikeouts, walk-forward by game-day
python scripts/demo_model_quality.py nfl   # LightGBM vs linear, calibration
python scripts/demo_model_quality.py mlb
```

## Model quality (calibration)

For betting, calibrated PROBABILITIES matter, not point accuracy: when the model says
62%, those bets should hit ~62%. `src/backtest/calibration.py` measures this with
Brier score, log-loss, expected calibration error, and a reliability table.
`demo_model_quality.py` trains the LightGBM model against the linear fallback
(`Model(force_linear=True)`) on the same season and prints them side by side, so you
can see the boosted tree's calibration edge directly (the synthetic matchup effect is
nonlinear, which linear regression can't fully capture). Always calibration-check a
model before trusting its edges — a miscalibrated model invents edges that aren't there.

## Calibration gate (only bet a calibrated model)

`run_walkforward(..., calibration_gate=True, max_ece=0.05)` turns the calibration check
into a live safety brake. As the walk-forward proceeds it accumulates each period's
out-of-sample (probability, outcome) pairs, and before betting a period it requires the
trailing-window ECE to be at or below `max_ece` (with a minimum sample count). A model
that isn't calibrated on recent games simply doesn't bet. In the demos this benches the
NFL linear model entirely (ECE ~0.09) while the better-calibrated MLB linear model
passes most periods — and gating actually *raises* its ROI by dropping the noisy early
season. The returned frame reports `.attrs["periods_bet"]` and
`.attrs["periods_skipped_calibration"]`.

## Recalibration (correct a model so it clears the gate)

`run_walkforward(..., recalibrate="isotonic")` (or `"platt"`) fits a monotone
probability map on the trailing window of RAW out-of-sample predictions and applies it
to the current period before edge/gate — the standard way to fix miscalibration without
retraining. `src/models/recalibration.py` implements both dependency-free: **isotonic**
(Pool-Adjacent-Violators step map, flexible, needs a few hundred samples) and **Platt**
(1-parameter logistic in logit space, stable on small samples). Both are monotone, so
ranking and relative edges are preserved — only probability *levels* move. In the NFL
demo, isotonic recalibration turns the benched linear model (0 bets) into one that
clears the gate and bets at positive CLV; Platt can't fix that particular non-sigmoid
miscalibration, which is a useful illustration of when to reach for which.

The walk-forward harness (`src/backtest/walkforward.py`) trains only on prior periods
and bets the current one — no leakage. The synthetic markets model a realistic edge:
the book prices mostly off recent production and is slow to fully bake in the matchup
(opponent/park/game-script), which the model prices, so it earns positive CLV on
extreme matchups. Note: without `lightgbm` installed the models fall back to a linear
baseline (the demos still show positive CLV; lightgbm makes them sharper).

## Live data adapter

Two live adapters are implemented and return the `RAW_SCHEMA` for `build_features()`:

- `src/data/nfl_stats.load_raw_weekly()` — `nfl_data_py` (weekly stats + snap counts +
  schedule). Needs `pip install nfl_data_py`; pass your odds feed's per-team-week
  `team_implied_total`/`spread` and an opponent pass-defense table.
- `src/data/mlb_stats.load_raw_starts()` — `pybaseball` Statcast, aggregated pitch-level
  to one row per start (batters faced, K, swinging strikes). Needs `pip install
  pybaseball`; pass park factors and the opposing lineup's K%/contact per game.

- `src/data/nba_stats.load_raw_gamelogs()` — `nba_api` (player game logs + team
  advanced PACE/DEF_RATING). Needs `pip install nba_api`. Builds proj-minutes, a usage
  proxy, and trailing scoring rate; attach live game lines to bet.

All three need network access and couldn't be executed in this build environment, so
give each a smoke test after installing its package. The offline `build_features` for
every sport is unit-tested in `tests/test_features_smoke.py`.

## The one metric that matters

Win rate over a backtest lies to you (variance + overfit). **Closing Line Value** does not:
did your bets consistently get a better number than the market's close? Positive CLV is the
leading indicator of long-term profit. `src/backtest/clv.py` computes it.

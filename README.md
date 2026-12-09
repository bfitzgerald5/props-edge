# props-edge

Can a model beat DraftKings on player props? This repo prices **NFL receiving yards**
and **MLB pitcher strikeouts** against real DraftKings lines, with leakage-free
walk-forward backtests and a live forward test.

**Final strategy (v1b, NFL):** a market-informed LightGBM model that starts from
DraftKings' devigged price and learns only the corrections past data supports; it bets
**unders only** at a 3-20% edge. Backtest 2023-2026: 1,875 bets, 55.4% wins (95% CI
53.1-57.6%), **+5.0% ROI** (break-even at -110 = 52.4%). Now being forward-tested on new
games. Full numbers: [`results/RESULTS_SUMMARY.md`](results/RESULTS_SUMMARY.md); every
version tried: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
setx ODDS_API_KEY "your-key"    # once; open a new terminal afterwards
```

Run every command below from this folder (the one that contains `src/`).

## NFL receiving yards

**Forward test (live, weekly)** - bet ~24 h before kickoff, like the backtest:

```bash
python -m src.collect.collect_props --sport nfl              # pull today's DraftKings lines
python scripts/nfl_today_live.py --date 2026-12-03           # Thu: only the TNF game
python scripts/nfl_today_live.py                             # Sat: all remaining games
python scripts/nfl_settle_forward.py                         # Tue/Wed: grade + scoreboard
```

`nfl_today_live.py` uses v1b by default (`--model s1` = the original stats model).
Run it once per slate; re-running the same day overwrites that day's log.

**Backtests**

```bash
python -m src.collect.odds_history --sport nfl --seasons 2026 --weeks 12 --dry-run   # cost check
python -m src.collect.odds_history --sport nfl --seasons 2026 --weeks 12             # buy history
python scripts/nfl_backtest_real.py --lines data/lines/nfl_receiving_yards_history.csv --skip-part-a   # S1
python scripts/market_informed_backtest.py --sport nfl --lines data/lines/nfl_receiving_yards_history.csv --version v1b
```

`--version`: `v1` market-informed, `v2` + recency weighting, `v1b` unders only (final),
`v1c` unders at the closing price.

## MLB pitcher strikeouts

```bash
python -m src.collect.collect_props --sport mlb              # forward test (in season)
python scripts/mlb_today_live.py
python scripts/mlb_settle_forward.py

python scripts/mlb_backtest_real.py --lines data/lines/mlb_strikeouts_history.csv                                    # S1
python scripts/market_informed_backtest.py --sport mlb --lines data/lines/mlb_strikeouts_history.csv --no-per-start-whiff --version v1
```

## Results and tests

```bash
python scripts/build_results_summary.py     # rebuild every table in results/ from the logs
python tests/run_all.py                     # all tests incl. 9 leakage tests (no pytest needed)
```

## Paper

The final paper's LaTeX source is in [`paper/`](paper/) (Oxy CS comps template).
Build it with `cd paper && make` (needs `latexmk` + `biber`), or upload the `paper/` folder
to Overleaf. Figures are rebuilt from `results/` with `python scripts/make_paper_figures.py`
(needs matplotlib). Exact package versions: `pip install -r requirements-lock.txt`.

## Where everything is

```
src/                      the library
  collect/                collect_props.py (live lines), odds_history.py (purchased history)
  data/                   nfl_live.py, nfl_stats.py, mlb_live.py, mlb_stats.py, mlb_savant.py
                          -> real stats + point-in-time features
  models/                 market_informed.py (v1/v1b), nfl_yards.py, mlb_strikeouts.py (S1)
  backtest/               walkforward.py (engine), datasets.py (stats x lines), report.py
  devig.py, kelly.py      fair probabilities (Shin) and stake sizing
scripts/                  everything you run (commands above)
  demos/                  offline demos on fixtures / synthetic data (no API key)
tests/                    run_all.py + leakage, devig, Kelly, calibration tests
data/
  lines/                  *_history.csv = purchased DraftKings lines
                          *_snapshots.csv = lines collected live by collect_props
  ledger/                 every prediction and bet, one row per prop
    nfl/backtest/           S1 backtest
    nfl/forward/v1b/        LIVE forward test of the final strategy
    nfl/forward/s1/         early forward test of the stats model
    mlb/backtest/           S1 backtest
    mlb/forward/            MLB forward test
    market_informed/v0..v2, v1b, v1c/   market-informed backtests (v0 = first run)
    demo/                   output of the offline demos
  fixtures/               small real datasets the demos and tests use
  cache/                  downloaded stats (not committed; rebuilt automatically)
results/                  summary tables (CSV) + RESULTS_SUMMARY.md
  raw_outputs/            full console printout of every backtest run
docs/                     EXPERIMENTS.md (version log), MODELING.md, SPEC.md (original design)
paper/                    final paper: document.tex, references.bib, figures/
db/schema.sql             optional Postgres schema (not required)
```

Log columns: every `*_predictions.csv` has the line, model probability, devigged market
probability, edge, decision (`bet`, `no_edge`, `side_excluded`, `over_cap`, ...), the
actual stat and the result. `*_bets.csv` / `pending_*.csv` hold only placed bets.

## Offline demos (no API key, no network)

```bash
python scripts/demos/demo_synthetic.py          # full pipeline on synthetic data
python scripts/demos/demo_mlb_real.py           # real Gerrit Cole 2024 fixture
python scripts/demos/demo_nfl_backtest.py       # walk-forward on synthetic NFL
python scripts/demos/demo_collect_selftest.py   # line collector self-test
```

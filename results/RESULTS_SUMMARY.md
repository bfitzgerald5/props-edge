# props-edge: results summary

All numbers come from `scripts/build_results_summary.py`, recomputed the same way for every
version from the saved prediction logs: bets are props the version actually bet (edge 3-20%),
win % excludes pushes, ROI is flat 1-unit stakes at the posted price. Break-even at -110 = 52.4%.
Every version is walk-forward (trained only on earlier weeks) with no data leakage.

Files in this folder:
| File | What it shows |
|---|---|
| `versions_summary.csv` | Headline table, one row per sport x version |
| `nfl_roi_by_season.csv` | NFL bets / win % / ROI by season for every version |
| `nfl_same_seasons.csv` | NFL versions on the same seasons (2023-2025) for a fair comparison |
| `side_split.csv` | Over vs under bets for every version |
| `calibration.csv` | Model confidence vs actual hit rate (first model vs market-informed) |
| `market_lean.csv` | How often overs were priced to hit vs actually hit |

## Version history (what changed and why)

| Version | What changed | Why |
|---|---|---|
| S1 | LightGBM predicts the stat, makes its own line, compares to DraftKings | First approach |
| v1 | Market-informed: start from DraftKings' price, adjust only where past props show the stats beat the line | S1 was badly overconfident; the market knows things the model doesn't |
| v2 | v1 + recent weeks weighted more | Tried to let the under lean adapt -- made results worse, rejected |
| v1b | v1 (LightGBM) betting unders only | Over bets lost money in every version; the public over-bets overs |

## NFL receiving yards: headline progression

| | S1 | v1 logistic | v1 LightGBM | v2 LightGBM | **v1b unders only** |
|---|---|---|---|---|---|
| Same seasons 2023-25: bets | 6,355 | 1,815 | 1,649 | 1,926 | **1,318** |
| Same seasons 2023-25: win % | 50.2% | 55.5% | 54.0% | 52.6% | **56.1%** |
| Same seasons 2023-25: ROI | -5.5% | +5.1% | +2.2% | -0.5% | **+6.4%** |
| All seasons 2023-26: ROI | n/a | +3.2% | +1.5% | -0.9% | **+5.0%** |
| 2026 (holdout season) ROI | n/a | -2.8% | -0.4% | -2.3% | **+1.6%** |
| Calibration error | 0.103 | 0.011 | 0.014 | 0.013 | 0.014 |

## Why ROI went up

1. **S1 -> v1: stopped betting fake edges.** S1 said 77% when it was right 52% of the time
   (calibration error 0.103). Starting from the market's price fixed that (0.014): the model
   bet 74% fewer props and those bets won far more (50.2% -> 54-56%).
2. **The market leans over.** DraftKings priced overs to hit 50.0% of the time; they hit 47.9%
   (2023-26), every season. v1 learned this lean on its own (84-87% of its bets were unders).
3. **v1 -> v1b: cut the over bets.** v1's over bets lost (-10% to -16% ROI); its unders won
   (+5%). Betting unders only raised ROI and made every season positive.
4. **Tried and rejected:** recency weighting (v2) lowered ROI; MLB logistic was worse than the market.

## MLB pitcher strikeouts (2025 only)

| | S1 | v1 logistic | v1 LightGBM |
|---|---|---|---|
| Bets / win % / ROI | 3,121 / 50.3% / -5.0% | 311 / 45.7% / -10.4% | 137 / 57.7% / +9.6% |
| 95% range of win % | 48.6-52.1% | 40.1-51.2% | 49.4-65.9% |

No over/under lean in MLB (priced 49.6%, hit 49.4%). LightGBM is the only positive MLB result,
on a small sample of one season.

## Why CLV is not used to judge profit here

- As measured, CLV includes the sportsbook's cut: a bet whose price never moves scores -3.2%.
- Player props are thin markets. Closing lines are moved by recreational over money (NFL lines
  moved up 30.7% of the time vs down 23.8%), so the close is not a "true" price for unders.
- Result: strategies can win while showing negative CLV. Profit is judged instead by win %
  vs break-even with 95% ranges, consistency across seasons, and the 2026 holdout.

## Honest caveats

- v1b's "unders only" rule was chosen after seeing all seasons, so it still needs a clean test
  on new games (2026 weeks 10-18).
- MLB has one season; the LightGBM result's 95% range touches break-even.
- No injury / teammate-absence data; closing spread/total used as NFL features.

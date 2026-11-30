# Experiment log

Every model version tested against REAL DraftKings lines, walk-forward, no leakage.
Break-even at -110 odds = 52.4%. "z" = out-of-sample log-loss improvement / its standard
error (z > ~2 = real evidence). Raw printouts are in `results/raw_outputs/*_output.txt` (`mi_*` without a version = the first, pre-v1 run); every
prop is logged under `data/ledger/` (see the README for the folder map).

Data: NFL receiving yards 11,179 props (2023 - 2026 wk 8; 2026 = holdout never used to
build anything before it was run). MLB strikeouts 4,703 props (2025).

## Version history

| Ver | Model | What changed | Output |
|---|---|---|---|
| S1 | Stats model (own line) | LightGBM projection -> distribution -> P(over) vs line | `nfl_backtest_output.txt`, `mlb_backtest_output.txt` |
| v1 | Market-informed | Starts at DraftKings' price; learns from past props which features beat the line | `mi_v1_nfl_output.txt`, `mi_v1_mlb_output.txt` |
| v2 | Market-informed + recency | Same as v1, recent weeks weighted more (half-life chosen on training holdout) | `mi_v2_nfl_output.txt`, `mi_v2_mlb_output.txt` |
| v1b | v1 boosted, unders only | Bet only unders at 3-20% edge, at the OPEN price | `mi_v1b_nfl_output.txt` |
| v1c | v1 boosted, unders only, at close | Same as v1b but bet the CLOSING line/price | `mi_v1c_nfl_output.txt` |

Every market-informed run is also compared with a **market + lean** baseline: the
market price plus one learned over/under shift. Player features only add value if
they beat it.

## S1 - stats model

| | NFL 2023-25 | MLB 2025 |
|---|---|---|
| Bets / win % / ROI | 6,355 / 50.2% / -5.0% | 3,121 / 50.3% / -5.3% |
| Brier model vs market | 0.267 vs 0.250 | 0.268 vs 0.248 |
| Calibration error | 0.103 | 0.106 |

No edge; model overconfident, adds ~0 information beyond the line.

## v1 vs v2 - NFL (bets at 3-20% edge, flat units)

| Season | v1 logistic | v2 logistic | v1 boosted | v2 boosted |
|---|---|---|---|---|
| 2023 | 220, 50.5%, -5.5% | 238, 51.3%, -4.1% | 190, 47.9%, -10.5% | 212, 47.2%, -11.8% |
| 2024 | 536, 52.1%, -1.5% | 682, 51.3%, -3.0% | 228, 52.2%, -1.2% | 376, 48.9%, -7.8% |
| 2025 | 1,059, 58.3%, +10.6% | 1,309, 57.2%, +8.5% | 1,231, 55.2%, +4.8% | 1,338, 54.5%, +3.4% |
| **2026 holdout** | **574, 51.2%, -2.8%** | **735, 52.1%, -1.5%** | **591, 52.5%, -0.4%** | **613, 51.5%, -2.3%** |
| All | 2,389, 54.5%, +3.2% | 2,964, 54.1%, +2.4% | 2,240, 53.6%, +1.5% | 2,539, 52.3%, -0.9% |
| Unders share | 87% | 87% | 84% | 82% |

Log-loss z, all seasons:

| | v1 vs market | v1 vs market+lean | v2 vs market | v2 vs market+lean |
|---|---|---|---|---|
| lean | **+2.86** | - | +2.07 | - |
| logistic | +1.49 | **-0.01** | +0.65 | -0.72 |
| boosted | +1.22 | -0.25 | +0.38 | -1.03 |

2026 holdout vs market+lean: v1 logistic -1.43, v2 logistic **-2.06**, v1 boosted -0.90,
v2 boosted -0.99.

**NFL takeaways**
- The under lean is real (lean beats the market, z = +2.86 in v1) but too small to bet
  profitably: v1 lean never clears 3% edge; v2 lean bets 1,398 unders at 52.4%, ROI -1.2%.
- Player features add **nothing** beyond the lean (logistic vs market+lean z = -0.01).
  The v1 profit was the lean riding an unusually under-heavy 2025.
- Recency weighting (v2) made results **worse** (2026 logistic now significantly
  worse than market+lean). v1 remains the better version; neither has an edge.

## v1 vs v2 - MLB 2025

| | v1 logistic | v2 logistic | v1 boosted | v2 boosted |
|---|---|---|---|---|
| Bets / win % / ROI | 311 / 45.7% / -10.4% | 324 / 45.4% / -11.4% | 137 / 57.7% (49.4-65.9) / +9.6% | 150 / 58.7% (50.8-66.5) / +11.4% |
| z vs market | **-2.43** | **-2.56** | +1.74 | +1.90 |
| z vs market+lean | -2.12 | -2.27 | +1.96 | +2.08 |
| Unders share | 66% | 64% | 56% | 57% |

(These MLB v1 numbers supersede the first MLB market-informed run, which used a
non-deterministic sort; v1 here is the deterministic re-run.)

**MLB takeaways**
- No over/under lean in MLB (lean ~= market).
- Logistic is significantly worse than the market (overfits).
- Boosted is the one candidate: borderline evidence (z ~= 2), bets split over/under (not
  a lean), but only ~140 bets in one season, the CI touches break-even, and it was
  chosen after looking at 2025. Needs an untouched test (e.g. MLB 2024 lines, never
  examined) before it counts.

## v1b vs v1c - NFL boosted, UNDER bets only, edge 3-20% (flat units)

Rule chosen AFTER looking at every season (incl. 2026), so all numbers below are
in-sample for the rule; it needs a frozen forward test (2026 week 10+) to count.
v1b bets the OPEN price (24h before kickoff); v1c bets the CLOSE (5 min before) to test
"public over money pushes lines up late, so unders are better bet late".

| Season | v1b open | v1c close |
|---|---|---|
| 2023 | 101, 55.4%, +3.8% | 85, 62.4%, +15.2% |
| 2024 | 159, 54.7%, +3.5% | 153, 48.4%, -9.0% |
| 2025 | 1,058, 56.4%, +7.1% | 991, 56.1%, +6.1% |
| 2026 | 557, 53.5%, +1.6% | 553, 53.7%, +1.6% |
| **All** | **1,875, 55.4% (53.1-57.6), +5.0%** | **1,782, 55.0% (52.7-57.3), +3.9%** |

Line movement check (all NFL props, open -> close): up 30.7%, down 23.8%, same 45.4%,
average +0.18 yds -- the late upward drift exists but is tiny. On unmoved props the
"CLV" of a bet is -3.2% from the vig alone; v1b unders average -2.8%, i.e. slightly
better than no movement.

**Takeaways**
- Betting unders at the close is NOT better (theory not confirmed); bet early (v1b).
- v1b is the best NFL strategy so far: positive every season, CI above break-even
  overall; ~54% / ~+2% excluding 2025. Selected post hoc -> freeze and forward test.

## Overall status
No version has a confirmed edge. Best open lead: MLB boosted market-informed model
(test on unseen MLB 2024). Most promising new information: other sportsbooks' lines
(DraftKings vs consensus), line movement, injuries/teammate absences.

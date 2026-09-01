# Player-Props Betting System — Architecture & Method Spec

Scope: NFL, NBA, and MLB player props, priced against DraftKings, with an edge found by
modeling each player's stat distribution from advanced metrics and comparing to the
market's vig-free price. This document is the "why" and the "how"; the accompanying
`props-edge/` repo is a runnable NBA-points reference implementation of it.

A note to set expectations before anything else. Main player-prop markets are reasonably
efficient and DraftKings' core numbers are sharp; realistic edges are small and mostly
live in less-liquid props, alternate lines, and stale numbers right after news. Books
also limit or ban consistent winners quickly, which caps how much any edge can scale.
The modeling below is necessary but not the hard part — data quality and beating the
closing line are what separate a profitable system from an overfit backtest.

## 1. System overview

The system is five layers plus a validation loop:

1. Ingest — pull DraftKings prop lines on a schedule, and pull advanced stats per sport.
2. Store — keep every line snapshot (a time series) plus realized player results.
3. Model — predict the full distribution of each stat, then read off P(over the line).
4. Edge — remove the vig from DraftKings' price to get a fair probability, and compare.
5. Size — stake with fractional Kelly, subject to hard caps.

The validation loop backtests strictly on point-in-time data and judges itself primarily
on Closing Line Value, not on backtest ROI.

## 2. Data ingestion

### DraftKings lines

DraftKings has no official public props API. There are two realistic paths. The first is
scraping DraftKings' internal JSON sportsbook endpoints directly — feasible but fragile,
rate-limited, and it breaks whenever they change their front end. The second, recommended,
is a paid odds aggregator that already scrapes many books including DraftKings and exposes
player props through a documented API. The aggregator route is more reliable, gives you
multiple books for line-shopping, and usually offers historical odds for backtesting.

Whichever you choose, the non-negotiable requirement is to snapshot lines on a schedule
— every five to fifteen minutes from the moment a market opens until it closes — and to
persist every snapshot. The final snapshot before tip-off or first pitch is the closing
line, and the closing line is the yardstick you grade yourself against (see section 6).

Provider landscape as of mid-2026 (verify current terms before committing, pricing moves):

| Provider | Public price | Props coverage | Notes |
|---|---|---|---|
| The Odds API | Free / $29 / $99 mo | Player props on the $99 Business tier (NBA, NHL, MLB, WNBA; NFL in season) | Credit-based metering; also sells historical odds for backtests; includes Pinnacle as a sharp anchor on Business |
| SportsGameOdds | ~$99–$499 mo (free tier: 9 books, 10-min delay) | Game + player props + futures, transparent pricing | Best value for a production app on a budget |
| OddsJam | "Contact us" API; consumer plans ~$99–$499 mo | Broad props, multi-book comparison | Well-known consumer brand; API pricing is quote-only |
| OpticOdds | Unpublished (sales form: company, size, use case) | Real-time props + alternates, 200+ books, sub-second latency | The premium/low-latency option; enterprise pricing |

A pragmatic default: start on The Odds API's Business tier or SportsGameOdds to prove the
concept, and only move to OpticOdds if latency on live/alt markets becomes your bottleneck.

### Advanced stats per sport

All of the following are free or open. The recurring theme is that opportunity volume —
minutes, snaps, plate appearances — drives props more than efficiency does, so invest
there first.

For the NBA, use `nba_api` (the stats.nba.com endpoints) for game logs, usage, minutes,
team pace, and opponent defensive rating; pbpstats and Cleaning the Glass add lineup and
on/off and possession-level detail. The single biggest lever is the minutes projection:
injuries, blowout risk, and rotation changes move it more than anything about the player's
skill.

For the NFL, use nflfastR / the nflverse for play-by-play, EPA, and participation
(snap counts), and feed in the Vegas game total and spread as features because game script
governs pass/run volume, which governs receiving, rushing, and passing props. PFF data
helps if you'll pay for it.

For MLB, use Statcast via `pybaseball` and Baseball Savant for expected stats (xwOBA, xBA,
barrel rate), FanGraphs for projections and park factors, and model batter props off
projected plate appearances and pitcher props (strikeouts) off projected pitch count and
opponent strikeout rate.

## 3. Storage

Use Postgres, with Timescale as an option for the line-snapshot time series. Keep four
tables: line snapshots (every capture through the day), game logs (realized results for
training and grading), predictions (what the model said, so you can audit calibration
later), and bets (what you placed, with the closing line captured for CLV). The repo ships
this exact schema in `db/schema.sql`. The design rule that matters most is reproducibility:
every backtest must be able to reconstruct the exact information that was available before
each game, with no leakage of post-game data into features.

## 4. Modeling

The central design decision is to predict a distribution, not a number. A point estimate
of "27.3 points" is useless on its own; you need the probability mass on each side of a
specific line like 24.5. So every model outputs, ultimately, P(stat > line).

The recommended structure is two stages. The first stage models opportunity volume, which
is the dominant driver of every prop: projected minutes times pace times usage for the NBA,
projected snaps and targets and attempts for the NFL (heavily conditioned on the Vegas
spread and total), and projected plate appearances or pitch count for MLB. The second stage
models the rate or efficiency per unit of opportunity, adjusted for the opponent, and the
two are combined — analytically or by simulation — into a distribution over the final stat.

Distribution choice follows the stat type. Counts such as receptions, made threes, and
strikeouts are overdispersed, so a Negative Binomial fits far better than a Poisson.
Continuous-ish yardage totals (passing, rushing, receiving) are well described by a Gamma
or log-normal. Composite stats such as points, which are the sum of twos, threes, and free
throws, are best simulated from their components and summed.

For the estimator itself, gradient-boosted trees (LightGBM or XGBoost) are the workhorse
for predicting the mean, and you obtain the distribution either by quantile regression
across several quantiles or by predicting the parameters of a chosen distribution
(distributional regression, e.g. NGBoost or a LightGBM custom objective). For players with
small samples — rookies, players in new roles, post-trade — a Bayesian hierarchical model
with partial pooling across players (PyMC or NumPyro) calibrates noticeably better because
it shrinks noisy individual estimates toward sensible group priors. Many strong systems are
an ensemble: a boosted-tree mean model with a parametric distribution fit around its
residuals.

The metric you optimize is calibration, not RMSE. If your model says "60% to go over" you
need those bets to hit close to 60% of the time; a model with a lower error but poorly
calibrated tail probabilities will lose money. Check reliability curves on held-out data,
and only trust P(over) once it is calibrated.

The reference implementation. The repo models NBA points with a LightGBM mean model plus a
Negative Binomial whose dispersion is estimated from the training residuals; `prob_over`
then returns the exact tail probability. NFL and MLB reuse this skeleton by swapping the
feature builder and the distribution (Gamma for yards, Negative Binomial for strikeouts).

## 5. Edge calculation

For each prop, DraftKings quotes two-way American odds whose implied probabilities sum to
more than one — the excess is the vig. Removing the vig yields the market's fair estimate
of each side, which is the honest thing to compare your model against. Proportional devig
(normalize the two implied probabilities so they sum to one) is the common default; the
Shin method is more accurate for lopsided two-way markets because it accounts for informed
money. Both are implemented in `src/devig.py`.

The edge on a side is simply your modeled probability minus that side's fair probability.
Do not bet at edge greater than zero — bet only when the edge clears a threshold that
budgets for your own model error, on the order of three to four percent to start. And line
shop: comparing DraftKings' number to a sharper book such as Pinnacle or Circa tells you
whether DraftKings is the outlier (an opportunity) or whether you are (a red flag).

## 6. Bet sizing

Size with the Kelly criterion on the devigged edge, but never at full Kelly — your
probability estimate is itself uncertain, and full Kelly assumes it is exact, which makes
it wildly too aggressive in practice. Use a quarter to a half of full Kelly and cap any
single stake at a small fraction of bankroll (one to two percent). The repo's `src/kelly.py`
implements fractional Kelly with a hard cap.

## 7. Validation — the part people skip

Two questions a backtest must answer. First, did the strategy make money — the ROI. This is
necessary but noisy and dangerously easy to overfit, especially across a single season.
Second, and more important, did the bets beat the closing line — the Closing Line Value. If
you consistently bet a better number than the market closed at, you are positive expected
value even during a losing variance stretch, because the closing line is the market's best
and final estimate. A backtest that shows positive ROI but negative CLV is almost certainly
overfit and should be discarded. The repo's `src/backtest/clv.py` computes both, and the
synthetic demo shows the intended pattern: positive average CLV and a beat-the-close rate
above fifty percent.

Backtest discipline: train and evaluate strictly on point-in-time data, walk forward
through the season rather than using future information, expect thin margins and long
variance swings, and remember that scalability is capped by book limits regardless of how
good the model is.

## 8. Suggested build order

Start with one sport and one prop type — NBA points is the recommended first target because
the data is rich and the outcome is minutes-driven and well-behaved. Get the volume model
and, above all, the calibration right; prove positive CLV on a walk-forward backtest before
risking meaningful money; then extend to a second prop type and eventually to NFL and MLB
using the same skeleton. Resist the urge to add sports before the first one shows real CLV.

---

Legal and responsible-use note. Sports betting is legal only in certain jurisdictions and
only for adults; comply with the laws where you are and with each sportsbook's terms of
service, which often restrict automated tools. This document describes a modeling and
research approach, not financial advice — there is no guaranteed profit, real money can be
lost, and you should only ever stake money you can afford to lose.

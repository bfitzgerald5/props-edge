# How the model produces its own line

This answers: *what algorithm turns all these stats into the model's own line, and how
does the opponent/matchup change it?*

## The two-part algorithm

**Part 1 — a gradient-boosted decision tree (LightGBM) predicts the expected value.**
Every feature — the player's own recent form *and* the opponent/matchup features — feeds
a LightGBM regressor that outputs the expected stat for that game: expected strikeouts,
expected receiving yards, expected points. Boosted trees are used because the real
relationships are non-linear and full of interactions (a high-strikeout pitcher gains
*more* from facing a whiff-heavy lineup than a soft-tosser does), and trees capture that
automatically. When LightGBM isn't installed the code falls back to a linear regression
so everything still runs; LightGBM is the intended production estimator.

The objective matches the stat: Poisson for counts (strikeouts, receptions), Gamma for
yards. The output of Part 1 is a single number — the projection, i.e. **the model's
line**.

**Part 2 — wrap that projection in a probability distribution.**
A single number can't tell you the probability of going over 5.5; you need the spread of
outcomes. So the projection becomes the mean of a distribution chosen to fit the stat:

- **Negative Binomial** for counts (strikeouts, points, receptions) — it allows the
  variance to exceed the mean (overdispersion), which real counts show.
- **Log-normal** for yards — right-skewed, non-negative.

The distribution's dispersion is estimated from historical residuals. Then:

```
model_line     = mean of the distribution          (the number we'd post)
P(over L)      = distribution.survival(L)           (feeds edge + the bet decision)
```

That's it: **LightGBM for the projection, a parametric distribution for the
probabilities.** From `P(over L)` we devig the market price, compute edge, size with
Kelly, and (once we have real lines) grade with win% / CLV.

## How the opponent / matchup changes the line

The matchup is not a bolt-on — it enters as *features to the tree*, so the projection
already reflects it. The real opponent features per sport:

- **MLB strikeouts:** the opposing lineup's strikeout rate and contact rate
  (`opp_k_rate`, `opp_contact_rate`), pulled real from statsapi team hitting. A lineup
  that whiffs a lot lifts the projection; a contact-heavy lineup drags it down. In the
  real demo, the same Gerrit Cole form projects **4.55 K vs contact-heavy San Diego**
  (K% .176) but **6.91 K vs whiff-heavy Colorado** (K% .268) — a nearly 2.4-strikeout
  swing from the matchup alone, which flips a 5.5 line from a lean-under to a lean-over.
- **NFL yards:** the opponent's pass defense (`opp_pass_def_epa`, real from nflverse) and
  the game script from the real Vegas spread + total (`team_implied_total`, `spread`) —
  a team down two scores throws more, lifting receiving volume.
- **NBA points:** opponent defensive rating and pace.

Because these are inputs to the same tree that sees the player's own form, the model
learns *interactions* — e.g. how much a specific pitcher's strikeouts respond to a weak
lineup — rather than applying a flat league-wide adjustment.

## Why "predict the distribution, not a number"

A point projection of 5.8 strikeouts is useless for betting a 5.5 line on its own — you
need the probability mass above 5.5. Two pitchers can both project 5.8 but with very
different spreads, and the wider one is more likely to clear a high line. Modeling the
full distribution (and checking it's **calibrated** — see `demo_model_quality.py`) is
what makes `P(over)` trustworthy enough to bet.

## Data feeding the algorithm (real, today)

- MLB player stats + opponent K%: **statsapi.mlb.com** (free, no key) — wired and verified.
- MLB advanced (whiff%, CSW%, xwOBA): **Baseball Savant / Statcast** via `mlb_savant.py`.
- NFL stats + lines + opponent pass D: **nflverse / nflfastR** via `nfl_live.py`.
- NBA: official endpoint blocked from some hosts; use Basketball-Reference / a mirror.

The only piece still not free is the historical **prop line** to compare the model's
line against — that comes from a paid odds feed (or forward collection) and joins on
`(game_date, player)` right before the edge/grade step.

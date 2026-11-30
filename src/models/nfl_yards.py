"""NFL receiving-yards prop model.

Same two-part skeleton as the MLB strikeouts model:
  1. LightGBM predicts expected receiving yards from point-in-time features
     (data/nfl_stats.py). Objective is Tweedie: yards are continuous, right-skewed and
     have a real mass at exactly 0 (a log-normal or Gamma can't put probability on 0).
  2. P(yards > line) comes from the EMPIRICAL distribution of actual/predicted ratios,
     measured on a time-ordered holdout inside fit() -- so the spread reflects true
     out-of-sample error, not the (much tighter) in-sample fit of a boosted tree. This
     handles zeros and the fat right tail without assuming a shape. The ratios are
     kept separately per projection quintile: a 25-yard TE2 and an 80-yard WR1 have
     very differently shaped outcomes, and pooling them made every star look like an
     under (on 2024-26 walk-forward: ECE 0.042 pooled -> 0.035 binned, and P(over)
     within ~2 pts of the observed rate in every volume tier).

Falls back to numpy least squares when lightgbm isn't installed.
`dist="lognormal"` keeps the old parametric tail for comparison.
"""
from __future__ import annotations
import numpy as np
from .distributions import lognormal_sf, lognormal_sample, lognormal_cv_mom

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    _HAS_LGB = False

FEATURES = [
    "snap_share_l4",       # offensive snap share, last 4 games (role)
    "targets_l6",          # targets per game, last 6
    "target_share_l6",     # share of team targets, last 6
    "air_yards_share_l6",  # share of team air yards, last 6 (downfield role)
    "rec_yds_l6",          # receiving yards per game, last 6
    "yds_per_target_l6",   # efficiency, last 6 (ratio of sums)
    "games_prior",         # sample size behind the trailing stats (capped 16)
    "team_implied_total",  # closing total/2 +- spread/2 -> team scoring environment
    "spread",              # closing spread, negative = favored -> game script
    "opp_def_rec_yds",     # opponent rec yds allowed vs league, as-of prior weeks
    "is_home",
    "days_rest",
    "is_te",
    "is_rb",
]

HOLDOUT_FRAC = 0.2   # last 20% of training rows (by date) measure the OOS spread
N_BINS = 5           # ratio distributions per projection quintile


def prob_over(mean_yards: float, cv: float, line: float) -> float:
    """P(yards > line) under a Log-normal (used by the synthetic demos)."""
    return lognormal_sf(line, float(mean_yards), cv)


class NFLYardsModel:
    def __init__(self, dist: str = "empirical", **lgb_params):
        self.params = dict(
            objective="tweedie", tweedie_variance_power=1.5, n_estimators=300,
            learning_rate=0.03, num_leaves=15, min_child_samples=50, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, verbosity=-1,
        )
        self.force_linear = lgb_params.pop("force_linear", False)
        self.params.update(lgb_params)
        self.dist = dist
        self.model = None
        self._lin_coef = None
        self.cv_ = None
        self.ratios_ = None   # list of sorted ratio arrays, one per bin
        self.bin_edges_ = None

    # ---- mean model ----
    def _fit_mean(self, X, y):
        if _HAS_LGB and not self.force_linear:
            m = lgb.LGBMRegressor(**self.params)
            m.fit(X[FEATURES], np.clip(y, 0, None))
            return ("lgb", m)
        A = self._design(X)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return ("lin", coef)

    def _predict_with(self, fitted, X):
        kind, m = fitted
        mu = m.predict(X[FEATURES]) if kind == "lgb" else self._design(X) @ m
        return np.clip(mu, 1.0, None)

    @staticmethod
    def _design(X):
        A = np.asarray(X[FEATURES], dtype=float)
        return np.column_stack([np.ones(len(A)), A])

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if "game_date" in X.columns:  # holdout must be the LATEST games
            order = np.argsort(X["game_date"].values, kind="stable")
            X, y = X.iloc[order], y[order]
        n = len(y)
        cut = int(n * (1 - HOLDOUT_FRAC))
        if n >= 500 and cut < n:
            # spread from a genuine time-ordered holdout
            early = self._fit_mean(X.iloc[:cut], y[:cut])
            mu_h = self._predict_with(early, X.iloc[cut:])
            y_h = y[cut:]
        else:
            mu_h, y_h = None, None
        fitted = self._fit_mean(X, y)
        if fitted[0] == "lgb":
            self.model = fitted[1]
        else:
            self._lin_coef = fitted[1]
        if mu_h is None:  # tiny sample: in-sample residuals (overconfident; demo only)
            mu_h, y_h = self.predict_mean(X), y
        n_bins = N_BINS if len(mu_h) >= 50 * N_BINS else 1
        self.bin_edges_ = np.quantile(mu_h, np.linspace(0, 1, n_bins + 1)[1:-1])
        b = np.searchsorted(self.bin_edges_, mu_h)
        ratio = y_h / mu_h
        self.ratios_ = [np.sort(ratio[b == i]) for i in range(n_bins)]
        self.cv_ = lognormal_cv_mom(np.clip(y_h, 1e-6, None), mu_h)
        return self

    def predict_mean(self, X):
        if self.model is not None:
            return self._predict_with(("lgb", self.model), X)
        return self._predict_with(("lin", self._lin_coef), X)

    def predict_prob_over(self, X, lines):
        mu = self.predict_mean(X)
        lines = np.asarray(lines, dtype=float)
        if self.dist == "lognormal":
            return np.array([lognormal_sf(lines[i], mu[i], self.cv_) for i in range(len(mu))])
        # P(Y > L) = P(ratio > L/mu), using the OOS ratios of this row's projection bin
        thresh = lines / mu
        bins = np.searchsorted(self.bin_edges_, mu)
        p = np.array([1.0 - np.searchsorted(self.ratios_[b], t, side="right") / len(self.ratios_[b])
                      for b, t in zip(bins, thresh)])
        return np.clip(p, 0.01, 0.99)

    def sample(self, X, rng):
        return lognormal_sample(self.predict_mean(X), self.cv_, rng)

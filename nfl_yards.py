"""NFL yardage prop model (receiving / rushing / passing yards).

Same skeleton as the NBA points model, two swaps:
  - the feature set is opportunity-driven for football: projected snaps, routes,
    targets/carries, air-yards share, and -- critically -- GAME SCRIPT, proxied by
    the Vegas implied team total and spread. A team favored by two touchdowns runs
    the ball and sits starters; an underdog throws all game. Script moves volume
    more than talent does.
  - yards are continuous and right-skewed, so the distribution is LOG-NORMAL rather
    than a count distribution. (Gamma is an equally reasonable choice; log-normal is
    used here because its survival function needs only math.erf -> no scipy.)

The mean model is LightGBM with a Gamma objective (falls back to numpy least squares
if lightgbm isn't installed). The coefficient of variation is estimated from the
training residuals; in production, let it vary by position (RB rushing yards are less
volatile than a deep WR's receiving yards).
"""
from __future__ import annotations
import numpy as np
from .distributions import lognormal_sf, lognormal_sample, lognormal_cv_mom

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    _HAS_LGB = False

# Works for receiving yards out of the box; reuse for rushing/passing by feeding the
# analogous volume columns (carries instead of targets, dropbacks for a QB).
FEATURES = [
    "proj_snap_share",     # projected share of team offensive snaps (0-1)
    "proj_targets",        # projected targets (or carries / dropbacks)
    "air_yards_share",     # share of team air yards -> downfield role
    "yards_per_opp_l6",    # yards per target/carry, last 6 games
    "team_implied_total",  # Vegas implied points for this player's team
    "spread",              # point spread (negative = favored) -> game script
    "opp_pass_def_epa",    # opponent EPA/play allowed (higher = weaker defense)
    "is_home",
    "days_rest",
]


def prob_over(mean_yards: float, cv: float, line: float) -> float:
    """P(yards > line) under the fitted Log-normal."""
    return lognormal_sf(line, float(mean_yards), cv)


class NFLYardsModel:
    def __init__(self, **lgb_params):
        self.params = dict(
            objective="gamma", n_estimators=300, learning_rate=0.05, num_leaves=31,
            min_child_samples=30, subsample=0.8, colsample_bytree=0.8, verbosity=-1,
        )
        self.force_linear = lgb_params.pop("force_linear", False)
        self.params.update(lgb_params)
        self.model = None
        self.cv_ = None
        self._lin_coef = None

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if _HAS_LGB and not self.force_linear:
            self.model = lgb.LGBMRegressor(**self.params)
            self.model.fit(X[FEATURES], np.clip(y, 1e-6, None))
            mu = np.clip(self.model.predict(X[FEATURES]), 1e-6, None)
        else:
            A = self._design(X)
            self._lin_coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            mu = np.clip(A @ self._lin_coef, 1e-6, None)
        self.cv_ = lognormal_cv_mom(y, mu)
        return self

    @staticmethod
    def _design(X):
        A = np.asarray(X[FEATURES], dtype=float)
        return np.column_stack([np.ones(len(A)), A])

    def predict_mean(self, X):
        if self.model is not None:
            return np.clip(self.model.predict(X[FEATURES]), 1e-6, None)
        return np.clip(self._design(X) @ self._lin_coef, 1e-6, None)

    def predict_prob_over(self, X, lines):
        mu = self.predict_mean(X)
        lines = np.asarray(lines, dtype=float)
        return np.array([lognormal_sf(lines[i], mu[i], self.cv_) for i in range(len(mu))])

    def sample(self, X, rng):
        return lognormal_sample(self.predict_mean(X), self.cv_, rng)

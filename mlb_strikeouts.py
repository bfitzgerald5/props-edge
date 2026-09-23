"""MLB pitcher strikeouts prop model.

Strikeouts are counts with overdispersion -> Negative Binomial, same machinery as
NBA points. The opportunity driver here is projected BATTERS FACED (a function of
expected pitch count / innings), and the efficiency driver is the pitcher's whiff/K
skill interacted with how much the opposing lineup strikes out. Park and umpire
matter at the margin.

Batter props (hits, total bases) use the same skeleton with a different feature set
(projected plate appearances x per-PA hit probability) -- see mlb_stats for the
feature list to add.
"""
from __future__ import annotations
import numpy as np
from .distributions import nb_sf, nb_sample, nb_dispersion_mom

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    _HAS_LGB = False

FEATURES = [
    "proj_batters_faced",  # projected batters faced (from expected pitch count/IP)
    "k_rate_l5",           # pitcher's K% over last 5 starts
    "whiff_pct",           # REAL Baseball Savant whiff% (misses/swing) -- K skill
    "opp_k_rate",          # opposing lineup's aggregate strikeout rate
    "opp_contact_rate",    # opposing lineup contact rate (higher = fewer Ks)
    "park_k_factor",       # park factor for strikeouts (~1.0 neutral)
    "is_home",
    "days_rest",
]


def prob_over(mean_ks: float, r: float, line: float) -> float:
    """P(strikeouts > line) under the fitted Negative Binomial."""
    return nb_sf(line, float(mean_ks), r)


class MLBStrikeoutsModel:
    def __init__(self, **lgb_params):
        self.params = dict(
            objective="poisson", n_estimators=300, learning_rate=0.05, num_leaves=31,
            min_child_samples=30, subsample=0.8, colsample_bytree=0.8, verbosity=-1,
        )
        self.force_linear = lgb_params.pop("force_linear", False)
        self.params.update(lgb_params)
        self.model = None
        self.dispersion_ = None
        self._lin_coef = None

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if _HAS_LGB and not self.force_linear:
            self.model = lgb.LGBMRegressor(**self.params)
            self.model.fit(X[FEATURES], y)
            mu = np.clip(self.model.predict(X[FEATURES]), 1e-6, None)
        else:
            A = self._design(X)
            self._lin_coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            mu = np.clip(A @ self._lin_coef, 1e-6, None)
        self.dispersion_ = nb_dispersion_mom(y, mu)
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
        return np.array([nb_sf(lines[i], mu[i], self.dispersion_) for i in range(len(mu))])

    def sample(self, X, rng):
        return nb_sample(self.predict_mean(X), self.dispersion_, rng)

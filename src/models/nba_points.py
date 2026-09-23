"""NBA points prop model.

Key idea: DON'T predict a single number. Predict the full distribution of points,
then read off P(points > line). Points are counts with overdispersion (variance >
mean), so a Negative Binomial fits far better than Poisson.

Two pieces:
  1. MEAN model: a gradient-boosted tree (LightGBM) predicts expected points from
     features. The biggest driver is projected MINUTES, then usage, pace, opponent
     defense. Everything else is secondary. (If lightgbm isn't installed, the model
     degrades to a global mean so the repo still runs.)
  2. DISPERSION: we estimate the NB dispersion r from the training residuals. Given
     (mean mu, dispersion r) we compute the exact P(over) in closed form.

The NB math is implemented with numpy + math.lgamma so there is no scipy dependency
(prop lines cap out around 60 points, so summing the PMF tail is trivially cheap).
Swap the feature builder + distribution and this same skeleton handles NFL yards
(Gamma) or MLB strikeouts (Negative Binomial), etc.
"""
from __future__ import annotations
import math
import numpy as np

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:  # fallback so the repo runs without lightgbm
    _HAS_LGB = False

FEATURES = [
    "proj_minutes",     # projected minutes -- the dominant feature
    "usage_rate",       # share of team possessions the player finishes
    "pace",             # team+opponent possessions per 48
    "opp_def_rating",   # opponent points allowed per 100 (higher = weaker D)
    "pts_per_min_l10",  # recent scoring rate, last 10 games
    "is_home",
    "days_rest",
]


def _nb_logpmf(k: int, mu: float, r: float) -> float:
    """log P(X = k) for NB with mean mu, dispersion r (n=r, p=r/(r+mu))."""
    p = r / (r + mu)
    return (math.lgamma(k + r) - math.lgamma(k + 1) - math.lgamma(r)
            + r * math.log(p) + k * math.log1p(-p))


def _nb_sf_scalar(line: float, mu: float, r: float) -> float:
    """P(X > line) = 1 - sum_{k=0}^{floor(line)} pmf(k). Exact tail sum."""
    kmax = int(math.floor(line))
    cdf = sum(math.exp(_nb_logpmf(k, mu, r)) for k in range(kmax + 1))
    return float(min(max(1.0 - cdf, 0.0), 1.0))


def prob_over(mu, r: float, line: float) -> float:
    """P(points > line) under a Negative Binomial (mean mu, dispersion r).

    Lines are half-points (e.g. 24.5), so 'over 24.5' == P(X >= 25) == P(X > 24).
    """
    return _nb_sf_scalar(line, float(mu), r)


def nb_sample(mu, r: float, rng: np.random.Generator):
    """Draw NB samples with mean mu (array-like) and dispersion r."""
    mu = np.asarray(mu, dtype=float)
    p = r / (r + mu)
    return rng.negative_binomial(r, p)


class NBAPointsModel:
    def __init__(self, **lgb_params):
        self.params = dict(
            objective="poisson",  # good for non-negative counts; predicts the mean
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            min_child_samples=30, subsample=0.8, colsample_bytree=0.8, verbosity=-1,
        )
        self.force_linear = lgb_params.pop("force_linear", False)
        self.params.update(lgb_params)
        self.model = None
        self.dispersion_ = None
        self._lin_coef = None  # dependency-free fallback (numpy least squares)

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if _HAS_LGB and not self.force_linear:
            self.model = lgb.LGBMRegressor(**self.params)
            self.model.fit(X[FEATURES], y)
            mu = np.clip(self.model.predict(X[FEATURES]), 1e-6, None)
        else:
            # Fallback when lightgbm isn't installed: an honest linear-regression
            # baseline via numpy least squares (intercept + FEATURES). Not as good
            # as the boosted tree, but a real predictor -- so the demo stays valid.
            A = self._design(X)
            self._lin_coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            mu = np.clip(A @ self._lin_coef, 1e-6, None)
        self.dispersion_ = self._estimate_dispersion(y, mu)
        return self

    @staticmethod
    def _design(X):
        A = np.asarray(X[FEATURES], dtype=float)
        return np.column_stack([np.ones(len(A)), A])  # intercept + features

    def predict_mean(self, X):
        if self.model is not None:
            return np.clip(self.model.predict(X[FEATURES]), 1e-6, None)
        return np.clip(self._design(X) @ self._lin_coef, 1e-6, None)

    def predict_prob_over(self, X, lines):
        mu = self.predict_mean(X)
        lines = np.asarray(lines, dtype=float)
        return np.array([_nb_sf_scalar(lines[i], mu[i], self.dispersion_)
                         for i in range(len(mu))])

    @staticmethod
    def _estimate_dispersion(y, mu):
        """Method-of-moments estimate of NB dispersion r from Var = mu + mu^2/r.
        Clipped to a sane range. In production, model r as a function of mu.
        """
        resid_var = float(np.mean((y - mu) ** 2))
        mean_mu = float(np.mean(mu))
        extra = max(resid_var - mean_mu, 1e-6)
        r = (mean_mu ** 2) / extra
        return float(np.clip(r, 1.0, 200.0))

"""Dependency-free probability distributions for prop modeling.

Each stat type gets the distribution that fits its shape:
  - counts (strikeouts, receptions, made 3s)  -> Negative Binomial (overdispersed)
  - yardage / continuous positive totals       -> Log-normal
All survival functions are implemented with the standard library (math.erf, lgamma)
so the whole repo runs without scipy. Prop lines cap out small, so summing the NB
tail is trivially cheap.

Every distribution exposes the same two verbs used across the codebase:
  sf(line, ...)      P(X > line)      -> feeds edge/Kelly
  sample(..., rng)   draw outcomes    -> feeds backtests / simulation
"""
from __future__ import annotations
import math
import numpy as np

# --------------------------------------------------------------------------- #
# Negative Binomial (mean mu, dispersion r).  Var = mu + mu^2 / r.
# scipy's nbinom (n, p) mapping: n = r, p = r / (r + mu).
# --------------------------------------------------------------------------- #

def nb_logpmf(k: int, mu: float, r: float) -> float:
    p = r / (r + mu)
    return (math.lgamma(k + r) - math.lgamma(k + 1) - math.lgamma(r)
            + r * math.log(p) + k * math.log1p(-p))


def nb_sf(line: float, mu: float, r: float) -> float:
    """P(X > line) for a Negative Binomial. Lines are half-points, so
    'over 5.5' == P(X >= 6) == P(X > 5) == 1 - CDF(5)."""
    kmax = int(math.floor(line))
    cdf = sum(math.exp(nb_logpmf(k, mu, r)) for k in range(kmax + 1))
    return float(min(max(1.0 - cdf, 0.0), 1.0))


def nb_sample(mu, r: float, rng: np.random.Generator):
    mu = np.asarray(mu, dtype=float)
    p = r / (r + mu)
    return rng.negative_binomial(r, p)


def nb_dispersion_mom(y, mu) -> float:
    """Method-of-moments NB dispersion r from Var = mu + mu^2/r, clipped sane."""
    y = np.asarray(y, dtype=float)
    resid_var = float(np.mean((y - mu) ** 2))
    mean_mu = float(np.mean(mu))
    extra = max(resid_var - mean_mu, 1e-6)
    return float(np.clip((mean_mu ** 2) / extra, 1.0, 200.0))


# --------------------------------------------------------------------------- #
# Log-normal, parameterised by the natural mean and coefficient of variation
# (cv = sd/mean). Good for yards. Uses erf via math -> no scipy.
#   sigma^2 = ln(1 + cv^2);  mu_ln = ln(mean) - sigma^2 / 2
# --------------------------------------------------------------------------- #

def _lognorm_params(mean: float, cv: float):
    sigma2 = math.log(1.0 + cv * cv)
    sigma = math.sqrt(sigma2)
    mu_ln = math.log(max(mean, 1e-9)) - 0.5 * sigma2
    return mu_ln, sigma


def lognormal_sf(line: float, mean: float, cv: float) -> float:
    """P(Y > line) for a Log-normal with the given mean and coefficient of variation."""
    if line <= 0:
        return 1.0
    mu_ln, sigma = _lognorm_params(mean, cv)
    z = (math.log(line) - mu_ln) / (sigma * math.sqrt(2.0))
    return float(0.5 * math.erfc(z))   # erfc(z) = 1 - erf(z) = upper tail


def lognormal_sample(mean, cv: float, rng: np.random.Generator):
    mean = np.asarray(mean, dtype=float)
    sigma2 = np.log(1.0 + cv * cv)
    sigma = np.sqrt(sigma2)
    mu_ln = np.log(np.clip(mean, 1e-9, None)) - 0.5 * sigma2
    return rng.lognormal(mean=mu_ln, sigma=sigma)


def lognormal_cv_mom(y, mu) -> float:
    """Estimate a single coefficient of variation from residuals: cv = sd(y/mu)."""
    y = np.asarray(y, dtype=float)
    ratio = y / np.clip(mu, 1e-9, None)
    return float(np.clip(np.std(ratio), 0.05, 2.0))

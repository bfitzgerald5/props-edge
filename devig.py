"""Odds conversions and vig removal.

These must be exact -- everything downstream (edge, Kelly) depends on them.
A prop is a two-way market (Over / Under). Each side's American odds imply a
probability that includes the book's margin (vig). Removing the vig gives the
market's *fair* estimate, which is what you compare your model against.
"""
from __future__ import annotations
import math
from typing import Tuple


def american_to_decimal(american: float) -> float:
    if american > 0:
        return 1.0 + american / 100.0
    return 1.0 + 100.0 / abs(american)


def decimal_to_american(dec: float) -> float:
    if dec >= 2.0:
        return round((dec - 1.0) * 100.0)
    return round(-100.0 / (dec - 1.0))


def american_to_implied(american: float) -> float:
    """Implied probability (WITH vig) from American odds."""
    if american > 0:
        return 100.0 / (american + 100.0)
    return abs(american) / (abs(american) + 100.0)


def devig_proportional(over_am: float, under_am: float) -> Tuple[float, float]:
    """Simplest, most common devig: normalise the two implied probs so they sum to 1.

    Returns (fair_prob_over, fair_prob_under).
    """
    o = american_to_implied(over_am)
    u = american_to_implied(under_am)
    total = o + u
    return o / total, u / total


def devig_shin(over_am: float, under_am: float, tol: float = 1e-10) -> Tuple[float, float]:
    """Shin (1993) devig: models a fraction z of 'informed' money. Tends to be more
    accurate than proportional for lopsided two-way markets. Solves for z, then the
    fair probabilities. Falls back to proportional if the market has no vig.
    """
    pi = [american_to_implied(over_am), american_to_implied(under_am)]
    booksum = sum(pi)
    if booksum <= 1.0:  # no vig to remove
        return devig_proportional(over_am, under_am)

    def fair(z: float):
        # Shin closed form for a 2-outcome book
        return [
            (math.sqrt(z * z + 4.0 * (1.0 - z) * (p * p) / booksum) - z) / (2.0 * (1.0 - z))
            for p in pi
        ]

    lo, hi = 0.0, 0.999
    for _ in range(200):  # bisection on "fair probs sum to 1"
        mid = (lo + hi) / 2.0
        s = sum(fair(mid))
        if abs(s - 1.0) < tol:
            break
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    f = fair((lo + hi) / 2.0)
    return f[0], f[1]


def edge(model_prob: float, fair_prob: float) -> float:
    """Modeled probability minus the market's fair probability, on the same side."""
    return model_prob - fair_prob

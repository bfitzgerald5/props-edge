"""Bet sizing via the Kelly criterion.

Full Kelly maximises long-run log growth but is far too aggressive when your
probability estimate is itself uncertain (it always is). Use a FRACTION of Kelly
(0.25-0.5) and cap the per-bet stake. This module returns a stake fraction of the
bankroll; multiply by bankroll for a dollar amount.
"""
from __future__ import annotations
from .devig import american_to_decimal


def kelly_fraction(prob: float, decimal_odds: float) -> float:
    """Full-Kelly optimal fraction of bankroll for a single bet.

    b = net decimal odds (decimal_odds - 1). f* = (b*p - q) / b, where q = 1-p.
    Returns 0 if the bet is -EV (never stake on a losing proposition).
    """
    b = decimal_odds - 1.0
    if b <= 0:
        return 0.0
    q = 1.0 - prob
    f = (b * prob - q) / b
    return max(0.0, f)


def stake(
    prob: float,
    american_odds: float,
    bankroll: float,
    kelly_frac: float = 0.25,
    max_stake_frac: float = 0.02,
) -> float:
    """Dollar stake using fractional Kelly, capped at max_stake_frac of bankroll."""
    dec = american_to_decimal(american_odds)
    f_full = kelly_fraction(prob, dec)
    f = min(f_full * kelly_frac, max_stake_frac)
    return round(f * bankroll, 2)

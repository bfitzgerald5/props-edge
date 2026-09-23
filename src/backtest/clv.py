"""Backtest harness centred on Closing Line Value (CLV).

Two questions a backtest must answer:
  1. Did the strategy make money?  (ROI) -- necessary but NOISY and easy to overfit.
  2. Did our bets beat the closing line?  (CLV) -- the real signal. If we consistently
     bet a better number than the market closed at, we are +EV even across a losing
     variance stretch. Negative CLV with positive backtest ROI == overfit; ignore it.

Feed this a DataFrame with, per bet: the price we bet, the CLOSING price, our modeled
prob, and the realised outcome (1 = over hit).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..devig import american_to_implied, american_to_decimal, devig_proportional


def clv_report(bets: pd.DataFrame, stake_col: str = "stake") -> dict:
    """bets columns required:
        bet_odds       American odds we got
        close_over_odds, close_under_odds   closing two-way market
        side           'over' or 'under'
        won            1/0 realised
        stake          dollars risked
    """
    df = bets.copy()

    # ROI
    dec = df["bet_odds"].map(american_to_decimal)
    df["profit"] = np.where(df["won"] == 1, df[stake_col] * (dec - 1.0), -df[stake_col])
    roi = df["profit"].sum() / df[stake_col].sum()

    # CLV: compare the fair (devigged) closing prob on the side we bet vs the fair
    # prob implied by the price we actually got. Positive => we beat the close.
    fair_close = df.apply(
        lambda r: devig_proportional(r["close_over_odds"], r["close_under_odds"])[
            0 if r["side"] == "over" else 1], axis=1)
    # Our entry price's fair prob (single-sided implied, de-vigged by the close's margin)
    entry_implied = df["bet_odds"].map(american_to_implied)
    df["clv"] = fair_close - entry_implied  # >0 means we locked a better number
    beat_close_rate = float((df["clv"] > 0).mean())

    return {
        "n_bets": int(len(df)),
        "total_staked": float(df[stake_col].sum()),
        "profit": float(df["profit"].sum()),
        "roi": float(roi),
        "avg_clv": float(df["clv"].mean()),
        "beat_close_rate": beat_close_rate,
        "win_rate": float(df["won"].mean()),
    }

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
    push = (df["push"].astype(bool) if "push" in df.columns
            else pd.Series(False, index=df.index))

    # ROI (a push returns the stake: profit 0)
    dec = df["bet_odds"].map(american_to_decimal)
    df["profit"] = np.where(push, 0.0,
                            np.where(df["won"] == 1, df[stake_col] * (dec - 1.0), -df[stake_col]))
    roi = df["profit"].sum() / df[stake_col].sum()

    # CLV: compare the fair (devigged) closing prob on the side we bet vs the fair
    # prob implied by the price we actually got. Positive => we beat the close.
    fair_close = df.apply(
        lambda r: devig_proportional(r["close_over_odds"], r["close_under_odds"])[
            0 if r["side"] == "over" else 1], axis=1)
    # Our entry price's fair prob (single-sided implied, de-vigged by the close's margin)
    entry_implied = df["bet_odds"].map(american_to_implied)
    df["clv"] = fair_close - entry_implied  # >0 means we locked a better number
    beat = df["clv"] > 0
    if "close_line" in df.columns and "line" in df.columns:
        # number moved: closing odds price a different bet -> no CLV; beat-the-close
        # is whether the line moved toward our side
        moved = df["close_line"] != df["line"]
        df.loc[moved, "clv"] = np.nan
        beat = beat.where(~moved, np.where(df["side"] == "over",
                                           df["close_line"] > df["line"],
                                           df["close_line"] < df["line"]))
    beat_close_rate = float(beat.astype(bool).mean())

    return {
        "n_bets": int(len(df)),
        "total_staked": float(df[stake_col].sum()),
        "profit": float(df["profit"].sum()),
        "roi": float(roi),
        "avg_clv": float(df["clv"].mean()),          # same-number bets only
        "n_clv": int(df["clv"].notna().sum()),
        "beat_close_rate": beat_close_rate,
        "win_rate": float(df.loc[~push, "won"].mean()) if (~push).any() else float("nan"),
        "n_push": int(push.sum()),
    }

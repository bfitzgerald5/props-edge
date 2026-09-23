"""Glue: ingest DK lines -> build features -> model P(over) -> devig -> edge -> size.

This is the production loop skeleton. Run it on a schedule. It intentionally keeps
each concern in its own module so you can test them independently.
"""
from __future__ import annotations
import pandas as pd
from .devig import devig_shin, edge
from .kelly import stake


def find_bets(lines: pd.DataFrame, model, features: pd.DataFrame,
              bankroll: float, min_edge: float = 0.03,
              kelly_frac: float = 0.25, max_stake_frac: float = 0.02) -> pd.DataFrame:
    """lines: one row per prop with player, line, over_odds, under_odds.
    features: model features joined on player. Returns recommended bets with stakes.
    """
    df = lines.merge(features, on="player", how="inner")
    df["model_p_over"] = model.predict_prob_over(df, df["line"].values)

    recs = []
    for _, r in df.iterrows():
        fair_over, fair_under = devig_shin(r["over_odds"], r["under_odds"])
        # Consider both sides; take whichever has positive edge.
        for side, mp, fair, odds in (
            ("over", r["model_p_over"], fair_over, r["over_odds"]),
            ("under", 1 - r["model_p_over"], fair_under, r["under_odds"]),
        ):
            e = edge(mp, fair)
            if e >= min_edge:
                s = stake(mp, odds, bankroll, kelly_frac, max_stake_frac)
                if s > 0:
                    recs.append({
                        "player": r["player"], "line": r["line"], "side": side,
                        "odds": odds, "model_prob": round(mp, 4),
                        "fair_prob": round(fair, 4), "edge": round(e, 4), "stake": s,
                    })
    return pd.DataFrame(recs).sort_values("edge", ascending=False) if recs else pd.DataFrame()


def flag_prop_bets(feat_lines: pd.DataFrame, model, min_edge: float = 0.05) -> pd.DataFrame:
    """Flag today's bets: model line vs posted line. `feat_lines` = model features joined
    to lines (must carry game_date, player, line, over_odds, under_odds, close_over_odds,
    close_under_odds). Returns a pending-bets ledger ready for grade.settle():
    game_date, player, side, line, bet_odds, close_over_odds, close_under_odds,
    model_line, edge."""
    df = feat_lines.copy()
    df["model_line"] = model.predict_mean(df)
    p_over = model.predict_prob_over(df, df["line"].values)
    out = []
    for (_, r), po in zip(df.iterrows(), p_over):
        fair_over, fair_under = devig_shin(r["over_odds"], r["under_odds"])
        side, mp, fair, odds = max(
            (("over", float(po), fair_over, r["over_odds"]),
             ("under", 1.0 - float(po), fair_under, r["under_odds"])),
            key=lambda c: c[1] - c[2])
        e = edge(mp, fair)
        if e < min_edge:
            continue
        out.append({"game_date": r["game_date"], "player": r["player"], "side": side,
                    "line": r["line"], "bet_odds": odds,
                    "close_over_odds": r["close_over_odds"],
                    "close_under_odds": r["close_under_odds"],
                    "model_line": round(float(r["model_line"]), 2), "edge": round(e, 4)})
    return pd.DataFrame(out)

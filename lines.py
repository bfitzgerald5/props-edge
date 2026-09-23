"""The prop-lines seam: join your odds feed to model features so the grade step runs.

Stats + model are real today; the one missing piece is the historical/live prop LINE.
This module defines the exact lines table the rest of the pipeline expects and joins it
to features on (game_date, player). The moment you have an odds feed (paid API or your
own forward-collected snapshots), write it into LINES_SCHEMA and everything downstream —
edge, Kelly, win%/ROI, CLV — runs unchanged.
"""
from __future__ import annotations
import pandas as pd

# One row per player-prop you could bet.
LINES_SCHEMA = [
    "game_date",         # joins to the feature row
    "player",            # joins to the feature row (pitcher / receiver / etc.)
    "market",            # e.g. "strikeouts", "receiving_yards"
    "line",              # the posted number, e.g. 5.5
    "over_odds",         # American odds you could bet the OVER at (the number you act on)
    "under_odds",        # American odds for the UNDER
    "close_over_odds",   # closing OVER odds (for CLV); optional but recommended
    "close_under_odds",  # closing UNDER odds (for CLV)
]


def blank_lines_frame() -> pd.DataFrame:
    """An empty lines table with the right columns — the template to fill from your feed."""
    return pd.DataFrame(columns=LINES_SCHEMA)


def join_lines(features: pd.DataFrame, lines: pd.DataFrame,
               player_col: str = "player", date_col: str = "game_date") -> pd.DataFrame:
    """Inner-join model features to posted lines on (date, player).

    `features` must contain the model's feature columns + the realized target (for
    grading) + player/date. Returns rows carrying both the features and the line/odds,
    ready for the model + backtest/grade step. Missing closing odds fall back to the
    open (so CLV is 0 rather than crashing) — replace once you capture closes.
    """
    for c in ("game_date", "player", "line", "over_odds", "under_odds"):
        if c not in lines.columns:
            raise ValueError(f"lines table missing required column '{c}'")
    lines = lines.copy()
    lines["close_over_odds"] = lines.get("close_over_odds", lines["over_odds"]).fillna(lines["over_odds"])
    lines["close_under_odds"] = lines.get("close_under_odds", lines["under_odds"]).fillna(lines["under_odds"])
    keep = ["game_date", "player", "line", "over_odds", "under_odds",
            "close_over_odds", "close_under_odds"]
    return features.merge(lines[keep], left_on=[date_col, player_col],
                          right_on=["game_date", "player"], how="inner")

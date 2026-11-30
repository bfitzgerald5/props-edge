"""Point-in-time feature builder for NFL receiving-yards props.

Input: RAW_SCHEMA rows, one per player-game, as produced by data.nfl_live.build_raw()
(completed games) plus, for a live run, data.nfl_live.upcoming_rows() (next game with
the realized columns blank).

The leakage rule: a row's features may use
  * pregame context for THAT game  (closing spread/total, home, rest, opponent defense
                                    as-of the week before -- all known before kickoff)
  * the player's own stats from EARLIER games only (every trailing stat is shifted one
                                    game before it is averaged)
and nothing else. In particular, that game's snap share, target share and air-yards
share are OUTCOMES, not inputs -- the previous version of this file used them
same-game, which made the model look ~13% more accurate on holdout than it really is.

tests/test_nfl_pointintime.py enforces this: changing a game's realized stats must not
change that game's (or any earlier game's) features.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

RAW_SCHEMA = [  # one row per player per game
    "player", "player_id", "player_key", "position", "team", "opponent",
    "season", "week", "game_id", "game_date",
    # pregame context (known before kickoff)
    "is_home", "days_rest", "spread", "team_implied_total", "opp_def_rec_yds",
    # realized in that game (NaN for an upcoming game) -- used ONLY via trailing means
    "offense_pct", "targets", "target_share", "air_yards", "air_yards_share",
    "receiving_yards",
]

# Leakage-safe fills for players with no prior games: fixed constants (roughly a
# fringe WR3/TE2), never statistics of the dataset itself.
_FILL = {
    "snap_share_l4": 0.45, "targets_l6": 3.0, "target_share_l6": 0.10,
    "air_yards_share_l6": 0.08, "rec_yds_l6": 25.0, "yds_per_target_l6": 7.5,
    "team_implied_total": 22.0, "spread": 0.0, "opp_def_rec_yds": 0.0, "days_rest": 7.0,
}


def _trail(df: pd.DataFrame, col: str, window: int) -> pd.Series:
    """Mean of `col` over the player's previous `window` games, excluding this one.
    NaN realized values (an upcoming game) are skipped by rolling().mean()."""
    return df.groupby("player_id")[col].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())


def _trail_sum(df: pd.DataFrame, col: str, window: int) -> pd.Series:
    return df.groupby("player_id")[col].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).sum())


def build_features(raw: pd.DataFrame, roll: int = 6, snap_roll: int = 4) -> pd.DataFrame:
    """Compute models.nfl_yards.FEATURES for every row of `raw`.

    Trailing windows run across season boundaries (a week-1 row uses last season's
    final games), which is what a bettor would know in September.
    Returns identifiers + FEATURES + the target `receiving_yards`.
    """
    df = raw.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["player_id", "game_date"]).reset_index(drop=True)

    df["snap_share_l4"] = _trail(df, "offense_pct", snap_roll)
    df["targets_l6"] = _trail(df, "targets", roll)
    df["target_share_l6"] = _trail(df, "target_share", roll)
    df["air_yards_share_l6"] = _trail(df, "air_yards_share", roll).clip(lower=0)
    df["rec_yds_l6"] = _trail(df, "receiving_yards", roll)
    # efficiency as a ratio of sums (stable; a 1-target 40-yard game doesn't explode it)
    yds = _trail_sum(df, "receiving_yards", roll)
    tgt = _trail_sum(df, "targets", roll)
    df["yds_per_target_l6"] = (yds / tgt.where(tgt > 0)).clip(0, 25)
    df["games_prior"] = df.groupby("player_id").cumcount().clip(upper=16)

    df["is_te"] = (df["position"] == "TE").astype(int)
    df["is_rb"] = (df["position"] == "RB").astype(int)
    for col, v in _FILL.items():
        df[col] = df[col].astype(float).fillna(v)
    df["is_home"] = df["is_home"].fillna(0).astype(int)

    from ..models.nfl_yards import FEATURES
    keep = ["player", "player_id", "player_key", "position", "team", "opponent",
            "season", "week", "game_id", "game_date"] + FEATURES + ["receiving_yards"]
    return df[keep].sort_values(["game_date", "player_id"]).reset_index(drop=True)

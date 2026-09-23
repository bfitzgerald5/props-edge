"""Feature builder for NFL yardage props.

Turns raw weekly player data (nflfastR / nfl_data_py style) plus the game's Vegas
lines into the columns models.nfl_yards.FEATURES expects. The heavy lifting in
football is (1) projecting volume and (2) encoding game script from the betting
market, because a blowout script silently caps a starter's opportunities.

Free sources:
  - nflfastR / nfl_data_py : play-by-play, weekly stats, snap counts, air yards, EPA
  - the game's spread + total (from your odds feed) -> team_implied_total, spread

`build_features` computes everything from an in-memory DataFrame so it is unit-testable
offline; `load_raw_weekly` is the adapter you implement against the live source.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

RAW_SCHEMA = [  # one row per player per game, chronological
    "player", "team", "opponent", "season", "week", "game_date",
    "offense_snaps", "team_offense_snaps", "targets", "air_yards",
    "team_air_yards", "receiving_yards", "is_home", "days_rest",
    "team_implied_total", "spread", "opp_pass_def_epa",
]


def _roll_shift_mean(values: pd.Series, key: pd.Series, window: int) -> pd.Series:
    """Trailing mean over the last `window` rows within each key, SHIFTED one row so
    a row never sees its own outcome (prevents leakage). Index-aligned, warning-free."""
    return values.groupby(key).transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())


def build_features(raw: pd.DataFrame, roll: int = 6) -> pd.DataFrame:
    """Compute per-player-game FEATURES from raw weekly data.

    Rolling stats are shifted by one game so a row NEVER sees its own outcome
    (no leakage). Returns identifier columns + models.nfl_yards.FEATURES, plus the
    target `receiving_yards` for training rows.
    """
    df = raw.sort_values(["player", "season", "week"]).copy()

    # opportunity shares
    df["proj_snap_share"] = (df["offense_snaps"] / df["team_offense_snaps"]).clip(0, 1)
    df["air_yards_share"] = (df["air_yards"] / df["team_air_yards"].replace(0, np.nan)).fillna(0).clip(0, 1)

    # recent efficiency: yards per target over the trailing window, shifted
    ypt = (df["receiving_yards"] / df["targets"].replace(0, np.nan))
    df["yards_per_opp_l6"] = _roll_shift_mean(ypt, df["player"], roll).fillna(ypt.median())

    # projected volume: trailing-mean targets (a real system swaps in a dedicated
    # projection or a rotation/usage feed here)
    df["proj_targets"] = _roll_shift_mean(df["targets"], df["player"], roll).fillna(df["targets"].median())

    keep = ["player", "team", "opponent", "season", "week", "game_date",
            "proj_snap_share", "proj_targets", "air_yards_share", "yards_per_opp_l6",
            "team_implied_total", "spread", "opp_pass_def_epa", "is_home", "days_rest",
            "receiving_yards"]
    return df[keep].reset_index(drop=True)


def load_raw_weekly(seasons, vegas: "pd.DataFrame | None" = None,
                    opp_def: "pd.DataFrame | None" = None) -> pd.DataFrame:
    """Live adapter: pull weekly receiver data with nfl_data_py and assemble RAW_SCHEMA.

    Requires `pip install nfl_data_py` and network access (it downloads public
    nflverse parquet files). Returns a DataFrame with exactly the RAW_SCHEMA columns,
    ready for build_features().

    Parameters
    ----------
    seasons : list[int]           e.g. [2023, 2024]
    vegas   : optional DataFrame  per team-week Vegas context, columns:
              [season, week, team, team_implied_total, spread]. Get this from your
              odds feed (implied total = f(game total, spread)). If omitted, those
              columns are filled with NaN and you must join them before modeling.
    opp_def : optional DataFrame  per team-week opponent pass defense, columns:
              [season, week, team, opp_pass_def_epa]. If omitted, filled with 0.0.

    Notes
    -----
    - Uses weekly stats for targets / air yards / receiving yards, snap counts for
      snap share, and a team-week air-yards total (sum of team air yards that week).
    - `days_rest` is approximated from the schedule gap; refine with exact kickoff
      timestamps if you have them.
    """
    import nfl_data_py as nfl

    wk = nfl.import_weekly_data(list(seasons))
    wk = wk[wk["position"].isin(["WR", "TE", "RB"])].copy()

    # team air yards per team-week (denominator for air_yards_share)
    team_ay = (wk.groupby(["season", "week", "recent_team"])["air_yards"]
                 .sum().rename("team_air_yards").reset_index())
    wk = wk.merge(team_ay, on=["season", "week", "recent_team"], how="left")

    # snap counts -> offensive snap share
    snaps = nfl.import_snap_counts(list(seasons))
    snaps = snaps.rename(columns={"player": "player_name"})
    snap_cols = snaps[["season", "week", "player_name", "offense_snaps", "team"]].copy()

    sched = nfl.import_schedules(list(seasons))  # for home/away + rest

    df = wk.rename(columns={
        "player_display_name": "player", "recent_team": "team",
        "opponent_team": "opponent", "air_yards": "air_yards",
        "targets": "targets", "receiving_yards": "receiving_yards",
    })
    df = df.merge(snap_cols, left_on=["season", "week", "player"],
                  right_on=["season", "week", "player_name"], how="left")

    # team offensive snaps per team-week
    team_snaps = (snaps.groupby(["season", "week", "team"])["offense_snaps"]
                       .max().rename("team_offense_snaps").reset_index())
    df = df.merge(team_snaps, on=["season", "week", "team"], how="left")

    # home flag + days rest from schedule
    home = sched[["season", "week", "home_team"]].rename(columns={"home_team": "team"})
    home["is_home"] = 1
    df = df.merge(home, on=["season", "week", "team"], how="left")
    df["is_home"] = df["is_home"].fillna(0).astype(int)
    df["game_date"] = pd.to_datetime(
        sched.set_index(["season", "week"]).get("gameday", pd.Series(dtype=str))
             .reindex(list(zip(df["season"], df["week"]))).values, errors="coerce")
    df = df.sort_values(["player", "season", "week"])
    df["days_rest"] = (df.groupby("player")["game_date"].diff().dt.days).fillna(7)

    # optional context joins
    if vegas is not None:
        df = df.merge(vegas, on=["season", "week", "team"], how="left")
    else:
        df["team_implied_total"] = float("nan"); df["spread"] = float("nan")
    if opp_def is not None:
        df = df.merge(opp_def, on=["season", "week", "team"], how="left")
    else:
        df["opp_pass_def_epa"] = 0.0

    for col in RAW_SCHEMA:
        if col not in df.columns:
            df[col] = float("nan")
    return df[RAW_SCHEMA].reset_index(drop=True)

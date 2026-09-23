"""Feature builder for MLB pitcher-strikeout props.

Assembles models.mlb_strikeouts.FEATURES from raw start-by-start pitcher data plus
opponent-lineup and park context. The two ingredients that matter most are the
projected batters faced (no batters, no strikeouts) and the interaction between the
pitcher's whiff skill and how much the opposing lineup strikes out.

Free sources:
  - pybaseball / Baseball Savant : Statcast (swinging-strike rate, whiffs, K%)
  - FanGraphs : projections, park factors
  - the day's confirmed lineup -> opponent K% / contact rate for THAT lineup

`build_features` runs offline on an in-memory DataFrame; `load_raw_starts` is the
live adapter you implement.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

RAW_SCHEMA = [  # one row per pitcher per start, chronological
    "pitcher", "team", "opponent", "game_date",
    "batters_faced", "strikeouts", "pitches",
    "whiff_pct",          # REAL Baseball Savant whiff% (misses/swing) for the pitcher
    "opp_k_rate", "opp_contact_rate", "park_k_factor", "is_home", "days_rest",
]


def _roll_shift_mean(values: pd.Series, key: pd.Series, window: int) -> pd.Series:
    """Trailing mean over the last `window` starts within each pitcher, SHIFTED one
    start so a row never sees its own outcome (prevents leakage). Warning-free."""
    return values.groupby(key).transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())


def build_features(raw: pd.DataFrame, roll: int = 5) -> pd.DataFrame:
    """Compute per-start FEATURES. Trailing stats are shifted one start (no leakage).
    Returns identifiers + models.mlb_strikeouts.FEATURES + target `strikeouts`.

    Fills for a pitcher's first starts (no history yet) use FIXED league constants, not
    dataset-wide statistics, so no future information leaks into an early-season row.
    """
    # league-average constants (leakage-safe fills; do NOT derive these from `raw`)
    LG_K_PER_BF = 0.22     # ~league K per batter faced
    LG_BF = 24.0           # ~batters faced by a starter
    LG_WHIFF = 0.25        # ~league whiff rate

    df = raw.sort_values(["pitcher", "game_date"]).copy()

    k_rate = df["strikeouts"] / df["batters_faced"].replace(0, np.nan)
    df["k_rate_l5"] = _roll_shift_mean(k_rate, df["pitcher"], roll).fillna(LG_K_PER_BF)
    # projected batters faced: trailing mean (swap in a workload/IP projection live)
    df["proj_batters_faced"] = _roll_shift_mean(
        df["batters_faced"], df["pitcher"], roll).fillna(LG_BF)

    # whiff% is the pitcher's SKILL metric (real, from Baseball Savant / statsapi).
    # Take the incoming per-game whiff (or derive from swinging_strikes, else league
    # avg) and turn it into a LEAKAGE-SAFE trailing mean. When whiff is per-start this
    # updates game-to-game; when it's a season constant the trailing mean stays constant.
    if "whiff_pct" in df.columns:
        raw_whiff = df["whiff_pct"]
    elif "swinging_strikes" in df.columns:
        raw_whiff = df["swinging_strikes"] / df["pitches"].replace(0, np.nan)
    else:
        raw_whiff = pd.Series(LG_WHIFF, index=df.index)
    df["whiff_pct"] = (_roll_shift_mean(raw_whiff, df["pitcher"], roll)
                       .fillna(LG_WHIFF))

    keep = ["pitcher", "team", "opponent", "game_date",
            "proj_batters_faced", "k_rate_l5", "whiff_pct", "opp_k_rate",
            "opp_contact_rate", "park_k_factor", "is_home", "days_rest", "strikeouts"]
    return df[keep].reset_index(drop=True)


def load_raw_starts(pitchers, start_date: str, end_date: str,
                    park_factors: "dict | None" = None,
                    opp_k: "pd.DataFrame | None" = None) -> pd.DataFrame:
    """Live adapter: pull start-by-start pitcher data from Statcast via pybaseball and
    assemble RAW_SCHEMA.

    Requires `pip install pybaseball` and network access (it queries Baseball Savant).
    Statcast is pitch-level, so we aggregate to one row per pitcher per game.

    Parameters
    ----------
    pitchers : list[(name_last, name_first)]  e.g. [("Skenes","Paul"), ("Wheeler","Zack")]
    start_date, end_date : "YYYY-MM-DD" window to pull.
    park_factors : optional {home_team_abbr: k_factor}; defaults to 1.0 (neutral).
    opp_k        : optional DataFrame [game_date, opponent, opp_k_rate, opp_contact_rate];
                   the opposing lineup's strikeout/contact profile for that game. If
                   omitted, filled with league-average placeholders you should replace.

    Returns a DataFrame with exactly RAW_SCHEMA columns, ready for build_features().
    """
    from pybaseball import statcast_pitcher, playerid_lookup

    park_factors = park_factors or {}
    frames = []
    for last, first in pitchers:
        ids = playerid_lookup(last, first)
        if ids.empty:
            continue
        pid = int(ids.iloc[0]["key_mlbam"])
        sc = statcast_pitcher(start_date, end_date, pid)
        if sc is None or sc.empty:
            continue
        sc["game_date"] = pd.to_datetime(sc["game_date"])
        # one plate appearance ends when 'events' is non-null; a strikeout is a K event
        sc["is_pa"] = sc["events"].notna()
        sc["is_k"] = sc["events"].isin(["strikeout", "strikeout_double_play"])
        sc["is_swstr"] = sc["description"].isin(
            ["swinging_strike", "swinging_strike_blocked", "foul_tip"])

        grp = sc.groupby(["game_date"])
        per_start = grp.agg(
            batters_faced=("is_pa", "sum"),
            strikeouts=("is_k", "sum"),
            swinging_strikes=("is_swstr", "sum"),
            pitches=("pitch_type", "size"),
            opponent=("away_team", "first"),  # refine: pitcher's opponent per game
            home_team=("home_team", "first"),
        ).reset_index()
        per_start["pitcher"] = f"{first} {last}"
        per_start["team"] = ""  # fill from schedule if you need it
        per_start["park_k_factor"] = per_start["home_team"].map(park_factors).fillna(1.0)
        per_start["is_home"] = 0  # set from schedule; Statcast has home/away teams
        frames.append(per_start)

    if not frames:
        return pd.DataFrame(columns=RAW_SCHEMA)
    df = pd.concat(frames, ignore_index=True).sort_values(["pitcher", "game_date"])
    df["days_rest"] = df.groupby("pitcher")["game_date"].diff().dt.days.fillna(5)

    if opp_k is not None:
        df = df.merge(opp_k, on=["game_date", "opponent"], how="left")
    else:
        df["opp_k_rate"] = 0.22          # league-average placeholders -- replace!
        df["opp_contact_rate"] = 0.78

    for col in RAW_SCHEMA:
        if col not in df.columns:
            df[col] = float("nan")
    return df[RAW_SCHEMA].reset_index(drop=True)
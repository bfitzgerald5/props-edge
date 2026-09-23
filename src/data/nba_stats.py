"""Feature builder + live adapter for the NBA points model.

Assembles models.nba_points.FEATURES from raw player game-logs plus team context.
The single most important thing to get right is the MINUTES projection -- injuries,
blowout risk, and rotation changes move a points prop more than anything else, so in
production you replace the trailing-minutes proxy here with a real rotation/inactives
feed.

Free sources:
  - nba_api (stats.nba.com): player game logs (MIN, PTS, FGA, FTA, TOV), team
    advanced stats (PACE, DEF_RATING)
  - pbpstats / Cleaning the Glass: lineup + on/off, possession-level detail

`build_features` runs offline on an in-memory DataFrame (unit-testable); `load_raw_gamelogs`
is the nba_api adapter you run live.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

RAW_SCHEMA = [  # one row per player per game, chronological
    "player", "team", "opponent", "game_date",
    "minutes", "points", "fga", "fta", "tov",
    "team_pace", "opp_def_rating", "is_home", "days_rest",
]


def _roll_shift_mean(values: pd.Series, key: pd.Series, window: int) -> pd.Series:
    """Trailing mean over the last `window` games within each player, SHIFTED one game
    so a row never sees its own outcome (prevents leakage). Warning-free."""
    return values.groupby(key).transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())


def build_features(raw: pd.DataFrame, roll: int = 10) -> pd.DataFrame:
    """Compute per-player-game FEATURES from raw game logs.

    Returns identifiers + models.nba_points.FEATURES + target `points`.
      - proj_minutes    : trailing mean minutes (replace with a rotation projection live)
      - usage_rate      : trailing mean of a usage proxy = (FGA + 0.44*FTA + TOV)/minutes
      - pace            : this game's team pace (contemporaneous, known pre-game)
      - opp_def_rating  : this game's opponent defensive rating (contemporaneous)
      - pts_per_min_l10 : trailing scoring rate over the window
      - is_home, days_rest
    """
    df = raw.sort_values(["player", "game_date"]).copy()

    usage_proxy = (df["fga"] + 0.44 * df["fta"] + df["tov"]) / df["minutes"].replace(0, np.nan)
    ppm = df["points"] / df["minutes"].replace(0, np.nan)

    df["proj_minutes"] = _roll_shift_mean(df["minutes"], df["player"], roll).fillna(df["minutes"].median())
    df["usage_rate"] = _roll_shift_mean(usage_proxy, df["player"], roll).fillna(usage_proxy.median())
    df["pts_per_min_l10"] = _roll_shift_mean(ppm, df["player"], roll).fillna(ppm.median())
    df["pace"] = df["team_pace"]                 # contemporaneous matchup context
    df["opp_def_rating"] = df["opp_def_rating"]

    keep = ["player", "team", "opponent", "game_date",
            "proj_minutes", "usage_rate", "pace", "opp_def_rating", "pts_per_min_l10",
            "is_home", "days_rest", "points"]
    return df[keep].reset_index(drop=True)


def load_raw_gamelogs(season: str, season_type: str = "Regular Season") -> pd.DataFrame:
    """Live adapter: pull player game logs + team context via nba_api -> RAW_SCHEMA.

    Requires `pip install nba_api` and network access (queries stats.nba.com).

    Parameters
    ----------
    season : e.g. "2024-25"
    season_type : "Regular Season" | "Playoffs"

    Notes
    -----
    - Player logs give MIN, PTS, FGA, FTA, TOV, MATCHUP, GAME_DATE, HOME/AWAY.
    - Team PACE and DEF_RATING come from the season Advanced table (season-level here;
      for sharper features pull per-game advanced box scores). We attach the OPPONENT's
      DEF_RATING and the player's own TEAM PACE.
    """
    from nba_api.stats.endpoints import playergamelogs, leaguedashteamstats

    logs = playergamelogs.PlayerGameLogs(
        season_nullable=season, season_type_nullable=season_type
    ).get_data_frames()[0]

    # season-level team advanced context (PACE, DEF_RATING) keyed by team abbreviation
    adv = leaguedashteamstats.LeagueDashTeamStats(
        season=season, season_type_all_star=season_type, measure_type_detailed_defense="Advanced"
    ).get_data_frames()[0]
    team_pace = dict(zip(adv["TEAM_ID"], adv["PACE"]))
    team_def = dict(zip(adv["TEAM_ID"], adv["DEF_RATING"]))
    abbr_to_id = {}  # MATCHUP strings use abbreviations; map via the logs themselves
    for _, r in logs.iterrows():
        abbr_to_id[r["TEAM_ABBREVIATION"]] = r["TEAM_ID"]

    def opp_abbr(matchup: str) -> str:
        # "LAL vs. BOS" or "LAL @ BOS" -> "BOS"
        return matchup.replace("vs.", "@").split("@")[-1].strip()

    out = pd.DataFrame({
        "player": logs["PLAYER_NAME"],
        "team": logs["TEAM_ABBREVIATION"],
        "opponent": logs["MATCHUP"].map(opp_abbr),
        "game_date": pd.to_datetime(logs["GAME_DATE"]),
        "minutes": logs["MIN"], "points": logs["PTS"], "fga": logs["FGA"],
        "fta": logs["FTA"], "tov": logs["TOV"],
        "is_home": (~logs["MATCHUP"].str.contains("@")).astype(int),
    })
    out["team_pace"] = logs["TEAM_ID"].map(team_pace)
    out["opp_def_rating"] = out["opponent"].map(abbr_to_id).map(team_def)
    out = out.sort_values(["player", "game_date"])
    out["days_rest"] = out.groupby("player")["game_date"].diff().dt.days.fillna(3).clip(0, 10)

    for col in RAW_SCHEMA:
        if col not in out.columns:
            out[col] = float("nan")
    return out[RAW_SCHEMA].reset_index(drop=True)

"""Real NFL ingestion from nflverse (nflfastR data) -> receiving-yards RAW_SCHEMA.

nflverse publishes free, complete historical data as public CSVs (verified reachable).
This adapter pulls three real pieces and joins them, including the OPPONENT matchup:
  - weekly player stats  : targets, air yards, receiving yards, snaps proxy
  - games                : real closing spread + total  -> game script features
  - opponent pass defense: receiving yards allowed per game by each defense
                           (season-to-date, leakage-shifted) -> the matchup factor

Needs network (`urllib`); run on your machine. Code-complete; the large season CSVs
are too big to fetch inside the build sandbox, so this was not executed here.
"""
from __future__ import annotations
import io
import urllib.request
import numpy as np
import pandas as pd

WEEKLY_URL = ("https://github.com/nflverse/nflverse-data/releases/download/"
              "player_stats/player_stats_{season}.csv")
GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"


def _read_csv(url: str) -> pd.DataFrame:
    req = urllib.request.Request(url, headers={"User-Agent": "props-edge/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return pd.read_csv(io.BytesIO(r.read()))


def fetch_weekly(season: int) -> pd.DataFrame:
    return _read_csv(WEEKLY_URL.format(season=season))


def fetch_games() -> pd.DataFrame:
    return _read_csv(GAMES_URL)


def _implied_totals(games: pd.DataFrame) -> pd.DataFrame:
    """Per team-week implied points from the real spread + total.
    implied_team_total = total/2 - spread/2  (favorite's spread is negative)."""
    rows = []
    for _, g in games.iterrows():
        tot, spr = g.get("total_line"), g.get("spread_line")
        if pd.isna(tot) or pd.isna(spr):
            continue
        # spread_line is home spread in nfldata (home favored => negative)
        home_it = tot / 2.0 - spr / 2.0
        away_it = tot / 2.0 + spr / 2.0
        rows += [
            {"season": g["season"], "week": g["week"], "team": g["home_team"],
             "team_implied_total": home_it, "spread": spr},
            {"season": g["season"], "week": g["week"], "team": g["away_team"],
             "team_implied_total": away_it, "spread": -spr},
        ]
    return pd.DataFrame(rows)


def _opp_pass_defense(weekly: pd.DataFrame) -> pd.DataFrame:
    """Real opponent pass defense: receiving yards each defense allowed per game,
    season-to-date and SHIFTED one week (no leakage). Higher = weaker pass D.
    Standardised to a ~EPA-like scale so it plugs into FEATURES.opp_pass_def_epa."""
    allowed = (weekly.groupby(["season", "week", "opponent_team"])["receiving_yards"]
               .sum().reset_index()
               .rename(columns={"opponent_team": "team", "receiving_yards": "yds_allowed"}))
    allowed = allowed.sort_values(["team", "season", "week"])
    allowed["std_to_date"] = (allowed.groupby("team")["yds_allowed"]
                              .transform(lambda s: s.shift(1).expanding().mean()))
    mu, sd = allowed["std_to_date"].mean(), allowed["std_to_date"].std() or 1.0
    allowed["opp_pass_def_epa"] = (allowed["std_to_date"] - mu) / sd * 0.1  # ~EPA scale
    return allowed[["season", "week", "team", "opp_pass_def_epa"]]


def to_raw(season: int, positions=("WR", "TE", "RB")) -> pd.DataFrame:
    """Assemble the NFL RAW_SCHEMA (see data.nfl_stats.RAW_SCHEMA) for one season,
    with real opponent pass-defense + real Vegas game script attached."""
    from .nfl_stats import RAW_SCHEMA
    wk = fetch_weekly(season)
    wk = wk[wk["position"].isin(positions)].copy()

    team_air = (wk.groupby(["season", "week", "recent_team"])["air_yards"]
                .sum().reset_index().rename(columns={"air_yards": "team_air_yards"}))
    wk = wk.merge(team_air, on=["season", "week", "recent_team"], how="left")

    games = fetch_games()
    it = _implied_totals(games)
    oppdef = _opp_pass_defense(wk)

    df = wk.rename(columns={"player_display_name": "player", "recent_team": "team",
                            "opponent_team": "opponent"})
    df = df.merge(it, left_on=["season", "week", "team"],
                  right_on=["season", "week", "team"], how="left")
    # opponent's pass defense = the DEFENSE the receiver faces
    df = df.merge(oppdef.rename(columns={"team": "opponent"}),
                  on=["season", "week", "opponent"], how="left")

    df["offense_snaps"] = df.get("offense_snaps", np.nan)
    df["team_offense_snaps"] = 65
    df["is_home"] = 0            # set from schedule if needed
    df["days_rest"] = 7
    df["game_date"] = df["season"].astype(str) + "-W" + df["week"].astype(str)
    for col in RAW_SCHEMA:
        if col not in df.columns:
            df[col] = np.nan
    return df[RAW_SCHEMA].reset_index(drop=True)

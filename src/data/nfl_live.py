"""Real NFL ingestion from nflverse -> point-in-time receiving-yards RAW_SCHEMA.

The NFL counterpart of mlb_live.py. Everything here is free, public, and verified
reachable (nflverse GitHub releases):

  stats_player_week_{season}.csv  weekly player stats (targets, rec yards, air yards,
                                  target share, game_id, opponent)
  snap_counts_{season}.csv        offensive snap share per player-game (PFR ids)
  players.csv                     id crosswalk: gsis_id (stats) <-> pfr_id (snaps)
  nfldata games.csv               schedule: kickoff date, home/away, rest days, and the
                                  CLOSING spread + total (known before kickoff)

Two things make this backtest-safe (no leakage):
  * Every row is ONE player-game with that game's realized values only. All trailing
    features are built in nfl_stats.build_features, shifted one game.
  * The opponent pass-defense feature is computed AS OF each game: only the defense's
    games strictly before that week (`attach_opp_def_asof`).

The live forward test uses the exact same code path: `upcoming_rows()` appends a row
for the next game with the target left blank, and build_features fills in its trailing
features from completed games only. Train-time and bet-time features are identical.

Downloads are cached under data/cache/nfl/. Completed seasons never change, so they
are read from disk after the first pull; the current season is re-downloaded when the
cache is older than `max_age_hours`.
"""
from __future__ import annotations
import io
import os
import re
import time
import unicodedata
import urllib.request
import datetime as dt
import numpy as np
import pandas as pd

RELEASES = "https://github.com/nflverse/nflverse-data/releases/download"
WEEKLY_URL = RELEASES + "/stats_player/stats_player_week_{season}.csv"
SNAPS_URL = RELEASES + "/snap_counts/snap_counts_{season}.csv"
PLAYERS_URL = RELEASES + "/players/players.csv"
GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"

CACHE_DIR = os.path.join("data", "cache", "nfl")
POSITIONS = ("WR", "TE", "RB")

# Shrink a defense's yards-allowed toward league average by this many "phantom" games,
# so a week-2 defense isn't judged on one game.
OPP_DEF_SHRINK_GAMES = 4.0


# ------------------------------- download ---------------------------------- #

def _current_season(today: "dt.date | None" = None) -> int:
    """NFL season year: Jan-Feb games belong to the previous calendar year's season."""
    today = today or dt.date.today()
    return today.year if today.month >= 3 else today.year - 1


def _read_csv(url: str, cache_name: str, max_age_hours: "float | None") -> pd.DataFrame:
    """Download a CSV with a disk cache. max_age_hours=None means cache forever."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, cache_name)
    fresh = os.path.exists(path) and (
        max_age_hours is None or (time.time() - os.path.getmtime(path)) < max_age_hours * 3600)
    if not fresh:
        req = urllib.request.Request(url, headers={"User-Agent": "props-edge/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            body = r.read()
        with open(path, "wb") as f:
            f.write(body)
    return pd.read_csv(path, low_memory=False)


def _age(season: int, max_age_hours: float) -> "float | None":
    return max_age_hours if season >= _current_season() else None


def fetch_weekly(season: int, max_age_hours: float = 6) -> pd.DataFrame:
    return _read_csv(WEEKLY_URL.format(season=season), f"stats_player_week_{season}.csv",
                     _age(season, max_age_hours))


def fetch_snaps(season: int, max_age_hours: float = 6) -> pd.DataFrame:
    return _read_csv(SNAPS_URL.format(season=season), f"snap_counts_{season}.csv",
                     _age(season, max_age_hours))


def fetch_players(max_age_hours: float = 24 * 7) -> pd.DataFrame:
    return _read_csv(PLAYERS_URL, "players.csv", max_age_hours)


def fetch_games(max_age_hours: float = 6) -> pd.DataFrame:
    g = _read_csv(GAMES_URL, "games.csv", max_age_hours)
    g["gameday"] = pd.to_datetime(g["gameday"])
    return g


# ------------------------------- names ------------------------------------- #

_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def normalize_name(name: str) -> str:
    """Join key for player names across sources ("Marvin Harrison Jr." from the odds
    feed vs "Marvin Harrison" in nflverse; "D.K. Metcalf" vs "DK Metcalf")."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    s = _SUFFIX.sub("", s)
    return re.sub(r"[^a-z ]", "", re.sub(r"\s+", " ", s)).strip()


_ALIASES: "dict | None" = None


def canonical_key(name: str) -> str:
    """Sportsbook name -> the normalized nflverse display-name key.

    Books often use legal first names where nflverse uses the common one
    ("Kenneth Gainwell" vs "Kenny Gainwell", "Joshua Palmer" vs "Josh Palmer"). Any
    first_name / football_name / common_first_name + last_name variant that points to
    exactly ONE skill-position player is mapped to that player's display name;
    ambiguous variants are left alone rather than guessed."""
    global _ALIASES
    key = normalize_name(name)
    if _ALIASES is None:
        p = fetch_players()
        p = p[p["position"].isin(POSITIONS + ("QB", "FB"))]
        cand: dict = {}
        for _, r in p.iterrows():
            disp = normalize_name(r["display_name"])
            for first in {r.get("first_name"), r.get("football_name"), r.get("common_first_name")}:
                if isinstance(first, str) and isinstance(r.get("last_name"), str):
                    cand.setdefault(normalize_name(f"{first} {r['last_name']}"), set()).add(disp)
        displays = set(p["display_name"].dropna().map(normalize_name))
        _ALIASES = {k: next(iter(v)) for k, v in cand.items()
                    if len(v) == 1 and k not in displays}
    return _ALIASES.get(key, key)


# ------------------------------- schedule ---------------------------------- #

def team_games(games: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game from the schedule: date, opponent, home flag, rest,
    and the CLOSING spread/total turned into this team's spread + implied points.

    nflverse spread_line is the HOME team's expected margin: POSITIVE = home favored
    (verified: corr(spread_line, home margin) = +0.49 on 2024). We output `spread` in
    the betting convention -- NEGATIVE = this team favored -- and
    implied points = total/2 + expected_margin/2.
    """
    g = games.copy()
    home = pd.DataFrame({
        "game_id": g["game_id"], "season": g["season"], "week": g["week"],
        "game_type": g["game_type"], "game_date": g["gameday"], "gametime": g["gametime"],
        "team": g["home_team"], "opponent": g["away_team"], "is_home": 1,
        "days_rest": g["home_rest"], "spread": -g["spread_line"],
        "team_implied_total": g["total_line"] / 2 + g["spread_line"] / 2,
        "final": g["result"].notna()})
    away = pd.DataFrame({
        "game_id": g["game_id"], "season": g["season"], "week": g["week"],
        "game_type": g["game_type"], "game_date": g["gameday"], "gametime": g["gametime"],
        "team": g["away_team"], "opponent": g["home_team"], "is_home": 0,
        "days_rest": g["away_rest"], "spread": g["spread_line"],
        "team_implied_total": g["total_line"] / 2 - g["spread_line"] / 2,
        "final": g["result"].notna()})
    out = pd.concat([home, away], ignore_index=True)
    # neutral-site games (London etc.) still have a nominal home team; fine for a flag
    return out.sort_values(["season", "week", "team"]).reset_index(drop=True)


# ------------------------------ opponent D --------------------------------- #

def _yards_allowed(weekly: pd.DataFrame) -> pd.DataFrame:
    """Receiving yards each defense allowed per game (all positions)."""
    w = weekly[weekly["season_type"].isin(["REG", "POST"])]
    return (w.groupby(["season", "week", "opponent_team"])["receiving_yards"].sum()
             .reset_index().rename(columns={"opponent_team": "team",
                                            "receiving_yards": "yds_allowed"}))


def opp_def_asof(allowed: pd.DataFrame, keys: pd.DataFrame,
                 k: float = OPP_DEF_SHRINK_GAMES) -> pd.DataFrame:
    """For each (season, week, team=DEFENSE) in `keys`, the defense's receiving yards
    allowed per game using ONLY games strictly before that week of that season, shrunk
    toward the league average over the same prior window, expressed as yards above
    league average (higher = softer pass defense).

    Week 1 (no prior games this season) falls back to the league average of the prior
    season -> feature 0. Works for unplayed weeks too, which is what the live run needs.
    """
    out = []
    for (season, week), grp in keys.groupby(["season", "week"]):
        prior = allowed[(allowed["season"] == season) & (allowed["week"] < week)]
        if len(prior):
            league = prior["yds_allowed"].mean()
        else:
            prev = allowed[allowed["season"] == season - 1]
            league = prev["yds_allowed"].mean() if len(prev) else np.nan
        per_team = prior.groupby("team")["yds_allowed"].agg(["sum", "count"])
        for team in grp["team"].unique():
            s, n = (per_team.loc[team, "sum"], per_team.loc[team, "count"]) \
                if team in per_team.index else (0.0, 0)
            shrunk = (s + k * league) / (n + k) if pd.notna(league) else np.nan
            out.append({"season": season, "week": week, "team": team,
                        "opp_def_rec_yds": (shrunk - league) if pd.notna(league) else 0.0})
    return pd.DataFrame(out)


# ------------------------------- raw build --------------------------------- #

def _snap_share(seasons, players: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for s in seasons:
        try:
            frames.append(fetch_snaps(s))
        except Exception as e:  # snap file can lag a day behind stats
            print(f"  (snap counts {s} unavailable: {e})")
    if not frames:
        return pd.DataFrame(columns=["game_id", "player_id", "offense_pct"])
    sn = pd.concat(frames, ignore_index=True)
    xwalk = players[["gsis_id", "pfr_id"]].dropna().drop_duplicates("pfr_id")
    sn = sn.merge(xwalk, left_on="pfr_player_id", right_on="pfr_id", how="inner")
    return (sn.rename(columns={"gsis_id": "player_id"})
              [["game_id", "player_id", "offense_pct"]]
              .drop_duplicates(["game_id", "player_id"]))


def _played_without_stats(seasons, wk: pd.DataFrame, players: pd.DataFrame,
                          positions, include_post: bool) -> pd.DataFrame:
    """Player-games where a receiver took offensive snaps but has NO weekly stat row
    (nflverse only writes a row when a player records a stat). These are real 0-yard
    games -- usually unders that cashed -- and must not vanish from the backtest."""
    frames = []
    for s_ in seasons:
        try:
            frames.append(fetch_snaps(s_))
        except Exception:
            pass
    if not frames:
        return wk.iloc[0:0]
    sn = pd.concat(frames, ignore_index=True)
    sn = sn[sn["position"].isin(positions) & (sn["offense_snaps"] > 0)]
    if not include_post:
        sn = sn[sn["game_type"] == "REG"]
    xwalk = players[["gsis_id", "pfr_id", "display_name"]].dropna(subset=["gsis_id", "pfr_id"])
    sn = sn.merge(xwalk.drop_duplicates("pfr_id"), left_on="pfr_player_id",
                  right_on="pfr_id", how="inner")
    have = set(zip(wk["game_id"], wk["player_id"]))
    sn = sn[[(g, p) not in have for g, p in zip(sn["game_id"], sn["gsis_id"])]]
    return pd.DataFrame({
        "player_id": sn["gsis_id"], "player_display_name": sn["display_name"],
        "position": sn["position"], "season": sn["season"], "week": sn["week"],
        "season_type": np.where(sn["game_type"] == "REG", "REG", "POST"),
        "game_id": sn["game_id"], "team": sn["team"], "opponent_team": sn["opponent"],
        "targets": 0, "receiving_yards": 0.0, "receiving_air_yards": 0.0,
        "target_share": 0.0, "air_yards_share": 0.0})


def build_raw(seasons, positions=POSITIONS, include_post: bool = True) -> pd.DataFrame:
    """Completed player-games for `seasons` in nfl_stats.RAW_SCHEMA. One row per
    player per game with that game's realized stats + pregame context (closing
    spread/total, rest, home) + point-in-time opponent defense."""
    from .nfl_stats import RAW_SCHEMA
    seasons = sorted(set(int(s) for s in seasons))
    # one extra prior season for the week-1 league-average fallback of opp defense
    wk_all = pd.concat([fetch_weekly(s) for s in seasons], ignore_index=True)
    try:
        wk_prev = fetch_weekly(seasons[0] - 1)
    except Exception:
        wk_prev = wk_all.iloc[0:0]
    allowed = _yards_allowed(pd.concat([wk_prev, wk_all], ignore_index=True))

    types = ["REG", "POST"] if include_post else ["REG"]
    wk = wk_all[wk_all["position"].isin(positions) & wk_all["season_type"].isin(types)].copy()
    players = fetch_players()
    zero = _played_without_stats(seasons, wk, players, positions, include_post)
    wk = pd.concat([wk, zero], ignore_index=True)

    tg = team_games(fetch_games())
    wk = wk.merge(tg.drop(columns=["season", "week", "opponent"]),
                  on=["game_id", "team"], how="left")

    snaps = _snap_share(seasons, players)
    wk = wk.merge(snaps, on=["game_id", "player_id"], how="left")

    keys = wk[["season", "week", "opponent_team"]].drop_duplicates().rename(
        columns={"opponent_team": "team"})
    od = opp_def_asof(allowed, keys).rename(columns={"team": "opponent_team"})
    wk = wk.merge(od, on=["season", "week", "opponent_team"], how="left")

    df = wk.rename(columns={"player_display_name": "player", "opponent_team": "opponent",
                            "receiving_air_yards": "air_yards"})
    df["player_key"] = df["player"].map(normalize_name)
    df["receiving_yards"] = df["receiving_yards"].astype(float)
    return df[RAW_SCHEMA].sort_values(["game_date", "player_id"]).reset_index(drop=True)


def upcoming_rows(history_raw: pd.DataFrame, player_keys, game_date,
                  seasons_for_def=None) -> pd.DataFrame:
    """Pregame rows for players with a posted line on `game_date` (ET calendar date).

    For each normalized player name: take their most recent team from history, find
    that team's game on `game_date` in the schedule, and build a RAW_SCHEMA row with the
    pregame context filled in and the realized stats left blank (NaN). Concatenate with
    history and run build_features -> the trailing features for this row are computed
    from completed games only, exactly as in the backtest.

    Players whose latest team has no game that day (traded, name mismatch) are skipped
    and reported via the returned frame's .attrs["skipped"].
    """
    from .nfl_stats import RAW_SCHEMA
    game_date = pd.Timestamp(game_date).normalize()
    tg = team_games(fetch_games())
    today_games = tg[tg["game_date"] == game_date]

    last = (history_raw.sort_values("game_date")
                       .groupby("player_key").tail(1).set_index("player_key"))
    rows, skipped = [], []
    for key in pd.unique(pd.Series(list(player_keys))):
        if key not in last.index:
            skipped.append((key, "no nflverse history")); continue
        p = last.loc[key]
        g = today_games[today_games["team"] == p["team"]]
        if g.empty:
            skipped.append((key, f"{p['team']} has no game on {game_date.date()}")); continue
        g = g.iloc[0]
        rows.append({
            "player": p["player"], "player_id": p["player_id"], "player_key": key,
            "position": p["position"], "team": p["team"], "opponent": g["opponent"],
            "season": int(g["season"]), "week": int(g["week"]), "game_id": g["game_id"],
            "game_date": game_date, "is_home": g["is_home"], "days_rest": g["days_rest"],
            "spread": g["spread"], "team_implied_total": g["team_implied_total"]})
    up = pd.DataFrame(rows)
    if not up.empty:
        seasons = sorted(set(up["season"]))
        frames = [f for f in (_safe_weekly(x) for x in [seasons[0] - 1] + seasons)
                  if f is not None]
        allowed = _yards_allowed(pd.concat(frames, ignore_index=True))
        od = opp_def_asof(allowed, up[["season", "week", "opponent"]]
                          .rename(columns={"opponent": "team"}).drop_duplicates())
        up = up.merge(od.rename(columns={"team": "opponent"}),
                      on=["season", "week", "opponent"], how="left")
        for col in RAW_SCHEMA:
            if col not in up.columns:
                up[col] = np.nan
        up = up[RAW_SCHEMA]
    up.attrs["skipped"] = skipped
    return up


def _safe_weekly(season):
    try:
        return fetch_weekly(season)
    except Exception:
        return None


# ------------------------------- settling ---------------------------------- #

def actual_receiving_yards(player_key: str, team: str, game_date) -> "tuple[str, float | None]":
    """Settle one prop from nflverse. Returns (status, yards):
        ("final", yds)    game final and the player recorded a stat row, or played
                          offensive snaps without a catch (-> 0 yards)
        ("void", None)    game final, stats published, player took no offensive snap
                          (books void props for players who don't play)
        ("pending", None) game not final yet, or nflverse hasn't published it yet
    """
    game_date = pd.Timestamp(game_date).normalize()
    g = team_games(fetch_games())
    g = g[(g["game_date"] == game_date) & (g["team"] == team)]
    if g.empty or not bool(g["final"].iloc[0]):
        return ("pending", None)
    gid, season = g["game_id"].iloc[0], int(g["season"].iloc[0])
    wk = fetch_weekly(season)
    wk = wk[wk["game_id"] == gid]
    if wk.empty:
        return ("pending", None)  # nflverse hasn't published that game yet
    hit = wk[wk["player_display_name"].map(normalize_name) == player_key]
    if len(hit):
        return ("final", float(hit["receiving_yards"].fillna(0).sum()))
    sn = fetch_snaps(season)
    sn = sn[sn["game_id"] == gid]
    if sn.empty:
        return ("pending", None)  # snap file lags; decide next run
    played = sn[(sn["player"].map(normalize_name) == player_key) & (sn["offense_snaps"] > 0)]
    return ("final", 0.0) if len(played) else ("void", None)

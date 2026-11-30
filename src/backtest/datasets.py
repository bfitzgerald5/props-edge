"""Leakage-safe backtest frames: point-in-time features joined to REAL posted lines.

Shared by every real-lines backtest (nfl_backtest_real.py, mlb_backtest_real.py,
market_informed_backtest.py) so they all evaluate exactly the same props.

Each loader returns:
    feat   every player-game with point-in-time features (training history)
    df     the subset that has a real line: features + line, open odds, close line/odds,
           plus `mkt_fair_over` -- DraftKings' devigged OPEN probability of the over
           (known at bet time; the close is used only for CLV)
    lines  the cleaned lines table (for match-rate reporting)
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

from ..devig import devig_shin

LINE_COLS = ["game_date", "player_key", "line", "over_odds", "under_odds",
             "close_over_odds", "close_under_odds", "close_line"]


def load_lines(path: str, market: str, key_fn) -> pd.DataFrame:
    """Read purchased history (LINES_SCHEMA) or raw collector snapshots -> one row per
    (game_date, player) with open line/odds and close line/odds."""
    lines = pd.read_csv(path)
    if "captured_at" in lines.columns:  # raw snapshot file -> reduce to open/close
        from ..collect.collect_props import to_lines_schema
        lines = to_lines_schema(path)
    if "market" in lines.columns:
        lines = lines[lines["market"] == market]
    lines = lines.copy()
    lines["game_date"] = pd.to_datetime(lines["game_date"])
    lines["player_key"] = lines["player"].map(key_fn)
    lines = lines.drop_duplicates(["game_date", "player_key"])
    if "close_line" not in lines.columns:
        lines["close_line"] = lines["line"]
    return lines


def _add_market(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["mkt_fair_over"] = [devig_shin(o, u)[0] for o, u in zip(df["over_odds"], df["under_odds"])]
    return df


def nfl_frame(lines_path: str, seasons, test_from: int):
    from ..data.nfl_live import build_raw, canonical_key
    from ..data.nfl_stats import build_features
    feat = build_features(build_raw(seasons))
    feat["period"] = feat["season"] * 100 + feat["week"]
    feat = feat.sort_values(["game_date", "player_id"]).reset_index(drop=True)
    lines = load_lines(lines_path, "receiving_yards", canonical_key)
    df = feat.merge(lines[LINE_COLS], on=["game_date", "player_key"], how="inner")
    df = df[df["season"] >= test_from]
    return feat, _add_market(df), lines


def mlb_frame(lines_path: str, per_start_whiff: bool = True, period: str = "week",
              cache_dir: str = os.path.join("data", "cache", "mlb")):
    """As-of MLB dataset for every pitcher in the lines file (statsapi game logs,
    opponent K% from games strictly before each start, optional per-start whiff),
    starts only, grouped by MLBAM id. Cached per season."""
    from ..data.mlb_live import (build_pitcher_dataset, fetch_team_hitting_gamelog,
                                 fetch_active_pitchers)
    from ..data.mlb_stats import build_features
    from ..data.nfl_live import normalize_name   # generic name key (accents, Jr., dots)

    lines = load_lines(lines_path, "strikeouts", normalize_name)
    line_seasons = sorted(lines["game_date"].dt.year.unique())
    seasons = [line_seasons[0] - 1] + line_seasons

    os.makedirs(cache_dir, exist_ok=True)
    lined_keys = set(lines["player_key"])
    frames = []
    for s in seasons:
        path = os.path.join(cache_dir, f"raw_v2_{s}_{'whiff' if per_start_whiff else 'nowhiff'}.csv")
        cached = (pd.read_csv(path, parse_dates=["game_date"]) if os.path.exists(path)
                  else pd.DataFrame())
        pool = fetch_active_pitchers(s, min_starts=1)
        ids = [p["id"] for p in pool if normalize_name(p["name"]) in lined_keys]
        have = set(cached["pitcher_id"]) if not cached.empty else set()
        todo = [i for i in ids if i not in have]
        if todo:
            print(f"  {s}: fetching {len(todo)} pitchers from statsapi "
                  f"({'with' if per_start_whiff else 'without'} per-start whiff) ...")
            tg = fetch_team_hitting_gamelog(s)
            new = build_pitcher_dataset(todo, s, team_gamelog=tg, per_start_whiff=per_start_whiff)
            cached = pd.concat([cached, new], ignore_index=True)
            cached.to_csv(path, index=False)
        print(f"  {s}: {len(cached):,} pitcher games cached")
        frames.append(cached)
    raw = pd.concat(frames, ignore_index=True)
    # STARTS only: known before the game (probable pitchers). Filtering on anything from
    # the outing itself (e.g. batters faced) would drop early knockouts = big unders.
    raw = raw[raw["games_started"] == 1].copy()

    # trailing stats by MLBAM id, not name (two pitchers can share a name)
    names = raw.drop_duplicates("pitcher_id").set_index("pitcher_id")["pitcher"]
    raw["pitcher"] = raw["pitcher_id"].astype(str)
    feat = build_features(raw)
    feat["pitcher_id"] = feat["pitcher"].astype(int)
    feat["pitcher"] = feat["pitcher_id"].map(names)
    feat["player_key"] = feat["pitcher"].map(normalize_name)
    feat["game_date"] = pd.to_datetime(feat["game_date"])
    if period == "week":
        feat["period"] = feat["game_date"] - pd.to_timedelta(feat["game_date"].dt.weekday, unit="D")
    else:
        feat["period"] = feat["game_date"]
    feat = feat.sort_values("game_date").reset_index(drop=True)

    df = feat.merge(lines[LINE_COLS], on=["game_date", "player_key"], how="inner")
    df = df[df["game_date"].dt.year.isin(line_seasons)]
    # a name shared by two pitchers starting the same day can't be matched safely
    df = df[~df.duplicated(["game_date", "player_key"], keep=False)]
    return feat, _add_market(df), lines

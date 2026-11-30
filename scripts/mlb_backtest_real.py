"""MLB pitcher-strikeouts walk-forward backtest against REAL historical lines.

The real-lines counterpart of scripts/demos/demo_mlb_calibration_real.py (which uses synthetic lines).

  Lines  : purchased DraftKings strikeout props (src/collect/odds_history.py --sport mlb)
           or your own collected snapshots (data/lines/mlb_strikeout_snapshots.csv).
  Stats  : the SAME leakage-safe as-of dataset as the calibration script --
           statsapi game logs, opponent K% from games strictly before each start
           (attach_opponent_asof), per-start whiff% trailed and shifted.
  Method : walk forward one period (default: a calendar week) at a time. The model is
           trained ONLY on starts before the period, then bets that period's props:
           the model's own line + P(over) -> compared to the real line -> side with the
           larger edge vs the devigged price -> bet rules (edge 3-20%, fractional Kelly,
           2% cap) -> graded on the real result (pushes refunded).
           EVERY prop is logged with its confidence and graded, bet or not.

Training data includes the season BEFORE the first lined season, so April bets aren't
made by a model that has seen almost nothing.

    python -m src.collect.odds_history --sport mlb --seasons 2025 --start 2025-04-01 --end 2025-04-07
    python scripts/mlb_backtest_real.py --lines data/lines/mlb_strikeouts_history.csv

The stats pull is slow the first time (statsapi, plus one play-by-play call per start
for per-start whiff). It is cached per season in data/cache/mlb/ and only missing
pitchers are fetched on later runs. --no-per-start-whiff is much faster for a first try.
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from src.data.mlb_live import (build_pitcher_dataset, fetch_team_hitting_gamelog,
                               fetch_active_pitchers)
from src.data.mlb_stats import build_features
from src.data.nfl_live import normalize_name   # generic name key (accents, Jr., dots)
import src.models.mlb_strikeouts as M
from src.backtest.walkforward import run_walkforward
from src.backtest.calibration import brier_score, ece
from src.backtest.report import summarize, confidence_report, save
from src.devig import devig_shin

CACHE = os.path.join("data", "cache", "mlb")

ap = argparse.ArgumentParser()
ap.add_argument("--lines", required=True, help="LINES_SCHEMA csv or raw snapshot csv")
ap.add_argument("--period", choices=["week", "day"], default="week",
                help="retrain cadence (week is ~7x faster; both are leakage-free)")
ap.add_argument("--no-per-start-whiff", action="store_true",
                help="skip per-start play-by-play whiff (faster; whiff feature = league avg)")
ap.add_argument("--min-edge", type=float, default=0.03)
ap.add_argument("--max-edge", type=float, default=0.20, help="sanity cap, as in live")
args = ap.parse_args()

# ---------------- 1) real lines ----------------
lines = pd.read_csv(args.lines)
if "captured_at" in lines.columns:  # raw snapshot file -> open/close per prop
    from src.collect.collect_props import to_lines_schema
    lines = to_lines_schema(args.lines)
if "market" in lines.columns:
    lines = lines[lines["market"] == "strikeouts"]
lines = lines.copy()
lines["game_date"] = pd.to_datetime(lines["game_date"])
lines["player_key"] = lines["player"].map(normalize_name)
lines = lines.drop_duplicates(["game_date", "player_key"])
if "close_line" not in lines.columns:
    lines["close_line"] = lines["line"]
moved = lines["close_line"] != lines["line"]
line_seasons = sorted(lines["game_date"].dt.year.unique())
seasons = [line_seasons[0] - 1] + line_seasons
print(f"lines: {len(lines):,} strikeout props, {lines['player_key'].nunique()} pitchers, "
      f"seasons {line_seasons}; training history from {seasons[0]}\n")

# ---------------- 2) leakage-safe as-of stats (cached per season) ----------------
os.makedirs(CACHE, exist_ok=True)
whiff = not args.no_per_start_whiff
lined_keys = set(lines["player_key"])
frames = []
for s in seasons:
    path = os.path.join(CACHE, f"raw_v2_{s}_{'whiff' if whiff else 'nowhiff'}.csv")
    cached = pd.read_csv(path, parse_dates=["game_date"]) if os.path.exists(path) else pd.DataFrame()
    pool = fetch_active_pitchers(s, min_starts=1)
    ids = [p["id"] for p in pool if normalize_name(p["name"]) in lined_keys]
    have = set(cached["pitcher_id"]) if not cached.empty else set()
    todo = [i for i in ids if i not in have]
    if todo:
        print(f"  {s}: fetching {len(todo)} pitchers from statsapi "
              f"({'with' if whiff else 'without'} per-start whiff) ...")
        tg = fetch_team_hitting_gamelog(s)
        new = build_pitcher_dataset(todo, s, team_gamelog=tg, per_start_whiff=whiff)
        cached = pd.concat([cached, new], ignore_index=True)
        cached.to_csv(path, index=False)
    print(f"  {s}: {len(cached):,} pitcher games cached")
    frames.append(cached)
raw = pd.concat(frames, ignore_index=True)
# Keep STARTS only. Whether a pitcher is starting is known before the game (probable
# pitchers); filtering on anything from the outing itself -- e.g. batters faced --
# would silently drop early knockouts (big unders) and bias the test toward overs.
raw = raw[raw["games_started"] == 1].copy()

# Group trailing stats by MLBAM id, not name: two different pitchers can share a name.
names = raw.drop_duplicates("pitcher_id").set_index("pitcher_id")["pitcher"]
raw["pitcher"] = raw["pitcher_id"].astype(str)
feat = build_features(raw)              # trailing + shifted, across seasons
feat["pitcher_id"] = feat["pitcher"].astype(int)
feat["pitcher"] = feat["pitcher_id"].map(names)
feat["player_key"] = feat["pitcher"].map(normalize_name)
feat["game_date"] = pd.to_datetime(feat["game_date"])
if args.period == "week":
    feat["period"] = feat["game_date"] - pd.to_timedelta(feat["game_date"].dt.weekday, unit="D")
else:
    feat["period"] = feat["game_date"]
feat = feat.sort_values("game_date").reset_index(drop=True)

# ---------------- 3) join lines -> walk forward ----------------
df = feat.merge(lines[["game_date", "player_key", "line", "over_odds", "under_odds",
                       "close_over_odds", "close_under_odds", "close_line"]],
                on=["game_date", "player_key"], how="inner")
df = df[df["game_date"].dt.year.isin(line_seasons)]
# a name shared by two pitchers starting the same day can't be matched safely -> drop
df = df[~df.duplicated(["game_date", "player_key"], keep=False)]
print(f"\nmatched {len(df):,} of {len(lines):,} lines to real starts "
      f"({len(df) / max(len(lines), 1):.0%}); line moved open->close on {moved.mean():.0%}")
if df.empty:
    sys.exit("No lines matched -- check dates and pitcher names.")

fair_over = np.array([devig_shin(o, u)[0] for o, u in zip(df["over_odds"], df["under_odds"])])
over = (df["strikeouts"] > df["line"]).astype(int).values
print(f"market (devigged open) Brier on these props: {brier_score(fair_over, over):.4f}  "
      f"ECE {ece(fair_over, over):.4f}")


def wf(**kw):
    return run_walkforward(df, lambda: M.MLBStrikeoutsModel(), M.FEATURES, "strikeouts",
                           train_df=feat, min_train_periods=0, min_edge=args.min_edge,
                           max_edge=args.max_edge, line_grid=np.arange(0.5, 16.0, 1.0),
                           keep_cols=("game_date", "pitcher", "opponent"), **kw)


runs = {"ungated": wf(),
        "gated": wf(calibration_gate=True, max_ece=0.05),
        "gated_isotonic": wf(calibration_gate=True, max_ece=0.05, recalibrate="isotonic")}
for label, bets in runs.items():
    summarize(bets, label)
confidence_report(runs["ungated"])
for label, bets in runs.items():
    save(bets, f"data/ledger/mlb/backtest/{label}")
print("Judge on CLV first (positive avg_clv, beat_close > 50%), ROI second. Positive ROI")
print("with negative CLV is variance or overfit, not edge.")

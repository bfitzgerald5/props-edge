"""Calibration check on the REAL, leakage-safe as-of dataset (the green-light test).

Builds a real multi-pitcher dataset with:
  - per-start real whiff% (as-of date, no leak)
  - as-of opponent K% (only the opponent's games before each start)
  - trailing+shifted features with leakage-safe fills
then runs a walk-forward and measures calibration (Brier, LogLoss, ECE, reliability).

If ECE stays low here -- on HONEST features, not synthetic -- that's the signal the
model is trustworthy enough to justify buying real prop lines to backtest against.

Lines are SYNTHESIZED (round(proj K)+0.5) only to set the over/under threshold; we are
measuring calibration of P(over), which is meaningful regardless of the exact line.

Run (needs network; ~1 call per start, so keep the pitcher list short the first time):
    python scripts/demos/demo_mlb_calibration_real.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
import pandas as pd

from src.data.mlb_live import (build_pitcher_dataset, fetch_team_hitting_gamelog,
                               fetch_active_pitchers)
from src.data.mlb_stats import build_features
import src.models.mlb_strikeouts as M
from src.backtest.walkforward import walkforward_predictions
from src.backtest.calibration import brier_score, log_loss, ece, print_reliability

SEASON = 2024
N_PITCHERS = 40   # keep small first (per-start whiff = 1 PBP call per start). Raise later.

print(f"Building REAL as-of dataset: {N_PITCHERS} pitchers, {SEASON} "
      f"(per-start whiff + as-of opponent). This takes a few minutes...\n")

# real starting-pitcher pool, most starts first
pool = sorted(fetch_active_pitchers(SEASON, min_starts=15),
              key=lambda p: -p["gamesStarted"])[:N_PITCHERS]
ids = [p["id"] for p in pool]
print("pitchers:", ", ".join(p["name"] for p in pool), "\n")

# as-of opponent K% needs team game logs
tg = fetch_team_hitting_gamelog(SEASON)

# leakage-safe raw dataset: as-of opponent + per-start whiff
raw = build_pitcher_dataset(ids, SEASON, team_gamelog=tg, per_start_whiff=True)

# features (trailing+shifted, leakage-safe fills), per pitcher then recombined
feat = pd.concat([build_features(g.sort_values("game_date")).assign(player=n)
                  for n, g in raw.groupby("pitcher")], ignore_index=True)

# walk-forward needs a sortable period and a line threshold
feat["period"] = feat["game_date"]
feat["line"] = np.round(feat["proj_batters_faced"] * feat["k_rate_l5"]) + 0.5

print(f"dataset: {len(feat)} starts across {feat['pitcher'].nunique()} pitchers\n")

configs = [("linear", lambda: M.MLBStrikeoutsModel(force_linear=True))]
if M._HAS_LGB:
    configs.append(("lightgbm", lambda: M.MLBStrikeoutsModel(force_linear=False)))

summary = []
for name, factory in configs:
    preds = walkforward_predictions(feat, factory, M.FEATURES, "strikeouts",
                                    min_train_periods=6)
    if preds.empty:
        print(f"[{name}] no predictions (need more history) -- add pitchers\n")
        continue
    b = brier_score(preds["prob_over"], preds["over"])
    ll = log_loss(preds["prob_over"], preds["over"])
    e = ece(preds["prob_over"], preds["over"])
    summary.append((name, b, ll, e))
    print_reliability(preds["prob_over"], preds["over"], n_bins=8, label=f"[{name}]")
    print()

print(f"{'model':>10} {'Brier':>8} {'LogLoss':>8} {'ECE':>8}   (lower is better)")
for name, b, ll, e in summary:
    print(f"{name:>10} {b:8.4f} {ll:8.4f} {e:8.4f}")

print("\nGreen light to buy lines if ECE is low (~<=0.05) on honest features.")
print("If ECE is high, the model -- not leakage -- needs work before spending money.")
"""Model-quality check: LightGBM vs the linear fallback, judged on CALIBRATION.

Point estimates aren't what matter for betting -- calibrated probabilities are. This
trains both estimators on the same synthetic season (walk-forward, no leakage) and
compares how well their P(over) matches reality, via Brier score, log-loss, expected
calibration error, and a bin-by-bin reliability table.

If lightgbm isn't installed, only the linear model runs and the script says so.
Run:  python scripts/demos/demo_model_quality.py [nfl|mlb]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np

from src.synth import make_nfl_season, make_mlb_season
from src.backtest.walkforward import walkforward_predictions
from src.backtest.calibration import brier_score, log_loss, ece, print_reliability

sport = (sys.argv[1] if len(sys.argv) > 1 else "nfl").lower()
if sport == "mlb":
    import src.models.mlb_strikeouts as M
    feat = make_mlb_season(np.random.default_rng(21)); FEATURES = M.FEATURES
    Model, target, mtp = M.MLBStrikeoutsModel, "strikeouts", 6
else:
    import src.models.nfl_yards as M
    feat = make_nfl_season(np.random.default_rng(11)); FEATURES = M.FEATURES
    Model, target, mtp = M.NFLYardsModel, "receiving_yards", 5

print(f"=== Model quality: {sport.upper()} (lightgbm installed: {M._HAS_LGB}) ===\n")

configs = [("linear", lambda: Model(force_linear=True))]
if M._HAS_LGB:
    configs.append(("lightgbm", lambda: Model(force_linear=False)))

summary = []
for name, factory in configs:
    preds = walkforward_predictions(feat, factory, FEATURES, target, min_train_periods=mtp)
    b = brier_score(preds["prob_over"], preds["over"])
    ll = log_loss(preds["prob_over"], preds["over"])
    e = ece(preds["prob_over"], preds["over"])
    summary.append((name, b, ll, e, preds))
    print_reliability(preds["prob_over"], preds["over"], n_bins=10, label=f"[{name}]")
    print()

print(f"{'model':>10} {'Brier':>8} {'LogLoss':>8} {'ECE':>8}   (lower is better)")
for name, b, ll, e, _ in summary:
    print(f"{name:>10} {b:8.4f} {ll:8.4f} {e:8.4f}")
if not M._HAS_LGB:
    print("\n(install lightgbm to see the boosted-tree row; it should beat linear on"
          "\n all three metrics because the true matchup effect is nonlinear.)")

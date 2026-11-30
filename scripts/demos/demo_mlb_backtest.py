"""Walk-forward backtest demo: MLB pitcher strikeouts. No keys, no network.

Runs ungated, then WITH the calibration gate (only bet once trailing ECE is low
enough on recent out-of-sample predictions). See src/synth.py.
Run: python scripts/demos/demo_mlb_backtest.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from src.synth import make_mlb_season
from src.models.mlb_strikeouts import MLBStrikeoutsModel, FEATURES
import src.models.mlb_strikeouts as M
from src.backtest.walkforward import run_walkforward
from src.backtest.clv import clv_report

feat = make_mlb_season(np.random.default_rng(21))
print(f"MLB walk-forward  (lightgbm={'yes' if M._HAS_LGB else 'no -> linear fallback'})\n")


def show(bets, label):
    print(f"[{label}]  periods bet={bets.attrs.get('periods_bet','-')} "
          f"skipped_by_gate={bets.attrs.get('periods_skipped_calibration',0)}")
    if len(bets):
        r = clv_report(bets)
        print(f"   bets={r['n_bets']}  roi={r['roi']:+.3f}  avg_clv={r['avg_clv']:+.4f}  "
              f"beat_close={r['beat_close_rate']:.2f}")
    else:
        print("   0 bets — model never cleared the calibration gate this run.")
    print()


show(run_walkforward(feat, lambda: MLBStrikeoutsModel(), FEATURES, "strikeouts",
                     min_train_periods=6, min_edge=0.05), "ungated")
show(run_walkforward(feat, lambda: MLBStrikeoutsModel(), FEATURES, "strikeouts",
                     min_train_periods=6, min_edge=0.05,
                     calibration_gate=True, max_ece=0.05), "gated (ECE<=0.05)")

print("The gate is a safety brake: it only lets a model bet once its recent")
print("probabilities are calibrated. Install LightGBM for a better-calibrated model")
print("that clears it. See scripts/demo_model_quality.py.")

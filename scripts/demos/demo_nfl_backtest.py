"""Walk-forward backtest demo: NFL receiving yards. No keys, no network.

Runs the pipeline twice: without the calibration gate, then WITH it. The gate only
lets the model bet a period once it has proven calibrated (trailing ECE <= threshold)
on recent out-of-sample predictions -- a safety brake against phantom edges. See
src/synth.py for the data-generating story. Run: python scripts/demos/demo_nfl_backtest.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from src.synth import make_nfl_season
from src.models.nfl_yards import NFLYardsModel, FEATURES
import src.models.nfl_yards as M
from src.backtest.walkforward import run_walkforward
from src.backtest.clv import clv_report

feat = make_nfl_season(np.random.default_rng(11))
print(f"NFL walk-forward  (lightgbm={'yes' if M._HAS_LGB else 'no -> linear fallback'})\n")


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


def wf(**kw):
    return run_walkforward(feat, lambda: NFLYardsModel(), FEATURES, "receiving_yards",
                           min_train_periods=5, min_edge=0.05, **kw)

show(wf(), "ungated")
show(wf(calibration_gate=True, max_ece=0.05), "gated (ECE<=0.05)")
show(wf(calibration_gate=True, max_ece=0.05, recalibrate="isotonic"),
     "gated + isotonic recal")

print("Ungated trusts the model blindly. The gate benches the linear fallback because")
print("its probabilities are miscalibrated (ECE ~0.09). Rolling ISOTONIC recalibration")
print("corrects those probabilities on recent out-of-sample games, so the same model")
print("now clears the gate and bets. (Platt can't fix this one -- the miscalibration")
print("isn't a simple sigmoid; try recalibrate='platt' to see.)")

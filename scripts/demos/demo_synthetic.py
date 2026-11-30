"""End-to-end demo on synthetic data -- no API keys, no network, no scipy.

Fabricates a season where we KNOW the true scoring distribution, then builds DK
lines that are mostly fair but occasionally soft (mispriced). A good pipeline should
(a) train a calibrated model, (b) find the soft lines, (c) show positive CLV. This is
your smoke test: if the numbers look sane, the wiring is correct.

Run:  python scripts/demos/demo_synthetic.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd

from src.models.nba_points import NBAPointsModel, FEATURES, prob_over, nb_sample
from src.devig import decimal_to_american
from src.pipeline import find_bets
from src.backtest.clv import clv_report

RNG = np.random.default_rng(7)
N_PLAYERS = 60
ROUNDS = 60          # training games per player
DISP_TRUE = 12.0     # true NB dispersion


def true_mean(minutes, usage, pace, opp_def, ppm):
    base = ppm * minutes
    return np.clip(base * (0.9 + 0.4 * usage) * (pace / 100.0) * (opp_def / 110.0), 2, 60)


def sample_features(n):
    return pd.DataFrame({
        "proj_minutes": RNG.uniform(18, 38, n),
        "usage_rate":   RNG.uniform(0.14, 0.34, n),
        "pace":         RNG.uniform(96, 104, n),
        "opp_def_rating": RNG.uniform(105, 118, n),
        "pts_per_min_l10": RNG.uniform(0.45, 0.85, n),
        "is_home":      RNG.integers(0, 2, n),
        "days_rest":    RNG.integers(0, 4, n),
    })


# ---- 1. Training set with known truth -----------------------------------------
rows = []
for _ in range(ROUNDS):
    f = sample_features(N_PLAYERS)
    mu = true_mean(f.proj_minutes, f.usage_rate, f.pace, f.opp_def_rating, f.pts_per_min_l10)
    f["points"] = nb_sample(mu.values, DISP_TRUE, RNG)
    rows.append(f)
train = pd.concat(rows, ignore_index=True)

model = NBAPointsModel().fit(train[FEATURES], train["points"])
print(f"Trained. Estimated NB dispersion r = {model.dispersion_:.1f} (true {DISP_TRUE})")

# ---- 2. A slate with DK lines (some fair, some soft) --------------------------
slate = sample_features(N_PLAYERS).reset_index(drop=True)
slate["player"] = [f"Player_{i}" for i in range(len(slate))]
mu_true = true_mean(slate.proj_minutes, slate.usage_rate, slate.pace,
                    slate.opp_def_rating, slate.pts_per_min_l10).values

book_mu = mu_true * RNG.normal(1.0, 0.06, len(slate))   # book's noisy estimate
lines = np.round(book_mu) + 0.5
p_over_book = np.clip([prob_over(book_mu[i], DISP_TRUE, lines[i]) for i in range(len(slate))],
                      0.05, 0.95)

def add_vig(p):
    return decimal_to_american((1.0 / p) / 1.045)   # inflate implied prob ~4.5%

slate["line"] = lines
slate["over_odds"] = [add_vig(p) for p in p_over_book]
slate["under_odds"] = [add_vig(1 - p) for p in p_over_book]

# ---- 3. Find bets -------------------------------------------------------------
feats = slate[["player"] + FEATURES].copy()
bets = find_bets(slate[["player", "line", "over_odds", "under_odds"]], model, feats,
                 bankroll=1000, min_edge=0.03, kelly_frac=0.25, max_stake_frac=0.02)
print(f"\nFound {len(bets)} +EV bets (edge >= 3%):")
if len(bets):
    print(bets.head(10).to_string(index=False))

# ---- 4. Simulate outcomes + closing line, grade with CLV ----------------------
if len(bets):
    graded = []
    for _, b in bets.iterrows():
        i = int(b["player"].split("_")[1])
        pts = int(nb_sample(np.array([mu_true[i]]), DISP_TRUE, RNG)[0])
        won = (pts > b["line"]) if b["side"] == "over" else (pts < b["line"])
        close_mu = 0.3 * book_mu[i] + 0.7 * mu_true[i]   # close moves toward truth
        cpo = float(np.clip(prob_over(close_mu, DISP_TRUE, b["line"]), 0.05, 0.95))
        graded.append({
            "player": b["player"], "side": b["side"], "bet_odds": b["odds"],
            "close_over_odds": add_vig(cpo), "close_under_odds": add_vig(1 - cpo),
            "won": int(won), "stake": b["stake"],
        })
    rep = clv_report(pd.DataFrame(graded))
    print("\n--- Backtest report ---")
    for k, v in rep.items():
        print(f"  {k:16s}: {v:.4f}" if isinstance(v, float) else f"  {k:16s}: {v}")
    print("\nCLV > 0 and beat_close_rate > 0.5 mean we consistently beat the close,")
    print("the signal that the edge is real (not just variance).")
else:
    print("No bets cleared the edge threshold this run.")

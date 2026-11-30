"""Train the strikeout model on REAL multi-pitcher data.

Loads a real multi-pitcher fixture (Cole, Skubal, Wheeler 2024 — pulled from statsapi),
attaches the real opponent K% matchup, builds features, and trains the actual
MLBStrikeoutsModel across all pitchers (LightGBM if installed, else linear). Then
projects each start and reports how well the model's line tracks reality.

Scale-up: swap the fixture for a full roster via mlb_live.build_pitcher_dataset(...).
Run: python scripts/demos/demo_mlb_train.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd

from src.data.mlb_live import load_team_hitting, attach_opponent
from src.data.mlb_savant import load_whiff_fixture, attach_whiff
from src.data.mlb_stats import build_features
from src.models.mlb_strikeouts import MLBStrikeoutsModel, FEATURES
import src.models.mlb_strikeouts as M

HERE = os.path.dirname(__file__)
PITCHERS = os.path.join(HERE, "..", "..", "data", "fixtures", "pitchers_2024.csv")
TEAMS = os.path.join(HERE, "..", "..", "data", "fixtures", "mlb_team_hitting_2024.csv")
WHIFF = os.path.join(HERE, "..", "..", "data", "fixtures", "mlb_pitcher_whiff_2024.csv")

raw = pd.read_csv(PITCHERS, parse_dates=["game_date"])
raw["team"] = ""
raw["park_k_factor"] = 1.0
raw["days_rest"] = raw.groupby("pitcher")["game_date"].diff().dt.days.fillna(5).clip(0,12)
raw = attach_opponent(raw, load_team_hitting(TEAMS))          # REAL opponent K%/contact
raw = attach_whiff(raw, load_whiff_fixture(WHIFF))            # REAL Savant whiff%
print("real whiff% attached:",
      raw.groupby("pitcher")["whiff_pct"].first().round(3).to_dict())

# features per pitcher (rolling, leakage-safe), then train across ALL pitchers
feats = []
for name, g in raw.groupby("pitcher"):
    f = build_features(g.sort_values("game_date")); f["pitcher"] = name
    feats.append(f)
feat = pd.concat(feats, ignore_index=True)
print(f"REAL training data: {feat['pitcher'].nunique()} pitchers, {len(feat)} starts "
      f"(lightgbm={'yes' if M._HAS_LGB else 'no -> linear'})")

model = MLBStrikeoutsModel().fit(feat[FEATURES], feat["strikeouts"].values)
feat["proj_K"] = model.predict_mean(feat)

# in-sample fit quality on real data
err = (feat["proj_K"] - feat["strikeouts"]).abs().mean()
corr = np.corrcoef(feat["proj_K"], feat["strikeouts"])[0, 1]
print(f"trained NB dispersion r = {model.dispersion_:.1f}")
print(f"projection vs actual K: MAE = {err:.2f}, corr = {corr:.2f}")
print("\nfeature importances (what drives the line):")
if M._HAS_LGB and model.model is not None:
    imp = sorted(zip(FEATURES, model.model.feature_importances_), key=lambda x:-x[1])
    for k,v in imp: print(f"  {k:20s} {v}")
else:
    coef = dict(zip(FEATURES, model._lin_coef[1:]))
    for k,v in sorted(coef.items(), key=lambda x:-abs(x[1])):
        print(f"  {k:20s} {v:+.3f}")

print("\nsample real projections (last 3 starts per pitcher):")
show = feat.groupby("pitcher").tail(3)[["pitcher","opp_k_rate","proj_K","strikeouts"]]
print(show.round(2).to_string(index=False))

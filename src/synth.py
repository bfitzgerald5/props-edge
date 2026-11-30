"""Synthetic season generators for demos and tests.

Each returns a feature DataFrame with a KNOWN ground truth plus a modeled DraftKings
market (open + close). The market has a realistic blind spot: it prices mostly off a
player's recent production and is SLOW to fully bake in the matchup (opponent / park /
game script), which the closing line only moves ~60% of the way toward. A model that
prices the matchup therefore earns positive CLV on extreme matchups -- the same story
in every sport. These are for validating the pipeline, NOT a claim about real markets.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .models.distributions import lognormal_sample, nb_sample
from .models.nfl_yards import prob_over as nfl_prob_over
from .models.mlb_strikeouts import prob_over as mlb_prob_over
from .data.mlb_stats import build_features as mlb_build
from .devig import decimal_to_american


def _vig(p):
    return decimal_to_american((1.0 / np.clip(p, 0.05, 0.95)) / 1.045)


def make_nfl_season(rng: np.random.Generator, n_players: int = 60, weeks: int = 18,
                    cv: float = 0.5) -> pd.DataFrame:
    def role_mean(tgt, ay, eff):
        return np.clip(tgt * (6.0 + 12 * ay) * eff, 5, 160)

    def matchup_mult(tot, spread, oppdef):
        return float(np.clip(1 + 0.12 * (tot - 23.5) / 6.0 - 0.05 * (spread / 10.0)
                             + 1.2 * oppdef, 0.75, 1.30))

    roles = [dict(tgt=rng.uniform(3, 10), ay=rng.uniform(0.08, 0.42),
                  snap=rng.uniform(0.45, 0.9), eff=rng.uniform(0.85, 1.15))
             for _ in range(n_players)]
    rows = []
    for wk in range(1, weeks + 1):
        for pl in range(n_players):
            r = roles[pl]
            tgt = max(1.0, r["tgt"] + rng.normal(0, 0.8))
            ay = float(np.clip(r["ay"] + rng.normal(0, 0.03), 0.03, 0.6))
            snap = float(np.clip(r["snap"] + rng.normal(0, 0.04), 0.3, 0.98))
            tot = rng.uniform(17, 30); spread = rng.uniform(-12, 12); oppdef = rng.uniform(-0.12, 0.12)
            rm = role_mean(tgt, ay, r["eff"]); mm = matchup_mult(tot, spread, oppdef)
            # features are generated directly in models.nfl_yards.FEATURES form (the
            # real point-in-time builder lives in data/nfl_stats.py + data/nfl_live.py)
            rows.append(dict(player=f"WR_{pl}", player_id=f"WR_{pl}", season=2025, week=wk,
                game_date=pd.Timestamp("2025-09-04") + pd.Timedelta(days=7 * (wk - 1)),
                snap_share_l4=snap, targets_l6=tgt, target_share_l6=tgt / 35.0,
                air_yards_share_l6=ay, rec_yds_l6=rm * rng.normal(1.0, 0.1),
                yds_per_target_l6=rm / tgt, games_prior=min(wk - 1, 16),
                team_implied_total=tot, spread=spread, opp_def_rec_yds=oppdef * 300,
                is_home=int(rng.integers(0, 2)), days_rest=7, is_te=0, is_rb=0,
                receiving_yards=float(lognormal_sample(rm * mm, cv, rng)),
                _role_mean=rm, _mm=mm))
    feat = pd.DataFrame(rows)
    feat["period"] = feat["week"]

    book_mu = feat["_role_mean"].values * rng.normal(1.0, 0.04, len(feat))
    close_mu = feat["_role_mean"].values * (1 + 0.60 * (feat["_mm"].values - 1))
    feat["line"] = np.round(book_mu) + 0.5
    pb = np.array([nfl_prob_over(book_mu[i], cv, feat["line"].values[i]) for i in range(len(feat))])
    pc = np.array([nfl_prob_over(close_mu[i], cv, feat["line"].values[i]) for i in range(len(feat))])
    feat["over_odds"] = [_vig(p) for p in pb]; feat["under_odds"] = [_vig(1 - p) for p in pb]
    feat["close_over_odds"] = [_vig(p) for p in pc]; feat["close_under_odds"] = [_vig(1 - p) for p in pc]
    return feat


def make_mlb_season(rng: np.random.Generator, n_pitchers: int = 60, starts: int = 26,
                    disp: float = 10.0) -> pd.DataFrame:
    def role_k(bf, kskill):
        return np.clip(bf * kskill, 2, 13)

    def matchup_mult(opp_k, park):
        return float(np.clip(1 + 2.0 * (opp_k - 0.23) + 0.8 * (park - 1.0), 0.75, 1.30))

    pitchers = [dict(bf=rng.uniform(20, 26), kskill=rng.uniform(0.16, 0.32))
                for _ in range(n_pitchers)]
    rows = []
    for s in range(starts):
        for pi in range(n_pitchers):
            p = pitchers[pi]
            bf = float(np.clip(p["bf"] + rng.normal(0, 1.3), 15, 30))
            opp_k = rng.uniform(0.18, 0.28); park = rng.uniform(0.94, 1.06)
            rk = role_k(bf, p["kskill"]); mm = matchup_mult(opp_k, park)
            tm = float(np.clip(rk * mm, 2, 14))
            rows.append(dict(pitcher=f"SP_{pi}", team="A", opponent="B",
                game_date=pd.Timestamp("2025-04-01") + pd.Timedelta(days=5 * s),
                batters_faced=int(bf), strikeouts=int(nb_sample(np.array([tm]), disp, rng)[0]),
                whiff_pct=float(p["kskill"]), pitches=95, opp_k_rate=opp_k,
                opp_contact_rate=1 - opp_k, park_k_factor=park, is_home=int(rng.integers(0, 2)),
                days_rest=5, _role_k=rk, _mm=mm))
    raw = pd.DataFrame(rows)
    feat = mlb_build(raw).merge(raw[["pitcher", "game_date", "_role_k", "_mm"]],
                                on=["pitcher", "game_date"])
    feat["period"] = feat["game_date"]

    book_mu = feat["_role_k"].values * rng.normal(1.0, 0.05, len(feat))
    close_mu = feat["_role_k"].values * (1 + 0.60 * (feat["_mm"].values - 1))
    feat["line"] = np.round(book_mu) + 0.5
    pb = np.array([mlb_prob_over(book_mu[i], disp, feat["line"].values[i]) for i in range(len(feat))])
    pc = np.array([mlb_prob_over(close_mu[i], disp, feat["line"].values[i]) for i in range(len(feat))])
    feat["over_odds"] = [_vig(p) for p in pb]; feat["under_odds"] = [_vig(1 - p) for p in pb]
    feat["close_over_odds"] = [_vig(p) for p in pc]; feat["close_under_odds"] = [_vig(1 - p) for p in pc]
    return feat

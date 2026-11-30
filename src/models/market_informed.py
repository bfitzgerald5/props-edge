"""Market-informed prop model: does anything we know beat the line?

The stats models (nfl_yards, mlb_strikeouts) predict the stat and then compare their
own line to the book's. Against real DraftKings lines that lost: the market's
probabilities were better, and the model added ~zero information once the line was
known. This model asks the question directly.

    logit P(over) = logit(market's devigged P(over))  +  b0 + b . x

The market's probability is an OFFSET: with every b = 0 the model IS the market and
finds no edges. It is trained on "did the over hit?" over past props that had a real
line, so the coefficients can only move it away from the market where the features
(recent form vs the line, matchup, game script, the market's own price shape) have
predicted which side hits on EARLIER weeks. Pushes are excluded from training.

Two learners:
  kind="logistic"  L2-regularized logistic regression (Newton's method, numpy only).
                   Strength chosen on a time-ordered holdout (last 20% of training
                   props), with "market only" (all b = 0) always a candidate -- if no
                   regularization level beats the market there, the model stays at the
                   market and makes no bets.
  kind="boosted"   LightGBM classifier with the market logit as init_score (it learns
                   only corrections to the market), small trees, heavy regularization.
                   Same holdout check against market-only.

Plugs into backtest.walkforward.run_walkforward. Requires these columns on X: `line`,
`mkt_fair_over`, the feature columns, and (optional) `game_date` for time ordering.
There is no projected stat here, so projection / model_line are reported as NaN.
"""
from __future__ import annotations
import numpy as np

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    _HAS_LGB = False

# engineered + raw features per sport (all known before kickoff / first pitch)
NFL_FEATURES = [
    "mkt_logit",           # market's own price shape (lets the slope differ from 1)
    "log_line",            # where the line sits (low-line props behave differently)
    "gap_l6",              # last-6 average yards vs the line: rec_yds_l6 / line - 1
    "targets_l6", "target_share_l6", "air_yards_share_l6", "snap_share_l4",
    "yds_per_target_l6", "games_prior",
    "team_implied_total", "spread", "opp_def_rec_yds",
    "is_home", "days_rest", "is_te", "is_rb",
]
MLB_FEATURES = [
    "mkt_logit", "line",
    "gap_k",               # trailing BF x K-rate vs the line
    "gap_k_opp",           # same, scaled by opponent K% vs league
    "k_rate_l5", "proj_batters_faced", "whiff_pct", "opp_k_rate",
    "is_home", "days_rest",
]

LAMBDAS = (1.0, 10.0, 100.0, 1000.0)
HOLDOUT_FRAC = 0.2
MIN_TRAIN = 300


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def add_features(df, sport: str):
    """Engineered columns used above. Pure functions of pregame features + the line."""
    df = df.copy()
    df["mkt_logit"] = _logit(df["mkt_fair_over"])
    if sport == "nfl":
        df["log_line"] = np.log(df["line"].clip(lower=0.5))
        df["gap_l6"] = df["rec_yds_l6"] / df["line"].clip(lower=0.5) - 1.0
    else:
        proj = df["proj_batters_faced"] * df["k_rate_l5"]
        df["gap_k"] = proj - df["line"]
        df["gap_k_opp"] = proj * df["opp_k_rate"] / 0.22 - df["line"]
    return df


def _fit_logistic(Z, y, off, lam, sw=None, iters=25):
    """Newton's method for logistic regression with offset; L2 on slopes only.
    sw: optional per-row weights (mean ~1), e.g. recency weights."""
    A = np.column_stack([np.ones(len(Z)), Z])
    w = np.zeros(A.shape[1])
    sw = np.ones(len(y)) if sw is None else sw
    pen = np.full(A.shape[1], lam); pen[0] = 0.0
    for _ in range(iters):
        p = _sigmoid(A @ w + off)
        g = A.T @ (sw * (y - p)) - pen * w
        H = (A * (sw * p * (1 - p))[:, None]).T @ A + np.diag(pen) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


class MarketInformedModel:
    def __init__(self, features, kind: str = "logistic", lambdas=LAMBDAS,
                 min_train: int = MIN_TRAIN, half_lives=(None,)):
        """half_lives: candidate recency half-lives in DAYS (None = all past props
        weighted equally). Chosen on the time-ordered holdout together with lambda, so
        e.g. a league-wide under lean can fade when it stops holding. The default
        (None,) reproduces v1 exactly. features=[] gives the 'market + lean' baseline:
        the market price plus a single learned over/under shift."""
        self.features = list(features)
        self.half_lives = tuple(half_lives)
        self.kind = kind if (kind != "boosted" or _HAS_LGB) else "logistic"
        self.lambdas = lambdas
        self.min_train = min_train
        self.choice_ = "market"      # "market" | lambda | "boosted"
        self.w_ = None
        self.booster_ = None
        self.mu_ = self.sd_ = None

    # ---- data ----
    def _prep(self, X, y=None):
        off = _logit(X["mkt_fair_over"].values)
        Z = X[self.features].astype(float).values
        if y is None:
            return Z, off, None, None
        y = np.asarray(y, float)
        line = X["line"].values.astype(float)
        keep = y != line                              # pushes: no information
        return Z[keep], off[keep], (y[keep] > line[keep]).astype(float), keep

    def _std(self, Z):
        return np.nan_to_num((Z - self.mu_) / self.sd_)

    # ---- fit ----
    @staticmethod
    def _recency(dates, half_life):
        if half_life is None or dates is None:
            return np.ones(len(dates)) if dates is not None else None
        age = (dates.max() - dates) / np.timedelta64(1, "D")
        w = 0.5 ** (age / half_life)
        return w / w.mean()

    def fit(self, X, y):
        if "game_date" in X.columns:                  # holdout must be the LATEST props
            order = np.argsort(X["game_date"].values, kind="stable")
            X, y = X.iloc[order], np.asarray(y)[order]
        Z, off, t, keep = self._prep(X, y)
        dates = (X["game_date"].values[keep].astype("datetime64[ns]")
                 if "game_date" in X.columns else np.zeros(len(t), "datetime64[ns]"))
        self.choice_, self.w_, self.booster_ = "market", None, None
        if len(t) < self.min_train:
            return self                               # not enough history: be the market
        if Z.shape[1]:
            self.mu_ = np.nanmean(Z, axis=0)
            self.sd_ = np.nanstd(Z, axis=0); self.sd_[self.sd_ == 0] = 1.0
        else:                                         # 'market + lean' baseline
            self.mu_, self.sd_ = np.zeros(0), np.ones(0)
        Zs = self._std(Z)

        cut = int(len(t) * (1 - HOLDOUT_FRAC))
        Ztr, Zho, otr, oho, ttr, tho = Zs[:cut], Zs[cut:], off[:cut], off[cut:], t[:cut], t[cut:]
        best, best_loss, best_hl = "market", _logloss(_sigmoid(oho), tho), None
        if self.kind == "logistic" or Z.shape[1] == 0:
            for hl in self.half_lives:
                sw = self._recency(dates[:cut], hl)
                for lam in self.lambdas:
                    w = _fit_logistic(Ztr, ttr, otr, lam, sw)
                    loss = _logloss(_sigmoid(np.column_stack([np.ones(len(Zho)), Zho]) @ w + oho), tho)
                    if loss < best_loss:
                        best, best_loss, best_hl = lam, loss, hl
            if best != "market":
                self.w_ = _fit_logistic(Zs, t, off, best, self._recency(dates, best_hl))
        else:
            params = dict(n_estimators=150, learning_rate=0.02, num_leaves=7,
                          min_child_samples=100, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, reg_lambda=10.0, verbosity=-1)
            for hl in self.half_lives:
                m = lgb.LGBMClassifier(**params).fit(
                    Ztr, ttr, init_score=otr, sample_weight=self._recency(dates[:cut], hl))
                loss = _logloss(_sigmoid(m.predict(Zho, raw_score=True) + oho), tho)
                if loss < best_loss:
                    best, best_loss, best_hl = "boosted", loss, hl
            if best == "boosted":
                self.booster_ = lgb.LGBMClassifier(**params).fit(
                    Zs, t, init_score=off, sample_weight=self._recency(dates, best_hl))
        self.choice_ = best
        self.half_life_ = best_hl
        return self

    # ---- predict ----
    def predict_prob_over(self, X, lines=None):
        Z, off, _, _ = self._prep(X)
        if self.choice_ == "market":
            return _sigmoid(off)
        Zs = self._std(Z)
        if self.choice_ == "boosted":
            return _sigmoid(self.booster_.predict(Zs, raw_score=True) + off)
        return _sigmoid(np.column_stack([np.ones(len(Zs)), Zs]) @ self.w_ + off)

    def predict_mean(self, X):
        return np.full(len(X), np.nan)        # no stat projection in this model

    def model_line(self, X):
        return np.full(len(X), np.nan)        # prices the posted line only

    def coefficients(self):
        """Standardized slopes (logistic only): how far each feature moves the market's
        log-odds per 1 SD. Descriptive -- use on a final all-data fit."""
        if self.w_ is None:
            return {}
        return {"intercept": float(self.w_[0]),
                **{f: float(b) for f, b in zip(self.features, self.w_[1:])}}

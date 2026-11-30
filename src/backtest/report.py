"""Shared reporting for the real-lines backtests (NFL + MLB).

Given the output of run_walkforward (bets, with .attrs["predictions"] holding EVERY
graded prop), print the scoreboard and write the logs:

  <prefix>_predictions.csv  every prop: model projection + model line vs the real line,
                            P(over), side picked, confidence (model_prob), fair prob,
                            edge, decision, stake, actual result, unit profit, CLV
  <prefix>_bets.csv         only the props that passed the bet rules
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from .clv import clv_report
from .calibration import ece

CONF_BINS = [0.0, 0.50, 0.55, 0.60, 0.65, 0.70, 1.01]
EDGE_BINS = [-1.0, 0.0, 0.03, 0.05, 0.08, 0.12, 0.20, 1.0]


def _table(df: pd.DataFrame, col: str, bins) -> pd.DataFrame:
    g = df[df["result"] != "push"].copy()
    g["bucket"] = pd.cut(g[col], bins, right=False)
    t = g.groupby("bucket", observed=True).agg(
        n=("result", "size"), avg_conf=("model_prob", "mean"),
        hit_rate=("result", lambda r: (r == "win").mean()),
        unit_roi=("unit_profit", "mean"), avg_clv=("clv", "mean"),
        beat_close=("beat_close", "mean"))
    return t.round(3)


def summarize(bets: pd.DataFrame, label: str) -> None:
    preds = bets.attrs.get("predictions", pd.DataFrame())
    print(f"\n[{label}]  periods bet={bets.attrs.get('periods_bet', '-')}  "
          f"skipped_by_gate={bets.attrs.get('periods_skipped_calibration', 0)}  "
          f"props graded={len(preds)}")
    if len(preds):
        print("   decisions: " + ", ".join(f"{k}={v}" for k, v in
                                           preds["decision"].value_counts().items()))
    if not len(bets):
        print("   0 bets")
        return
    r = clv_report(bets)
    n = r["n_bets"] - r["n_push"]
    half = 1.96 * np.sqrt(r["win_rate"] * (1 - r["win_rate"]) / max(n, 1))
    print(f"   bets={r['n_bets']} (pushes {r['n_push']})  win={r['win_rate']:.1%} "
          f"(95% CI {r['win_rate'] - half:.1%}-{r['win_rate'] + half:.1%})  "
          f"roi={r['roi']:+.3f}  avg_clv={r['avg_clv']:+.4f} (n={r['n_clv']} same-number)  "
          f"beat_close={r['beat_close_rate']:.2f}")


def confidence_report(bets: pd.DataFrame) -> None:
    """Did confidence mean anything? Hit rate by the model's confidence in its side,
    and by edge, across ALL graded props (bet or not) -- plus calibration of P(over)."""
    preds = bets.attrs.get("predictions", pd.DataFrame())
    if preds.empty:
        return
    settled = preds[preds["result"] != "push"]
    over = (settled["actual"] > settled["line"]).astype(int)
    print(f"\nall props: calibration of P(over) ECE={ece(settled['p_over'], over):.4f}  "
          f"(raw model ECE={ece(settled['p_over_raw'], over):.4f})")
    print("\nconfidence in the side picked (all props): avg_conf should track hit_rate")
    print(_table(preds, "model_prob", CONF_BINS).to_string())
    print("\nby edge vs the market (all props): ROI should rise with edge if edge is real")
    print(_table(preds, "edge", EDGE_BINS).to_string())


def save(bets: pd.DataFrame, prefix: str) -> None:
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    bets.attrs.get("predictions", pd.DataFrame()).to_csv(f"{prefix}_predictions.csv", index=False)
    bets.to_csv(f"{prefix}_bets.csv", index=False)
    print(f"\nlogs -> {prefix}_predictions.csv (every prop), {prefix}_bets.csv (bets)")

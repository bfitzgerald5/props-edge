"""Build the figures used in paper/ from the summary tables in results/.

    python scripts/build_results_summary.py   # (re)build results/*.csv from the logs
    python scripts/make_paper_figures.py      # -> paper/figures/*.png

Needs matplotlib (pip install matplotlib); nothing else in the project uses it.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#718096"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join("paper", "figures", name))


# ---------- 1. pipeline diagram ----------
fig, ax = plt.subplots(figsize=(7.0, 1.9))
ax.set_xlim(-2, 101); ax.set_ylim(0, 30); ax.axis("off")
W, H = 15, 9
boxes = [
    (0, 17, "DraftKings lines\n(The Odds API)"), (0, 3, "Player stats\n(nflverse, MLB)"),
    (21, 10, "Join + point-in-\ntime features"), (42, 10, "Remove vig\n(Shin method)"),
    (63, 10, "Market-informed\nLightGBM"), (84, 10, "Decide, grade,\nevaluate"),
]
for x, y, t in boxes:
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.5", fc="#ebf4ff", ec=BLUE))
    ax.text(x + W / 2, y + H / 2, t, ha="center", va="center", fontsize=6.8)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color=GREY, lw=1.2))


arrow(15.6, 21.5, 20.4, 16.5); arrow(15.6, 7.5, 20.4, 12.5)
for x in (36, 57, 78):
    arrow(x + 0.6, 14.5, x + 5.4, 14.5)
ax.text(57, 26.5, "repeated every week: train on all earlier weeks, predict the next week",
        ha="center", fontsize=7.5, style="italic", color=GREY)
save(fig, "pipeline.png")

# ---------- 2. calibration (reliability) ----------
cal = pd.read_csv(os.path.join(RES, "calibration.csv"))
cal = cal[(cal["sport"] == "NFL") & (cal["props"] >= 50)]
fig, ax = plt.subplots(figsize=(3.3, 3.0))
ax.plot([45, 80], [45, 80], ls="--", color=GREY, lw=1, label="perfect calibration")
for ver, c, lab in (("S1", ORANGE, "first model (S1), ECE 0.103"),
                    ("v1-boosted", BLUE, "market-informed, ECE 0.014")):
    d = cal[cal["version"] == ver]
    ax.plot(d["avg_confidence_pct"], d["actual_hit_pct"], "o-", color=c, label=lab, ms=4)
ax.set_xlabel("model's stated confidence in its side (%)")
ax.set_ylabel("how often that side actually won (%)")
ax.set_xlim(45, 80); ax.set_ylim(45, 80)
ax.legend(fontsize=7, frameon=False, loc="upper left")
save(fig, "calibration.png")

# ---------- 3. over lean by season ----------
ml = pd.read_csv(os.path.join(RES, "market_lean.csv"))
ml = ml[ml["season"] != "ALL"]
labels = [f"{sp}\n{s}" for sp, s in zip(ml["sport"], ml["season"])]
x = range(len(ml))
fig, ax = plt.subplots(figsize=(3.3, 2.4))
ax.bar([i - 0.2 for i in x], ml["market_priced_over_pct"], 0.4, color=GREY, label="priced to hit")
ax.bar([i + 0.2 for i in x], ml["overs_actually_hit_pct"], 0.4, color=BLUE, label="actually hit")
ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=7)
ax.set_ylim(44, 52); ax.set_ylabel("overs (%)")
ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
save(fig, "over_lean.png")

# ---------- 4. NFL ROI by version, same seasons ----------
ss = pd.read_csv(os.path.join(RES, "nfl_same_seasons.csv"))
names = {"S1": "S1", "v1-logistic": "v1\nlogistic", "v1-boosted": "v1\nLightGBM",
         "v2-boosted": "v2\nrecency", "v1b": "v1b\nunders"}
fig, ax = plt.subplots(figsize=(3.3, 2.3))
cols = [ORANGE if r < 0 else BLUE for r in ss["roi_pct"]]
ax.bar([names[v] for v in ss["version"]], ss["roi_pct"], color=cols)
ax.axhline(0, color="black", lw=0.8)
for i, r in enumerate(ss["roi_pct"]):
    ax.text(i, r + (0.3 if r >= 0 else -0.9), f"{r:+.1f}%", ha="center", fontsize=7)
ax.set_ylim(-7.5, 8)
ax.set_ylabel("ROI per 1-unit bet (%)"); ax.tick_params(axis="x", labelsize=7)
save(fig, "roi_by_version.png")

"""Figure for the report: change of the AObench score when the target is made sparse.

Same style as experiment 1 (results/aobench_layer_sweep/scripts/figures.py). Needs only
../stats_per_setting.csv, so it runs without the raw outputs.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "figures"
o = pd.read_csv(HERE.parent / "stats_per_setting.csv")
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {  # same colours as experiment 1
    "aggregate": ("#257de0", "All 9 evals (AObench aggregate)"),
    "objective_only": ("#f47230", "4 judge-free evals"),
    "judged_only": ("#00b894", "5 LLM-judged evals"),
}
TARGETS = sorted(o["target"].unique())
WINDOWS = [16, 21, 26]
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, constrained_layout=True)
for ax, start in zip(axes, WINDOWS, strict=True):
    ax.axhline(0, color=AXIS, linewidth=1)
    for key, (color, label) in SERIES.items():
        t = o[(o["metric"] == key) & (o["start"] == start)].sort_values("target")
        ax.fill_between(
            t["target"], t["diff_lo"], t["diff_hi"], color=color, alpha=0.13, linewidth=0
        )
        ax.plot(
            t["target"],
            t["diff"],
            color=color,
            linewidth=2,
            marker="o",
            markersize=4,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=label,
        )
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(TARGETS)
    ax.set_xticklabels(["dense" if t == 0 else f"{t}%" for t in TARGETS])
    ax.set_xlabel("TEAL sparsity target of Qwen3-8B")
    trained = " (trained window)" if start == 21 else ""
    ax.set_title(f"Layers {start}-{start + 4}{trained}", loc="left", color=INK, fontsize=10)
axes[0].set_ylabel("change vs dense (paired 95% CI)")
axes[0].legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK)
fig.suptitle(
    "Change of the oracle's AObench score when the Qwen3-8B it reads is made sparse by TEAL",
    x=0.01,
    ha="left",
    color=INK,
    fontsize=11,
)
fig.savefig(OUT / "exp2_change_vs_dense.png", dpi=200)
print("saved")

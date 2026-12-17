"""Figures for the report: what TEAL does to Qwen3-8B on the project's dataset.

    uv run python figures.py [OUT]

OUT: folder for the PNG files (default: ../figures). Needs only the CSVs of the parent folder
(sparsity_per_layer_theme.csv, per_theme.csv), so it runs without the raw outputs. Same style as
experiments 1 and 2 (results/aobench_sparsity_sweep/scripts/figures.py).

- dataset_sparsity_per_layer.png: sparsity reached at each of the 36 layers, one line per theme,
  one panel per level; the dashed line is the target, the shaded band the layers read by the
  oracle (16-30);
- dataset_effect_per_theme.png: change of accuracy vs the dense model, KL on the continuation and
  dense / sparse cosine, as a function of the level, one line per theme, with the 95% CIs of
  per_theme.csv (bootstrap over contrastive pairs).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
THEMES = {  # fixed categorical order (validated palette: 4 slots, CVD-safe)
    "facts": "#257de0",
    "context": "#f47230",
    "arithmetic": "#00b894",
    "predictable": "#f2a600",
}
TARGETS = [25, 40, 50, 60]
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


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)


# ---------- Sparsity per layer and theme ----------
layers = pd.read_csv(HERE.parent / "sparsity_per_layer_theme.csv")
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), constrained_layout=True)
for ax, target in zip(axes, TARGETS, strict=True):
    ax.axvspan(15.5, 30.5, color="#f4f4f4", linewidth=0)
    ax.axhline(target, color=MUTED, linewidth=1, linestyle="--")
    for theme, color in THEMES.items():
        t = layers[(layers["target"] == target) & (layers["theme"] == theme)].sort_values("layer")
        ax.plot(t["layer"], 100 * t["sparsity"], color=color, linewidth=2, label=theme)
    style(ax)
    ax.set_ylim(target - 9, target + 7)
    ax.set_xticks([0, 8, 16, 21, 26, 30, 35])
    ax.set_xlabel("layer")
    ax.set_title(f"Target {target}%", loc="left", color=INK, fontsize=10)
axes[0].set_ylabel("sparsity reached (% of MACs)")
axes[0].text(23, 25 + 6.2, "layers read\nby the oracle", ha="center", va="top", color=MUTED,
             fontsize=7.5)  # fmt: skip
axes[0].legend(loc="lower right", frameon=False, fontsize=8, labelcolor=INK)
fig.suptitle(
    "Sparsity of Qwen3-8B reached at each layer on the dataset, per theme "
    "(dashed: target; tokens cut only)",
    x=0.01,
    ha="left",
    color=INK,
    fontsize=11,
)
fig.savefig(OUT / "dataset_sparsity_per_layer.png", dpi=200)

# ---------- Accuracy, KL and cosine per theme ----------
themes = pd.read_csv(HERE.parent / "per_theme.csv")
panels = [
    ("accuracy_change", 100, 0.0, "accuracy change vs dense (points, 95% CI)", "Accuracy"),
    ("kl_continuation", 1, 0.0, "KL(dense || sparse), nats (95% CI)", "KL on the continuation"),
    ("cosine", 1, 1.0, "cosine dense / sparse (95% CI)", "Cosine, layers 16-30"),
]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
for ax, (col, scale, dense_value, ylabel, title) in zip(axes, panels, strict=True):
    for theme, color in THEMES.items():
        t = themes[themes["theme"] == theme].sort_values("target")
        x = t["target"].to_numpy()
        y = t[col].fillna(dense_value).to_numpy() * scale
        lo = t[f"{col}_lo"].fillna(dense_value).to_numpy() * scale
        hi = t[f"{col}_hi"].fillna(dense_value).to_numpy() * scale
        ax.fill_between(x, lo, hi, color=color, alpha=0.13, linewidth=0)
        ax.plot(
            x,
            y,
            color=color,
            linewidth=2,
            marker="o",
            markersize=4,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=theme,
        )
    style(ax)
    ax.set_xticks([0, *TARGETS])
    ax.set_xticklabels(["dense"] + [f"{t}%" for t in TARGETS])
    ax.set_xlabel("TEAL sparsity target of Qwen3-8B")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
axes[0].axhline(0, color=AXIS, linewidth=1)
axes[0].legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK)
fig.suptitle(
    "Effect of TEAL on Qwen3-8B on the dataset, per theme",
    x=0.01,
    ha="left",
    color=INK,
    fontsize=11,
)
fig.savefig(OUT / "dataset_effect_per_theme.png", dpi=200)
print(f"saved in {OUT}")

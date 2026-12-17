"""Tables of the run, with 95% bootstrap CIs, from ../per_example.csv (written by load.py).

    python stats.py

Writes, in the parent folder:
- per_level.csv: one row per level (accuracy and its change vs the dense model, measured
  sparsity, KL, cosine, changed generations);
- per_theme.csv: the same per (level, theme);
- accuracy_changes.csv: every labeled example whose correctness differs from the dense model's.

Bootstrap: the examples are resampled by contrastive pair (`pair_id`, 210 pairs), B = 2000, seed
0, percentile intervals. The same draws are used for every level and the dense model, so the
changes vs the dense model are paired. Accuracy is over the labeled examples (370: the 50
`predictable` examples with `predictability = low` have no target); everything else is over the
420 examples.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
B = 2000
rng = np.random.default_rng(0)

df = pd.read_csv(HERE.parent / "per_example.csv")
assert df["pair_id"].notna().all()
clusters = sorted(df["pair_id"].unique())
index = {c: i for i, c in enumerate(clusters)}
W = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=B).astype(float)
LEVELS = list(dict.fromkeys(df["level"]))


def mean_ci(sub: pd.DataFrame, values) -> tuple[float, float, float]:
    """Mean of `values` (one per row of `sub`) and its 95% cluster-bootstrap CI."""
    x = np.asarray(values, dtype=float)
    w = W[:, sub["pair_id"].map(index).to_numpy()]
    ok = ~np.isnan(x)
    x, w = x[ok], w[:, ok]
    boot = (w * x).sum(1) / w.sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return x.mean(), lo, hi


def describe(sub: pd.DataFrame) -> dict:
    out = {"n": len(sub)}
    labeled = sub[sub["labeled"]]
    correct = labeled["model_correct"].astype(float)
    dense_correct = labeled["dense_correct"].astype(float)
    out["n_labeled"] = len(labeled)
    out["n_correct"] = int(correct.sum())
    out["accuracy"] = correct.mean()
    m, lo, hi = mean_ci(labeled, correct - dense_correct)
    out.update(accuracy_change=m, accuracy_change_lo=lo, accuracy_change_hi=hi)
    out["n_lost"] = int(((dense_correct == 1) & (correct == 0)).sum())
    out["n_gained"] = int(((dense_correct == 0) & (correct == 1)).sum())
    out["n_top1_changed"] = int(sub["top1_changed"].sum())
    out["n_same_generation_as_dense"] = int(sub["same_generation_as_dense"].sum())
    if sub["target"].iloc[0] == 0:
        return out
    for col in [
        "prompt_sparsity",
        "generation_sparsity",
        "kl_first_token",
        "kl_continuation",
        "cosine",
        "cosine_16_20",
        "cosine_21_25",
        "cosine_26_30",
    ]:
        m, lo, hi = mean_ci(sub, sub[col])
        out.update({col: m, f"{col}_lo": lo, f"{col}_hi": hi})
    for col in ["kl_first_token", "kl_continuation"]:
        out[f"{col}_median"] = sub[col].median()
        out[f"{col}_max"] = sub[col].max()
    # Is one window more affected than the trained one (21-25)? Paired differences
    for w in ["16_20", "26_30"]:
        m, lo, hi = mean_ci(sub, sub[f"cosine_{w}"] - sub["cosine_21_25"])
        out.update(
            {
                f"cosine_{w}_minus_21_25": m,
                f"cosine_{w}_minus_21_25_lo": lo,
                f"cosine_{w}_minus_21_25_hi": hi,
            }
        )
    return out


per_level = pd.DataFrame(
    [
        {
            "level": lvl,
            "target": df[df["level"] == lvl]["target"].iloc[0],
            **describe(df[df["level"] == lvl]),
        }
        for lvl in LEVELS
    ]
)
per_theme = pd.DataFrame(
    [
        {"level": lvl, "target": sub["target"].iloc[0], "theme": theme, **describe(sub)}
        for lvl in LEVELS
        for theme, sub in df[df["level"] == lvl].groupby("theme")
    ]
)
per_level.round(6).to_csv(HERE.parent / "per_level.csv", index=False)
per_theme.round(6).to_csv(HERE.parent / "per_theme.csv", index=False)

# Every labeled example whose correctness changed, with the dense and the sparse answers
dense = df[df["level"] == "dense"].set_index("id")
changes = df[(df["target"] > 0) & df["labeled"]].copy()
changes = changes[changes["model_correct"].astype(bool) != changes["dense_correct"].astype(bool)]
changes["change"] = np.where(changes["model_correct"].astype(bool), "gained", "lost")
changes["dense_generated_text"] = changes["id"].map(dense["generated_text"])
changes[
    [
        "level",
        "target",
        "id",
        "theme",
        "sub_type",
        "change",
        "target_text",
        "dense_generated_text",
        "generated_text",
    ]
].to_csv(HERE.parent / "accuracy_changes.csv", index=False)

pd.set_option("display.width", 200)
cols = [
    "level",
    "n_correct",
    "accuracy",
    "accuracy_change",
    "accuracy_change_lo",
    "accuracy_change_hi",
    "n_lost",
    "n_gained",
    "prompt_sparsity",
    "kl_first_token",
    "kl_continuation",
    "cosine",
]
print(per_level[cols].round(4).to_string(index=False))
print("Wrote per_level.csv, per_theme.csv, accuracy_changes.csv")

"""Reads the raw outputs of the run and writes the tables the statistics start from.

    uv run python load.py [RAW]

RAW: folder holding dense/ and target_XX/ (default: ../raw). Writes, in the parent folder:

- per_example.csv: one row per (level, example): correctness, measured sparsity, KL to the dense
  model, cosine with the dense activations, whether the generation or the first token changed;
- sparsity_per_layer.csv: mean MAC sparsity of each of the 36 layers, per level;
- sparsity_per_layer_theme.csv: the same per (level, theme);
- cosine_per_layer.csv: mean dense / sparse cosine of each saved layer (16-30), per level.

Definitions (also in ../README.md):
- sparsity: MAC sparsity of one example, over the tokens cut (all but the first 3) and, for
  `prompt_sparsity`, the 36 layers of the extraction pass (the prompt); `generation_sparsity`
  covers every forward pass of the validation generation. Averages over examples weigh each
  example equally;
- KL: KL(dense || sparse) of the next-token distributions, in nats, both passes teacher-forced on
  the prompt + the dense model's greedy continuation. `kl_first_token`: at the last prompt token
  (the distribution of the first generated token); `kl_continuation`: mean over the positions
  that predict the dense continuation (6 to 8 tokens);
- cosine: cosine similarity between the dense and the sparse activation of the same token and
  layer, averaged over the saved positions (last 20 tokens) that are cut, i.e. not among the 3
  first tokens left intact, then over the layers.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import torch

from procom.activations import load_activations

HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "raw"
LEVELS = {"dense": 0, "target_25": 25, "target_40": 40, "target_50": 50, "target_60": 60}
WINDOWS = {"16_20": range(16, 21), "21_25": range(21, 26), "26_30": range(26, 31)}
SAVED_LAYERS = range(16, 31)
N_DENSE_TOKENS = 3


def validations(level):
    return {r["id"]: r for r in map(json.loads, (RAW / level / "validation.jsonl").open())}


def cosine_per_layer(level, ex_id):
    """{layer: mean cosine over the cut saved positions} between `level` and the dense model."""
    sparse = load_activations(RAW / level / "activations" / f"{ex_id}.safetensors")
    dense = load_activations(RAW / "dense" / "activations" / f"{ex_id}.safetensors")
    assert torch.equal(sparse.positions, dense.positions)
    cut = sparse.positions >= N_DENSE_TOKENS
    return {
        layer: torch.nn.functional.cosine_similarity(
            sparse.acts[layer][cut].float(), dense.acts[layer][cut].float(), dim=-1
        )
        .mean()
        .item()
        for layer in SAVED_LAYERS
    }


dense = validations("dense")
rows, layer_rows, cos_rows = [], [], []
for level, target in LEVELS.items():
    records = validations(level)
    assert records.keys() == dense.keys(), f"{level}: not the same examples as the dense level"
    for ex_id, r in records.items():
        d = dense[ex_id]
        row = {
            "level": level,
            "target": target,
            "id": ex_id,
            "theme": r["theme"],
            "sub_type": r["sub_type"],
            "pair_id": r["pair_id"],
            "labeled": r["target"] is not None,
            "target_text": r["target"],
            "model_correct": r["model_correct"],
            "dense_correct": d["model_correct"],
            "n_prompt_tokens": r["n_prompt_tokens"],
            "top1_changed": r["top1_token_id"] != d["top1_token_id"],
            "same_generation_as_dense": r["generated_token_ids"] == d["generated_token_ids"],
            "target_first_token_prob": r["target_first_token_prob"],
            "generated_text": r["generated_text"],
        }
        if target:
            cos = cosine_per_layer(level, ex_id)
            row.update(
                prompt_sparsity=r["sparsity"]["prompt_overall"],
                generation_sparsity=r["sparsity"]["generation_overall"],
                kl_first_token=r["kl"]["kl_first_token"],
                kl_continuation=r["kl"]["kl_continuation_mean"],
                kl_n_continuation_tokens=r["kl"]["kl_n_continuation_tokens"],
                cosine=sum(cos.values()) / len(cos),
                **{
                    f"cosine_{w}": sum(cos[layer] for layer in ls) / len(ls)
                    for w, ls in WINDOWS.items()
                },
            )
            for layer, value in enumerate(r["sparsity"]["prompt_per_layer"]):
                layer_rows.append(
                    {
                        "level": level,
                        "target": target,
                        "id": ex_id,
                        "theme": r["theme"],
                        "layer": layer,
                        "sparsity": value,
                    }
                )
            for layer, value in cos.items():
                cos_rows.append(
                    {"level": level, "target": target, "id": ex_id, "layer": layer, "cosine": value}
                )
        rows.append(row)
    print(f"{level}: {len(records)} examples")

per_example = pd.DataFrame(rows)
per_example.to_csv(HERE.parent / "per_example.csv", index=False)

group = ["level", "target", "layer"]
(
    pd.DataFrame(layer_rows)
    .groupby(group, sort=False)["sparsity"]
    .mean()
    .round(6)
    .reset_index()
    .to_csv(HERE.parent / "sparsity_per_layer.csv", index=False)
)
(
    pd.DataFrame(layer_rows)
    .groupby(["level", "target", "theme", "layer"], sort=False)["sparsity"]
    .mean()
    .round(6)
    .reset_index()
    .to_csv(HERE.parent / "sparsity_per_layer_theme.csv", index=False)
)
(
    pd.DataFrame(cos_rows)
    .groupby(group, sort=False)["cosine"]
    .mean()
    .round(6)
    .reset_index()
    .to_csv(HERE.parent / "cosine_per_layer.csv", index=False)
)
print(
    "Wrote per_example.csv, sparsity_per_layer.csv, sparsity_per_layer_theme.csv, "
    "cosine_per_layer.csv"
)

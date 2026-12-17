# Dataset activations, dense and sparse

Activations of Qwen3-8B on the project's dataset (420 examples, 4 themes: `facts`, `context`,
`arithmetic`, `predictable`; `src/procom/dataset/`), for the dense model and for TEAL at the four
sparsity targets of RoShift (25, 40, 50, 60 %). For each level, the run also checks the model's
answers and measures what the sparsity does to the model: sparsity actually reached, accuracy,
KL to the dense model's output, and cosine between the dense and sparse activations.

These activations are the input of the next step (asking the oracle about them). This folder only
describes them: no oracle was run here.

Setup: TEAL on the inputs of the 7 projections of every layer, RoShift's thresholds for
Qwen3-8B-Base, all tokens cut except the first 3 (`<|im_start|>user\n`). The prompts use the
dataset's chat format (fixed user turn "Continue the text.", prompt in the open assistant turn).
The activations are the outputs of layers 16-30 (the three oracle windows kept after
Experiment 1) at the last 20 tokens, read with the LoRA disabled, in bf16. Everything except the
sparsity is the same code for every level (`sparse_model` in
`scripts/save_dataset_activations.py`), and the run checks it (see Checks).

**Outcome.** The sparsity reached is slightly below the target (24.4, 38.7, 48.2, 57.7 %) and
almost the same at every layer. The model's accuracy does not change detectably up to 50 %; at
60 % it loses 3.0 points [-5.5, -0.8], mostly on `context` (indirect object identification). The
outputs and the activations move steadily with the target: the KL on the continuation grows from
0.012 to 0.253 nats (about ×2 per level from 40 %), and the cosine between dense and sparse
activations drops from 0.996 to 0.937.

| Level | Sparsity reached | Accuracy (of 370) | Change vs dense [95% CI] | Lost / gained | Same generation as dense (of 420) | KL first token, mean (median) | KL continuation, mean (median) | Cosine, layers 16-30 |
|---|---|---|---|---|---|---|---|---|
| dense | – | 351 (94.9 %) | – | – | 420 | – | – | 1 |
| 25 % | 24.4 % | 348 (94.1 %) | -0.8 [-1.9, 0.0] | 3 / 0 | 271 | 0.006 (0.0002) | 0.012 (0.010) | 0.996 |
| 40 % | 38.7 % | 349 (94.3 %) | -0.5 [-1.6, +0.5] | 3 / 1 | 177 | 0.023 (0.0005) | 0.057 (0.049) | 0.984 |
| 50 % | 48.2 % | 349 (94.3 %) | -0.5 [-2.5, +1.1] | 6 / 4 | 126 | 0.059 (0.0018) | 0.121 (0.101) | 0.966 |
| 60 % | 57.7 % | 340 (91.9 %) | **-3.0** [-5.5, -0.8] | 15 / 4 | 63 | 0.101 (0.0034) | 0.253 (0.233) | 0.937 |

Changes in accuracy points. All values in `per_level.csv`, with CIs for every mean.

## Definitions

- **Sparsity reached**: MAC sparsity (fraction of the multiplications skipped, each projection
  weighted by the size of its weight matrix) over the tokens cut, i.e. all but the first 3, and
  the 36 layers, in the forward pass that extracts the activations. Mean over examples, each
  example weighing the same. The validation generation (prompt + generated tokens) reaches almost
  the same: 24.6, 39.1, 48.6, 58.2 % (`generation_sparsity`).
- **Accuracy**: the greedy generation starts with the target at a word boundary
  (`model_correct`, case-sensitive), over the 370 examples with a target (the 50 `predictable`
  examples with `predictability = low` have none). Same rule as the dense run of 12/12.
- **KL**: KL(dense || sparse) of the next-token distributions, in nats, computed in float32. Both
  forward passes are teacher-forced on the same tokens, the prompt followed by the dense model's
  greedy continuation, in the same run. *First token*: at the last prompt token (the distribution
  of the target's first token). *Continuation*: mean over the 6 to 8 positions that predict the
  dense continuation. The KL at every position is in the raw validation files.
- **Cosine**: between the dense and the sparse activation of the same token and layer, averaged
  over the saved positions (last 20 tokens) that are cut, then over the layers and the examples.
  For prompts of 6 tokens or fewer, the 3 intact tokens fall in the last 20 and are left out.
  The 20 positions include the chat template (16 tokens before the prompt): the share of prompt
  tokens among them depends on the prompt's length.
- **CIs**: percentile bootstrap, 2000 draws, resampling the 210 contrastive pairs (`pair_id`), the
  same draws for every level, so changes vs the dense model are paired (`scripts/stats.py`).

## By theme

At 50 % (`per_theme.csv` has every level):

| Theme | Sparsity reached | Accuracy (dense) | Lost / gained | KL first token, mean (median) | KL continuation, mean (median) | Cosine |
|---|---|---|---|---|---|---|
| `arithmetic` | 48.8 % | 100 / 100 (100 / 100) | 0 / 0 | 0.0003 (0.0001) | 0.142 (0.128) | 0.960 |
| `context` | 48.8 % | 85 / 100 (86 / 100) | 5 / 4 | 0.075 (0.040) | 0.118 (0.103) | 0.972 |
| `facts` | 47.9 % | 115 / 120 (116 / 120) | 1 / 0 | 0.024 (0.0015) | 0.075 (0.068) | 0.969 |
| `predictable` | 47.2 % | 49 / 50 (49 / 50) | 0 / 0 | 0.143 (0.0040) | 0.160 (0.122) | 0.961 |

- **The sparsity reached hardly depends on the theme**: at most 1.7 points between themes at
  every level.
- **Almost every accuracy change is on `context`**: 3, 4, 9 and 16 of the 3, 4, 10 and 19
  changes at 25, 40, 50 and 60 %. At 60 %, `context` loses 8 points [-16.1, -0.9]
  (86 → 78). None of the lost answers gives the other name: they name a third character or thing
  ("the dog", "his brother", "her mother", "the gardener", "the plants"), as in the dense model's
  own `context` failures, or use a pronoun ("him", "her"). The gained ones are dense failures
  that the sparse model gets right (`accuracy_changes.csv`).
- `facts` loses 1 example at 50 % and 3 at 60 %, all two-hop prompts (3 distinct examples).
  One gives the right answer in another form ("Swedish krona" for "krona"); the others are wrong:
  "France" (the intermediate country instead of its capital, Paris), "Latin" for "Italian".
- `arithmetic` stays at 100 / 100 at every level, with an almost zero KL on the first token
  (at most 0.001), but its continuation after the number changes the most (same generation as
  dense: 57, 21, 28, 7 of 100).
- `predictable` never changes in accuracy; its mean KL on the first token is the largest,
  driven by a few examples (median 0.004 at 50 %).

## By layer

- **Sparsity** (`sparsity_per_layer.csv`): almost flat. At 50 %, from 46.7 % (layer 0) to 49.6 %
  (layer 33); 46.9 to 49.4 % over the saved layers 16-30. At 60 %, 55.6 % (layer 16) to 60.2 %
  (layer 33). RoShift's thresholds were set for the same target at every layer on their
  calibration text, so this is expected; the small spread comes from our prompts.
- **Sparsity per theme and layer** (`sparsity_per_layer_theme.csv`, `figures/dataset_sparsity_per_layer.png`):
  at 50 %, `arithmetic` is 4 to 7 points above every other theme in layers 0-5, then at their level
  from layer 7; from layer 13 on, `context` is the highest or close to it (up to +3 points at
  layer 34). In layers 16-30 the themes stay within 1.8, 2.6, 3.0 and 3.3 points at 25, 40, 50
  and 60 %. Means only, no CI. The 13 cut template tokens come before the prompt, so their
  sparsity is the same for every example (bit-identical for the 331 contexts under 32 tokens,
  within 0.3 point for the others, checked on the raw `sparsity/` files at 50 %): differences
  between themes come from the prompt tokens, 28 % (`predictable`) to 55 % (`context`) of the
  cut tokens.
- **Cosine** (`cosine_per_layer.csv`, and the three windows in `per_level.csv`): window 26-30 is
  the lowest at every level, by a small margin: -0.0008 [-0.0009, -0.0008] vs 21-25 at 25 %,
  -0.0043 [-0.0049, -0.0038] at 60 %. Window 16-20 is a little above 21-25 at 25 and 40 %, a
  little below at 50 and 60 %.

## Checks

All in `checks.json` (`scripts/check.py`, run on the local copy of the raw outputs, 17/12/2026):

- **Complete run**: 5 × 420 activation files, 420 validations per level and 4 × 420 sparsity
  files, all complete (file size = the one in the safetensors header), no temporary file left.
  Metadata as expected in every file: Qwen3-8B, bf16, no quantization, layers 16-30, last 20
  tokens, chat format, the level's `sparsity_target` and `n_dense_tokens`; transformers 5.22.2,
  torch 2.14.1.
- **The sparsity is the only difference** (checked by the run itself on the first example of each
  level, `logs/save-activations-105877.out`): with the TEAL hooks on but every token left intact,
  the activations are bit-identical to the dense ones; at the real level they differ. In the
  outputs: no sparse example has the dense activations, the sparsity files have NaN exactly on
  the 3 intact tokens, and the KL there is exactly 0.
- **`layer_L` = `hidden_states[L + 1]`** at every level (run itself, first example).
- **The dense run is reproducible**: the dense level of this run is bit-identical to the dense
  run of 12/12/2026 (same script before the sparse levels were added, same node): same
  activations for all 420 examples, same generations, probabilities, ranks and correctness, same
  `summary.json`.

## Limits

- **One greedy run per level.** The CIs cover the choice of examples, not the variation of the
  model: there is none to cover here (greedy decoding, deterministic run, see the dense rerun).
- **The accuracy rule is strict**: "Swiss franc" for "franc" counts as wrong, at every level
  alike. 4 of the 19 dense failures and 1 of the lost `facts` answers are of this kind.
- **Small numbers of changes.** At 25 to 50 %, 3 to 10 labeled examples change; only the 60 %
  level gives a CI that excludes 0, overall and on `context`.
- **The KL on the first token is heavy-tailed** (median 30 times below the mean): report the KL
  on the continuation, or medians, rather than the mean of the first token alone.
- **The `predictable` labels**: about a quarter of the `low` examples are in fact predictable
  (dense run, see CONTEXTE.md); they have no target and only enter the KL and cosine.
- The sparsity is measured on our prompts (short, 17 to 35 tokens with the template); RoShift's
  thresholds give a little less than the target here, as on AObench's prompts
  (`results/dense_token/`).

## How it was run

- Script `scripts/save_dataset_activations.py` at the repository root, with its defaults (dense,
  then 25, 40, 50, 60 %; `--n-dense-tokens 3`), Slurm job
  `scripts/slurm/save_dataset_activations.sbatch` (job 105877, 17/12/2026, one NVIDIA RTX 3090 on
  `sl-tp-br-522`, 41 min: 0.48 s per example for the dense model, 1.21 s for a sparse level).
  TEAL is `src/procom/sparsity/teal.py`; the activation format is `src/procom/activations/`.
- Log: `logs/save-activations-105877.out`.

## Files

| File | Content |
|---|---|
| `per_level.csv` | One row per level: accuracy and change vs dense (CI), lost / gained, first token and generation changed, sparsity reached (prompt and generation), KL first token and continuation (mean, CI, median, max), cosine (all saved layers and each window, CI), window differences vs 21-25 (CI) |
| `per_theme.csv` | The same per (level, theme) |
| `per_example.csv` | One row per (level, example): correctness (and the dense model's), sparsity, KL, cosine (all and per window), changes vs dense, generated text. All the other tables come from it |
| `sparsity_per_layer.csv` | Mean sparsity reached at each of the 36 layers, per level |
| `sparsity_per_layer_theme.csv` | The same per (level, theme) |
| `cosine_per_layer.csv` | Mean dense / sparse cosine at each saved layer (16-30), per level |
| `accuracy_changes.csv` | Every labeled example whose correctness differs from the dense model's, with the target and both generations |
| `checks.json` | Results of `scripts/check.py` (`"failed": []`) |
| `figures/` | `dataset_sparsity_per_layer.png` (sparsity per layer and theme, one panel per level), `dataset_effect_per_theme.png` (accuracy change, KL on the continuation and cosine vs level, per theme, with CIs) |
| `scripts/` | `check.py`, `load.py`, `stats.py`, `figures.py` (below) |

## Raw outputs

Not in Git (4.9 GB): on the cluster in `outputs/dataset_activations_sparse/`, and copied locally
outside the repository. One folder per level (`dense/`, `target_25/`, ...), each with
`activations/` (one `<id>.safetensors` per example, `index.jsonl`), `validations/` (one JSON per
example: generation, correctness, and for a sparse level the sparsity per layer and the KL at
every position), `validation.jsonl`, `all_validated.jsonl`, `summary.json`, and for a sparse level
`sparsity/` (one `<id>.safetensors` per example: fraction of the inputs cut per layer, projection
and token). The format is described in the docstring of `scripts/save_dataset_activations.py`.
Where they will be published, and how dense and sparse will be arranged, is not decided yet.

## Reproducing the tables

From the repository's environment (`uv`), with the raw outputs in `raw/` next to this README (or
give their folder as argument), and for the reproducibility check the dense run of 12/12 in
`raw_dense_1212/`:

```bash
cd results/dataset_activations_sparse/scripts
uv run python check.py [RAW] [DENSE_1212]   # rewrites ../checks.json, exit code 1 on failure
uv run python load.py [RAW]                 # reads the raw outputs (a few minutes on a CPU),
                                            # rewrites ../per_example.csv and the per-layer CSVs
uv run python stats.py                      # only needs ../per_example.csv; rewrites
                                            # ../per_level.csv, ../per_theme.csv,
                                            # ../accuracy_changes.csv
uv run python figures.py                    # only needs the CSVs; rewrites ../figures/
```

`sparsity_per_layer_theme.csv` was added to `load.py` after its last full run. The file in this
folder was written by the same grouping from the `validation.jsonl` files alone (no activation
loaded), and its per-level means equal `sparsity_per_layer.csv` exactly.

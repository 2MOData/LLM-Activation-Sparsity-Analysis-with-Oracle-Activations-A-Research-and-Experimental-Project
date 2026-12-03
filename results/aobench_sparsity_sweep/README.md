# AObench on a sparse target (Experiment 2)

How well the Activation Oracle (`ceselder/qwen3-8b-ao-v3-best`) still reads Qwen3-8B when
Qwen3-8B is made sparse by TEAL. The oracle itself stays dense: only the target model it reads is
cut. The oracle never saw sparse activations during training, so this measures how far its
answers can be trusted on the sparse model before we use it to compare dense and sparse
activations.

Setup: TEAL on the inputs of the 7 projections of every layer, with RoShift's thresholds for
targets of 25, 40, 50 and 60 % (MAC sparsity), all tokens cut except the first 3. The dense
model is the reference. The oracle reads the three windows kept after Experiment 1 (16-20, 21-25,
26-30) and is scored on the same 9 AObench evals.

**Outcome.** At 25 % the oracle's score does not change on any window. From 50 % it drops on
every window, and at 60 % the drop is clear everywhere (-5 to -9 %). The trained window 21-25
holds up best: at 50 % its change is not distinguishable from zero. Even the largest loss
(-0.047, layers 26-30 at 60 %) is about the size of moving the oracle one window away from the
one it was trained on (Experiment 1: -0.054 for 16-20, -0.038 for 26-30). The oracle stays
usable on the sparse model, with a known and moderate loss from 50 %.

Change of the AObench aggregate relative to the dense model of the same window (paired 95% CI;
`*` = the CI excludes 0):

| Target | 16-20 | 21-25 (trained) | 26-30 |
|---|---|---|---|
| dense (score) | 0.516 | 0.570 | 0.531 |
| 25 % | -0.005 [-0.020, 0.012] | +0.002 [-0.006, 0.011] | -0.007 [-0.016, 0.001] |
| 40 % | +0.002 [-0.012, 0.018] | +0.004 [-0.013, 0.017] | -0.025 [-0.042, -0.010] * |
| 50 % | -0.022 [-0.040, -0.003] * | -0.010 [-0.029, 0.005] | -0.026 [-0.048, -0.006] * |
| 60 % | -0.033 [-0.050, -0.017] * | -0.026 [-0.053, -0.006] * | -0.047 [-0.076, -0.021] * |

![Change vs dense](figures/exp2_change_vs_dense.png)

## What the evals show

- **The loss comes mostly from the judge-free evals.** `sycophancy` loses 0.06 to 0.10 at 50 and
  60 % on every window. `mmlu_prediction` loses 0.10 and 0.14 on 16-20 at 50 and 60 %, and 0.12
  on 26-30 at 60 %. `missing_info` and `number_prediction` do not move beyond their (wide) CIs.
- **The judged evals barely move**, except on 26-30 (-0.02 to -0.04 from 40 %, of which
  `hallucination` -0.067 at 60 %). On 16-20 and 21-25 no judged sub-aggregate changes.
- **The oracle's answers do change, even when the score does not.** Already at 25 %, 69 to 87 %
  of its free-text answers differ word for word from the dense ones, and 93 to 99 % at 60 %
  (`answers_changed.csv`). For `number_prediction`, 21 to 30 % of the answers change at 25 % and
  45 to 64 % at 60 %. Greedy decoding turns any small change of the activations into a different
  wording, so this alone says nothing about what is lost; the scores say that, at 25 and 40 %,
  the new answers are as good as the old ones.

Per-eval scores, with CIs, are in `stats_per_setting.csv` and in `figures/exp2_per_eval.png`.

## Sparsity measured

MAC sparsity of Qwen3-8B while AObench read it, over the tokens cut (all but the first 3) and
over layers 0 to the last layer the oracle reads (AObench stops the forward pass there), so 0-25
for the trained window (`sparsity.csv`):

| Target | 16-20 (layers 0-20) | 21-25 (0-25) | 26-30 (0-30) |
|---|---|---|---|
| 25 % | 27.2 % | 26.8 % | 26.5 % |
| 40 % | 42.5 % | 42.0 % | 41.8 % |
| 50 % | 52.2 % | 51.8 % | 51.7 % |
| 60 % | 61.3 % | 61.0 % | 61.2 % |

Means over the 9 evals. The sparsity depends on the prompts: at the 50 % target and layers
21-25, it ranges from 46.4 % (`mmlu_prediction`, short prompts) to 53.5 % (the long reasoning
traces of the judged evals). `mmlu_prediction`, whose sparsity is the lowest, still has one of
the largest losses: the loss is not just a matter of how much is cut.

## Checks

- **Complete run.** Every (setting, window, eval) has its summary, is graded, and every sparse
  run recorded the forward passes of its sparsity hooks (`n_passes` > 0 in each
  `<eval>_sparsity.json`). No eval failed.
- **The dense runs reproduce Experiment 1.** The 4 judge-free evals give exactly the same
  scores, and the oracle's answers to the 5 judged evals are identical word for word, on all three
  windows. Only the judge differs a little: 23 of about 5,000 verdicts changed (batched bf16
  decoding of the judge gives slightly different outputs when the batches are made of other
  prompts), which moves one eval by at most 0.010 and the aggregate by at most 0.0013. Changes of
  that size are judge noise.
- **Preemption.** The job was preempted and requeued by Slurm. The logs show two restarts, both
  while grading `target_25/window_16-20` (`backtracking`, then `domain_confusion`): those evals
  were graded again from the saved answers, with a greedy judge, so their grades are the ones an
  uninterrupted run gives. No generation was interrupted. The Slurm log of the first attempts was
  overwritten by the requeue (now fixed with `--open-mode=append`).

## Limits

- **The correct answers describe the dense model.** AObench's labels were made on dense Qwen3-8B
  (for instance whether it is sycophantic on a prompt, or what it answers). The sparse model may
  behave differently on some prompts, so a lower score can mean three things: the information is
  gone from the activations, the oracle is out of distribution, or the label no longer describes
  the model it reads. AObench alone does not separate them. At 50 %, RoShift's thresholds cost
  Qwen3-8B about 2 points of accuracy (`notebooks/test_base_thresholds.ipynb`), so the third
  cause should stay small.
- **Many comparisons.** 12 sparse settings × 13 scores; a few `*` are expected by chance at the
  5 % level (for example `hallucination` +0.028 on 21-25 at 25 %, a gain). Read the pattern across
  targets and windows rather than single cells.
- **Judge caveats from Experiment 1** still hold: `activation_sensitivity` sits near its ceiling
  and barely discriminates, and the `hallucination` judge over-uses "obviously wrong".
- Same deviations from the original AObench as Experiment 1 (local Qwen3-32B judge, one sentence
  added to the hallucination rubric, `prompt_layers="actual"`, `target_activations="base"`):
  absolute scores are not comparable with the AObench paper.

## How it was run

- Script: `scripts/aobench_sparsity_sweep.py` at the repository root, Slurm job
  `scripts/slurm/aobench_sparsity_sweep.sbatch` (job 89010, 2-3 December 2026, one NVIDIA A100
  80 GB). The sparse target is plugged into AObench by `sparse_target` in
  `src/procom/oracle/aobench.py`; TEAL is `src/procom/sparsity/teal.py`.
- 5 settings (dense, 25, 40, 50, 60 %) × 3 windows, the full benchmark, greedy decoding, so each
  setting was run once. Settings of each run are in `raw/<setting>/sweep_settings.json`.

## Files

| File | Content |
|---|---|
| `results.csv` | Raw and normalized score of every (target, window, eval), plus run time (`target` 0 = dense) |
| `sparsity.csv` | MAC sparsity measured for every sparse (target, window, eval) |
| `stats_per_setting.csv` | For every eval and sub-aggregate × (target, window): score, 95% CI, change vs the dense model of the same window with paired 95% CI, bootstrap p-value |
| `answers_changed.csv` | Fraction of the oracle's free-text answers that differ from the dense ones, per eval, target and window |
| `figures/exp2_change_vs_dense.png` | Change vs dense of the aggregate, judge-free and judged scores, per window |
| `figures/exp2_per_eval.png` | Score of each eval against the target, one line per window (drawn by `plot_sparsity_sweep` in `src/procom/oracle/aobench.py`) |
| `scripts/` | Analysis scripts (below) |

Sub-aggregates in `stats_per_setting.csv`, as in Experiment 1: `objective_only` = the 4
judge-free evals, `judged_only` = the 5 judged evals, `aggregate_no_actsens_no_vague` = the 7
evals left without the two that stay near their ceiling.

## Raw outputs

The per-example outputs of every run (oracle answers, judge verdicts, sparsity files, AObench
logs, the Slurm log; about 93 MB) are not versioned in Git. They are available as a release
asset:
[`aobench_sparsity_sweep.zip`](https://github.com/2MOData/LLM-Activation-Sparsity-Analysis-with-Oracle-Activations-A-Research-and-Experimental-Project/releases/download/raw_results_sparsity_sweep/aobench_sparsity_sweep.zip).

## Reproducing the statistics and figures

The scripts need `pandas`, `numpy` and `matplotlib`. Download the raw outputs so that the
`dense/` and `target_XX/` folders sit in `raw/` next to this README, then run:

```bash
cd results/aobench_sparsity_sweep/scripts
python load.py      # reads ../raw/ (or a folder given as argument), writes *.pkl here
python stats.py     # cluster bootstrap over problems, paired across settings;
                    # rewrites ../stats_per_setting.csv and ../answers_changed.csv
python figures.py   # redraws ../figures/exp2_change_vs_dense.png
```

`figures.py` only needs the CSV files in this folder, so it runs without the raw outputs. The
bootstrap draws one set of weights per problem and applies it to every setting, so the
difference with the dense model is paired.

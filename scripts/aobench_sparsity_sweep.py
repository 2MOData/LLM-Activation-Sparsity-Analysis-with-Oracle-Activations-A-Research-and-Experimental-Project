"""AObench sparsity sweep, as a script.

Experiment 2. The oracle reads a fixed window of 5 layers of Qwen3-8B, and Qwen3-8B is made sparse
by TEAL (`procom.sparsity`, thresholds of RoShift) while AObench reads it; the oracle itself stays
dense. We measure the oracle's AObench score for each sparsity target, against the dense model.
Everything else is experiment 1 (`scripts/aobench_layer_sweep.py`): same settings, same judge,
same two phases:

- generate: Qwen3-8B and the oracle answer every question, for every setting (needs >= 24 GB);
- judge: an open-weights judge grades the five judged evals from the saved answers.

One folder per setting, each a complete `aobench.run_sweep` folder:

    <output_dir>/dense/window_21-25/...
    <output_dir>/target_50/window_21-25/...   (+ <eval>_sparsity.json: the sparsity measured)

The work goes window by window (21-25 first), and within a window in the order of --targets
(dense, then 50 %, by default), so that an interrupted run first gives complete comparisons on
the trained window. Every (setting, window, eval) is saved as soon as it finishes: rerunning the
same command after a crash or a preemption resumes where it stopped.

--check runs the dense model and a "sparse" one whose TEAL hooks are on but leave every token
intact (n_dense_tokens larger than any prompt), then compares the oracle's answers: they must be
identical, which shows that the hooks touch nothing but the target's reads.

Examples:
    # check the pipeline and the hooks: 10 examples per eval, trained window
    uv run python scripts/aobench_sparsity_sweep.py --check --starts 21 --limit 10
    # check the whole pipeline, judge included: 2 settings, 10 examples per eval
    uv run python scripts/aobench_sparsity_sweep.py --targets 0 50 --starts 21 --limit 10
    # the full experiment, generation and judging in one job
    uv run python scripts/aobench_sparsity_sweep.py
    # only one phase (e.g. two jobs on different GPUs)
    uv run python scripts/aobench_sparsity_sweep.py --phase generate
    uv run python scripts/aobench_sparsity_sweep.py --phase judge
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # no display on the compute nodes

from procom.oracle import aobench  # noqa: E402

DENSE = 0  # the target that stands for the dense model
DEFAULT_TARGETS = [DENSE, 50, 25, 40, 60]  # TEAL targets of RoShift, in % of the MACs
# The windows kept after experiment 1: the trained one, then the two around it
DEFAULT_STARTS = [21, 16, 26]
# More tokens than any AObench prompt: the hooks run, but no token is cut
CHECK_DENSE_TOKENS = 10**6
CHECK_TARGET = 50
CHECK_NAME = f"check_target_{CHECK_TARGET}_nothing_cut"


def parse_args() -> argparse.Namespace:
    from procom.sparsity import TARGETS

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--phase",
        choices=["all", "generate", "judge"],
        default="all",
        help="generate: Qwen3-8B + oracle; judge: grade the saved answers; all: both, in order",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="examples per eval (10 for a quick check). Default: the full benchmark",
    )
    parser.add_argument(
        "--targets",
        type=int,
        nargs="+",
        default=DEFAULT_TARGETS,
        choices=[DENSE, *TARGETS],
        help="TEAL sparsity targets in %%, 0 for the dense model, run in this order "
        f"(default: {' '.join(map(str, DEFAULT_TARGETS))})",
    )
    parser.add_argument(
        "--starts",
        type=int,
        nargs="+",
        default=DEFAULT_STARTS,
        help="start layers of the oracle's 5-layer windows, run from the trained window outwards "
        f"(default: {' '.join(map(str, DEFAULT_STARTS))})",
    )
    parser.add_argument(
        "--n-dense-tokens",
        type=int,
        default=None,
        help="first tokens of each prompt TEAL leaves intact. Default: that of procom.sparsity (3)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="instead of the sweep, compare the dense run with a run whose hooks cut nothing "
        "(generation only)",
    )
    parser.add_argument("--judge-model", default="Qwen/Qwen3-32B")
    parser.add_argument(
        "--judge-4bit",
        action="store_true",
        help="load the judge in 4-bit (Qwen3-32B in bf16 needs about 65 GB)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="results folder. Default: outputs/aobench_sparsity_sweep, with _quick<N> if --limit",
    )
    parser.add_argument("--aobench-dir", default="outputs/aobench", help="where AObench is cloned")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="only clone AObench and download the model weights, then exit (for a login node "
        "with internet, when the compute nodes have none)",
    )
    args = parser.parse_args()
    if args.check and args.phase == "judge":
        parser.error("--check compares the oracle's answers: it has no judge phase")
    return args


def setting_name(target: int) -> str:
    return "dense" if target == DENSE else f"target_{target}"


def window_name(start: int) -> str:
    layers = aobench.window_layers(start)
    return f"{layers[0]}-{layers[-1]}"


def prepare(args: argparse.Namespace) -> None:
    from huggingface_hub import snapshot_download

    for repo in (aobench.MODEL_NAME, aobench.ORACLE_LORA, args.judge_model):
        print("Downloading", repo)
        snapshot_download(repo)
    print("Done. Downloads are in the Hugging Face cache (HF_HOME).")


def generate(model, tokenizer, runs, output_dir: Path, sample_limits) -> None:
    """runs: (folder name, start, sparsity target or None, n_dense_tokens or None), in order."""
    for index, (name, start, target, n_dense_tokens) in enumerate(runs, 1):
        print(f"\n[{index}/{len(runs)}] layers {window_name(start)}, {name}")
        aobench.run_sweep(
            model,
            tokenizer,
            starts=[start],
            output_dir=output_dir / name,
            sample_limits=sample_limits,
            # Experiment 1's settings: the oracle's prompt names the layers it is really given,
            # and the target is read with every LoRA disabled, as during training
            prompt_layers="actual",
            target_activations="base",
            judge_now=False,
            sparsity_target=target,
            n_dense_tokens=n_dense_tokens,
        )


def check_same_answers(output_dir: Path, starts: list[int]) -> bool:
    """Compares the dense run with the one whose hooks cut nothing. True if they agree."""
    dense, check = output_dir / setting_name(DENSE), output_dir / CHECK_NAME
    print("\nCheck: dense run against TEAL hooks that cut nothing")
    same = True
    # The objective evals: their score must be equal
    scores = {
        folder: aobench.collect_results(folder, starts).set_index(["start", "eval"])["score"]
        for folder in (dense, check)
    }
    for key, score in scores[dense].items():
        other = scores[check].get(key)
        agree = other is not None and other == score
        same &= agree
        print(f"  layers {window_name(key[0])}, {key[1]}: {score:.4f} vs {other} -> {agree}")
    # The judged evals: the oracle's answers must be the same, word for word
    for start in starts:
        for raw in sorted((aobench.window_dir(check, start) / "raw").glob("*.json")):
            reference = aobench.window_dir(dense, start) / "raw" / raw.name
            agree = reference.exists() and (
                json.loads(raw.read_text()) == json.loads(reference.read_text())
            )
            same &= agree
            print(f"  layers {window_name(start)}, {raw.stem}: same answers -> {agree}")
    passes = aobench.collect_sparsity(check, starts)
    reads = passes["n_passes"].sum()
    # The hooks must have run (forward passes recorded) without cutting anything
    hooks_ran = len(passes) > 0 and (passes["n_passes"] > 0).all()
    nothing_cut = passes["sparsity"].isna().all()
    print(f"  TEAL hooks ran on every eval ({reads} forward passes): {hooks_ran}")
    print(f"  nothing cut: {nothing_cut}")
    same &= bool(hooks_ran and nothing_cut)
    print("Check passed" if same else "CHECK FAILED: the hooks change more than the target reads")
    return same


def report(output_dir: Path, targets: list[int], starts: list[int]) -> None:
    """Writes results.csv, sparsity.csv and sweep.png, and prints the tables."""
    import pandas as pd

    results, sparsity = [], []
    for target in targets:
        folder = output_dir / setting_name(target)
        if not folder.exists():
            continue
        results.append(aobench.collect_results(folder, starts).assign(target=target))
        sparsity.append(aobench.collect_sparsity(folder, starts).assign(target=target))
    if not results:
        print("No results yet.")
        return
    results = pd.concat(results, ignore_index=True)
    results = results[["target", *results.columns.drop("target")]]
    results.to_csv(output_dir / "results.csv", index=False)
    sparsity = pd.concat(sparsity, ignore_index=True)
    sparsity = sparsity[["target", *sparsity.columns.drop("target")]]
    sparsity.to_csv(output_dir / "sparsity.csv", index=False)

    if len(sparsity):
        measured = sparsity.groupby(["target", "layers", "layers_cut"])["sparsity"]
        print("\nMAC sparsity measured while AObench read Qwen3-8B (over the evals):")
        print(measured.agg(["mean", "min", "max"]).round(3).to_string())

    table = aobench.aggregate_scores(results, index=["target", "start"])
    if not len(table):
        print("\nNo setting has every eval graded yet.")
        return
    print("\nNormalized scores per setting (aggregate = mean over the evals):")
    print(table.round(3).to_string())
    aggregate = table["aggregate"].unstack("start")
    if DENSE in aggregate.index:
        change = aggregate - aggregate.loc[DENSE]
        print("\nChange of the aggregate relative to the dense model, per window (start layer):")
        print(change.round(3).to_string())
        print((change / aggregate.loc[DENSE]).map("{:+.0%}".format).to_string())
    aobench.plot_sparsity_sweep(results).savefig(output_dir / "sweep.png", dpi=150)
    print(f"\nSaved results.csv, sparsity.csv and sweep.png in {output_dir}")


def main() -> None:
    args = parse_args()
    aobench.install_aobench(args.aobench_dir)
    if args.prepare:
        prepare(args)
        return

    import torch

    assert torch.cuda.is_available(), "No GPU visible: did the job request one (--gres=gpu:1)?"
    print("GPU:", torch.cuda.get_device_name(0))

    output_dir = Path(args.output_dir or "outputs/aobench_sparsity_sweep")
    if args.output_dir is None and args.limit is not None:
        output_dir = output_dir.with_name(f"{output_dir.name}_quick{args.limit}")
    sample_limits = (
        {name: args.limit for name in aobench.QUICK_SAMPLE_LIMITS} if args.limit else None
    )
    trained_start = aobench.TRAINED_WINDOW[0]
    starts = sorted(args.starts, key=lambda s: (abs(s - trained_start), s))
    targets = list(dict.fromkeys(args.targets))  # without repeats, in the given order
    if args.check:
        runs = [
            run
            for start in starts
            for run in [
                (setting_name(DENSE), start, None, None),
                (CHECK_NAME, start, CHECK_TARGET, CHECK_DENSE_TOKENS),
            ]
        ]
    else:
        runs = [
            (
                setting_name(target),
                start,
                None if target == DENSE else target,
                None if target == DENSE else args.n_dense_tokens,
            )
            for start in starts
            for target in targets
        ]
    print("Results in:", output_dir)
    print(f"{len(runs)} runs, in this order:", [f"{window_name(s)} {n}" for n, s, *_ in runs])

    if args.phase in ("all", "generate"):
        model, tokenizer = aobench.load_model_and_tokenizer()
        print(f"{aobench.MODEL_NAME}: {model.config.num_hidden_layers} layers")
        print("Oracle:", aobench.ORACLE_LORA)
        generate(model, tokenizer, runs, output_dir, sample_limits)
        del model, tokenizer  # frees Qwen3-8B for the judge
        gc.collect()
        torch.cuda.empty_cache()

    if args.check:
        sys.exit(0 if check_same_answers(output_dir, starts) else 1)

    if args.phase in ("all", "judge"):
        aobench.use_local_judge(args.judge_model, load_in_4bit=args.judge_4bit)
        print(f"GPU memory used by the judge: {torch.cuda.memory_allocated() / 1e9:.0f} GB")
        for index, (name, start, *_) in enumerate(runs, 1):
            folder = output_dir / name
            if not (folder / "sweep_settings.json").exists():
                print(f"\n[{index}/{len(runs)}] {name}: nothing generated yet, skipped")
                continue
            print(f"\n[{index}/{len(runs)}] judging layers {window_name(start)}, {name}")
            aobench.judge_sweep(folder, starts=[start])

    report(output_dir, targets, starts)


if __name__ == "__main__":
    main()

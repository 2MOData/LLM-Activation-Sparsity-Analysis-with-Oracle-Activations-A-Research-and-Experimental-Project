"""Query the Activation Oracle on saved dataset activations (dense and sparse levels).

Reads the pre-saved `.safetensors` activations produced by `scripts/save_dataset_activations.py`
(default: `outputs/dataset_activations_sparse/{dense,target_25,target_40,target_50,target_60}/`)
and asks the project's Activation Oracle (`ceselder/qwen3-8b-ao-v3-best`, bf16, never quantized)
every closed question in `oracle_questions` for each selected `(window, level)` combination.

Work runs window by window (trained window 21-25 first, then 16-20 and 26-30) and level by level
(dense, then 50, 25, 40, 60 % by default), so an interrupted run first yields complete dense-vs-50%
comparisons on the trained window.

Each example's answers are written atomically to
`<output_dir>/<level>/window_<AA>-<BB>/examples/<id>.json` as soon as it finishes. Rerunning the
exact same command after a crash or Slurm preemption checks `settings.json`, skips completed
examples, and resumes where it stopped. At the end of each `(level, window)`, the script writes:

- `responses.jsonl`: one row per `(example, question)` in dataset order;
- `summary.json`: accuracy and parse rates overall, per theme, per sub-type, and per question type
  (both on all examples and restricted to examples where the dense model was correct).

At the end of the run, `<output_dir>/summary.csv` and `<output_dir>/summary.json` aggregate every
completed `(level, window)`.

Examples:
    # 1. On the login node: clone AObench and download Qwen3-8B + oracle LoRA to HF_HOME
    uv run python scripts/run_oracle_on_dataset.py --prepare

    # 2. Quick pipeline test: 8 examples (2 per theme), trained window 21-25, dense + 50 %
    uv run python scripts/run_oracle_on_dataset.py --limit 8 --starts 21 --targets 0 50

    # 3. Full run: all 420 examples, 3 windows (21-25, 16-20, 26-30), 5 levels (resumes on crash)
    uv run python scripts/run_oracle_on_dataset.py

    # 4. RQ3 optional mode: feed delta activations (v_dense - v_sparse) for sparse levels
    uv run python scripts/run_oracle_on_dataset.py --mode delta --targets 25 40 50 60
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import re
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")  # no display on the compute nodes

DENSE = 0
DEFAULT_DATASET = "data/concepts/all.jsonl"
DEFAULT_ACTIVATIONS_DIR = "outputs/dataset_activations_sparse"
DEFAULT_OUTPUT_DIR = "outputs/oracle_dataset_eval"
DEFAULT_AOBENCH_DIR = "outputs/aobench"
DEFAULT_TARGETS = (DENSE, 50, 25, 40, 60)  # dense and 50 % first, as in exp. 2
DEFAULT_STARTS = (21, 16, 26)  # trained window first, then the two surrounding windows
DEFAULT_MAX_NEW_TOKENS = 32
DEFAULT_BATCH_SIZE = 16
DEFAULT_MODEL = "Qwen/Qwen3-8B"
DEFAULT_ORACLE_LORA = "ceselder/qwen3-8b-ao-v3-best"

_YES_RE = re.compile(r"^\s*(?:answer\s*[:\-]\s*)?(yes)\b", re.IGNORECASE)
_NO_RE = re.compile(r"^\s*(?:answer\s*[:\-]\s*)?(no)\b", re.IGNORECASE)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"input JSONL dataset holding `oracle_questions` (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--activations-dir",
        default=DEFAULT_ACTIVATIONS_DIR,
        help="root folder of saved activations with dense/ and target_<T>/ subfolders "
        f"(default: {DEFAULT_ACTIVATIONS_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=f"results folder (default: {DEFAULT_OUTPUT_DIR}, with _quick<N> when --limit is set)",
    )
    parser.add_argument(
        "--targets",
        type=int,
        nargs="+",
        default=list(DEFAULT_TARGETS),
        help="sparsity levels to evaluate: 0 for dense, or TEAL target in %% (25 40 50 60), "
        f"run in this order (default: {' '.join(map(str, DEFAULT_TARGETS))})",
    )
    parser.add_argument(
        "--starts",
        type=int,
        nargs="+",
        default=list(DEFAULT_STARTS),
        help="start layers of the 5-layer oracle windows, run in this order "
        f"(default: {' '.join(map(str, DEFAULT_STARTS))})",
    )
    parser.add_argument(
        "--mode",
        choices=["activations", "delta"],
        default="activations",
        help="activations: feed v_dense or v_sparse; delta: feed v_dense - v_sparse "
        "(sparse targets only, for RQ3). Default: activations",
    )
    parser.add_argument(
        "--themes",
        nargs="+",
        default=None,
        help="optional subset of themes (e.g. facts context arithmetic predictable)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="evaluate at most N examples (stratified round-robin across themes) for quick testing",
    )
    parser.add_argument(
        "--only-dense-correct",
        action="store_true",
        help="skip examples where the dense model's answer was marked incorrect "
        "(keeps unlabeled predictable/low controls)",
    )
    parser.add_argument(
        "--include-candidates",
        action="store_true",
        help="append the candidate list to `candidates` questions in the oracle prompt "
        "(default: ask the bare question verbatim)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=f"max tokens generated by the oracle per question (default: {DEFAULT_MAX_NEW_TOKENS})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"oracle evaluation batch size in questions (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"base Hugging Face model (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--oracle-lora",
        default=DEFAULT_ORACLE_LORA,
        help=f"Activation Oracle LoRA adapter (default: {DEFAULT_ORACLE_LORA})",
    )
    parser.add_argument(
        "--aobench-dir",
        default=DEFAULT_AOBENCH_DIR,
        help=f"where AObench is cloned (default: {DEFAULT_AOBENCH_DIR})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="recompute examples whose saved JSON file already exists",
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="only clone AObench and download Qwen3-8B + oracle LoRA to HF_HOME, then exit",
    )
    args = parser.parse_args(argv)
    if args.mode == "delta" and DENSE in args.targets:
        parser.error("--mode delta only applies to sparse targets (remove 0 from --targets)")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    return args


def level_name(target: int) -> str:
    return "dense" if target == DENSE else f"target_{target}"


def window_layers(start: int, width: int = 5) -> list[int]:
    return list(range(start, start + width))


def window_name(start: int, width: int = 5) -> str:
    layers = window_layers(start, width)
    return f"window_{layers[0]:02d}-{layers[-1]:02d}"


def prepare(args: argparse.Namespace) -> None:
    from huggingface_hub import snapshot_download

    from procom.oracle import aobench

    aobench.install_aobench(args.aobench_dir)
    for repo in (args.model, args.oracle_lora):
        print("Downloading", repo)
        snapshot_download(repo)
    print("Done. AObench is installed and weights are in HF_HOME.")


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def select_examples(
    examples: Sequence[dict[str, Any]],
    themes: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Filters examples by theme and optionally picks a stratified round-robin subset."""
    filtered = list(examples)
    if themes is not None:
        allowed = set(themes)
        filtered = [ex for ex in filtered if ex.get("theme") in allowed]
        missing = allowed - {ex.get("theme") for ex in filtered}
        if missing:
            raise ValueError(f"Requested theme(s) not found in dataset: {sorted(missing)}")

    if limit is None or limit >= len(filtered):
        return filtered
    if limit < 1:
        raise ValueError("--limit must be >= 1")

    buckets: dict[str, list[dict[str, Any]]] = {}
    for ex in filtered:
        buckets.setdefault(str(ex.get("theme", "")), []).append(ex)

    selected: list[dict[str, Any]] = []
    indices = {key: 0 for key in buckets}
    keys = list(buckets)
    while len(selected) < limit:
        progressed = False
        for key in keys:
            idx = indices[key]
            if idx < len(buckets[key]):
                selected.append(buckets[key][idx])
                indices[key] = idx + 1
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
    return selected


def resolve_activations_dir(root: Path, target: int) -> Path:
    """Finds `<root>/<level>/activations`, or `<root>/activations` for a flat dense folder."""
    sub = root / level_name(target) / "activations"
    if sub.is_dir():
        return sub
    flat = root / "activations"
    if target == DENSE and flat.is_dir():
        return flat
    raise FileNotFoundError(
        f"Activations folder not found for target={target}: expected {sub}"
        + (f" (or {flat})" if target == DENSE else "")
    )


def load_dense_correct_map(activations_root: Path) -> dict[str, bool | None]:
    """Reads `model_correct` per example id from dense validations if available."""
    for candidate in (
        activations_root / "dense" / "validation.jsonl",
        activations_root / "validation.jsonl",
    ):
        if candidate.exists():
            out: dict[str, bool | None] = {}
            with candidate.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        out[str(rec["id"])] = rec.get("model_correct")
            return out
    return {}


def format_question(question_obj: Mapping[str, Any], *, include_candidates: bool = False) -> str:
    """Formats an `oracle_questions` entry into the prompt string given to the oracle."""
    text = str(question_obj["question"]).strip()
    if include_candidates and question_obj.get("type") == "candidates":
        cands = question_obj.get("candidates") or []
        if cands:
            options = ", ".join(str(c) for c in cands)
            text = f"{text} Options: {options}."
    return text


def parse_yes_no(response: str) -> str | None:
    """Extracts 'yes' or 'no' from the start of an oracle response, or None if ambiguous."""
    if _YES_RE.match(response):
        return "yes"
    if _NO_RE.match(response):
        return "no"
    return None


def _contains_candidate(response: str, candidate: str) -> bool:
    """Case-insensitive word-boundary search for `candidate` inside `response`."""
    cand = candidate.strip()
    if not cand:
        return False
    pattern = r"(?<!\w)" + re.escape(cand) + r"(?!\w)"
    return re.search(pattern, response, flags=re.IGNORECASE) is not None


def grade_question(question_obj: Mapping[str, Any], response: str) -> dict[str, Any]:
    """Parses and grades a single oracle response against the ground-truth answer."""
    qtype = question_obj["type"]
    expected = str(question_obj["answer"])
    if qtype == "yes_no":
        parsed = parse_yes_no(response)
        return {
            "parsed_answer": parsed,
            "correct": (parsed == expected.lower()) if parsed is not None else False,
            "unparsed": parsed is None,
        }
    if qtype == "candidates":
        cands = [str(c) for c in question_obj.get("candidates") or []]
        matched = [c for c in cands if _contains_candidate(response, c)]
        # Unambiguous match: only one candidate appears in the response
        parsed = matched[0] if len(matched) == 1 else None
        return {
            "parsed_answer": parsed,
            "matched_candidates": matched,
            "correct": (parsed is not None and parsed.lower() == expected.lower()),
            "unparsed": parsed is None,
        }
    raise ValueError(f"Unknown question type: {qtype!r}")


def write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def check_or_write_settings(run_dir: Path, settings: Mapping[str, Any], overwrite: bool) -> None:
    """Ensures a resumed `(level, window)` folder was created with identical settings."""
    path = run_dir / "settings.json"
    if path.exists() and not overwrite:
        saved = json.loads(path.read_text(encoding="utf-8"))
        diffs = {k: (saved.get(k), v) for k, v in settings.items() if saved.get(k) != v}
        if diffs:
            raise ValueError(
                f"{path} has different settings (saved, now): {diffs}. "
                "Use a new --output-dir or pass --overwrite."
            )
    else:
        write_json_atomic(path, settings)


def yes_no_token_groups(tokenizer) -> dict[str, list[int]]:
    """Single-token id groups for 'yes' and 'no' (matching AObench's binary logsumexp scoring)."""
    groups: dict[str, list[int]] = {}
    for label, variants in (
        ("yes", ("Yes", "yes", " Yes", " yes")),
        ("no", ("No", "no", " No", " no")),
    ):
        ids: list[int] = []
        for text in variants:
            encoded = tokenizer.encode(text, add_special_tokens=False)
            if len(encoded) == 1 and encoded[0] not in ids:
                ids.append(int(encoded[0]))
        if not ids:
            raise ValueError(f"Could not find single-token ids for label {label!r}")
        groups[label] = ids
    return groups


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Exact AUROC via Mann-Whitney U (with 0.5 credit for ties), or None if only one class."""
    pos = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def summarize_responses(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Computes accuracy, parse rates, and Yes-No AUROC overall, by theme, sub-type, and qtype."""

    def _agg(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(group)
        if n == 0:
            return {
                "n_questions": 0,
                "n_correct": 0,
                "n_unparsed": 0,
                "accuracy": None,
                "unparsed_rate": None,
                "yes_no_auroc": None,
                "yes_no_logit_accuracy": None,
            }
        n_correct = sum(1 for r in group if r.get("correct") is True)
        n_unparsed = sum(1 for r in group if r.get("unparsed") is True)
        yn_scored = [
            r
            for r in group
            if r.get("question_type") == "yes_no" and r.get("yes_minus_no_logit") is not None
        ]
        if yn_scored:
            labels = [
                1 if str(r.get("expected_answer", "")).lower() == "yes" else 0 for r in yn_scored
            ]
            scores = [float(r["yes_minus_no_logit"]) for r in yn_scored]
            auroc = compute_auroc(labels, scores)
            logit_acc = round(
                sum(1 for y, s in zip(labels, scores, strict=True) if (s > 0) == (y == 1))
                / len(yn_scored),
                4,
            )
        else:
            auroc = None
            logit_acc = None
        return {
            "n_questions": n,
            "n_correct": n_correct,
            "n_unparsed": n_unparsed,
            "accuracy": round(n_correct / n, 4),
            "unparsed_rate": round(n_unparsed / n, 4),
            "yes_no_auroc": auroc,
            "yes_no_logit_accuracy": logit_acc,
        }

    by_theme: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_sub_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_qtype: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    dense_ok: list[Mapping[str, Any]] = []

    for r in rows:
        theme = str(r.get("theme", "unknown"))
        sub_type = str(r.get("sub_type", "unknown"))
        qtype = str(r.get("question_type", "unknown"))
        by_theme[theme].append(r)
        by_sub_type[f"{theme}/{sub_type}"].append(r)
        by_qtype[qtype].append(r)
        if r.get("dense_model_correct") is not False:
            dense_ok.append(r)

    return {
        "overall": _agg(rows),
        "overall_dense_correct": _agg(dense_ok),
        "by_question_type": {k: _agg(v) for k, v in sorted(by_qtype.items())},
        "by_theme": {k: _agg(v) for k, v in sorted(by_theme.items())},
        "by_sub_type": {k: _agg(v) for k, v in sorted(by_sub_type.items())},
    }


def _evaluate_chunk(
    model,
    tokenizer,
    chunk_items: Sequence[tuple[Mapping[str, Any], Mapping[int, Any], bool | None, bool | None]],
    layers: list[int],
    *,
    adapter: str,
    config,
    submodule,
    yn_groups: Mapping[str, list[int]],
    batch_size: int,
    include_candidates: bool,
    level: str,
    window: str,
    mode: str,
) -> dict[str, list[dict[str, Any]]]:
    """Evaluates a chunk of examples with batched generation + batched Yes-No logit scoring."""
    import AObench.utils.dataset_utils as dataset_utils
    import torch
    from AObench.utils.eval import run_binary_evaluation, run_evaluation

    def _make_dp(acts_map: Mapping[int, Any], q_prompt: str):
        vectors = [acts_map[layer] for layer in layers]
        n_positions = len(vectors[0])
        return dataset_utils.create_training_datapoint(
            datapoint_type="N/A",
            prompt=q_prompt,
            target_response="N/A",
            layers=config.selected_act_layers,
            num_positions=n_positions,
            tokenizer=tokenizer,
            acts_BD=torch.cat(vectors, dim=0),
            feature_idx=-1,
            special_token=config.special_token,
            prefix_template=config.prefix_template,
        )

    gen_datapoints = []
    yn_datapoints = []
    yn_indices: list[int] = []
    meta_rows: list[
        tuple[Mapping[str, Any], int, Mapping[str, Any], str, bool | None, bool | None]
    ] = []

    for example, acts, dense_mc, level_mc in chunk_items:
        for q_idx, q in enumerate(example["oracle_questions"]):
            q_prompt = format_question(q, include_candidates=include_candidates)
            flat_idx = len(gen_datapoints)
            gen_datapoints.append(_make_dp(acts, q_prompt))
            if q["type"] == "yes_no":
                yn_datapoints.append(_make_dp(acts, q_prompt))
                yn_indices.append(flat_idx)
            meta_rows.append((example, q_idx, q, q_prompt, dense_mc, level_mc))

    with (
        open(os.devnull, "w") as devnull,
        contextlib.redirect_stdout(devnull),
        contextlib.redirect_stderr(devnull),
    ):
        model.set_adapter(adapter)
        gen_results = run_evaluation(
            eval_data=gen_datapoints,
            model=model,
            tokenizer=tokenizer,
            submodule=submodule,
            device=model.device,
            dtype=torch.bfloat16,
            global_step=-1,
            lora_path=adapter,
            eval_batch_size=batch_size,
            steering_coefficient=config.steering_coefficient,
            generation_kwargs=config.verbalizer_generation_kwargs,
        )
        bin_by_idx: dict[int, Any] = {}
        if yn_datapoints:
            bin_results = run_binary_evaluation(
                eval_data=yn_datapoints,
                model=model,
                tokenizer=tokenizer,
                submodule=submodule,
                device=model.device,
                dtype=torch.bfloat16,
                lora_path=adapter,
                eval_batch_size=batch_size,
                steering_coefficient=config.steering_coefficient,
                candidate_token_groups=yn_groups,
            )
            bin_by_idx = dict(zip(yn_indices, bin_results, strict=True))

    per_example: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for flat_idx, (meta_item, gen_res) in enumerate(zip(meta_rows, gen_results, strict=True)):
        example, q_idx, q, q_prompt, dense_mc, level_mc = meta_item
        ex_id = str(example["id"])
        response = gen_res.api_response
        grade = grade_question(q, response)

        yes_logit = None
        no_logit = None
        yes_minus_no = None
        p_yes = None
        if flat_idx in bin_by_idx:
            scores = bin_by_idx[flat_idx].candidate_scores
            yes_logit = round(float(scores["yes"]), 6)
            no_logit = round(float(scores["no"]), 6)
            diff = float(scores["yes"]) - float(scores["no"])
            yes_minus_no = round(diff, 6)
            p_yes = round(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, diff)))), 6)

        per_example[ex_id].append(
            {
                "id": ex_id,
                "theme": example.get("theme"),
                "sub_type": example.get("sub_type"),
                "pair_id": example.get("pair_id"),
                "level": level,
                "window": window,
                "mode": mode,
                "question_idx": q_idx,
                "question_type": q["type"],
                "question": q["question"],
                "oracle_prompt": q_prompt,
                "candidates": q.get("candidates"),
                "expected_answer": q["answer"],
                "oracle_response": response,
                "parsed_answer": grade["parsed_answer"],
                "correct": grade["correct"],
                "unparsed": grade["unparsed"],
                "yes_logit": yes_logit,
                "no_logit": no_logit,
                "yes_minus_no_logit": yes_minus_no,
                "p_yes": p_yes,
                "dense_model_correct": dense_mc,
                "level_model_correct": level_mc,
            }
        )
    return per_example


def _write_aggregate_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.prepare:
        prepare(args)
        return

    import torch
    from tqdm.auto import tqdm

    from procom.activations import load_activations, quantization_of
    from procom.oracle import aobench

    assert torch.cuda.is_available(), "No GPU visible: did the job request one (--gres=gpu:1)?"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({gpu_mem_gb:.1f} GB)")

    aobench.install_aobench(args.aobench_dir)

    activations_root = Path(args.activations_dir)
    output_dir = Path(args.output_dir or DEFAULT_OUTPUT_DIR)
    if args.output_dir is None and args.limit is not None:
        output_dir = Path(f"{DEFAULT_OUTPUT_DIR}_quick{args.limit}")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_examples = load_dataset(args.dataset)
    examples = select_examples(all_examples, themes=args.themes, limit=args.limit)
    dense_correct_map = load_dense_correct_map(activations_root)
    if args.only_dense_correct:
        if not dense_correct_map:
            raise FileNotFoundError(
                "--only-dense-correct requires dense/validation.jsonl in --activations-dir"
            )
        examples = [ex for ex in examples if dense_correct_map.get(str(ex["id"])) is not False]

    # Validate that every requested level's activations folder exists before loading the model
    level_act_dirs = {t: resolve_activations_dir(activations_root, t) for t in args.targets}
    dense_act_dir = (
        resolve_activations_dir(activations_root, DENSE) if args.mode == "delta" else None
    )

    print(f"Dataset:     {args.dataset} ({len(examples)}/{len(all_examples)} examples)")
    print(f"Activations: {activations_root} (mode={args.mode})")
    print(f"Output:      {output_dir}")
    print(f"Windows:     {[window_name(s) for s in args.starts]}")
    print(f"Levels:      {[level_name(t) for t in args.targets]}")

    t0 = time.monotonic()
    print(f"Loading {args.model} in bf16 (never quantized)...")
    model, tokenizer = aobench.load_model_and_tokenizer(args.model)
    quant = quantization_of(model)
    assert quant == "none", f"Refusing quantized model ({quant}): oracle must run in bf16"
    print(f"Loaded {args.model} in {time.monotonic() - t0:.1f}s (quantization={quant})")

    import AObench.base_experiment as base_experiment
    import AObench.open_ended_eval.eval_runner as eval_runner
    from AObench.utils.activation_utils import get_hf_submodule

    eval_runner.ensure_default_adapter(model)
    yn_groups = yes_no_token_groups(tokenizer)
    print(f"Yes/No token ids: {yn_groups} | batch_size={args.batch_size}")

    aggregate_rows: list[dict[str, Any]] = []
    aggregate_summaries: dict[str, Any] = {}

    # Window-major order: finish all levels on 21-25 first, then 16-20, then 26-30
    for start in args.starts:
        layers = window_layers(start)
        wname = window_name(start)
        with aobench.shifted_window(layers, prompt_layers="actual"):
            adapter, training_config = base_experiment.load_oracle_adapter(model, args.oracle_lora)
            config = eval_runner.build_verbalizer_eval_config(
                model_name=args.model,
                training_config=training_config,
                eval_batch_size=args.batch_size,
                generation_kwargs={"do_sample": False, "max_new_tokens": args.max_new_tokens},
            )
            submodule = get_hf_submodule(model, config.injection_layer)

            for target in args.targets:
                lname = level_name(target)
                run_dir = output_dir / lname / wname
                ex_dir = run_dir / "examples"
                ex_dir.mkdir(parents=True, exist_ok=True)

                settings = {
                    "model": args.model,
                    "oracle_lora": args.oracle_lora,
                    "quantization": quant,
                    "level": lname,
                    "target": target,
                    "window": wname,
                    "layers": layers,
                    "mode": args.mode,
                    "max_new_tokens": args.max_new_tokens,
                    "include_candidates": args.include_candidates,
                    "yes_no_logit_scoring": True,
                    "aobench_commit": aobench.AOBENCH_COMMIT,
                }
                check_or_write_settings(run_dir, settings, overwrite=args.overwrite)

                todo = [
                    ex
                    for ex in examples
                    if args.overwrite or not (ex_dir / f"{ex['id']}.json").exists()
                ]
                skipped = len(examples) - len(todo)
                print(f"\n--- {lname} / {wname}: {skipped} done, {len(todo)} remaining ---")

                t_run = time.monotonic()
                act_dir = level_act_dirs[target]
                # Group examples into small chunks (at least `batch_size` questions per chunk)
                # so GPU batching stays full while checkpointing atomically every few seconds.
                chunks: list[list[dict[str, Any]]] = []
                cur_chunk: list[dict[str, Any]] = []
                cur_q = 0
                for ex in todo:
                    cur_chunk.append(ex)
                    cur_q += len(ex["oracle_questions"])
                    if cur_q >= args.batch_size:
                        chunks.append(cur_chunk)
                        cur_chunk, cur_q = [], 0
                if cur_chunk:
                    chunks.append(cur_chunk)

                bar = tqdm(total=len(todo), desc=f"{lname}/{wname}")
                for chunk in chunks:
                    chunk_items = []
                    for example in chunk:
                        ex_id = str(example["id"])
                        saved = load_activations(act_dir / f"{ex_id}.safetensors", layers=layers)
                        if args.mode == "delta":
                            assert dense_act_dir is not None
                            dense_saved = load_activations(
                                dense_act_dir / f"{ex_id}.safetensors", layers=layers
                            )
                            acts = {
                                layer: (
                                    dense_saved.acts[layer].float() - saved.acts[layer].float()
                                ).to(saved.acts[layer].dtype)
                                for layer in layers
                            }
                        else:
                            acts = saved.acts

                        level_mc = (saved.metadata.get("extra") or {}).get("model_correct")
                        dense_mc = dense_correct_map.get(
                            ex_id, level_mc if target == DENSE else None
                        )
                        chunk_items.append((example, acts, dense_mc, level_mc))

                    per_example = _evaluate_chunk(
                        model,
                        tokenizer,
                        chunk_items,
                        layers,
                        adapter=adapter,
                        config=config,
                        submodule=submodule,
                        yn_groups=yn_groups,
                        batch_size=args.batch_size,
                        include_candidates=args.include_candidates,
                        level=lname,
                        window=wname,
                        mode=args.mode,
                    )
                    for example in chunk:
                        ex_id = str(example["id"])
                        write_json_atomic(
                            ex_dir / f"{ex_id}.json",
                            {
                                "id": ex_id,
                                "level": lname,
                                "window": wname,
                                "questions": per_example[ex_id],
                            },
                        )
                    bar.update(len(chunk))
                bar.close()

                if todo:
                    elapsed = time.monotonic() - t_run
                    print(
                        f"Finished {lname}/{wname}: {len(todo)} examples in {elapsed:.1f}s "
                        f"({elapsed / len(todo):.2f}s/ex)"
                    )

                # Rebuild per-(level, window) responses.jsonl and summary.json
                all_q_rows: list[dict[str, Any]] = []
                for example in examples:
                    ex_id = str(example["id"])
                    payload = json.loads((ex_dir / f"{ex_id}.json").read_text(encoding="utf-8"))
                    all_q_rows.extend(payload["questions"])

                write_jsonl_atomic(run_dir / "responses.jsonl", all_q_rows)
                summary = summarize_responses(all_q_rows)
                write_json_atomic(run_dir / "summary.json", summary)

                ov = summary["overall"]
                ov_ok = summary["overall_dense_correct"]
                auroc_str = f"{ov['yes_no_auroc']:.3f}" if ov["yes_no_auroc"] is not None else "n/a"
                print(
                    f"  => {lname}/{wname}: overall={ov['accuracy']:.1%} "
                    f"({ov['n_correct']}/{ov['n_questions']}, unparsed={ov['unparsed_rate']:.1%}) "
                    f"| yes_no_auroc={auroc_str} | dense_correct={ov_ok['accuracy']:.1%}"
                )
                aggregate_summaries[f"{lname}/{wname}"] = summary
                aggregate_rows.append(
                    {
                        "level": lname,
                        "target": target,
                        "window": wname,
                        "mode": args.mode,
                        "n_questions": ov["n_questions"],
                        "accuracy": ov["accuracy"],
                        "accuracy_dense_correct": ov_ok["accuracy"],
                        "yes_no_auroc": ov["yes_no_auroc"],
                        "yes_no_auroc_dense_correct": ov_ok["yes_no_auroc"],
                        "yes_no_logit_accuracy": ov["yes_no_logit_accuracy"],
                        "unparsed_rate": ov["unparsed_rate"],
                        "yes_no_accuracy": (
                            summary["by_question_type"].get("yes_no", {}).get("accuracy")
                        ),
                        "candidates_accuracy": (
                            summary["by_question_type"].get("candidates", {}).get("accuracy")
                        ),
                        **{
                            f"theme_{t}": summary["by_theme"].get(t, {}).get("accuracy")
                            for t in ("facts", "context", "arithmetic", "predictable")
                        },
                        **{
                            f"theme_{t}_auroc": summary["by_theme"].get(t, {}).get("yes_no_auroc")
                            for t in ("facts", "context", "arithmetic", "predictable")
                        },
                    }
                )

    write_json_atomic(output_dir / "summary.json", aggregate_summaries)
    _write_aggregate_csv(output_dir / "summary.csv", aggregate_rows)
    print(f"\nSaved aggregate summary: {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()

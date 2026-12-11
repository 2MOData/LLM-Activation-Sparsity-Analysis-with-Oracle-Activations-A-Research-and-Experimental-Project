"""Extract Qwen3-8B activations on a JSONL dataset and validate the model's answers.

Saves one `.safetensors` file per example in `<output_dir>/activations/` using the exact format
and extraction conventions of `procom.activations` (described in
`notebooks/tutorial_saving_activations.ipynb`), and checks for each example whether the target LLM
(Qwen3-8B, base weights with any LoRA disabled) produces the expected completion.

Each prompt is given to the model in the dataset's chat format (`procom.dataset.chat_format`): the
fixed user turn "Continue the text.", then the prompt as the beginning of the assistant's answer,
left open so that the model continues it. The activations and the validation generation start
from the same token ids.

Each example is written atomically (`activations/<id>.safetensors` and `validations/<id>.json`) as
soon as it finishes, so rerunning the same command after a crash or a Slurm preemption resumes
where it stopped. At the end of the run, the script writes:

- `<output_dir>/activations/index.jsonl`: standard `procom.activations` index;
- `<output_dir>/validation.jsonl`: one validation record per example (in dataset order);
- `<output_dir>/all_validated.jsonl`: copy of the selected dataset rows with `meta.model_correct`
  and `meta.validation` populated;
- `<output_dir>/summary.json`: aggregate accuracy, probability, and entropy stats by theme and
  sub-type.

Examples:
    # 1. On the login node (with internet): download Qwen3-8B to HF_HOME before submitting
    uv run python scripts/save_dataset_activations.py --prepare

    # 2. Quick pipeline test on 8 examples (2 per theme, stratified)
    uv run python scripts/save_dataset_activations.py --limit 8

    # 3. Full run on data/concepts/all.jsonl (resumes automatically if interrupted)
    uv run python scripts/save_dataset_activations.py
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")  # no display on the compute nodes

DEFAULT_MODEL = "Qwen/Qwen3-8B"
DEFAULT_INPUT = "data/concepts/all.jsonl"  # written by python -m procom.dataset.build_all
DEFAULT_OUTPUT_DIR = "outputs/dataset_activations"
DEFAULT_LAYERS = tuple(range(16, 31))  # matches procom.activations.PROJECT_LAYERS
DEFAULT_N_LAST_TOKENS = 20  # matches procom.activations.DEFAULT_N_LAST_TOKENS
DEFAULT_MAX_NEW_TOKENS = 8


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help=f"input JSONL dataset (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=f"results folder (default: {DEFAULT_OUTPUT_DIR}, with _quick<N> when --limit is set)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"target Hugging Face model (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=list(DEFAULT_LAYERS),
        help="decoder layer indices to save (default: PROJECT_LAYERS = 16..30)",
    )
    parser.add_argument(
        "--n-last-tokens",
        type=int,
        default=DEFAULT_N_LAST_TOKENS,
        help=f"number of trailing prompt tokens to save; 0 keeps all tokens "
        f"(default: {DEFAULT_N_LAST_TOKENS})",
    )
    parser.add_argument(
        "--themes",
        nargs="+",
        default=None,
        help="optional subset of themes to process (e.g. facts context arithmetic predictable)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process at most N examples (stratified round-robin across themes) for quick testing",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=f"minimum number of greedy tokens generated to check full target match "
        f"(default: {DEFAULT_MAX_NEW_TOKENS})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="recompute examples whose activation and validation files already exist",
    )
    parser.add_argument(
        "--no-sanity-check",
        action="store_true",
        help="skip the hidden_states[L + 1] consistency check on the first processed example",
    )
    parser.add_argument(
        "--load-in-8bit",
        action="store_true",
        help="load in 8-bit (ONLY for small-GPU pipeline tests; never use for real experiments)",
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="only download the model weights to HF_HOME and exit (for a login node with internet)",
    )
    return parser.parse_args(argv)


def prepare(model_name: str) -> None:
    from huggingface_hub import snapshot_download

    print("Downloading", model_name)
    snapshot_download(model_name)
    print("Done. Weights are in the Hugging Face cache (HF_HOME).")


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Loads a JSONL file into a list of example dicts."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    examples = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    from procom.activations.saving import _check_examples

    _check_examples(examples)
    return examples


def select_examples(
    examples: Sequence[dict[str, Any]],
    themes: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Filters examples by theme and optionally takes a stratified round-robin subset."""
    filtered = list(examples)
    if themes is not None:
        allowed = set(themes)
        filtered = [ex for ex in filtered if ex.get("theme") in allowed]
        missing = allowed - {ex.get("theme") for ex in filtered}
        if missing:
            raise ValueError(f"Requested theme(s) not found in dataset: {sorted(missing)}")

    if limit is None:
        return filtered
    if limit < 1:
        raise ValueError("--limit must be >= 1")
    if limit >= len(filtered):
        return filtered

    # Group by theme in order of first appearance, then pick round-robin so a small --limit
    # exercises every theme (single-token, multi-token, arithmetic, unpredictable controls, ...).
    buckets: dict[str, list[dict[str, Any]]] = {}
    for ex in filtered:
        key = str(ex.get("theme", ""))
        buckets.setdefault(key, []).append(ex)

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


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def matches_target(generated_text: str, target: str, *, case_sensitive: bool = True) -> bool:
    """Checks whether `generated_text` starts with `target` at a clean word/number boundary.

    Prevents false positives such as target="81" matching generated="810" or target=" np"
    matching generated=" np_array", while allowing punctuation or whitespace after the target
    (e.g. " Tokyo.", "81\\n", ".println(").
    """
    if not target:
        return False
    gen = generated_text if case_sensitive else generated_text.lower()
    tgt = target if case_sensitive else target.lower()
    if not gen.startswith(tgt):
        return False
    if len(gen) == len(tgt):
        return True
    if _is_word_char(tgt[-1]) and _is_word_char(gen[len(tgt)]):
        return False
    return True


def write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    """Writes a JSON file atomically via a temporary file and `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Writes a JSONL file atomically via a temporary file and `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _resolve_target_token_info(
    tokenizer, example: Mapping[str, Any]
) -> tuple[int | None, int | None]:
    """Returns (first_token_id, n_target_tokens) for an example, or (None, None) if unlabeled."""
    target = example.get("target")
    if target is None:
        return None, None
    tok_meta = (example.get("meta") or {}).get("tokenization") or {}
    first_id = tok_meta.get("first_token_id")
    n_tokens = tok_meta.get("n_target_tokens")
    if first_id is not None and n_tokens is not None:
        return int(first_id), int(n_tokens)
    encoded = tokenizer(str(target), add_special_tokens=False).input_ids
    if not encoded:
        return None, 0
    return int(encoded[0]), len(encoded)


def validate_example(
    model,
    tokenizer,
    example: Mapping[str, Any],
    prompt_token_ids: Sequence[int],
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Runs greedy decoding on `example` (with adapters disabled) and checks target validity."""
    import torch

    from procom.activations import adapters_disabled

    target = example.get("target")
    target_first_token_id, n_target_tokens = _resolve_target_token_info(tokenizer, example)
    n_gen = max(max_new_tokens, (n_target_tokens or 0) + 2)

    input_ids = torch.tensor([list(prompt_token_ids)], dtype=torch.long, device=model.device)
    attention_mask = torch.ones_like(input_ids)
    pad_token_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )

    with torch.no_grad(), adapters_disabled(model):
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=n_gen,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=pad_token_id,
        )

    # First-step next-token distribution
    first_logits = out.scores[0][0].float()
    probs = torch.softmax(first_logits, dim=-1)
    top1_prob_t, top1_id_t = probs.max(dim=-1)
    top1_token_id = int(top1_id_t.item())
    top1_prob = float(top1_prob_t.item())
    top1_token = tokenizer.decode([top1_token_id])

    # Next-token Shannon entropy (nats)
    log_probs = torch.log_softmax(first_logits, dim=-1)
    entropy = float(-(probs * log_probs).sum().item())
    if not math.isfinite(entropy):
        entropy = 0.0

    gen_ids = out.sequences[0, len(prompt_token_ids) :].tolist()
    generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    record: dict[str, Any] = {
        "id": str(example["id"]),
        "theme": example.get("theme"),
        "sub_type": example.get("sub_type"),
        "pair_id": example.get("pair_id"),
        "prompt": example["prompt"],
        "target": target,
        "target_first_token": example.get("target_first_token"),
        "target_single_token": example.get("target_single_token"),
        "n_prompt_tokens": len(prompt_token_ids),  # the whole chat-formatted context
        "top1_token_id": top1_token_id,
        "top1_token": top1_token,
        "top1_prob": round(top1_prob, 6),
        "next_token_entropy": round(entropy, 6),
        "generated_token_ids": gen_ids,
        "generated_text": generated_text,
        "target_first_token_id": target_first_token_id,
        "target_first_token_prob": None,
        "target_first_token_rank": None,
        "first_token_correct": None,
        "exact_match": None,
        "case_insensitive_match": None,
        "model_correct": None,
    }

    if target is not None:
        if target_first_token_id is not None:
            tgt_logit = first_logits[target_first_token_id]
            tgt_prob = float(probs[target_first_token_id].item())
            # 1-based rank (1 = highest logit)
            tgt_rank = int((first_logits > tgt_logit).sum().item()) + 1
            record["target_first_token_prob"] = round(tgt_prob, 6)
            record["target_first_token_rank"] = tgt_rank
            record["first_token_correct"] = top1_token_id == target_first_token_id

        exact = matches_target(generated_text, str(target), case_sensitive=True)
        ci = matches_target(generated_text, str(target), case_sensitive=False)
        record["exact_match"] = exact
        record["case_insensitive_match"] = ci
        record["model_correct"] = exact

    return record


def verify_saved_hidden_states(model, saved_path: Path) -> None:
    """Checks that each saved `layer_L` matches `hidden_states[L + 1]` (tutorial §5)."""
    import torch

    from procom.activations import adapters_disabled, load_activations

    saved = load_activations(saved_path)
    ids = saved.input_ids.unsqueeze(0).to(model.device)
    with torch.no_grad(), adapters_disabled(model):
        hidden_states = model(input_ids=ids, output_hidden_states=True).hidden_states

    for layer in saved.layers:
        reference = hidden_states[layer + 1][0, saved.positions.to(model.device)].cpu()
        diff = (saved.acts[layer].float() - reference.float()).abs().max().item()
        scale = reference.float().abs().max().item()
        if diff > 1e-3 * max(scale, 1.0):
            raise AssertionError(
                f"Sanity check failed on {saved_path.name} layer {layer}: max_diff={diff:.6g}"
            )


def summarize_validations(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Computes overall, per-theme, and per-sub_type validation summaries."""

    def _agg(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        labeled = [r for r in group if r.get("target") is not None]
        unlabeled = [r for r in group if r.get("target") is None]
        n_correct = sum(1 for r in labeled if r.get("model_correct") is True)
        n_ci_correct = sum(1 for r in labeled if r.get("case_insensitive_match") is True)
        n_first_correct = sum(1 for r in labeled if r.get("first_token_correct") is True)
        probs = [
            r["target_first_token_prob"]
            for r in labeled
            if r.get("target_first_token_prob") is not None
        ]
        entropies = [
            r["next_token_entropy"] for r in group if r.get("next_token_entropy") is not None
        ]
        unlabeled_entropies = [
            r["next_token_entropy"] for r in unlabeled if r.get("next_token_entropy") is not None
        ]
        return {
            "n_total": len(group),
            "n_labeled": len(labeled),
            "n_unlabeled": len(unlabeled),
            "n_correct": n_correct,
            "accuracy": round(n_correct / len(labeled), 4) if labeled else None,
            "case_insensitive_accuracy": round(n_ci_correct / len(labeled), 4) if labeled else None,
            "first_token_accuracy": round(n_first_correct / len(labeled), 4) if labeled else None,
            "mean_target_first_token_prob": round(sum(probs) / len(probs), 4) if probs else None,
            "mean_entropy": round(sum(entropies) / len(entropies), 4) if entropies else None,
            "mean_unlabeled_entropy": (
                round(sum(unlabeled_entropies) / len(unlabeled_entropies), 4)
                if unlabeled_entropies
                else None
            ),
        }

    by_theme: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_sub_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        theme = str(rec.get("theme", "unknown"))
        sub_type = str(rec.get("sub_type", "unknown"))
        by_theme[theme].append(rec)
        by_sub_type[f"{theme}/{sub_type}"].append(rec)

    invalid_ids = [r["id"] for r in records if r.get("model_correct") is False]
    return {
        "overall": _agg(records),
        "by_theme": {k: _agg(v) for k, v in sorted(by_theme.items())},
        "by_sub_type": {k: _agg(v) for k, v in sorted(by_sub_type.items())},
        "invalid_ids": invalid_ids,
    }


def _print_summary(summary: Mapping[str, Any]) -> None:
    overall = summary["overall"]
    print("\n=== Validation summary ===")
    if overall["n_labeled"]:
        print(
            f"Overall: {overall['n_correct']}/{overall['n_labeled']} valid "
            f"({overall['accuracy']:.1%}), "
            f"first-token={overall['first_token_accuracy']:.1%}, "
            f"case-insensitive={overall['case_insensitive_accuracy']:.1%}, "
            f"unlabeled={overall['n_unlabeled']}"
        )
    else:
        print(f"Overall: 0 labeled examples ({overall['n_unlabeled']} unlabeled)")

    print("\nBy theme:")
    for theme, stats in summary["by_theme"].items():
        if stats["n_labeled"]:
            acc = f"{stats['n_correct']}/{stats['n_labeled']} ({stats['accuracy']:.1%})"
            prob = (
                f"p_tgt={stats['mean_target_first_token_prob']:.3f}"
                if stats["mean_target_first_token_prob"] is not None
                else "p_tgt=n/a"
            )
        else:
            acc = "n/a"
            prob = "p_tgt=n/a"
        extra_unlab = (
            f" | unlabeled={stats['n_unlabeled']} (H={stats['mean_unlabeled_entropy']:.2f})"
            if stats["n_unlabeled"]
            else ""
        )
        print(f"  {theme:14} {acc:18} {prob:12} H={stats['mean_entropy']:.2f}{extra_unlab}")

    invalid_ids = summary["invalid_ids"]
    print(f"\nInvalid examples ({len(invalid_ids)}): {invalid_ids[:20]}")
    if len(invalid_ids) > 20:
        print(f"  ... and {len(invalid_ids) - 20} more (see validation.jsonl)")


def load_target_model(model_name: str, *, load_in_8bit: bool = False):
    """Loads Qwen3-8B in bf16 (or 8-bit only when explicitly requested for local tests)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(load_in_8bit=True) if load_in_8bit else None
    if load_in_8bit:
        logging.getLogger("bitsandbytes").setLevel(logging.ERROR)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=quantization,
    )
    model.eval()
    torch.set_grad_enabled(False)
    return model, tokenizer


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.prepare:
        prepare(args.model)
        return

    import torch
    import transformers
    from tqdm.auto import tqdm

    from procom.activations import (
        decoder_layers,
        extract_activations,
        quantization_of,
        write_activations,
        write_index,
    )
    from procom.activations.saving import _settings_match
    from procom.dataset.chat_format import USER_INSTRUCTION, to_conversation

    assert torch.cuda.is_available(), "No GPU visible: did the job request one (--gres=gpu:1)?"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({gpu_mem_gb:.1f} GB)")

    output_dir = Path(args.output_dir or DEFAULT_OUTPUT_DIR)
    if args.output_dir is None and args.limit is not None:
        output_dir = Path(f"{DEFAULT_OUTPUT_DIR}_quick{args.limit}")
    acts_dir = output_dir / "activations"
    vals_dir = output_dir / "validations"
    acts_dir.mkdir(parents=True, exist_ok=True)
    vals_dir.mkdir(parents=True, exist_ok=True)

    all_examples = load_dataset(args.input)
    examples = select_examples(all_examples, themes=args.themes, limit=args.limit)
    n_last_tokens = None if args.n_last_tokens == 0 else args.n_last_tokens
    if n_last_tokens is not None and n_last_tokens < 1:
        raise ValueError("--n-last-tokens must be >= 1, or 0 for all tokens")

    theme_counts: dict[str, int] = defaultdict(int)
    for ex in examples:
        theme_counts[str(ex.get("theme", "unknown"))] += 1
    print(f"Input:  {args.input} ({len(examples)}/{len(all_examples)} examples selected)")
    print(f"Themes: {dict(sorted(theme_counts.items()))}")
    print(f"Output: {output_dir}")
    print(f"Layers: {sorted(set(args.layers))} | n_last_tokens: {n_last_tokens}")
    print(f"Format: user turn {USER_INSTRUCTION!r}, prompt in the open assistant turn")

    t0 = time.monotonic()
    print(f"Loading {args.model} (8-bit={args.load_in_8bit})...")
    model, tokenizer = load_target_model(args.model, load_in_8bit=args.load_in_8bit)
    print(
        f"Loaded {args.model} ({len(decoder_layers(model))} layers) in {time.monotonic() - t0:.1f}s"
    )

    quantization = quantization_of(model)
    if quantization != "none" and not args.load_in_8bit:
        raise ValueError(
            f"Model is quantized ({quantization}). Experiment activations must come from bf16."
        )

    layers = sorted(set(args.layers))
    settings = {
        "model": model.config._name_or_path,
        "layers": layers,
        "n_last_tokens": n_last_tokens,
        "add_generation_prompt": None,
        "continue_final_message": True,
        "user_instruction": USER_INSTRUCTION,
        "quantization": quantization,
    }

    todo: list[dict[str, Any]] = []
    skipped = 0
    for example in examples:
        ex_id = str(example["id"])
        act_path = acts_dir / f"{ex_id}.safetensors"
        val_path = vals_dir / f"{ex_id}.json"
        if not args.overwrite and act_path.exists() and val_path.exists():
            _settings_match(act_path, settings)
            skipped += 1
        else:
            todo.append(example)

    print(f"Progress: {skipped} already done, {len(todo)} remaining")

    sanity_checked = args.no_sanity_check
    t_run = time.monotonic()
    for example in tqdm(todo, desc="extract + validate"):
        ex_id = str(example["id"])
        conversation = to_conversation(example["prompt"])

        # 1. Extract activations identically to procom.activations.save_activations (batch_size=1)
        activations = extract_activations(
            model,
            tokenizer,
            [conversation],
            layers,
            n_last_tokens=n_last_tokens,
            add_generation_prompt=None,
            continue_final_message=True,
        )[0]

        # 2. Validate the target LLM's response with greedy decoding, from the same token ids
        val_record = validate_example(
            model,
            tokenizer,
            example,
            activations.input_ids.tolist(),
            max_new_tokens=args.max_new_tokens,
        )

        # 3. Write activations atomically with the exact procom-activations/1 metadata schema
        extra = {k: v for k, v in example.items() if k not in ("id", "prompt")}
        extra["model_correct"] = val_record["model_correct"]
        activations.metadata = {
            "id": ex_id,
            **settings,
            "activation_site": "output of model.model.layers[L], LoRA disabled",
            "dtype": str(next(iter(activations.acts.values())).dtype).removeprefix("torch."),
            "generation_prompt_added": False,  # the assistant turn is left open instead
            "batch_size": 1,
            "prompt": conversation,
            "extra": extra,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        }
        act_path = write_activations(acts_dir / f"{ex_id}.safetensors", activations)

        # Optional one-time sanity check matching tutorial_saving_activations.ipynb §5
        if not sanity_checked:
            verify_saved_hidden_states(model, act_path)
            print(f"Sanity check passed on {ex_id}: every saved layer matches hidden_states[L + 1]")
            sanity_checked = True

        # 4. Write per-example validation atomically (marks this example as completely done)
        write_json_atomic(vals_dir / f"{ex_id}.json", val_record)

    if todo:
        elapsed = time.monotonic() - t_run
        print(f"Processed {len(todo)} examples in {elapsed:.1f}s ({elapsed / len(todo):.2f}s/ex)")

    # Rebuild aggregated artifacts from all completed per-example files
    index_path = write_index(acts_dir)
    validation_records: list[dict[str, Any]] = []
    validated_dataset: list[dict[str, Any]] = []
    for example in examples:
        ex_id = str(example["id"])
        val_record = json.loads((vals_dir / f"{ex_id}.json").read_text(encoding="utf-8"))
        validation_records.append(val_record)

        enriched = copy.deepcopy(example)
        meta = enriched.setdefault("meta", {})
        meta["model_correct"] = val_record["model_correct"]
        meta["validation"] = {
            "model": args.model,
            "quantization": quantization,
            "top1_token": val_record["top1_token"],
            "top1_prob": val_record["top1_prob"],
            "next_token_entropy": val_record["next_token_entropy"],
            "target_first_token_prob": val_record["target_first_token_prob"],
            "target_first_token_rank": val_record["target_first_token_rank"],
            "first_token_correct": val_record["first_token_correct"],
            "exact_match": val_record["exact_match"],
            "case_insensitive_match": val_record["case_insensitive_match"],
            "generated_text": val_record["generated_text"],
        }
        validated_dataset.append(enriched)

    write_jsonl_atomic(output_dir / "validation.jsonl", validation_records)
    write_jsonl_atomic(output_dir / "all_validated.jsonl", validated_dataset)
    summary = summarize_validations(validation_records)
    summary = {
        "format": {
            "user_instruction": USER_INSTRUCTION,
            "prompt_in_open_assistant_turn": True,
            "enable_thinking": False,
        },
        **summary,
    }
    write_json_atomic(output_dir / "summary.json", summary)

    _print_summary(summary)
    print(f"\nSaved index:       {index_path}")
    print(f"Saved validations: {output_dir / 'validation.jsonl'}")
    print(f"Saved dataset:     {output_dir / 'all_validated.jsonl'}")
    print(f"Saved summary:     {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

"""Extract Qwen3-8B activations on a JSONL dataset and validate its answers, dense and sparse.

Saves one `.safetensors` file per example in `<level>/activations/` using the exact format
and extraction conventions of `procom.activations` (described in
`notebooks/tutorial_saving_activations.ipynb`), and checks for each example whether the target LLM
(Qwen3-8B, base weights with any LoRA disabled) produces the expected completion.

Each prompt is given to the model in the dataset's chat format (`procom.dataset.chat_format`): the
fixed user turn "Continue the text.", then the prompt as the beginning of the assistant's answer,
left open so that the model continues it. The activations and the validation generation start
from the same token ids.

Sparsity levels (`--targets`): 0 is the dense model; 25, 40, 50 and 60 are TEAL with RoShift's
thresholds (`procom.sparsity`), with the first `--n-dense-tokens` tokens left intact. For a sparse
level, the extraction and the validation generation run inside `sparsify`: everything else is the
same code as for the dense model, so the sparsity is the only difference. Each level gets its own
folder, `<output_dir>/dense/` or `<output_dir>/target_<T>/`. A sparse level also saves:

- `sparsity/<id>.safetensors`: the sparsity of the extraction pass, `per_projection_token`
  (36 layers, 7 projections, n_tokens): fraction of the input entries cut, NaN for the tokens left
  intact. The validation record holds its averages (overall, per layer);
- in the validation record, the KL(dense || sparse) of the next-token distributions at every
  position of the prompt followed by the dense model's greedy continuation (read from
  `<output_dir>/dense/validations/`, so the dense level must be run first), both passes
  teacher-forced in this run.

Each example is written atomically (`activations/<id>.safetensors`, `sparsity/<id>.safetensors`
and, last, `validations/<id>.json`) as soon as it finishes, so rerunning the same command after a
crash or a Slurm preemption resumes where it stopped. At the end of each level, the script writes,
in the level's folder:

- `activations/index.jsonl`: standard `procom.activations` index;
- `validation.jsonl`: one validation record per example (in dataset order);
- `all_validated.jsonl`: copy of the selected dataset rows with `meta.model_correct`
  and `meta.validation` populated (`model_correct` is that of the model at this level);
- `summary.json`: aggregate accuracy, probability, and entropy stats by theme and sub-type, and for
  a sparse level the measured sparsity and the KL to the dense model.

Examples:
    # 1. On the login node (with internet): download Qwen3-8B to HF_HOME before submitting
    uv run python scripts/save_dataset_activations.py --prepare

    # 2. Quick pipeline test on 8 examples (2 per theme, stratified), every level
    uv run python scripts/save_dataset_activations.py --limit 8

    # 3. Full run on data/concepts/all.jsonl, dense then the 4 levels (resumes if interrupted)
    uv run python scripts/save_dataset_activations.py

    # 4. Dense model only
    uv run python scripts/save_dataset_activations.py --targets 0
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import logging
import math
import os
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")  # no display on the compute nodes

DEFAULT_MODEL = "Qwen/Qwen3-8B"
DEFAULT_INPUT = "data/concepts/all.jsonl"  # written by python -m procom.dataset.build_all
DEFAULT_OUTPUT_DIR = "outputs/dataset_activations_sparse"
DEFAULT_LAYERS = tuple(range(16, 31))  # matches procom.activations.PROJECT_LAYERS
DEFAULT_N_LAST_TOKENS = 20  # matches procom.activations.DEFAULT_N_LAST_TOKENS
DEFAULT_MAX_NEW_TOKENS = 8

DENSE = 0  # sparsity target of the dense model
DEFAULT_TARGETS = (DENSE, 25, 40, 50, 60)  # TEAL targets of RoShift, in % of the MACs
DEFAULT_N_DENSE_TOKENS = 3  # matches procom.sparsity.teal.N_DENSE_TOKENS
# Larger than any prompt: the TEAL hooks run but leave every token intact (check of the hooks)
CHECK_N_DENSE_TOKENS = 10**6
SPARSITY_METHOD = "TEAL, thresholds of RoShift for Qwen3-8B-Base (RoShift_thresholds/)"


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
        help=f"results folder, one subfolder per level (default: {DEFAULT_OUTPUT_DIR}, with "
        "_quick<N> when --limit is set)",
    )
    parser.add_argument(
        "--targets",
        type=int,
        nargs="+",
        default=list(DEFAULT_TARGETS),
        help="sparsity levels: TEAL targets in %% (25 40 50 60), 0 for the dense model; the dense "
        "model always runs first, the sparse levels need its continuations "
        f"(default: {' '.join(map(str, DEFAULT_TARGETS))})",
    )
    parser.add_argument(
        "--n-dense-tokens",
        type=int,
        default=DEFAULT_N_DENSE_TOKENS,
        help="first tokens of each prompt left intact by TEAL "
        f"(default: {DEFAULT_N_DENSE_TOKENS}, i.e. <|im_start|>user\\n)",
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


# ---------------------------------------------------------------------------
# Sparsity levels
# ---------------------------------------------------------------------------


def order_targets(targets: Sequence[int]) -> list[int]:
    """The levels to run, without repeats, the dense model first (the sparse ones need it)."""
    from procom.sparsity import TARGETS

    unknown = sorted(set(targets) - {DENSE, *TARGETS})
    if unknown:
        raise ValueError(f"unknown target(s) {unknown}: choose among {DENSE} (dense) and {TARGETS}")
    unique = list(dict.fromkeys(targets))
    return sorted(unique, key=lambda target: target != DENSE)  # stable: keeps the given order


def setting_name(target: int) -> str:
    """Folder of a level: `dense` or `target_<T>`, as in the AObench sparsity sweep."""
    return "dense" if target == DENSE else f"target_{target}"


def level_settings(base: Mapping[str, Any], target: int, n_dense_tokens: int) -> dict[str, Any]:
    """The settings of one level, checked on resume: `base` plus the sparsity (None if dense)."""
    sparse = target != DENSE
    return {
        **base,
        "sparsity_target": target if sparse else None,
        "n_dense_tokens": n_dense_tokens if sparse else None,
    }


@contextlib.contextmanager
def sparse_model(model, target: int, n_dense_tokens: int, per_token: bool = False) -> Iterator:
    """Inside this block, the model is at the sparsity level `target`.

    For a sparse level, `procom.sparsity.sparsify` (TEAL), which yields its `SparsityRecord`. For
    the dense model, nothing changes and the block yields None. The same code thus runs at every
    level.
    """
    if target == DENSE:
        yield None
        return
    from procom.sparsity import sparsify

    with sparsify(model, target, n_dense_tokens=n_dense_tokens, per_token=per_token) as record:
        yield record


def kl_per_position(dense_logits, sparse_logits):
    """(n_positions,) KL(dense || sparse) of the next-token distributions, in nats.

    Logits (n_positions, vocab), compared in float32. Rounding errors below zero are clipped.
    """
    import torch

    dense = torch.log_softmax(dense_logits.float(), dim=-1)
    sparse = torch.log_softmax(sparse_logits.float(), dim=-1)
    return (dense.exp() * (dense - sparse)).sum(dim=-1).clamp_min(0)


def summarize_kl(kl: Sequence[float], n_prompt_tokens: int, n_continuation: int) -> dict[str, Any]:
    """The KL record of one example, from the KL at each position of prompt + continuation.

    Position i holds the distribution of token i + 1: the continuation's tokens are predicted at
    positions n_prompt_tokens - 1 to n_prompt_tokens + n_continuation - 2. The last position
    predicts the token after the continuation.
    """
    if len(kl) != n_prompt_tokens + n_continuation:
        raise ValueError(f"{len(kl)} KL values for {n_prompt_tokens} + {n_continuation} tokens")
    first = n_prompt_tokens - 1
    continuation = list(kl[first : first + n_continuation])
    return {
        "kl_per_position": [float(v) for v in kl],
        "kl_n_continuation_tokens": n_continuation,
        "kl_first_token": float(kl[first]),
        "kl_continuation_mean": (sum(continuation) / len(continuation) if continuation else None),
    }


def full_logits(model, token_ids: Sequence[int]):
    """(n_tokens, vocab) logits of one text, LoRA disabled, in float32 on the model's device."""
    import torch

    from procom.activations import adapters_disabled

    ids = torch.tensor([list(token_ids)], dtype=torch.long, device=model.device)
    with torch.no_grad(), adapters_disabled(model):
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    return out.logits[0].float()


def kl_to_dense(
    model,
    target: int,
    n_dense_tokens: int,
    prompt_ids: Sequence[int],
    continuation_ids: Sequence[int],
) -> dict[str, Any]:
    """KL(dense || sparse) on the prompt followed by the dense model's greedy continuation.

    Both passes are teacher-forced on the same tokens, in this run: the dense one outside
    `sparsify`, the sparse one inside.
    """
    token_ids = [*prompt_ids, *continuation_ids]
    dense = full_logits(model, token_ids)
    with sparse_model(model, target, n_dense_tokens):
        sparse = full_logits(model, token_ids)
    kl = kl_per_position(dense, sparse).cpu().tolist()
    return summarize_kl(kl, len(prompt_ids), len(continuation_ids))


def read_dense_reference(dense_dir: Path, ex_id: str) -> dict[str, Any]:
    """The dense model's validation record of an example (its greedy continuation)."""
    path = dense_dir / "validations" / f"{ex_id}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: the sparse levels need the dense model's continuations, "
            f"run the dense level (--targets {DENSE}) into the same output folder first"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def write_sparsity(path: Path, record, input_ids, metadata: Mapping[str, Any]) -> Path:
    """Writes the sparsity of one extraction pass (per layer, projection and token), atomically."""
    import torch
    from safetensors.torch import save_file

    from procom.sparsity import PROJECTIONS

    tensors = {
        "per_projection_token": record.per_projection_token().float().contiguous(),
        "input_ids": torch.as_tensor(input_ids).to(torch.long).contiguous(),
    }
    meta = {
        **{key: json.dumps(value) for key, value in metadata.items()},
        "projections": json.dumps(list(PROJECTIONS)),
        "macs": json.dumps([int(m) for m in record.macs.tolist()]),
        "content": json.dumps(
            "per_projection_token[layer, projection, token]: fraction of the input entries of the "
            "projection set to zero, for each token of input_ids; NaN for the tokens left intact. "
            "Extraction pass only (the prompt, all layers)."
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save_file(tensors, tmp, metadata=meta)
    os.replace(tmp, path)
    return path


def check_hooks(
    model, tokenizer, conversation, layers, n_last_tokens, target, sparse_acts, sparse_record
) -> None:
    """Checks on one example that the sparsity is the only difference with the dense model.

    With the TEAL hooks on but every token left intact, the activations must be bit-identical to
    the dense ones; with the real level, they must differ and the hooks must have run.
    """
    import torch

    from procom.activations import extract_activations

    def extract():
        return extract_activations(
            model,
            tokenizer,
            [conversation],
            layers,
            n_last_tokens=n_last_tokens,
            add_generation_prompt=None,
            continue_final_message=True,
        )[0]

    dense = extract()
    with sparse_model(model, target, CHECK_N_DENSE_TOKENS) as nothing_cut:
        intact = extract()
    if nothing_cut.n_passes != 1 or int(nothing_cut.cut.sum()) != 0:
        raise AssertionError("hooks on, nothing cut: the hooks did not run, or cut something")
    for layer in layers:
        if not torch.equal(dense.acts[layer], intact.acts[layer]):
            raise AssertionError(f"hooks on, nothing cut: layer {layer} differs from the dense")
    if not torch.equal(dense.input_ids, sparse_acts.input_ids):
        raise AssertionError("the sparse pass did not read the same tokens as the dense one")
    if all(torch.equal(dense.acts[layer], sparse_acts.acts[layer]) for layer in layers):
        raise AssertionError(f"target {target}: the activations are those of the dense model")
    if sparse_record.n_passes != 1 or not sparse_record.overall() > 0:
        raise AssertionError(f"target {target}: no sparsity recorded in the extraction pass")


def summarize_sparsity(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean measured sparsity and KL to the dense model, overall, by theme and per layer."""

    def mean(values):
        values = [v for v in values if v is not None and not math.isnan(v)]
        return round(sum(values) / len(values), 6) if values else None

    def agg(group):
        return {
            "n": len(group),
            "prompt_sparsity": mean([r["sparsity"]["prompt_overall"] for r in group]),
            "generation_sparsity": mean([r["sparsity"]["generation_overall"] for r in group]),
            "kl_first_token": mean([r["kl"]["kl_first_token"] for r in group]),
            "kl_continuation_mean": mean([r["kl"]["kl_continuation_mean"] for r in group]),
        }

    by_theme: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        by_theme[str(rec.get("theme", "unknown"))].append(rec)
    n_layers = len(records[0]["sparsity"]["prompt_per_layer"]) if records else 0
    return {
        "note": "sparsity: MAC sparsity on the tokens cut only (prompt: extraction pass; "
        "generation: every pass of the validation generation); KL(dense || sparse) in nats, "
        "teacher-forced on the prompt + the dense greedy continuation",
        "overall": agg(records),
        "by_theme": {theme: agg(group) for theme, group in sorted(by_theme.items())},
        "prompt_sparsity_per_layer": [
            mean([r["sparsity"]["prompt_per_layer"][layer] for r in records])
            for layer in range(n_layers)
        ],
    }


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


def _rounded(values: Sequence[float]) -> list[float | None]:
    """Rounded floats for JSON, None for NaN (JSON has no NaN)."""
    return [None if math.isnan(v) else round(v, 6) for v in values]


def run_level(
    model,
    tokenizer,
    args: argparse.Namespace,
    examples: Sequence[dict[str, Any]],
    output_dir: Path,
    target: int,
    base_settings: Mapping[str, Any],
) -> dict[str, Any]:
    """Extracts and validates every example at one sparsity level; returns the level's summary."""
    import torch
    import transformers
    from tqdm.auto import tqdm

    from procom.activations import extract_activations, write_activations, write_index
    from procom.activations.saving import _settings_match
    from procom.dataset.chat_format import USER_INSTRUCTION, to_conversation

    sparse = target != DENSE
    n_dense_tokens = args.n_dense_tokens
    name = setting_name(target)
    level_dir = output_dir / name
    dense_dir = output_dir / setting_name(DENSE)
    acts_dir = level_dir / "activations"
    vals_dir = level_dir / "validations"
    sparsity_dir = level_dir / "sparsity"
    for folder in (acts_dir, vals_dir, sparsity_dir) if sparse else (acts_dir, vals_dir):
        folder.mkdir(parents=True, exist_ok=True)

    settings = level_settings(base_settings, target, n_dense_tokens)
    layers = settings["layers"]
    n_last_tokens = settings["n_last_tokens"]
    print(f"\n=== Level {name} -> {level_dir} ===")
    if sparse:
        print(f"TEAL, target {target}%, first {n_dense_tokens} tokens of each prompt left intact")

    todo: list[dict[str, Any]] = []
    skipped = 0
    for example in examples:
        ex_id = str(example["id"])
        act_path = acts_dir / f"{ex_id}.safetensors"
        paths = [act_path, vals_dir / f"{ex_id}.json"]
        if sparse:
            paths.append(sparsity_dir / f"{ex_id}.safetensors")
        if not args.overwrite and all(path.exists() for path in paths):
            _settings_match(act_path, settings)
            skipped += 1
        else:
            todo.append(example)

    print(f"Progress: {skipped} already done, {len(todo)} remaining")

    sanity_checked = args.no_sanity_check
    t_run = time.monotonic()
    for example in tqdm(todo, desc=f"{name}: extract + validate"):
        ex_id = str(example["id"])
        conversation = to_conversation(example["prompt"])

        # 1. Extract activations identically to procom.activations.save_activations (batch_size=1),
        #    with the model at this level (record: None for the dense model)
        with sparse_model(model, target, n_dense_tokens, per_token=True) as record:
            activations = extract_activations(
                model,
                tokenizer,
                [conversation],
                layers,
                n_last_tokens=n_last_tokens,
                add_generation_prompt=None,
                continue_final_message=True,
            )[0]

        # 2. Validate the target LLM's response with greedy decoding, from the same token ids,
        #    with the model at this level
        with sparse_model(model, target, n_dense_tokens) as generation_record:
            val_record = validate_example(
                model,
                tokenizer,
                example,
                activations.input_ids.tolist(),
                max_new_tokens=args.max_new_tokens,
            )
        val_record["sparsity_target"] = target if sparse else None

        # 3. Sparse level only: measured sparsity, and KL to the dense model on its continuation
        if sparse:
            prompt_ids = activations.input_ids.tolist()
            dense_ref = read_dense_reference(dense_dir, ex_id)
            if dense_ref["n_prompt_tokens"] != len(prompt_ids):
                raise ValueError(
                    f"{ex_id}: {len(prompt_ids)} prompt tokens, {dense_ref['n_prompt_tokens']} in "
                    f"the dense reference {dense_dir}: not the same dataset or format"
                )
            val_record["n_dense_tokens"] = n_dense_tokens
            val_record["sparsity"] = {
                "prompt_overall": round(record.overall(), 6),
                "prompt_per_layer": _rounded(record.per_layer().tolist()),
                "generation_overall": round(generation_record.overall(), 6),
            }
            val_record["same_generation_as_dense"] = (
                val_record["generated_token_ids"] == dense_ref["generated_token_ids"]
            )
            val_record["kl"] = kl_to_dense(
                model, target, n_dense_tokens, prompt_ids, dense_ref["generated_token_ids"]
            )

        # 4. Write activations atomically with the exact procom-activations/1 metadata schema
        extra = {k: v for k, v in example.items() if k not in ("id", "prompt")}
        extra["model_correct"] = val_record["model_correct"]  # of the model at this level
        if sparse:
            extra["measured_sparsity"] = val_record["sparsity"]["prompt_overall"]
        activations.metadata = {
            "id": ex_id,
            **settings,
            **({"sparsity_method": SPARSITY_METHOD} if sparse else {}),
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
        if sparse:
            write_sparsity(
                sparsity_dir / f"{ex_id}.safetensors",
                record,
                activations.input_ids,
                {
                    "id": ex_id,
                    "model": settings["model"],
                    "sparsity_target": target,
                    "n_dense_tokens": n_dense_tokens,
                    "sparsity_method": SPARSITY_METHOD,
                },
            )

        # One-time checks on the first processed example of the level
        if not sanity_checked:
            if sparse:
                check_hooks(
                    model,
                    tokenizer,
                    conversation,
                    layers,
                    n_last_tokens,
                    target,
                    activations,
                    record,
                )
                print(
                    f"Hooks check passed on {ex_id}: hooks on with nothing cut = dense "
                    f"(bit for bit), target {target} differs from the dense"
                )
            # tutorial_saving_activations.ipynb §5, with the model at this level
            with sparse_model(model, target, n_dense_tokens):
                verify_saved_hidden_states(model, act_path)
            print(f"Sanity check passed on {ex_id}: every saved layer matches hidden_states[L + 1]")
            sanity_checked = True

        # 5. Write per-example validation atomically (marks this example as completely done)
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
            "quantization": settings["quantization"],
            "sparsity_target": val_record.get("sparsity_target"),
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
        if sparse:
            meta["validation"]["n_dense_tokens"] = val_record["n_dense_tokens"]
            meta["validation"]["prompt_sparsity"] = val_record["sparsity"]["prompt_overall"]
            meta["validation"]["same_generation_as_dense"] = val_record["same_generation_as_dense"]
            meta["validation"]["kl_first_token"] = val_record["kl"]["kl_first_token"]
            meta["validation"]["kl_continuation_mean"] = val_record["kl"]["kl_continuation_mean"]
        validated_dataset.append(enriched)

    write_jsonl_atomic(level_dir / "validation.jsonl", validation_records)
    write_jsonl_atomic(level_dir / "all_validated.jsonl", validated_dataset)
    summary = summarize_validations(validation_records)
    summary = {
        "format": {
            "user_instruction": USER_INSTRUCTION,
            "prompt_in_open_assistant_turn": True,
            "enable_thinking": False,
            "sparsity_target": settings["sparsity_target"],
            "n_dense_tokens": settings["n_dense_tokens"],
            "sparsity_method": SPARSITY_METHOD if sparse else None,
        },
        **summary,
    }
    if sparse:
        summary["sparsity"] = summarize_sparsity(validation_records)
        summary["n_same_generation_as_dense"] = sum(
            1 for r in validation_records if r["same_generation_as_dense"]
        )
    write_json_atomic(level_dir / "summary.json", summary)

    _print_summary(summary)
    if sparse:
        overall = summary["sparsity"]["overall"]
        print(
            f"Sparsity (prompt, tokens cut): {overall['prompt_sparsity']:.3f} | "
            f"KL first token: {overall['kl_first_token']:.4f} | "
            f"KL continuation: {overall['kl_continuation_mean']:.4f} | "
            f"same generation as dense: {summary['n_same_generation_as_dense']}/{len(examples)}"
        )
    print(f"\nSaved index:       {index_path}")
    print(f"Saved validations: {level_dir / 'validation.jsonl'}")
    print(f"Saved dataset:     {level_dir / 'all_validated.jsonl'}")
    print(f"Saved summary:     {level_dir / 'summary.json'}")
    return summary


def _print_levels(summaries: Mapping[int, Mapping[str, Any]]) -> None:
    """One line per level: accuracy, measured sparsity and KL to the dense model."""

    def fmt(value, spec):
        return "n/a" if value is None else format(value, spec)

    print("\n=== All levels ===")
    print(f"{'level':10} {'accuracy':>9} {'sparsity':>9} {'KL 1st':>8} {'KL cont':>8}")
    for target, summary in summaries.items():
        sparsity = (summary.get("sparsity") or {}).get("overall") or {}
        print(
            f"{setting_name(target):10} {fmt(summary['overall']['accuracy'], '.1%'):>9} "
            f"{fmt(sparsity.get('prompt_sparsity'), '.3f'):>9} "
            f"{fmt(sparsity.get('kl_first_token'), '.4f'):>8} "
            f"{fmt(sparsity.get('kl_continuation_mean'), '.4f'):>8}"
        )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.prepare:
        prepare(args.model)
        return

    import torch

    from procom.activations import decoder_layers, quantization_of
    from procom.dataset.chat_format import USER_INSTRUCTION

    targets = order_targets(args.targets)
    if args.n_dense_tokens < 0:
        raise ValueError("--n-dense-tokens must be >= 0")

    assert torch.cuda.is_available(), "No GPU visible: did the job request one (--gres=gpu:1)?"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({gpu_mem_gb:.1f} GB)")

    output_dir = Path(args.output_dir or DEFAULT_OUTPUT_DIR)
    if args.output_dir is None and args.limit is not None:
        output_dir = Path(f"{DEFAULT_OUTPUT_DIR}_quick{args.limit}")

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
    print(f"Levels: {[setting_name(t) for t in targets]} | n_dense_tokens: {args.n_dense_tokens}")
    print(f"Layers: {sorted(set(args.layers))} | n_last_tokens: {n_last_tokens}")
    print(f"Format: user turn {USER_INSTRUCTION!r}, prompt in the open assistant turn")

    # The sparse levels need the dense continuations: check before the long model loading
    if DENSE not in targets:
        dense_dir = output_dir / setting_name(DENSE)
        missing = [
            str(ex["id"])
            for ex in examples
            if not (dense_dir / "validations" / f"{ex['id']}.json").exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} example(s) have no dense reference in {dense_dir} (e.g. "
                f"{missing[0]}): add {DENSE} to --targets, or run the dense level first"
            )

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

    base_settings = {
        "model": model.config._name_or_path,
        "layers": sorted(set(args.layers)),
        "n_last_tokens": n_last_tokens,
        "add_generation_prompt": None,
        "continue_final_message": True,
        "user_instruction": USER_INSTRUCTION,
        "quantization": quantization,
    }

    summaries = {}
    for target in targets:
        summaries[target] = run_level(
            model, tokenizer, args, examples, output_dir, target, base_settings
        )
    _print_levels(summaries)


if __name__ == "__main__":
    main()

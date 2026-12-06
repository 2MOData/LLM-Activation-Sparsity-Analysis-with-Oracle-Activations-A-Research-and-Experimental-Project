"""OPTIONAL GPU STEP — do not run on a laptop. Needs an A100-class GPU.

Loads Qwen/Qwen3-8B in bf16 (never 4/8-bit: quantization changes the activations),
runs every prompt as raw text (no chat template), and records in meta whether greedy
decoding reproduces the whole target (`meta.model_correct`, every target token is the
argmax under teacher forcing) and whether the most probable next token is the first
target token (`meta.model_first_token_correct`), plus the top-1 token, its probability
and the next-token entropy. For `predictable`
the entropy tests the high/low label, which is a design hypothesis.

Only examples the dense model gets right should be kept for the oracle analysis
(Meng et al. 2022 keep the facts "known by GPT-2 XL"): otherwise the information is
not in the internal states and the oracle cannot recover it.

The source files are never modified; the output goes to a separate file.

Usage (on the GPU machine):
    uv sync --extra gpu
    uv run python -m procom.dataset.filter_with_model \
        --in data/concepts/all.jsonl --out data/concepts/filtered/all_with_model.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from .schema import DATA_DIR, THEMES

MODEL_NAME = "Qwen/Qwen3-8B"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="inp", type=Path, default=DATA_DIR / "all.jsonl")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "filtered" / "all_with_model.jsonl")
    parser.add_argument("--model", default=MODEL_NAME)
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found: this step must run on a GPU machine (A100).")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()

    rows = [json.loads(line) for line in args.inp.read_text("utf-8").splitlines() if line]
    correct: dict[str, list[bool]] = defaultdict(list)
    entropy_by_pred: dict[str, list[float]] = defaultdict(list)

    with torch.no_grad():
        for r in rows:
            ids = tok(r["prompt"], return_tensors="pt", add_special_tokens=False).input_ids
            logits = model(ids.to("cuda")).logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            top_id = int(probs.argmax())
            entropy = float(-(probs * torch.log(probs.clamp_min(1e-30))).sum())
            r["meta"]["model_top1_token"] = tok.decode([top_id])
            r["meta"]["model_top1_prob"] = round(float(probs[top_id]), 6)
            r["meta"]["model_next_token_entropy_nats"] = round(entropy, 6)

            if r["target"] is not None:
                # Target tokens computed in context, as in tokens.py.
                p_ids = tok(r["prompt"], add_special_tokens=False).input_ids
                f_ids = tok(r["prompt"] + r["target"], add_special_tokens=False).input_ids
                if f_ids[: len(p_ids)] == p_ids:
                    t_ids = f_ids[len(p_ids) :]
                else:
                    t_ids = tok(r["target"], add_special_tokens=False).input_ids
                first_ok = top_id == t_ids[0]
                # Teacher forcing: every target token must be the argmax. Needed for
                # multi-token targets (digits of "42", " Kuala Lumpur", ...).
                seq = torch.tensor([p_ids + t_ids[:-1]], device="cuda")
                preds = model(seq).logits[0, len(p_ids) - 1 :].argmax(-1).tolist()
                ok = preds == t_ids
                r["meta"]["model_first_token_correct"] = first_ok
                r["meta"]["model_correct"] = ok
                r["meta"]["model_target_first_token_prob"] = round(float(probs[t_ids[0]]), 6)
                correct[r["theme"]].append(ok)
            if r["theme"] == "predictable":
                entropy_by_pred[r["meta"]["predictability"]].append(entropy)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )

    print(f"Greedy accuracy of {args.model} (bf16) on the full target:")
    for theme in THEMES:
        c = correct.get(theme, [])
        if c:
            print(f"  {theme:<12} {sum(c)}/{len(c)} = {sum(c) / len(c):.1%}")
    for pred, ents in sorted(entropy_by_pred.items()):
        mean = sum(ents) / len(ents)
        print(
            f"  predictable/{pred}: mean next-token entropy {mean:.3f} nats "
            f"({mean / math.log(2):.3f} bits), n={len(ents)}"
        )
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()

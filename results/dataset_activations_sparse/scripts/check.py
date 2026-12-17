"""Checks the raw outputs of the run: complete files, expected settings, dense rerun = run of 12/12.

    uv run python check.py [RAW] [DENSE_1212]

RAW: folder holding dense/ and target_XX/ (default: ../raw). DENSE_1212: the dense run of
12/12/2026, written by the same script before the sparse levels existed (flat layout:
activations/, validations/, summary.json; default: ../raw_dense_1212). Writes ../checks.json and
exits with code 1 if a check fails.
"""

import json
import struct
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from procom.activations import load_activations, read_metadata
from procom.dataset.chat_format import USER_INSTRUCTION, to_conversation

HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "raw"
DENSE_1212 = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "raw_dense_1212"
LEVELS = {"dense": None, "target_25": 25, "target_40": 40, "target_50": 50, "target_60": 60}
N_DENSE_TOKENS = 3
VALIDATION_FIELDS = (
    "n_prompt_tokens",
    "generated_token_ids",
    "top1_token_id",
    "top1_prob",
    "next_token_entropy",
    "target_first_token_prob",
    "target_first_token_rank",
    "model_correct",
)


def complete(path: Path) -> bool:
    """The file is as long as its safetensors header says (not truncated by the download)."""
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
    return path.stat().st_size == 8 + n + end


def same_acts(a, b) -> bool:
    return (
        torch.equal(a.input_ids, b.input_ids)
        and torch.equal(a.positions, b.positions)
        and a.layers == b.layers
        and all(torch.equal(a.acts[layer], b.acts[layer]) for layer in a.layers)
    )


dataset = [json.loads(line) for line in (RAW / "dense" / "all_validated.jsonl").open()]
ids = [ex["id"] for ex in dataset]
prompts = {ex["id"]: ex["prompt"] for ex in dataset}
checks = {"n_examples": len(ids), "levels": {}}

for level, target in LEVELS.items():
    folder = RAW / level
    files = [folder / "activations" / f"{i}.safetensors" for i in ids]
    sparsity_files = [folder / "sparsity" / f"{i}.safetensors" for i in ids] if target else []
    missing = [p.name for p in files + sparsity_files if not p.exists()]
    missing += [i for i in ids if not (folder / "validations" / f"{i}.json").exists()]
    incomplete = [p.name for p in files + sparsity_files if p.exists() and not complete(p)]
    leftovers = [p.name for p in folder.rglob("*.tmp")]

    wrong_metadata, versions = [], set()
    for i, path in zip(ids, files, strict=True):
        m = read_metadata(path)
        versions.add(f"transformers {m['transformers_version']}, torch {m['torch_version']}")
        expected = {
            "model": "Qwen/Qwen3-8B",
            "quantization": "none",
            "dtype": "bfloat16",
            "layers": list(range(16, 31)),
            "n_last_tokens": 20,
            "continue_final_message": True,
            "user_instruction": USER_INSTRUCTION,
            "prompt": to_conversation(prompts[i]),
            "sparsity_target": target,
            "n_dense_tokens": N_DENSE_TOKENS if target else None,
        }
        if any(m.get(key) != value for key, value in expected.items()):
            wrong_metadata.append(i)

    result = {
        "missing": missing,
        "incomplete": incomplete,
        "tmp_files_left": leftovers,
        "wrong_metadata": wrong_metadata,
        "versions": sorted(versions),
    }
    if target:
        # The sparse activations differ from the dense ones; the 3 first tokens are left intact
        equal_to_dense, intact_not_nan, cut_nan, kl_on_intact = [], [], [], 0.0
        for i in ids:
            sparse = load_activations(folder / "activations" / f"{i}.safetensors")
            dense = load_activations(RAW / "dense" / "activations" / f"{i}.safetensors")
            if same_acts(sparse, dense):
                equal_to_dense.append(i)
            with safe_open(str(folder / "sparsity" / f"{i}.safetensors"), "pt") as f:
                t = f.get_tensor("per_projection_token")
            if not t[:, :, :N_DENSE_TOKENS].isnan().all():
                intact_not_nan.append(i)
            if t[:, :, N_DENSE_TOKENS:].isnan().any():
                cut_nan.append(i)
            record = json.loads((folder / "validations" / f"{i}.json").read_text())
            kl_on_intact = max(kl_on_intact, *record["kl"]["kl_per_position"][:N_DENSE_TOKENS])
        result.update(
            activations_equal_to_dense=equal_to_dense,
            sparsity_recorded_on_intact_tokens=intact_not_nan,
            sparsity_missing_on_cut_tokens=cut_nan,
            max_kl_on_intact_tokens=kl_on_intact,
        )
    checks["levels"][level] = result

# Dense rerun of 17/12 = dense run of 12/12?
if DENSE_1212.exists():
    acts_differ, fields_differ = [], {}
    for i in ids:
        new = load_activations(RAW / "dense" / "activations" / f"{i}.safetensors")
        old = load_activations(DENSE_1212 / "activations" / f"{i}.safetensors")
        if not same_acts(new, old):
            acts_differ.append(i)
        a = json.loads((RAW / "dense" / "validations" / f"{i}.json").read_text())
        b = json.loads((DENSE_1212 / "validations" / f"{i}.json").read_text())
        for key in VALIDATION_FIELDS:
            if a.get(key) != b.get(key):
                fields_differ.setdefault(key, []).append(i)
    s_new = json.loads((RAW / "dense" / "summary.json").read_text())
    s_old = json.loads((DENSE_1212 / "summary.json").read_text())
    s_new.pop("format", None)
    s_old.pop("format", None)
    checks["dense_rerun_vs_1212"] = {
        "activations_not_bit_identical": acts_differ,
        "validation_fields_that_differ": fields_differ,
        "summary_identical": s_new == s_old,
    }
else:
    checks["dense_rerun_vs_1212"] = f"not checked: {DENSE_1212} not found"

failed = [
    f"{level}.{key}"
    for level, result in checks["levels"].items()
    for key, value in result.items()
    if key not in ("versions", "max_kl_on_intact_tokens") and value
]
failed += [
    f"{level}.max_kl_on_intact_tokens"
    for level, r in checks["levels"].items()
    if r.get("max_kl_on_intact_tokens", 0) != 0
]
rerun = checks["dense_rerun_vs_1212"]
if isinstance(rerun, dict):
    if rerun["activations_not_bit_identical"] or rerun["validation_fields_that_differ"]:
        failed.append("dense_rerun_vs_1212")
    if not rerun["summary_identical"]:
        failed.append("dense_rerun_vs_1212.summary")
checks["failed"] = failed

(HERE.parent / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
print(json.dumps(checks, indent=2))
print("ALL CHECKS PASSED" if not failed else f"FAILED: {failed}")
sys.exit(1 if failed else 0)

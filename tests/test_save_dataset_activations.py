"""Unit tests for scripts/save_dataset_activations.py (no GPU or model weights needed)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "save_dataset_activations.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("save_dataset_activations", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load_script_module()


def test_matches_target():
    assert mod.matches_target(" Tokyo.\n", " Tokyo")
    assert mod.matches_target(" Tokyo", " Tokyo")
    assert not mod.matches_target(" Paris", " Tokyo")

    # Multi-token and numeric boundary checks
    assert mod.matches_target("81\n", "81")
    assert mod.matches_target("81.", "81")
    assert not mod.matches_target("810", "81")
    assert mod.matches_target(" New York City", " New York")

    # Code identifier boundary checks
    assert mod.matches_target(" np\n", " np")
    assert not mod.matches_target(" np_array", " np")
    assert mod.matches_target(".println('hi')", ".println")
    assert not mod.matches_target(".println2()", ".println")
    assert mod.matches_target(".h>\n", ".h")

    # Case sensitivity
    assert not mod.matches_target(" Yen", " yen", case_sensitive=True)
    assert mod.matches_target(" Yen", " yen", case_sensitive=False)


def test_select_examples_stratified_limit():
    examples = [
        {"id": "facts-1", "theme": "facts", "prompt": "a"},
        {"id": "facts-2", "theme": "facts", "prompt": "b"},
        {"id": "facts-3", "theme": "facts", "prompt": "c"},
        {"id": "ctx-1", "theme": "context", "prompt": "d"},
        {"id": "ctx-2", "theme": "context", "prompt": "e"},
        {"id": "arith-1", "theme": "arithmetic", "prompt": "f"},
        {"id": "pred-1", "theme": "predictable", "prompt": "g"},
    ]

    # Round-robin across the 4 themes
    picked = mod.select_examples(examples, limit=4)
    assert [e["id"] for e in picked] == ["facts-1", "ctx-1", "arith-1", "pred-1"]

    picked6 = mod.select_examples(examples, limit=6)
    assert [e["id"] for e in picked6] == [
        "facts-1",
        "ctx-1",
        "arith-1",
        "pred-1",
        "facts-2",
        "ctx-2",
    ]

    # Theme filter
    only_facts = mod.select_examples(examples, themes=["facts"], limit=2)
    assert [e["id"] for e in only_facts] == ["facts-1", "facts-2"]

    with pytest.raises(ValueError, match="not found"):
        mod.select_examples(examples, themes=["nonexistent"])

    with pytest.raises(ValueError, match="--limit"):
        mod.select_examples(examples, limit=0)


def test_summarize_validations():
    records = [
        {
            "id": "facts-1",
            "theme": "facts",
            "sub_type": "capital_of",
            "target": " Tokyo",
            "model_correct": True,
            "case_insensitive_match": True,
            "first_token_correct": True,
            "target_first_token_prob": 0.9,
            "next_token_entropy": 0.4,
        },
        {
            "id": "facts-2",
            "theme": "facts",
            "sub_type": "capital_of",
            "target": " Rome",
            "model_correct": False,
            "case_insensitive_match": True,
            "first_token_correct": False,
            "target_first_token_prob": 0.2,
            "next_token_entropy": 1.2,
        },
        {
            "id": "pred-2",
            "theme": "predictable",
            "sub_type": "idiom",
            "target": None,
            "model_correct": None,
            "case_insensitive_match": None,
            "first_token_correct": None,
            "target_first_token_prob": None,
            "next_token_entropy": 3.5,
        },
    ]
    summary = mod.summarize_validations(records)
    assert summary["overall"]["n_total"] == 3
    assert summary["overall"]["n_labeled"] == 2
    assert summary["overall"]["n_unlabeled"] == 1
    assert summary["overall"]["n_correct"] == 1
    assert summary["overall"]["accuracy"] == 0.5
    assert summary["overall"]["case_insensitive_accuracy"] == 1.0
    assert summary["overall"]["mean_unlabeled_entropy"] == 3.5
    assert summary["invalid_ids"] == ["facts-2"]
    assert summary["by_theme"]["predictable"]["accuracy"] is None


def test_atomic_writes_and_load_dataset(tmp_path):
    rows = [
        {"id": "ex-1", "theme": "facts", "prompt": "The capital of Japan is"},
        {"id": "ex-2", "theme": "arithmetic", "prompt": "1 + 1 = "},
    ]
    jsonl_path = tmp_path / "sample.jsonl"
    mod.write_jsonl_atomic(jsonl_path, rows)
    assert not (tmp_path / "sample.jsonl.tmp").exists()
    assert mod.load_dataset(jsonl_path) == rows

    json_path = tmp_path / "out.json"
    mod.write_json_atomic(json_path, {"ok": True})
    assert not (tmp_path / "out.json.tmp").exists()
    assert json.loads(json_path.read_text(encoding="utf-8")) == {"ok": True}


def test_parse_args_defaults():
    args = mod.parse_args([])
    assert args.input == "data/concepts/all.jsonl"
    assert args.output_dir is None
    assert args.model == "Qwen/Qwen3-8B"
    assert args.layers == list(range(16, 31))
    assert args.n_last_tokens == 20
    assert args.targets == [0, 25, 40, 50, 60]
    assert args.n_dense_tokens == 3
    assert args.limit is None
    assert not args.prepare
    assert not args.overwrite
    assert not args.load_in_8bit


def test_defaults_match_the_library():
    from procom.sparsity import TARGETS
    from procom.sparsity.teal import N_DENSE_TOKENS

    assert mod.DEFAULT_N_DENSE_TOKENS == N_DENSE_TOKENS
    assert set(mod.DEFAULT_TARGETS) == {mod.DENSE, *TARGETS}


def test_order_targets_puts_the_dense_model_first():
    assert mod.order_targets([50, 25, 0, 50]) == [0, 50, 25]
    assert mod.order_targets([60, 40]) == [60, 40]
    with pytest.raises(ValueError, match="unknown target"):
        mod.order_targets([0, 30])


def test_setting_name_and_level_settings():
    assert mod.setting_name(0) == "dense"
    assert mod.setting_name(25) == "target_25"
    base = {"model": "Qwen/Qwen3-8B", "layers": [16, 17]}
    assert mod.level_settings(base, 0, 3) == {
        **base,
        "sparsity_target": None,
        "n_dense_tokens": None,
    }
    assert mod.level_settings(base, 50, 3) == {**base, "sparsity_target": 50, "n_dense_tokens": 3}


def _write_file(path, settings):
    import torch

    from procom.activations import Activations, write_activations

    acts = Activations(
        {16: torch.zeros(2, 4, dtype=torch.bfloat16)},
        torch.arange(5),
        torch.tensor([3, 4]),
        {"id": path.stem, **settings},
    )
    return write_activations(path, acts)


def test_resume_refuses_another_level(tmp_path):
    from procom.activations.saving import _settings_match

    base = {"model": "Qwen/Qwen3-8B", "continue_final_message": True}
    dense, sparse_50 = mod.level_settings(base, 0, 3), mod.level_settings(base, 50, 3)

    path = _write_file(tmp_path / "dense.safetensors", dense)
    _settings_match(path, dense)
    with pytest.raises(ValueError, match="other settings"):
        _settings_match(path, sparse_50)

    path = _write_file(tmp_path / "sparse.safetensors", sparse_50)
    _settings_match(path, sparse_50)
    for other in (dense, mod.level_settings(base, 25, 3), mod.level_settings(base, 50, 0)):
        with pytest.raises(ValueError, match="other settings"):
            _settings_match(path, other)

    # A file written before the sparsity settings existed (dense run of 12/12) counts as dense
    path = _write_file(tmp_path / "old.safetensors", base)
    _settings_match(path, dense)
    with pytest.raises(ValueError, match="other settings"):
        _settings_match(path, sparse_50)


def test_sparse_model_leaves_the_dense_model_alone():
    with mod.sparse_model(object(), mod.DENSE, 3, per_token=True) as record:
        assert record is None


def test_kl_per_position():
    import torch

    dense = torch.tensor([[0.0, 0.0], [1.0, 2.0]])
    sparse = torch.tensor([[math.log(3.0), 0.0], [1.0, 2.0]])
    kl = mod.kl_per_position(dense, sparse)
    # p = (1/2, 1/2), q = (3/4, 1/4): KL = 1/2 ln(2/3) + 1/2 ln(2) = 1/2 ln(4/3)
    assert kl.tolist() == pytest.approx([0.5 * math.log(4 / 3), 0.0], abs=1e-6)
    assert kl.dtype == torch.float32
    assert (kl >= 0).all()


def test_summarize_kl_positions():
    # 4 prompt tokens + 2 continuation tokens: the continuation is predicted at positions 3 and 4
    kl = [0.0, 0.0, 0.0, 0.4, 0.2, 9.0]
    record = mod.summarize_kl(kl, n_prompt_tokens=4, n_continuation=2)
    assert record["kl_per_position"] == kl
    assert record["kl_first_token"] == 0.4
    assert record["kl_continuation_mean"] == pytest.approx(0.3)
    assert record["kl_n_continuation_tokens"] == 2
    with pytest.raises(ValueError, match="KL values"):
        mod.summarize_kl(kl, n_prompt_tokens=4, n_continuation=3)


def test_summarize_sparsity():
    def rec(theme, prompt, generation, first, cont, layers):
        return {
            "theme": theme,
            "sparsity": {
                "prompt_overall": prompt,
                "generation_overall": generation,
                "prompt_per_layer": layers,
            },
            "kl": {"kl_first_token": first, "kl_continuation_mean": cont},
        }

    records = [
        rec("facts", 0.5, 0.6, 0.1, 0.2, [0.4, 0.6]),
        rec("facts", 0.3, 0.4, 0.3, None, [0.2, 0.4]),
        rec("context", 0.4, 0.5, 0.2, 0.6, [0.3, None]),
    ]
    summary = mod.summarize_sparsity(records)
    assert summary["overall"]["n"] == 3
    assert summary["overall"]["prompt_sparsity"] == pytest.approx(0.4)
    assert summary["overall"]["kl_continuation_mean"] == pytest.approx(0.4)  # None skipped
    assert summary["by_theme"]["facts"]["kl_first_token"] == pytest.approx(0.2)
    assert summary["prompt_sparsity_per_layer"] == pytest.approx([0.3, 0.5])


def test_write_sparsity(tmp_path):
    import torch
    from safetensors import safe_open

    from procom.sparsity import SparsityRecord

    record = SparsityRecord(2, torch.tensor([1, 3, 1, 1, 1, 1, 1]), per_token=True)
    tokens = torch.tensor([[False, True, True]])
    record._start_pass(tokens)
    for layer in range(2):
        for projection in range(7):
            record._add(layer, projection, torch.tensor([[0, 2, 5]]), tokens, 10)

    path = mod.write_sparsity(
        tmp_path / "facts-0001.safetensors",
        record,
        torch.tensor([7, 8, 9]),
        {"id": "facts-0001", "sparsity_target": 50, "n_dense_tokens": 1},
    )
    assert not (tmp_path / "facts-0001.safetensors.tmp").exists()
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
        values = f.get_tensor("per_projection_token")
        assert f.get_tensor("input_ids").tolist() == [7, 8, 9]
    assert values.shape == (2, 7, 3)
    assert values[:, :, 0].isnan().all()  # token left intact
    assert values[0, 0, 1:].tolist() == pytest.approx([0.2, 0.5])
    assert json.loads(meta["sparsity_target"]) == 50
    assert json.loads(meta["projections"]) == ["q", "k", "v", "o", "gate", "up", "down"]
    assert json.loads(meta["macs"]) == [1, 3, 1, 1, 1, 1, 1]

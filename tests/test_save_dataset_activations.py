"""Unit tests for scripts/save_dataset_activations.py (no GPU or model weights needed)."""

from __future__ import annotations

import importlib.util
import json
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
    assert args.model == "Qwen/Qwen3-8B"
    assert args.layers == list(range(16, 31))
    assert args.n_last_tokens == 20
    assert args.limit is None
    assert not args.prepare
    assert not args.overwrite
    assert not args.load_in_8bit

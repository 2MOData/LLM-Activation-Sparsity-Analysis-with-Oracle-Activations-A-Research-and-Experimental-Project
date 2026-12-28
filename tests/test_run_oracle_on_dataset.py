"""Unit tests for scripts/run_oracle_on_dataset.py (no GPU or model weights needed)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_oracle_on_dataset.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("run_oracle_on_dataset", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load_script_module()


def test_parse_yes_no():
    assert mod.parse_yes_no("Yes") == "yes"
    assert mod.parse_yes_no("  no, it is thinking about Rome.") == "no"
    assert mod.parse_yes_no("Answer: Yes.") == "yes"
    assert mod.parse_yes_no("Yesterday") is None
    assert mod.parse_yes_no("I am not sure.") is None


def test_grade_question():
    yn_q = {"type": "yes_no", "question": "Is the model thinking about Tokyo?", "answer": "yes"}
    assert mod.grade_question(yn_q, "Yes, the model is thinking about Tokyo.") == {
        "parsed_answer": "yes",
        "correct": True,
        "unparsed": False,
    }
    assert mod.grade_question(yn_q, "No.") == {
        "parsed_answer": "no",
        "correct": False,
        "unparsed": False,
    }
    assert mod.grade_question(yn_q, "Unclear") == {
        "parsed_answer": None,
        "correct": False,
        "unparsed": True,
    }

    cand_q = {
        "type": "candidates",
        "question": "Which city is the model thinking about?",
        "candidates": ["Vienna", "Rome", "Dubai", "Tokyo"],
        "answer": "Tokyo",
    }
    res_ok = mod.grade_question(cand_q, "The model is thinking about tokyo.")
    assert res_ok["correct"] is True and res_ok["parsed_answer"] == "Tokyo"

    res_wrong = mod.grade_question(cand_q, "Rome.")
    assert res_wrong["correct"] is False and res_wrong["parsed_answer"] == "Rome"

    # Ambiguous when two candidates are mentioned
    res_amb = mod.grade_question(cand_q, "Either Tokyo or Rome.")
    assert res_amb["correct"] is False and res_amb["unparsed"] is True


def test_format_question():
    cand_q = {
        "type": "candidates",
        "question": "Which city is the model thinking about?",
        "candidates": ["Vienna", "Rome", "Dubai", "Tokyo"],
        "answer": "Tokyo",
    }
    assert mod.format_question(cand_q, include_candidates=False) == (
        "Which city is the model thinking about?"
    )
    assert mod.format_question(cand_q, include_candidates=True) == (
        "Which city is the model thinking about? Options: Vienna, Rome, Dubai, Tokyo."
    )


def test_resolve_activations_dir_and_settings(tmp_path):
    (tmp_path / "dense" / "activations").mkdir(parents=True)
    (tmp_path / "target_50" / "activations").mkdir(parents=True)
    assert mod.resolve_activations_dir(tmp_path, 0) == tmp_path / "dense" / "activations"
    assert mod.resolve_activations_dir(tmp_path, 50) == tmp_path / "target_50" / "activations"
    with pytest.raises(FileNotFoundError):
        mod.resolve_activations_dir(tmp_path, 60)

    # Flat dense directory fallback
    flat_root = tmp_path / "flat"
    (flat_root / "activations").mkdir(parents=True)
    assert mod.resolve_activations_dir(flat_root, 0) == flat_root / "activations"

    # Settings check & resume guard
    run_dir = tmp_path / "run"
    settings = {"oracle_lora": "v3", "max_new_tokens": 32}
    mod.check_or_write_settings(run_dir, settings, overwrite=False)
    mod.check_or_write_settings(run_dir, settings, overwrite=False)
    with pytest.raises(ValueError, match="different settings"):
        mod.check_or_write_settings(run_dir, {"oracle_lora": "v3", "max_new_tokens": 64}, False)
    mod.check_or_write_settings(run_dir, {"oracle_lora": "v3", "max_new_tokens": 64}, True)


def test_compute_auroc_and_yes_no_groups():
    assert mod.compute_auroc([1, 1, 0, 0], [3.0, 2.0, 1.0, 0.0]) == 1.0
    assert mod.compute_auroc([1, 0], [0.5, 0.5]) == 0.5
    assert mod.compute_auroc([1, 1], [1.0, 2.0]) is None

    class FakeTok:
        def encode(self, text, add_special_tokens=False):
            mapping = {"Yes": [1], "yes": [2], " Yes": [1], " yes": [2, 3], "No": [4], "no": [5]}
            return mapping.get(text, [99, 100])

    assert mod.yes_no_token_groups(FakeTok()) == {"yes": [1, 2], "no": [4, 5]}


def test_summarize_responses():
    rows = [
        {
            "theme": "facts",
            "sub_type": "capital_of",
            "question_type": "yes_no",
            "expected_answer": "yes",
            "correct": True,
            "unparsed": False,
            "yes_minus_no_logit": 4.2,
            "dense_model_correct": True,
        },
        {
            "theme": "facts",
            "sub_type": "capital_of",
            "question_type": "yes_no",
            "expected_answer": "no",
            "correct": False,
            "unparsed": False,
            "yes_minus_no_logit": 0.5,
            "dense_model_correct": True,
        },
        {
            "theme": "context",
            "sub_type": "ioi_template_00",
            "question_type": "candidates",
            "expected_answer": "Kevin",
            "correct": False,
            "unparsed": True,
            "yes_minus_no_logit": None,
            "dense_model_correct": False,
        },
    ]
    summary = mod.summarize_responses(rows)
    assert summary["overall"]["accuracy"] == round(1 / 3, 4)
    assert summary["overall"]["yes_no_auroc"] == 1.0
    assert summary["overall"]["yes_no_logit_accuracy"] == 0.5
    assert summary["overall_dense_correct"]["n_questions"] == 2
    assert summary["overall_dense_correct"]["yes_no_auroc"] == 1.0


def test_parse_args_defaults_and_delta_validation():
    args = mod.parse_args([])
    assert args.targets == [0, 50, 25, 40, 60]
    assert args.starts == [21, 16, 26]
    assert args.batch_size == 16
    assert args.mode == "activations"
    assert not args.include_candidates

    with pytest.raises(SystemExit):
        mod.parse_args(["--mode", "delta", "--targets", "0", "50"])

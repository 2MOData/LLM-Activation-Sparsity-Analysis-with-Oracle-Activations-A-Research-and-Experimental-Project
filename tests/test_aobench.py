import contextlib
import json
import sys
import types

import pandas as pd
import pytest
import torch

from procom.oracle import aobench
from procom.sparsity import SparsityRecord, teal


def test_every_layer_has_a_percentage():
    for layer in range(aobench.N_LAYERS):
        percent = aobench.layer_to_percent(layer)
        assert int(aobench.N_LAYERS * (percent / 100)) == layer


def test_trained_window_gets_the_paper_percentages():
    # layer_combinations of ceselder/qwen3-8b-ao-v3-best
    assert [aobench.layer_to_percent(layer) for layer in aobench.TRAINED_WINDOW] == [
        59,
        62,
        64,
        67,
        70,
    ]


def test_schedule_starts_at_the_trained_window_and_moves_outwards():
    starts = aobench.window_schedule()
    assert starts[:5] == [21, 20, 22, 19, 23]
    assert sorted(starts) == list(range(13, 32))
    assert aobench.window_layers(starts[0]) == list(aobench.TRAINED_WINDOW)
    assert max(aobench.window_layers(max(starts))) == aobench.N_LAYERS - 1


def test_schedule_with_a_stride_keeps_the_trained_window():
    assert sorted(aobench.window_schedule(stride=2)) == [13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
    assert sorted(aobench.window_schedule(first_start=14, stride=3)) == [15, 18, 21, 24, 27, 30]


def test_eta_uses_per_eval_durations_and_a_fallback():
    durations = {"a": [100.0, 200.0], "b": [50.0]}
    remaining = [(21, "a"), (21, "b"), (21, "c")]
    assert aobench.estimate_remaining_seconds(remaining, durations) == 150 + 50 + 350 / 3
    assert aobench.estimate_remaining_seconds(remaining, {}) is None


def test_judge_answer_is_read_even_when_truncated_or_badly_escaped():
    parse = aobench.parse_judge_answer
    assert parse('{"category": "vague", "reasoning": "ok"}') == {
        "category": "vague",
        "reasoning": "ok",
    }
    assert (
        parse('{"category": "correct", "reasoning": "The answer stops he')["category"] == "correct"
    )
    truncated = parse('{"specificity": 4, "correctness": 1, "reasoning": "It mentions')
    assert (truncated["specificity"], truncated["correctness"]) == (4, 1)
    assert (
        parse('{"category": "generic", "reasoning": "uses \\frac{1}{2} and $7^{999}$"}')["category"]
        == "generic"
    )
    with pytest.raises(json.JSONDecodeError):
        parse('{"reasoning": "no verdict before the cut')
    with pytest.raises(json.JSONDecodeError):
        parse("I cannot grade this.")


def test_misspelled_category_snaps_to_the_closest_allowed_one():
    prompt = (
        'Respond with ONLY a JSON object: {"category": "<one of: divergent_meaningful, '
        'divergent_noise, same>", "reasoning": "<brief explanation>"}\n\nRESPONSE A: ...'
    )
    assert aobench.snap_category("divergent_meanful", prompt) == "divergent_meaningful"
    assert aobench.snap_category("Divergent_Noise ", prompt) == "divergent_noise"
    assert aobench.snap_category("same", prompt) == "same"
    # Nothing close, or no list of categories in the prompt: left for AObench to count as failed
    assert aobench.snap_category("unsure", prompt) == "unsure"
    assert aobench.snap_category("divergent_meanful", "Rate from 1 to 5.") == "divergent_meanful"
    assert aobench.snap_category(3, prompt) == 3


def test_only_the_placeholder_adapter_report_is_hidden():
    header = "Qwen3ForCausalLM LOAD REPORT from: ceselder/qwen3-8b-ao-v3-best\nKey | Status |\n"
    placeholder = "model.layers.{0...35}.self_attn.v_proj.lora_A.default.weight | MISSING | \n"
    oracle = "model.layers.{0...35}.self_attn.v_proj.lora_A.oracle.weight | MISSING | \n"
    notes = "Notes:\n- MISSING:\tthose params were newly initialized"
    assert aobench._is_placeholder_adapter_report(header + placeholder * 4 + notes)
    assert not aobench._is_placeholder_adapter_report(header + placeholder + oracle + notes)
    assert not aobench._is_placeholder_adapter_report(
        header + "model.layers.0.mlp.weight | UNEXPECTED | \n" + notes
    )
    assert not aobench._is_placeholder_adapter_report("`torch_dtype` is deprecated!")


# ---------------------------------------------------------------------------
# Sparse target (experiment 2). AObench and the TEAL hooks are replaced by stand-ins: the hooks
# themselves are tested in test_teal.py, and the whole pipeline by the script's --check.
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_aobench(monkeypatch):
    """A stand-in for AObench.base_experiment, and a `sparsify` that only says when it is on."""
    state = {"hooks_on": False, "calls": []}

    def collect_target_activations(model, inputs_BL, config, target_lora_path):
        return {"read_with_hooks_on": state["hooks_on"]}

    base_experiment = types.ModuleType("AObench.base_experiment")
    base_experiment.collect_target_activations = collect_target_activations
    package = types.ModuleType("AObench")
    package.base_experiment = base_experiment
    monkeypatch.setitem(sys.modules, "AObench", package)
    monkeypatch.setitem(sys.modules, "AObench.base_experiment", base_experiment)

    @contextlib.contextmanager
    def sparsify(model, target, *, n_dense_tokens, record):
        state["calls"].append((target, n_dense_tokens))
        record._start_pass(torch.ones(1, 1, dtype=torch.bool))
        state["hooks_on"] = True
        try:
            yield record
        finally:
            state["hooks_on"] = False

    monkeypatch.setattr(teal, "sparsify", sparsify)
    monkeypatch.setattr(teal, "new_record", lambda model: SparsityRecord(2, torch.ones(7)))
    return base_experiment, state


def read_target(base_experiment):
    return base_experiment.collect_target_activations(
        model=None, inputs_BL={}, config=None, target_lora_path=None
    )


def test_sparse_target_cuts_only_the_reads_of_the_target(fake_aobench):
    base_experiment, state = fake_aobench
    original = base_experiment.collect_target_activations
    with aobench.sparse_target(50) as records:
        assert records == []  # nothing read yet
        assert read_target(base_experiment) == {"read_with_hooks_on": True}
        assert not state["hooks_on"]  # off again when the oracle generates
        read_target(base_experiment)
    assert base_experiment.collect_target_activations is original
    assert read_target(base_experiment) == {"read_with_hooks_on": False}
    assert state["calls"] == [(50, teal.N_DENSE_TOKENS)] * 2
    assert len(records) == 1 and records[0].n_passes == 2  # one record for the whole block


def test_sparse_target_is_removed_after_an_error(fake_aobench):
    base_experiment, _ = fake_aobench
    original = base_experiment.collect_target_activations
    with pytest.raises(RuntimeError), aobench.sparse_target(25, n_dense_tokens=5):
        raise RuntimeError
    assert base_experiment.collect_target_activations is original


def test_a_folder_holds_a_single_sparsity_setting(tmp_path):
    path = tmp_path / "sweep_settings.json"
    dense = {"prompt_layers": "actual", "sparsity_target": None, "n_dense_tokens": None}
    # A folder of experiment 1, made before the sparsity settings existed: dense
    path.write_text(json.dumps({"prompt_layers": "actual"}))
    assert aobench._check_settings(path, dense) == {"prompt_layers": "actual"}
    with pytest.raises(AssertionError, match="sparsity_target"):
        aobench._check_settings(path, dense | {"sparsity_target": 50, "n_dense_tokens": 3})
    path.write_text(json.dumps(dense | {"sparsity_target": 50, "n_dense_tokens": 3}))
    with pytest.raises(AssertionError, match="n_dense_tokens"):
        aobench._check_settings(path, dense | {"sparsity_target": 50, "n_dense_tokens": 5})
    assert aobench._check_settings(tmp_path / "new.json", dense) == {}


def test_sparsity_is_saved_and_collected(tmp_path):
    record = SparsityRecord(3, torch.ones(7))  # layer 2 never runs, as past AObench's window
    tokens = torch.ones(1, 2, dtype=torch.bool)
    record._start_pass(tokens)
    for layer in range(2):
        for projection in range(7):
            record._add(layer, projection, torch.tensor([[2, 4]]), tokens, 10)
    summary = aobench.sparsity_summary(record)
    assert summary["overall"] == pytest.approx(0.3)
    assert summary["layers_cut"] == [0, 1]
    assert summary["per_layer"][2] is None
    assert summary["per_projection"]["down"][:2] == pytest.approx([0.3, 0.3])
    assert summary["cut"][0][0] == 6 and summary["seen"][0][0] == 20

    directory = aobench.window_dir(tmp_path, 21)
    directory.mkdir(parents=True)
    (directory / "sycophancy_sparsity.json").write_text(json.dumps(summary))
    table = aobench.collect_sparsity(tmp_path)
    assert table.to_dict("records") == [
        {
            "start": 21,
            "layers": "21-25",
            "eval": "sycophancy",
            "sparsity": pytest.approx(0.3),
            "layers_cut": "0-1",
            "n_passes": 1,
        }
    ]


def test_aggregate_per_target_and_window():
    results = pd.DataFrame(
        {
            "target": [0, 0, 50, 50, 50],
            "start": [21, 21, 21, 21, 16],
            "eval": ["a", "b", "a", "b", "a"],
            "normalized": [0.6, 0.4, 0.5, 0.3, 0.2],
        }
    )
    table = aobench.aggregate_scores(results, index=["target", "start"])
    # (50, 16) lacks eval b, so it is left out
    assert table["aggregate"].to_dict() == {
        (0, 21): pytest.approx(0.5),
        (50, 21): pytest.approx(0.4),
    }

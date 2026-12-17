"""Tests of the TEAL sparsity. No model is loaded.

The hooks themselves are checked on Qwen3-8B in notebooks/tutorial_teal_sparsity.ipynb, on a Colab
GPU.
"""

import pandas as pd
import pytest
import torch

from procom.sparsity import PROJECTIONS, TARGETS, SparsityRecord, load_thresholds, tokens_to_cut
from procom.sparsity.teal import N_LAYERS, THRESHOLDS_DIR

# Size of Qwen3-8B's weight matrices, in the order of PROJECTIONS
MACS = torch.tensor(
    [4096 * 4096, 4096 * 1024, 4096 * 1024, 4096 * 4096, 4096 * 12288, 4096 * 12288, 12288 * 4096]
)


@pytest.mark.parametrize("target", TARGETS)
def test_load_thresholds(target):
    thresholds = load_thresholds(target)
    assert list(thresholds.columns) == list(PROJECTIONS)
    assert thresholds.index.tolist() == list(range(N_LAYERS))
    assert (thresholds >= 0).all(axis=None)


def test_load_thresholds_values():
    thresholds = load_thresholds(50)
    assert thresholds.loc[0, "q"] == pytest.approx(0.005812137025867248)
    assert thresholds.loc[0, "down"] == pytest.approx(0.005873849314659014)
    assert thresholds.loc[1, "gate"] == pytest.approx(0.07549090085755364)


def test_load_thresholds_unknown_target():
    with pytest.raises(ValueError, match="no thresholds"):
        load_thresholds(30)


def test_tokens_to_cut_without_mask():
    assert tokens_to_cut(5, 3).tolist() == [[False, False, False, True, True]]
    assert tokens_to_cut(3, 0).tolist() == [[True, True, True]]
    assert tokens_to_cut(2, 5).tolist() == [[False, False]]  # text shorter than n_dense_tokens


def test_tokens_to_cut_during_generation():
    assert tokens_to_cut(1, 3, n_past=2).tolist() == [[False]]
    assert tokens_to_cut(1, 3, n_past=3).tolist() == [[True]]
    # Left padding of 2: the new token is the 4th real one, then the 3rd
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]])
    assert tokens_to_cut(1, 3, mask, n_past=5).tolist() == [[True], [False]]


def test_tokens_to_cut_padding():
    left = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    assert tokens_to_cut(5, 2, left).tolist() == [
        [False, False, False, False, True],
        [False, False, True, True, True],
    ]
    right = torch.tensor([[1, 1, 1, 0, 0]])
    assert tokens_to_cut(5, 2, right).tolist() == [[False, False, True, False, False]]


def test_tokens_to_cut_rejects_other_masks():
    with pytest.raises(ValueError, match="attention mask"):
        tokens_to_cut(1, 3, torch.ones(1, 1), n_past=4)  # misses the past tokens
    with pytest.raises(ValueError, match="attention mask"):
        tokens_to_cut(4, 3, torch.ones(1, 1, 4, 4))


@pytest.mark.parametrize("target", TARGETS)
def test_mac_sparsity_of_the_published_sparsities(target):
    """The sparsities RoShift publishes next to the thresholds must average to the target."""
    table = pd.read_csv(THRESHOLDS_DIR / f"teal_qwen3-8b-base_greedy_s{target}.csv")
    published = torch.tensor(table[[f"{p}_sparsity" for p in PROJECTIONS]].to_numpy())
    record = SparsityRecord(N_LAYERS, MACS)
    record.seen += 1_000_000
    record.cut += (published * 1_000_000).round().long()
    assert 100 * record.overall() == pytest.approx(target, abs=0.2)
    assert record.per_layer() == pytest.approx(table["effective_sparsity"].to_numpy(), abs=1e-5)


def make_record(per_token=False):
    """2 layers, 2 projections of 10 inputs; the second one has 3 times more MACs."""
    return SparsityRecord(2, torch.tensor([1, 3]), per_token=per_token)


def test_record_excludes_the_tokens_left_intact():
    record = make_record()
    tokens = torch.tensor([[False, True, True], [False, False, True]])
    for layer in range(2):
        record._add(layer, 0, torch.tensor([[0, 2, 4], [0, 0, 6]]), tokens, 10)
        record._add(layer, 1, torch.tensor([[0, 8, 8], [0, 0, 8]]), tokens, 10)
    assert record.per_projection()[0].tolist() == pytest.approx([0.4, 0.8])
    assert record.per_layer().tolist() == pytest.approx([0.7, 0.7])
    assert record.overall() == pytest.approx(0.7)


def test_record_ignores_the_layers_that_did_not_run():
    record = make_record()
    tokens = torch.tensor([[True]])
    record._add(0, 0, torch.tensor([[5]]), tokens, 10)
    record._add(0, 1, torch.tensor([[5]]), tokens, 10)
    assert record.per_layer()[1].isnan()
    assert record.overall() == pytest.approx(0.5)


def test_record_per_token():
    record = make_record(per_token=True)
    # Reading a prompt of 2 tokens, then generating: one more token
    for tokens, cut in [([[False, True]], [[0, 4]]), ([[True]], [[8]])]:
        tokens, cut = torch.tensor(tokens), torch.tensor(cut)
        record._start_pass(tokens)
        for layer in range(2):
            for projection in range(2):
                record._add(layer, projection, cut, tokens, 10)
    assert record.n_passes == 2
    values = record.per_token()
    assert values[0].isnan()
    assert values[1:].tolist() == pytest.approx([0.4, 0.8])
    full = record.per_projection_token()
    assert full.shape == (2, 2, 3)
    assert full[:, :, 0].isnan().all()
    assert full[1, 1, 1:].tolist() == pytest.approx([0.4, 0.8])


def test_record_per_token_errors():
    with pytest.raises(ValueError, match="per_token=True"):
        make_record().per_token()
    with pytest.raises(ValueError, match="per_token=True"):
        make_record().per_projection_token()
    with pytest.raises(ValueError, match="one text"):
        make_record(per_token=True)._start_pass(torch.ones(2, 3, dtype=torch.bool))

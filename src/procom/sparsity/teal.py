"""TEAL activation sparsity on Qwen3-8B, with the thresholds published by RoShift.

TEAL (arXiv:2408.14690) makes the input of the 7 linear projections of each layer sparse (q, k, v,
o in the attention, gate, up, down in the FFN): an entry x is set to zero if |x| <= threshold. The
thresholds are those RoShift (arXiv:2611.20549) computed for Qwen3-8B-Base, one per layer and
projection, for 4 sparsity targets. They also work on Qwen3-8B, the model we study: see
notebooks/test_base_thresholds.ipynb.

    with sparsify(model, target=50) as record:
        model(**inputs)
    print(record.overall())

Targets and measures are MAC sparsities: the fraction of the multiplications that are skipped. A
projection counts in proportion to the size of its weight matrix.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import torch

from procom.activations.saving import _base_model

TARGETS = (25, 40, 50, 60)  # sparsity targets, in % of the MACs
PROJECTIONS = ("q", "k", "v", "o", "gate", "up", "down")
N_LAYERS = 36  # of Qwen3-8B, the only model the thresholds are made for
D_MODEL = 4096

# First tokens of each text left intact by default: in a chat prompt, those of the template before
# the content (`<|im_start|>user\n`). See notebooks/test_dense_tokens.ipynb.
N_DENSE_TOKENS = 3

# At the root of the repo, which is found because the package is installed in editable mode
THRESHOLDS_DIR = Path(__file__).resolve().parents[3] / "RoShift_thresholds"


def load_thresholds(target: int) -> pd.DataFrame:
    """RoShift's thresholds for a sparsity target: one row per layer, one column per projection."""
    if target not in TARGETS:
        raise ValueError(f"no thresholds for target {target}: choose one of {TARGETS}")
    table = pd.read_csv(THRESHOLDS_DIR / f"teal_qwen3-8b-base_greedy_s{target}.csv")
    if table["layer"].tolist() != list(range(N_LAYERS)):
        raise ValueError(
            f"expected layers 0 to {N_LAYERS - 1} in the thresholds of target {target}"
        )
    table = table.set_index("layer")[[f"{name}_threshold" for name in PROJECTIONS]]
    return table.set_axis(list(PROJECTIONS), axis="columns")


def get_projection(block, name: str):
    """The linear layer `name` (one of PROJECTIONS) of a transformer block."""
    parent = block.self_attn if name in ("q", "k", "v", "o") else block.mlp
    return getattr(parent, f"{name}_proj")


def tokens_to_cut(
    n_tokens: int,
    n_dense_tokens: int,
    attention_mask: torch.Tensor | None = None,
    n_past: int = 0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Which of the `n_tokens` tokens of a forward pass are cut, as booleans (batch, n_tokens).

    All of them, except the first `n_dense_tokens` tokens of each text and the padding.

    attention_mask: (batch, n_past + n_tokens), 0 on the padding. The first tokens of a padded
        text are counted from its first real token, on whichever side the padding is.
    n_past: number of tokens already in the cache, when the model is generating.
    """
    if attention_mask is None:
        return torch.arange(n_past, n_past + n_tokens, device=device)[None] >= n_dense_tokens
    if attention_mask.ndim != 2 or attention_mask.shape[1] != n_past + n_tokens:
        raise ValueError(
            f"expected an attention mask (batch, {n_past + n_tokens}), "
            f"got {tuple(attention_mask.shape)}"
        )
    real = attention_mask.bool()
    positions = real.cumsum(dim=1) - 1
    return (real & (positions >= n_dense_tokens))[:, n_past:]


class SparsityRecord:
    """The sparsity measured inside a `sparsify` block.

    Only the tokens that are cut count: the first tokens left intact and the padding are excluded.
    Everything is a fraction (0.5 = 50 %), NaN where nothing was cut, such as the layers the model
    did not run.

    cut, seen: (n_layers, n_projections) input entries set to zero, and input entries in total.
    macs: (n_projections,) size of the weight matrix of each projection, same in every layer.
    n_passes: forward passes of the model recorded, including those where nothing was cut.
    """

    def __init__(self, n_layers: int, macs: torch.Tensor, device=None, per_token: bool = False):
        shape = (n_layers, len(macs))
        self.cut = torch.zeros(shape, dtype=torch.long, device=device)
        self.seen = torch.zeros(shape, dtype=torch.long, device=device)
        self.macs = macs.double().cpu()
        self._per_token = per_token
        self.n_passes = 0
        # One tensor (n_layers, n_projections, n_tokens) per forward pass
        self._passes: list[torch.Tensor] = []

    def _start_pass(self, tokens: torch.Tensor) -> None:
        self.n_passes += 1
        if self._per_token:
            if len(tokens) != 1:
                raise ValueError("per_token=True needs a batch of one text")
            shape = (*self.cut.shape, tokens.shape[1])
            self._passes.append(torch.full(shape, torch.nan, device=self.cut.device))

    def _add(
        self, layer: int, projection: int, cut: torch.Tensor, tokens: torch.Tensor, width: int
    ) -> None:
        """Adds one projection: `cut` entries out of `width` for each token (batch, n_tokens)."""
        self.cut[layer, projection] += cut.sum().to(self.cut.device)
        self.seen[layer, projection] += (tokens.sum() * width).to(self.seen.device)
        if self._per_token:
            fractions = (cut[0] / width).masked_fill(~tokens[0], torch.nan)
            self._passes[-1][layer, projection] = fractions.to(self.cut.device)

    def _weighted(self, fractions: torch.Tensor) -> torch.Tensor:
        """Averages the projections (dimension 1), each one counting as its MACs."""
        weights = self.macs / self.macs.sum()
        return torch.einsum("lp...,p->l...", fractions, weights)

    def per_projection(self) -> torch.Tensor:
        """(n_layers, n_projections) fraction of the input entries cut."""
        return self.cut.cpu().double() / self.seen.cpu().double()

    def per_layer(self) -> torch.Tensor:
        """(n_layers,) MAC sparsity of each layer (local sparsity)."""
        return self._weighted(self.per_projection())

    def overall(self) -> float:
        """MAC sparsity of the whole model (global sparsity), over the layers that ran."""
        return self.per_layer().nanmean().item()

    def per_projection_token(self) -> torch.Tensor:
        """(n_layers, n_projections, n_tokens) fraction of the input entries cut, for each token.

        NaN for the tokens left intact and the layers that did not run. Needs
        `sparsify(..., per_token=True)`; the tokens are ordered as in `per_token`.
        """
        if not self._passes:
            raise ValueError(
                "no token recorded: pass per_token=True to sparsify, and run the model"
            )
        return torch.cat([fractions.cpu().double() for fractions in self._passes], dim=2)

    def per_token(self) -> torch.Tensor:
        """(n_tokens,) MAC sparsity of each token over the layers that ran, NaN if left intact.

        Needs `sparsify(..., per_token=True)`. The tokens are those the model read inside the
        block, in order: use one block per text. The last token `generate` returns is never read.
        """
        return self._weighted(self.per_projection_token()).nanmean(dim=0)


def _decoder_and_macs(model):
    """The decoder of Qwen3-8B and the size of the weight matrix of each projection."""
    decoder = _base_model(model).model
    modules = [get_projection(decoder.layers[0], name) for name in PROJECTIONS]
    if len(decoder.layers) != N_LAYERS or modules[0].in_features != D_MODEL:
        raise ValueError("the thresholds are those of Qwen3-8B, this is another model")
    macs = torch.tensor([module.in_features * module.out_features for module in modules])
    return decoder, macs


def new_record(model, per_token: bool = False) -> SparsityRecord:
    """An empty record for `model`, to add up several `sparsify` blocks (pass it as `record`)."""
    decoder, macs = _decoder_and_macs(model)
    return SparsityRecord(len(decoder.layers), macs, next(decoder.parameters()).device, per_token)


@contextlib.contextmanager
def sparsify(
    model,
    target: int,
    *,
    n_dense_tokens: int = N_DENSE_TOKENS,
    per_token: bool = False,
    record: SparsityRecord | None = None,
) -> Iterator[SparsityRecord]:
    """Inside this block, the model is sparse: TEAL cuts the inputs of its projections.

    target: sparsity target in %, one of TARGETS.
    n_dense_tokens: number of tokens left intact at the start of each text (3 by default). 0 cuts
        every token, the length of the prompt cuts the generated tokens only.
    per_token: also records the sparsity of each token (one text at a time).
    record: a record to add to (from `new_record`), to sum several blocks; it then decides
        `per_token`. By default, a new record.

    Yields the `SparsityRecord` of what is cut. Works with padded batches and with `generate`.

    The oracle is the same model with a LoRA: never run it inside the block, or it is made sparse
    too. `aobench.ask_oracle` reads the target and runs the oracle in a single call, so it cannot be
    used here: extract the activations inside the block, then ask the oracle about them outside.
    """
    if n_dense_tokens < 0:
        raise ValueError("n_dense_tokens must be >= 0")
    thresholds = load_thresholds(target).to_numpy()
    decoder, macs = _decoder_and_macs(model)
    blocks = decoder.layers
    if record is None:
        record = SparsityRecord(len(blocks), macs, next(decoder.parameters()).device, per_token)
    elif record.cut.shape != (len(blocks), len(macs)) or not torch.equal(
        record.macs, macs.double()
    ):
        raise ValueError("this record was made for another model")
    tokens = None  # the tokens cut in the current forward pass, (batch, n_tokens)

    def choose_tokens(module, args, kwargs):  # runs before the first layer
        nonlocal tokens
        if len(args) > 1:
            raise ValueError("inside sparsify, pass the model's arguments by name")
        inputs = args[0] if args else kwargs.get("input_ids")
        if inputs is None:
            inputs = kwargs["inputs_embeds"]
        cache = kwargs.get("past_key_values")
        n_past = 0 if cache is None else int(cache.get_seq_length())
        mask = kwargs.get("attention_mask")
        tokens = tokens_to_cut(inputs.shape[1], n_dense_tokens, mask, n_past, inputs.device)
        tokens = tokens.expand(len(inputs), -1)  # without a mask, the same for every text
        record._start_pass(tokens)

    def make_hook(layer, projection, threshold):
        def hook(module, args):
            x = args[0]  # (batch, n_tokens, in_features)
            here = tokens.to(x.device)
            cut = (x.abs().float() <= threshold) & here[..., None]
            record._add(layer, projection, cut.sum(dim=-1), here, x.shape[-1])
            return (x.masked_fill(cut, 0), *args[1:])  # replaces the input of the projection

        return hook

    handles = []
    try:
        handles.append(decoder.register_forward_pre_hook(choose_tokens, with_kwargs=True))
        for layer, block in enumerate(blocks):
            for p, name in enumerate(PROJECTIONS):
                hook = make_hook(layer, p, float(thresholds[layer, p]))
                handles.append(get_projection(block, name).register_forward_pre_hook(hook))
        yield record
    finally:
        for handle in handles:
            handle.remove()  # always remove the hooks, otherwise they stay active afterwards

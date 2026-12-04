"""Making the target LLM's activations sparse with TEAL (owners: Raph, Momo)."""

from procom.sparsity.teal import (
    PROJECTIONS,
    TARGETS,
    SparsityRecord,
    get_projection,
    load_thresholds,
    new_record,
    sparsify,
    tokens_to_cut,
)

__all__ = [
    "PROJECTIONS",
    "TARGETS",
    "SparsityRecord",
    "get_projection",
    "load_thresholds",
    "new_record",
    "sparsify",
    "tokens_to_cut",
]

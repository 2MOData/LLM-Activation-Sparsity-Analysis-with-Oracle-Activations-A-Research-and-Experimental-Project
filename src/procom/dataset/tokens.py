"""Tokenizer check of the targets (Qwen/Qwen3-8B tokenizer only, never the model).

`python -m procom.dataset.tokens` downloads tokenizer.json (a few MB), tokenizes every
prompt + target and writes data/concepts/token_cache.json. build_all.py then reads this
cache, so the dataset can be rebuilt offline and stays byte-for-byte reproducible.
The first target token is computed in context: tokens(prompt + target) minus
tokens(prompt), which matters for digits and code (no leading space).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import DATA_DIR, Example

TOKENIZER_NAME = "Qwen/Qwen3-8B"
CACHE_PATH = DATA_DIR / "token_cache.json"
SEP = "␟"  # symbol for unit separator, used to build readable keys


def cache_key(prompt: str, target: str) -> str:
    return prompt + SEP + target


def load_cache(path: Path = CACHE_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["entries"]


def apply_cache(examples: list[Example], cache: dict[str, dict[str, Any]]) -> None:
    """Fill target_first_token / target_single_token from the cache (null if absent)."""
    for ex in examples:
        info = cache.get(cache_key(ex.prompt, ex.target)) if ex.target is not None else None
        if info is None:
            ex.target_first_token = None
            ex.target_single_token = None
            continue
        ex.target_first_token = info["first_token"]
        ex.target_single_token = info["n_tokens"] == 1
        ex.meta["tokenization"] = {
            "tokenizer": TOKENIZER_NAME,
            "first_token_id": info["first_token_id"],
            "n_target_tokens": info["n_tokens"],
            "prefix_consistent": info["prefix_consistent"],
        }


def compute_cache(examples: list[Example]) -> dict[str, dict[str, Any]]:
    """Tokenize every (prompt, target). Needs the optional `tokenizers` dependency."""
    from tokenizers import Tokenizer  # optional dependency, imported lazily

    tok = Tokenizer.from_pretrained(TOKENIZER_NAME)

    def ids(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False).ids

    entries: dict[str, dict[str, Any]] = {}
    for ex in examples:
        if ex.target is None:
            continue
        p_ids, full_ids = ids(ex.prompt), ids(ex.prompt + ex.target)
        prefix_ok = full_ids[: len(p_ids)] == p_ids
        t_ids = full_ids[len(p_ids) :] if prefix_ok else ids(ex.target)
        entries[cache_key(ex.prompt, ex.target)] = {
            "first_token": tok.decode([t_ids[0]]),
            "first_token_id": t_ids[0],
            "n_tokens": len(t_ids),
            "prefix_consistent": prefix_ok,
        }
    return dict(sorted(entries.items()))


def main() -> None:
    from .build_all import build_examples

    examples = [ex for exs in build_examples(token_cache={}).values() for ex in exs]
    entries = compute_cache(examples)
    payload = {"tokenizer": TOKENIZER_NAME, "entries": entries}
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", "utf-8")
    n_single = sum(e["n_tokens"] == 1 for e in entries.values())
    n_bad = sum(not e["prefix_consistent"] for e in entries.values())
    print(
        f"{len(entries)} targets tokenized: {n_single} single-token, "
        f"{n_bad} not prefix-consistent -> {CACHE_PATH}"
    )


if __name__ == "__main__":
    main()

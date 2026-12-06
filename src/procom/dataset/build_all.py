"""Run the four generators and write the JSONL files, all.csv and stats.json.

Usage: python -m procom.dataset.build_all [--out-dir DIR] [--no-token-cache]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any

from . import build_arithmetic, build_context, build_facts, build_predictable
from .schema import DATA_DIR, THEMES, Example
from .tokens import apply_cache, load_cache
from .validate import compute_stats

GENERATORS = {
    "facts": build_facts.build,
    "context": build_context.build,
    "arithmetic": build_arithmetic.build,
    "predictable": build_predictable.build,
}
CSV_COLUMNS = [
    "id", "theme", "sub_type", "pair_id", "prompt", "target",
    "yes_no_question", "yes_no_answer",
    "candidates_question", "candidates", "candidates_answer",
]  # fmt: skip


def build_examples(token_cache: dict | None = None) -> dict[str, list[Example]]:
    """Build all themes; token info comes from the cache (loaded from disk if None)."""
    cache = load_cache() if token_cache is None else token_cache
    out = {}
    for theme in THEMES:
        examples = GENERATORS[theme]()
        apply_cache(examples, cache)
        out[theme] = examples
    return out


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _csv(rows: list[dict[str, Any]]) -> str:
    """Flat read-only view; several yes/no questions are joined with ' | '."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for r in rows:
        yn = [q for q in r["oracle_questions"] if q["type"] == "yes_no"]
        cq = next((q for q in r["oracle_questions"] if q["type"] == "candidates"), None)
        writer.writerow(
            [
                r["id"], r["theme"], r["sub_type"], r["pair_id"],
                r["prompt"].replace("\n", "\\n"),
                "" if r["target"] is None else r["target"].replace("\n", "\\n"),
                " | ".join(q["question"] for q in yn),
                " | ".join(q["answer"] for q in yn),
                cq["question"] if cq else "",
                "|".join(cq["candidates"]) if cq else "",
                cq["answer"] if cq else "",
            ]
        )  # fmt: skip
    return buf.getvalue()


def write_outputs(out_dir: Path, examples: dict[str, list[Example]]) -> dict[str, Any]:
    """Write <theme>.jsonl, all.jsonl, all.csv and stats.json; return the stats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    for theme in THEMES:
        rows = [ex.to_dict() for ex in examples[theme]]
        (out_dir / f"{theme}.jsonl").write_text(_jsonl(rows), encoding="utf-8")
        all_rows += rows
    (out_dir / "all.jsonl").write_text(_jsonl(all_rows), encoding="utf-8")
    (out_dir / "all.csv").write_text(_csv(all_rows), encoding="utf-8")
    stats = compute_stats(all_rows)
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--no-token-cache", action="store_true", help="leave token fields null")
    args = parser.parse_args(argv)
    examples = build_examples(token_cache={} if args.no_token_cache else None)
    stats = write_outputs(args.out_dir, examples)
    print(f"{stats['n_examples']} examples written to {args.out_dir}")


if __name__ == "__main__":
    main()

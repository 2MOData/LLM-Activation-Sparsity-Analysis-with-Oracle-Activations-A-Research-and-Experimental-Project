"""Check the concept dataset and print a report.

Usage: python -m procom.dataset.validate [--data-dir DIR]
Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .schema import (
    DATA_DIR,
    EXPECTED_PAIRS_BY_THEME,
    SEED,
    THEMES,
    check_schema,
    target_in_prompt,
)

YES_RATE_MIN, YES_RATE_MAX = 0.45, 0.55
ARITH_RE = re.compile(r"^(\d+) ([+-]) (\d+) = $")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts per theme and sub_type, yes/no balance, token checks."""
    per_theme: dict[str, Any] = {}
    for theme in THEMES:
        tr = [r for r in rows if r["theme"] == theme]
        yn = [q["answer"] for r in tr for q in r["oracle_questions"] if q["type"] == "yes_no"]
        n_yes = yn.count("yes")
        single = Counter(str(r["target_single_token"]).lower() for r in tr)
        per_theme[theme] = {
            "n_examples": len(tr),
            "n_pairs": len({r["pair_id"] for r in tr}),
            "sub_types": dict(sorted(Counter(r["sub_type"] for r in tr).items())),
            "yes_no": {
                "yes": n_yes,
                "no": len(yn) - n_yes,
                "yes_rate": round(n_yes / len(yn), 4) if yn else None,
            },
            "n_candidates_questions": sum(
                q["type"] == "candidates" for r in tr for q in r["oracle_questions"]
            ),
            "target_null": sum(r["target"] is None for r in tr),
            "target_single_token": {k: single.get(k, 0) for k in ("true", "false", "none")},
            "target_in_prompt": sum(r["target_in_prompt"] for r in tr),
        }
    return {"seed": SEED, "n_examples": len(rows), "per_theme": per_theme}


def validate_rows(rows: list[dict[str, Any]]) -> list[str]:
    """Return the list of errors (empty if the dataset is valid)."""
    errors: list[str] = []
    for r in rows:
        errors += check_schema(r)
    if errors:
        return errors

    ids = Counter(r["id"] for r in rows)
    errors += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    prompts = Counter(r["prompt"] for r in rows)
    errors += [f"duplicate prompt {p!r}" for p, n in prompts.items() if n > 1]

    for theme in THEMES:
        tr = [r for r in rows if r["theme"] == theme]
        expected_pairs = EXPECTED_PAIRS_BY_THEME[theme]
        expected_examples = 2 * expected_pairs
        if len(tr) != expected_examples:
            errors.append(f"{theme}: {len(tr)} examples, expected {expected_examples}")
        pairs: dict[str, list[dict]] = defaultdict(list)
        for r in tr:
            pairs[r["pair_id"]].append(r)
        if len(pairs) != expected_pairs:
            errors.append(f"{theme}: {len(pairs)} pairs, expected {expected_pairs}")
        for pid, members in pairs.items():
            if len(members) != 2:
                errors.append(f"{pid}: {len(members)} members, expected 2")
            elif members[0]["sub_type"] != members[1]["sub_type"]:
                errors.append(f"{pid}: members have different sub_types")
            elif members[0]["target"] is not None and members[0]["target"] == members[1]["target"]:
                errors.append(f"{pid}: both members have the same target")
        yn = [q["answer"] for r in tr for q in r["oracle_questions"] if q["type"] == "yes_no"]
        rate = yn.count("yes") / len(yn) if yn else 0.0
        if not YES_RATE_MIN <= rate <= YES_RATE_MAX:
            errors.append(f"{theme}: yes rate {rate:.3f} outside [{YES_RATE_MIN}, {YES_RATE_MAX}]")

    for r in rows:
        rid, theme = r["id"], r["theme"]
        actual = target_in_prompt(r["prompt"], r["target"])
        if actual != r["target_in_prompt"]:
            errors.append(f"{rid}: target_in_prompt field {r['target_in_prompt']} != {actual}")
        if theme == "context" and not actual:
            errors.append(f"{rid}: IOI target should be in the prompt")
        if theme != "context" and actual:
            errors.append(f"{rid}: target {r['target']!r} readable in prompt (text inversion)")
        for q in r["oracle_questions"]:
            if q["type"] != "candidates":
                continue
            if q["answer"] not in q["candidates"]:
                errors.append(f"{rid}: answer {q['answer']!r} not in candidates")
            if r["target"] is not None and q["answer"] != r["target"].strip():
                errors.append(f"{rid}: candidates answer != target")
            if theme != "context" and q["answer"].lower() in r["prompt"].lower():
                errors.append(f"{rid}: candidates answer readable in prompt")
        if theme == "arithmetic":
            errors += _check_arithmetic(r)
        if theme == "predictable":
            pred = r["meta"].get("predictability")
            if pred not in ("high", "low") or (pred == "low") != (r["target"] is None):
                errors.append(f"{rid}: predictability/target mismatch")
        elif r["target"] is None:
            errors.append(f"{rid}: target is null outside `predictable`")
    return errors


def _check_arithmetic(r: dict[str, Any]) -> list[str]:
    m = ARITH_RE.match(r["prompt"])
    if not m:
        return [f"{r['id']}: arithmetic prompt {r['prompt']!r} not of the form 'a op b = '"]
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    result = a + b if op == "+" else a - b
    errs = []
    if r["target"] != str(result):
        errs.append(f"{r['id']}: target {r['target']!r} != computed {result}")
    expected = {
        "greater than": "yes" if result > 50 else "no",
        "even": "yes" if result % 2 == 0 else "no",
    }
    for q in r["oracle_questions"]:
        for key, ans in expected.items():
            if key in q["question"] and q["answer"] != ans:
                errs.append(f"{r['id']}: wrong answer to {q['question']!r}")
    return errs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    d: Path = args.data_dir

    rows = read_jsonl(d / "all.jsonl")
    errors = validate_rows(rows)
    concat = [row for t in THEMES for row in read_jsonl(d / f"{t}.jsonl")]
    if concat != rows:
        errors.append("all.jsonl is not the concatenation of the four theme files")
    stats = compute_stats(rows)
    stats_path = d / "stats.json"
    if not stats_path.exists() or json.loads(stats_path.read_text("utf-8")) != stats:
        errors.append("stats.json is missing or out of date (rerun build_all)")

    print(f"Concept dataset report ({d})")
    print(f"  {stats['n_examples']} examples, seed {stats['seed']}")
    for theme, s in stats["per_theme"].items():
        yn = s["yes_no"]
        print(
            f"  {theme:<12} n={s['n_examples']:>3}  pairs={s['n_pairs']:>2}  "
            f"yes/no={yn['yes']}/{yn['no']} ({yn['yes_rate']:.0%} yes)  "
            f"candidates_q={s['n_candidates_questions']:>3}  "
            f"single_token={s['target_single_token']}  "
            f"target_in_prompt={s['target_in_prompt']}"
        )
        print(f"  {'':<12} sub_types={s['sub_types']}")
    if errors:
        print(f"FAILED: {len(errors)} error(s)")
        for e in errors[:50]:
            print("  -", e)
        return 1
    print("OK: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

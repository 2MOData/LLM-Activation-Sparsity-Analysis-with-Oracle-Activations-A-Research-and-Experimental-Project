"""Tests for the four-concept dataset generation and validation (offline, deterministic)."""

from __future__ import annotations

import json

from procom.dataset import build_all, validate


def test_dataset_build_is_deterministic_and_valid(tmp_path):
    first = build_all.build_examples()
    second = build_all.build_examples()

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    build_all.write_outputs(out1, first)
    build_all.write_outputs(out2, second)

    assert (out1 / "all.jsonl").read_text("utf-8") == (out2 / "all.jsonl").read_text("utf-8")
    assert (out1 / "stats.json").read_text("utf-8") == (out2 / "stats.json").read_text("utf-8")

    rows = [json.loads(line) for line in (out1 / "all.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == 420
    assert validate.validate_rows(rows) == []

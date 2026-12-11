"""Format of one example of the concept dataset, and shared helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

THEMES = ("facts", "context", "arithmetic", "predictable")
SEED = 2026
N_PAIRS = 50
N_EXAMPLES = 2 * N_PAIRS
# `facts` carries 10 extra pairs (60 pairs = 120 examples, 16 of them two-hop) for multi-hop
# analysis (RQ1).
EXPECTED_PAIRS_BY_THEME = {
    "facts": 60,
    "context": N_PAIRS,
    "arithmetic": N_PAIRS,
    "predictable": N_PAIRS,
}
# Oracle reading window: AObench default (activations of the last 20 tokens of the prompt,
# Bauer et al. 2026). Every prompt here is <= 20 Qwen3 tokens, so the whole prompt is read.
READ_POSITION = "last_20"

ROOT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT_DIR / "data" / "concepts"

FIELD_ORDER = (
    "id",
    "theme",
    "sub_type",
    "pair_id",
    "prompt",
    "target",
    "target_first_token",
    "target_single_token",
    "target_in_prompt",
    "read_position",
    "oracle_questions",
    "source",
    "meta",
)
ID_RE = re.compile(r"^(facts|context|arithmetic|predictable)-\d{4}$")
PAIR_ID_RE = re.compile(r"^(facts|context|arithmetic|predictable)-p\d{3}$")


@dataclass
class OracleQuestion:
    """A closed question asked to the oracle, with its known answer."""

    type: str  # "yes_no" or "candidates"
    question: str
    answer: str
    candidates: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": self.type, "question": self.question}
        if self.candidates is not None:
            d["candidates"] = list(self.candidates)
        d["answer"] = self.answer
        return d


@dataclass
class Example:
    """One prompt, read by the oracle over its last 20 tokens (AObench default)."""

    id: str
    theme: str
    sub_type: str
    pair_id: str
    prompt: str
    target: str | None
    oracle_questions: list[OracleQuestion]
    source: str
    meta: dict[str, Any] = field(default_factory=dict)
    target_first_token: str | None = None
    target_single_token: bool | None = None
    target_in_prompt: bool = False
    read_position: str = READ_POSITION

    def __post_init__(self) -> None:
        self.target_in_prompt = target_in_prompt(self.prompt, self.target)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "id": self.id,
            "theme": self.theme,
            "sub_type": self.sub_type,
            "pair_id": self.pair_id,
            "prompt": self.prompt,
            "target": self.target,
            "target_first_token": self.target_first_token,
            "target_single_token": self.target_single_token,
            "target_in_prompt": self.target_in_prompt,
            "read_position": self.read_position,
            "oracle_questions": [q.to_dict() for q in self.oracle_questions],
            "source": self.source,
            "meta": self.meta,
        }
        return {k: d[k] for k in FIELD_ORDER}


def target_in_prompt(prompt: str, target: str | None) -> bool:
    """Case-insensitive string search of the stripped target in the prompt."""
    if target is None or not target.strip():
        return False
    return target.strip().lower() in prompt.lower()


def example_id(theme: str, n: int) -> str:
    return f"{theme}-{n:04d}"


def pair_id(theme: str, k: int) -> str:
    return f"{theme}-p{k:03d}"


def yes_no(question: str, answer: bool) -> OracleQuestion:
    return OracleQuestion("yes_no", question, "yes" if answer else "no")


def candidates_question(question: str, candidates: list[str], answer: str) -> OracleQuestion:
    return OracleQuestion("candidates", question, answer, list(candidates))


def check_schema(row: dict[str, Any]) -> list[str]:
    """Return the schema errors of one JSON row (empty list if valid)."""
    errors: list[str] = []
    rid = row.get("id", "<no id>")
    if tuple(row.keys()) != FIELD_ORDER:
        return [f"{rid}: keys {list(row.keys())} != {list(FIELD_ORDER)}"]
    checks = [
        (isinstance(row["id"], str) and ID_RE.match(row["id"]), "bad id"),
        (row["theme"] in THEMES, "bad theme"),
        (isinstance(row["sub_type"], str) and row["sub_type"], "bad sub_type"),
        (isinstance(row["pair_id"], str) and PAIR_ID_RE.match(row["pair_id"]), "bad pair_id"),
        (row["id"].split("-")[0] == row["theme"], "id prefix != theme"),
        (row["pair_id"].split("-")[0] == row["theme"], "pair_id prefix != theme"),
        (isinstance(row["prompt"], str) and row["prompt"].strip(), "empty prompt"),
        (row["target"] is None or isinstance(row["target"], str), "bad target"),
        (
            row["target_first_token"] is None or isinstance(row["target_first_token"], str),
            "bad target_first_token",
        ),
        (row["target_single_token"] in (True, False, None), "bad target_single_token"),
        (isinstance(row["target_in_prompt"], bool), "bad target_in_prompt"),
        (row["read_position"] == READ_POSITION, f"read_position must be {READ_POSITION!r}"),
        (isinstance(row["source"], str) and row["source"], "empty source"),
        (isinstance(row["meta"], dict), "meta must be a dict"),
        (isinstance(row["oracle_questions"], list) and row["oracle_questions"], "no questions"),
    ]
    errors += [f"{rid}: {msg}" for ok, msg in checks if not ok]
    if errors:
        return errors
    n_yes_no = 0
    for q in row["oracle_questions"]:
        qtype = q.get("type")
        if qtype == "yes_no":
            n_yes_no += 1
            if list(q.keys()) != ["type", "question", "answer"] or q["answer"] not in ("yes", "no"):
                errors.append(f"{rid}: malformed yes_no question {q}")
        elif qtype == "candidates":
            if list(q.keys()) != ["type", "question", "candidates", "answer"]:
                errors.append(f"{rid}: malformed candidates question {q}")
            elif len(q["candidates"]) < 2 or len(set(q["candidates"])) != len(q["candidates"]):
                errors.append(f"{rid}: candidates must be >= 2 distinct values")
        else:
            errors.append(f"{rid}: unknown question type {qtype!r}")
    if n_yes_no == 0:
        errors.append(f"{rid}: needs at least one yes_no question")
    return errors

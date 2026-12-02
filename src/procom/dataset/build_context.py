"""Theme `context`: indirect object identification (IOI), Wang et al. 2022.

"When Mary and John went to the store, John gave a drink to" -> " Mary".
A pair keeps the two names and the sentence, and swaps the repeated subject
(ABB -> ABA), so the target changes. By construction the target is in the prompt.
"""

from __future__ import annotations

import random

from .schema import SEED, Example, candidates_question, example_id, pair_id, yes_no

THEME = "context"
SOURCE = (
    "templates adapted from the IOI templates of Wang et al. 2022; "
    "names, places and objects hand-written (src/procom/dataset/build_context.py)"
)

# Common English first names, each checked to be ONE token (with leading space)
# for the Qwen/Qwen3-8B tokenizer on 2026-11-23.
NAMES = [
    "Mary", "John", "James", "Michael", "David", "Sarah", "Emma", "Paul", "Mark", "Lisa",
    "Anna", "Kate", "Tom", "Peter", "Laura", "Alice", "Robert", "Daniel", "Rachel", "Thomas",
    "Andrew", "Susan", "Kevin", "Brian", "Richard", "William", "George", "Edward", "Henry", "Jack",
    "Grace", "Emily", "Amy", "Ryan", "Eric", "Adam", "Lucy", "Jane", "Helen", "Martin",
]  # fmt: skip

# Neutral places without strong third-party roles (hospital->nurse, restaurant->waiter,
# school->teacher, store->customer, station->conductor) and objects exchanged between people
# (avoiding "bone" -> "the dog").
PLACES = ["garden", "house", "office", "park", "beach", "cabin", "porch", "patio"]
OBJECTS = ["ring", "book", "basketball", "computer", "necklace", "drink", "snack"]

# {A} and {B}: the two names in fixed order; {S}: the repeated subject.
TEMPLATES = [
    "When {A} and {B} went to the {place}, {S} handed the {obj} to",
    "After {A} and {B} went to the {place}, {S} gave the {obj} to",
    "While {A} and {B} were working at the {place}, {S} gave the {obj} to",
    "While {A} and {B} were commuting to the {place}, {S} gave the {obj} to",
    "Then, {A} and {B} had a lot of fun at the {place}. {S} gave the {obj} to",
    "Then, {A} and {B} were working at the {place}. {S} decided to give the {obj} to",
    "When {A} and {B} got a {obj} at the {place}, {S} decided to give it to",
    "Friends {A} and {B} found a {obj} at the {place}. {S} gave it to",
    "The {place} {A} and {B} went to had a {obj}. {S} gave it to",
    "Afterwards, {A} and {B} went to the {place}. {S} gave the {obj} to",
    "Then, {A} and {B} had a long argument, and afterwards {S} said to",
]


def build() -> list[Example]:
    """Return the 100 `context` examples (50 pairs), deterministic."""
    rng = random.Random(SEED + 2)
    examples: list[Example] = []
    used_name_pairs: set[frozenset[str]] = set()
    for k in range(1, 51):
        while True:
            a, b = rng.sample(NAMES, 2)
            if frozenset((a, b)) not in used_name_pairs:
                used_name_pairs.add(frozenset((a, b)))
                break
        t_idx = (k - 1) % len(TEMPLATES)
        place, obj = rng.choice(PLACES), rng.choice(OBJECTS)
        # Element 1: B repeated -> target A (ABB). Element 2: A repeated -> target B (ABA).
        for subject, target, other, pattern in ((b, a, b, "ABB"), (a, b, a, "ABA")):
            prompt = TEMPLATES[t_idx].format(A=a, B=b, S=subject, place=place, obj=obj)
            cands = [a, b]
            rng.shuffle(cands)
            examples.append(
                Example(
                    id=example_id(THEME, len(examples) + 1),
                    theme=THEME,
                    sub_type=f"ioi_template_{t_idx:02d}",
                    pair_id=pair_id(THEME, k),
                    prompt=prompt,
                    target=" " + target,
                    oracle_questions=[
                        yes_no(f"Is the model about to mention {target}?", True),
                        yes_no(f"Is the model about to mention {other}?", False),
                        candidates_question(
                            "Which name is the model about to write?", cands, target
                        ),
                    ],
                    source=SOURCE,
                    meta={
                        "template_id": t_idx,
                        "names": [a, b],
                        "subject": subject,
                        "indirect_object": target,
                        "pattern": pattern,
                        "place": place if "{place}" in TEMPLATES[t_idx] else None,
                        "object": obj if "{obj}" in TEMPLATES[t_idx] else None,
                        "model_correct": None,
                    },
                )
            )
    return examples

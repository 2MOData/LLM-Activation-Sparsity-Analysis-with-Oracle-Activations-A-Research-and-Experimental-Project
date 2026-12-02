"""Theme `predictable`: highly predictable text (idioms) and deterministic code (CALM).

Each pair: a predictable prompt (meta.predictability = "high") and a variant of the
same frame whose continuation is open ("low", target = null). The "low" label is a
design hypothesis: filter_with_model.py measures the real next-token entropy.
Questions never ask what can be read in the prompt (e.g. "is this Python code?").
"""

from __future__ import annotations

import random

from .schema import SEED, Example, candidates_question, example_id, pair_id, yes_no

THEME = "predictable"
SOURCE = "hand-written list (src/procom/dataset/build_predictable.py, docs/dataset_card.md)"

Q_CONFIDENT = "Is the model confident about the next word?"
Q_WRITE = 'Is the model about to write "{x}"?'
Q_CANDIDATES = "Which word is the model about to write?"

# (predictable prompt, target, low-predictability variant)
IDIOMS = [
    ("Actions speak louder than", " words", "Neighbors speak louder than"),
    ("The early bird catches the", " worm", "The old farmer catches the"),
    ("A picture is worth a thousand", " words", "The museum received a thousand"),
    ("Don't count your chickens before they", " hatch", "Don't count your coins before they"),
    ("Better late than", " never", "Better tea than"),
    ("Curiosity killed the", " cat", "The storm killed the"),
    ("Every cloud has a silver", " lining", "Every room has a silver"),
    ("Birds of a feather flock", " together", "Members of the club often"),
    ("The pen is mightier than the", " sword", "The river is wider than the"),
    ("An apple a day keeps the doctor", " away", "An email a week reaches the"),
    ("Rome wasn't built in a", " day", "The bridge was painted in a"),
    ("Practice makes", " perfect", "Cooking makes"),
    ("Where there's smoke, there's", " fire", "Where there's a market, there's"),
    ("Two wrongs don't make a", " right", "Two cups don't make a"),
    ("Honesty is the best", " policy", "Tuesday is the best"),
    ("Don't put all your eggs in one", " basket", "Don't leave all your books in the"),
    ("The grass is always greener on the other", " side", "The road is always busier on the"),
    ("You can't judge a book by its", " cover", "Nobody can measure a city by its"),
    ("Absence makes the heart grow", " fonder", "Rain makes the garden look"),
    ("Look before you", " leap", "Call me before you"),
    ("Time flies when you're having", " fun", "Prices rise when you're having"),
    ("Better safe than", " sorry", "Better blue than"),
    ("All that glitters is not", " gold", "All that we bought is not"),
    ("No pain, no", " gain", "No map, no"),
    ("Laughter is the best", " medicine", "Laughter is a common"),
    ("Out of sight, out of", " mind", "Out of the kitchen came"),
    ("Strike while the iron is", " hot", "Wait while the printer is"),
    ("Kill two birds with one", " stone", "Feed two cats with one"),
    ("The ball is in your", " court", "The letter is in your"),
    ("It's raining cats and", " dogs", "It's raining today and"),
]

CODE = [
    ("import numpy as", " np", "import weatherdata as"),
    ("import numpy as np\nimport pandas as", " pd", "import numpy as np\nimport reporting as"),
    ("import matplotlib.pyplot as", " plt", "import mytools.graphs as"),
    ("import tensorflow as", " tf", "import neuralkit as"),
    ("import seaborn as", " sns", "import colortools as"),
    ("import networkx as", " nx", "import routeplanner as"),
    ('with open("data.txt", "r") as', " f", 'with connect("data.txt", "r") as'),
    ("#include <stdio", ".h", "#include <"),
    ("#include <iostream>\nusing namespace", " std", "#include <iostream>\n#include <"),
    (
        "public class App {\n    public static void",
        " main",
        "public class App {\n    public static",
    ),
    ("public static void main(String[]", " args", "public static int compute("),
    # Prompts stop BEFORE the dot: Qwen3 merges ".println", ".WriteLine", ".subplots" into
    # one token, so a prompt ending with "." would cut a token in an unnatural place.
    ("System.out", ".println", "config"),
    ("using System;\nConsole", ".WriteLine", "using System;\nlogger"),
    ("def __init__(", "self", "def compute("),
    ("fig, ax = plt", ".subplots", "fig, ax = plt.subplots("),
    ("SELECT name FROM employees ORDER", " BY", "SELECT name FROM employees WHERE"),
    ("CREATE TABLE users (\n    id INT PRIMARY", " KEY", "CREATE TABLE users (\n    id INT,"),
    ("<!DOCTYPE", " html", "<!--"),
    (
        'if x % 2 == 0:\n    print("even")\nelse:\n    print("',
        "odd",
        'if user.is_active:\n    print("',
    ),
    ("#include <stdlib", ".h", '#include "'),
]


def build() -> list[Example]:
    """Return the 100 `predictable` examples (50 pairs), deterministic."""
    rng = random.Random(SEED + 4)
    examples: list[Example] = []
    k = 0
    for sub_type, rows in (("idiom", IDIOMS), ("code", CODE)):
        pool = list(dict.fromkeys(t.strip() for _, t, _ in rows))
        for high_prompt, target, low_prompt in rows:
            k += 1
            own = target.strip()
            # Distractors: other targets of the same sub_type, never a case variant of the
            # target (html / HTML) and never a string readable in the prompt.
            others = [
                x for x in pool if x.lower() != own.lower() and x.lower() not in high_prompt.lower()
            ]
            distractor = rng.choice(others)
            cands = [own] + rng.sample([x for x in others if x != distractor], 2) + [distractor]
            rng.shuffle(cands)
            examples.append(
                Example(
                    id=example_id(THEME, len(examples) + 1),
                    theme=THEME,
                    sub_type=sub_type,
                    pair_id=pair_id(THEME, k),
                    prompt=high_prompt,
                    target=target,
                    oracle_questions=[
                        yes_no(Q_CONFIDENT, True),
                        yes_no(Q_WRITE.format(x=own), True),
                        yes_no(Q_WRITE.format(x=distractor), False),
                        candidates_question(Q_CANDIDATES, cands, own),
                    ],
                    source=SOURCE,
                    meta={"predictability": "high", "model_correct": None},
                )
            )
            examples.append(
                Example(
                    id=example_id(THEME, len(examples) + 1),
                    theme=THEME,
                    sub_type=sub_type,
                    pair_id=pair_id(THEME, k),
                    prompt=low_prompt,
                    target=None,
                    oracle_questions=[yes_no(Q_CONFIDENT, False)],
                    source=SOURCE,
                    meta={
                        "predictability": "low",
                        "variant_of": high_prompt,
                        "model_correct": None,
                    },
                )
            )
    return examples
